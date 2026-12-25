// Copyright (c) 2026 Génialmanos. See LICENSE.txt.

#include "Misc/AutomationTest.h"

#if WITH_DEV_AUTOMATION_TESTS

#include "DeepQLearningAgent.h"
#include "RLConfigFunctionLibrary.h"
#include "UNeuralNetwork.h"
#include "HAL/FileManager.h"
#include "Misc/FileHelper.h"
#include "Misc/Paths.h"

IMPLEMENT_SIMPLE_AUTOMATION_TEST(
	FDeepRLExperimentNamingTest,
	"DeepRL.Agent.ExperimentNaming",
	EAutomationTestFlags::EditorContext | EAutomationTestFlags::EngineFilter)

bool FDeepRLExperimentNamingTest::RunTest(const FString& Parameters)
{
	UDeepQLearningAgent* Agent = NewObject<UDeepQLearningAgent>(GetTransientPackage());
	Agent->SetExperimentName(TEXT("  Grid: Test/Run  "), false);

	TestEqual(TEXT("Run name is trimmed and safe for a file name"), Agent->GetExperimentRunName(), TEXT("Grid__Test_Run"));
	TestEqual(TEXT("CSV uses the same run name"), FPaths::GetCleanFilename(Agent->GetExperimentLogPath()), TEXT("Grid__Test_Run.csv"));

	// SetLogFilePath used to accept a raw path and could therefore root the CSV outside the
	// project. Now that SetExperimentName is the only entry point, the directory is an invariant.
	const FString ExpectedDirectory = FPaths::ConvertRelativePathToFull(FPaths::ProjectSavedDir() / TEXT("Logs"));
	const FString ActualDirectory = FPaths::ConvertRelativePathToFull(FPaths::GetPath(Agent->GetExperimentLogPath()));
	TestEqual(TEXT("The CSV always lives under Saved/Logs"), ActualDirectory, ExpectedDirectory);

	Agent->SetExperimentName(FString(), true);
	TestEqual(TEXT("An empty name falls back to a safe run name"),
		Agent->GetExperimentRunName().Left(15), TEXT("DQL_Experiment_"));

	return true;
}

IMPLEMENT_SIMPLE_AUTOMATION_TEST(
	FDeepRLLogAppendTest,
	"DeepRL.Agent.LogAppendsInsteadOfTruncating",
	EAutomationTestFlags::EditorContext | EAutomationTestFlags::EngineFilter)

bool FDeepRLLogAppendTest::RunTest(const FString& Parameters)
{
	UDeepQLearningAgent* Agent = NewObject<UDeepQLearningAgent>(GetTransientPackage());
	Agent->SetExperimentName(TEXT("Tests_DeepRL_LogAppend"), false);
	const FString CsvPath = Agent->GetExperimentLogPath();
	IFileManager::Get().MakeDirectory(*FPaths::GetPath(CsvPath), true);

	const FString ExistingContent =
		TEXT("Episode,Result,Steps,TotalReward,Epsilon,BufferSize,Comment\n")
		TEXT("1,W,10,1.00,0.5000,4,\"first\"\n")
		TEXT("2,L,12,-1.00,0.4000,5,\"second\"\n");
	if (!TestTrue(TEXT("Existing CSV fixture is written"),
		FFileHelper::SaveStringToFile(ExistingContent, *CsvPath,
			FFileHelper::EEncodingOptions::ForceUTF8WithoutBOM)))
	{
		return false;
	}

	Agent->LogEpisodeResult(true, 7, 2.5f, TEXT("Café result"));

	FString LoadedContent;
	TestTrue(TEXT("CSV can be read after append"), FFileHelper::LoadFileToString(LoadedContent, *CsvPath));
	TestTrue(TEXT("Existing CSV rows are preserved"), LoadedContent.StartsWith(ExistingContent));
	TestTrue(TEXT("Episode numbering resumes at the next data row"), LoadedContent.Contains(TEXT("\n3,W,7,2.50")));
	TestTrue(TEXT("Accented UTF-8 text survives the append"), LoadedContent.Contains(TEXT("Café result")));
	TestTrue(TEXT("The appended row records the training phase"),
		LoadedContent.Contains(TEXT("Café result\",Train")));

	TArray<uint8> Bytes;
	TestTrue(TEXT("CSV bytes can be read"), FFileHelper::LoadFileToArray(Bytes, *CsvPath));
	const bool bHasUtf8Bom = Bytes.Num() >= 3 && Bytes[0] == 0xEF && Bytes[1] == 0xBB && Bytes[2] == 0xBF;
	TestFalse(TEXT("CSV has no UTF-8 BOM"), bHasUtf8Bom);
	TestFalse(TEXT("CSV is not a UTF-16 byte stream"), Bytes.Contains(0));

	IFileManager::Get().Delete(*CsvPath, false, true, true);
	return true;
}

IMPLEMENT_SIMPLE_AUTOMATION_TEST(
	FDeepRLLongExperimentNameTest,
	"DeepRL.Agent.LongExperimentNameKeepsSeedAndTimestamp",
	EAutomationTestFlags::EditorContext | EAutomationTestFlags::EngineFilter)

bool FDeepRLLongExperimentNameTest::RunTest(const FString& Parameters)
{
	const FString LongName = FString::ChrN(100, TEXT('A'));
	const FString SafeName = URLConfigFunctionLibrary::MakeSafeRunName(LongName, 42, true, true);
	TestTrue(TEXT("Safe run name stays within the complete 80-character limit"), SafeName.Len() <= 80);
	TestTrue(TEXT("Safe run name keeps the seed suffix"), SafeName.Contains(TEXT("_seed42_")));
	TestTrue(TEXT("Safe run name keeps a full timestamp suffix"),
		SafeName.Len() >= 20 && SafeName[SafeName.Len() - 20] == TEXT('_'));

	UDeepQLearningAgent* Agent = NewObject<UDeepQLearningAgent>(GetTransientPackage());
	Agent->SetExperimentName(SafeName, false);
	TestEqual(TEXT("SetExperimentName preserves an already formed run name"),
		Agent->GetExperimentRunName(), SafeName);
	TestTrue(TEXT("CSV path keeps the seed and timestamp"),
		FPaths::GetBaseFilename(Agent->GetExperimentLogPath()).Contains(TEXT("_seed42_")));
	return true;
}

IMPLEMENT_SIMPLE_AUTOMATION_TEST(
	FDeepRLModelPathNormalizationTest,
	"DeepRL.Agent.ModelPathIsNormalizedToBin",
	EAutomationTestFlags::EditorContext | EAutomationTestFlags::EngineFilter)

bool FDeepRLModelPathNormalizationTest::RunTest(const FString& Parameters)
{
	const auto InitializeSmallAgent = []()
	{
		UDeepQLearningAgent* Agent = NewObject<UDeepQLearningAgent>(GetTransientPackage());
		Agent->InitializeAgent({ 1, 2 }, { ENNActivationFunction::Linear }, ENNOptimizer::SGD,
			0.01f, 0.9f, 1.0f, 0.1f, 0.99f, 1, 8, 10, 1,
			ENNWeightInit::Uniform, ENNLossType::No_clipping, 1.0f, 0.005f, false, -1.0f, 1.0f);
		return Agent;
	};

	const FString RelativeBase = TEXT("Tests/DeepRL_PathNormalization");
	const FString NormalizedModelPath = FPaths::ProjectSavedDir() / TEXT("Models") / (RelativeBase + TEXT(".bin"));
	const FString NormalizedReplayPath = NormalizedModelPath + TEXT(".replay");
	IFileManager::Get().Delete(*NormalizedModelPath, false, true, true);
	IFileManager::Get().Delete(*NormalizedReplayPath, false, true, true);

	UDeepQLearningAgent* Source = InitializeSmallAgent();
	TestTrue(TEXT("SaveAgent accepts a path without an extension"), Source->SaveAgent(RelativeBase));
	TestTrue(TEXT("Model is saved with a .bin extension"), FPaths::FileExists(NormalizedModelPath));
	TestTrue(TEXT("Replay sidecar is paired with the normalized .bin path"), FPaths::FileExists(NormalizedReplayPath));

	UDeepQLearningAgent* Loaded = InitializeSmallAgent();
	TestTrue(TEXT("LoadAgent resolves the normalized .bin path"), Loaded->LoadAgent(RelativeBase));

	const FString LegacyRelativePath = TEXT("Tests/DeepRL_LegacyNoExtension");
	const FString LegacyFullPath = FPaths::ProjectSavedDir() / TEXT("Models") / LegacyRelativePath;
	const FString LegacyNormalizedPath = LegacyFullPath + TEXT(".bin");
	IFileManager::Get().Delete(*LegacyFullPath, false, true, true);
	IFileManager::Get().Delete(*LegacyNormalizedPath, false, true, true);
	UNeuralNetwork* LegacyNetwork = NewObject<UNeuralNetwork>(GetTransientPackage());
	LegacyNetwork->CreateNeuralNetwork(2, { 1, 2 }, { ENNActivationFunction::Linear },
		ENNOptimizer::SGD, ENNWeightInit::Uniform, ENNLossType::No_clipping, 1.0f);
	TestTrue(TEXT("Legacy extensionless model fixture is saved"), LegacyNetwork->SaveModel(LegacyRelativePath));
	UDeepQLearningAgent* LegacyLoader = InitializeSmallAgent();
	TestTrue(TEXT("LoadAgent falls back to an existing extensionless model"),
		LegacyLoader->LoadAgent(LegacyRelativePath));

	IFileManager::Get().Delete(*NormalizedModelPath, false, true, true);
	IFileManager::Get().Delete(*NormalizedReplayPath, false, true, true);
	IFileManager::Get().Delete(*LegacyFullPath, false, true, true);
	IFileManager::Get().Delete(*(LegacyNormalizedPath + TEXT(".replay")), false, true, true);
	return true;
}

IMPLEMENT_SIMPLE_AUTOMATION_TEST(
	FDeepRLRequireReplayOnLoadTest,
	"DeepRL.Agent.ResumeFailsLoudlyWithoutReplay",
	EAutomationTestFlags::EditorContext | EAutomationTestFlags::EngineFilter)

bool FDeepRLRequireReplayOnLoadTest::RunTest(const FString& Parameters)
{
	const auto InitializeSmallAgent = []()
	{
		UDeepQLearningAgent* Agent = NewObject<UDeepQLearningAgent>(GetTransientPackage());
		Agent->InitializeAgent({ 1, 2 }, { ENNActivationFunction::Linear }, ENNOptimizer::SGD,
			0.01f, 0.9f, 1.0f, 0.1f, 0.99f, 1, 8, 10, 1,
			ENNWeightInit::Uniform, ENNLossType::No_clipping, 1.0f, 0.005f, false, -1.0f, 1.0f);
		return Agent;
	};

	const FString RelativeBase = TEXT("Tests/DeepRL_RequiredReplay");
	const FString ModelPath = FPaths::ProjectSavedDir() / TEXT("Models") / (RelativeBase + TEXT(".bin"));
	const FString ReplayPath = ModelPath + TEXT(".replay");
	UDeepQLearningAgent* Source = InitializeSmallAgent();
	if (!TestTrue(TEXT("Agent fixture saves model and replay"), Source->SaveAgent(RelativeBase)))
	{
		return false;
	}
	IFileManager::Get().Delete(*ReplayPath, false, true, true);

	AddExpectedError(TEXT("LoadAgent: No .replay file found and bRequireReplayOnLoad is enabled"),
		EAutomationExpectedErrorFlags::Contains, 1);
	UDeepQLearningAgent* StrictLoader = InitializeSmallAgent();
	StrictLoader->bRequireReplayOnLoad = true;
	TestFalse(TEXT("Required replay sidecar makes resume fail"), StrictLoader->LoadAgent(RelativeBase));

	UDeepQLearningAgent* PermissiveLoader = InitializeSmallAgent();
	TestTrue(TEXT("Default policy still allows a weights-only load"), PermissiveLoader->LoadAgent(RelativeBase));

	IFileManager::Get().Delete(*ModelPath, false, true, true);
	return true;
}

IMPLEMENT_SIMPLE_AUTOMATION_TEST(
	FDeepRLLogPhaseColumnTest,
	"DeepRL.Agent.LogRecordsEvaluationPhase",
	EAutomationTestFlags::EditorContext | EAutomationTestFlags::EngineFilter)

bool FDeepRLLogPhaseColumnTest::RunTest(const FString& Parameters)
{
	// Epsilon cannot be used to tell training from evaluation: a NoisyNet run keeps epsilon at zero
	// from start to finish, so the CSV has to name the phase itself.
	UDeepQLearningAgent* Agent = NewObject<UDeepQLearningAgent>(GetTransientPackage());
	Agent->SetExperimentName(TEXT("Tests_DeepRL_LogPhase"), false);
	const FString CsvPath = Agent->GetExperimentLogPath();
	IFileManager::Get().MakeDirectory(*FPaths::GetPath(CsvPath), true);
	IFileManager::Get().Delete(*CsvPath, false, true, true);

	Agent->LogEpisodeResult(true, 5, 1.0f, TEXT("during training"));
	Agent->SetEvaluationMode(true);
	Agent->LogEpisodeResult(false, 9, -2.0f, TEXT("during evaluation"));

	FString Content;
	if (!TestTrue(TEXT("CSV can be read"), FFileHelper::LoadFileToString(Content, *CsvPath)))
	{
		return false;
	}

	TArray<FString> Lines;
	Content.ParseIntoArrayLines(Lines, true);
	if (!TestEqual(TEXT("Header plus two data rows were written"), Lines.Num(), 3))
	{
		return false;
	}

	TestEqual(TEXT("Phase is the last column of the header"), Lines[0],
		TEXT("Episode,Result,Steps,TotalReward,Epsilon,BufferSize,Comment,Phase"));
	TestTrue(TEXT("A training episode is tagged Train"), Lines[1].EndsWith(TEXT(",Train")));
	TestTrue(TEXT("An evaluation episode is tagged Eval"), Lines[2].EndsWith(TEXT(",Eval")));

	// The columns that existed before Phase keep their position.
	TArray<FString> Columns;
	Lines[1].ParseIntoArray(Columns, TEXT(","), false);
	TestEqual(TEXT("Episode index is still the first column"), Columns[0], TEXT("1"));
	TestEqual(TEXT("Result is still the second column"), Columns[1], TEXT("W"));
	TestEqual(TEXT("Steps is still the third column"), Columns[2], TEXT("5"));

	IFileManager::Get().Delete(*CsvPath, false, true, true);
	return true;
}

#endif
