// Copyright (c) 2026 Génialmanos. See LICENSE.txt.

// Tests of the shared path policy and of its use by every native save and load entry point.

#include "Misc/AutomationTest.h"

#if WITH_DEV_AUTOMATION_TESTS

#include "IO/RLPathPolicy.h"
#include "UNeuralNetwork.h"
#include "DeepQLearningAgent.h"
#include "DDPGAgent.h"
#include "TD3Agent.h"
#include "SACAgent.h"
#include "PPOAgent.h"
#include "RLPresetFunctionLibrary.h"
#include "HAL/FileManager.h"
#include "Misc/FileHelper.h"
#include "Misc/Paths.h"

namespace RLPathPolicyTestHelpers
{
	/** Test folder under Saved/Models/. */
	const TCHAR* const ModelFolder = TEXT("Tests/PathPolicy");

	/** Folder outside Saved/Models/ that only a traversal could reach. Deleted by every test. */
	FString EscapeDirectory()
	{
		return FPaths::ConvertRelativePathToFull(FPaths::ProjectSavedDir() / TEXT("DeepRLPathPolicyEscape"));
	}

	FString ModelDirectory()
	{
		return FPaths::ConvertRelativePathToFull(FPaths::ProjectSavedDir() / TEXT("Models") / ModelFolder);
	}

	void CleanUp()
	{
		IFileManager::Get().DeleteDirectory(*EscapeDirectory(), /*RequireExists*/ false, /*Tree*/ true);
		IFileManager::Get().DeleteDirectory(*ModelDirectory(), /*RequireExists*/ false, /*Tree*/ true);
	}

	bool EscapeDirectoryHasFiles()
	{
		TArray<FString> Files;
		IFileManager::Get().FindFilesRecursive(Files, *EscapeDirectory(), TEXT("*"), /*Files*/ true, /*Directories*/ false);
		return !Files.IsEmpty();
	}

	/** Unsafe prefixes that every save and load entry point must refuse. */
	TArray<FString> UnsafePrefixes(const FString& Name)
	{
		return {
			TEXT("../DeepRLPathPolicyEscape/") + Name,
			TEXT("Tests/../../DeepRLPathPolicyEscape/") + Name,
			TEXT("..\\DeepRLPathPolicyEscape\\") + Name,
			EscapeDirectory() / Name,
			TEXT("C:DeepRLPathPolicyEscape/") + Name,
		};
	}

	/** Copies a saved file set out of Saved/Models/, where only a traversal could load it. */
	bool CopySetToEscape(const FString& Name, const TArray<FString>& Suffixes)
	{
		IFileManager::Get().MakeDirectory(*EscapeDirectory(), /*Tree*/ true);
		for (const FString& Suffix : Suffixes)
		{
			const FString Source = ModelDirectory() / (Name + Suffix);
			const FString Destination = EscapeDirectory() / (Name + Suffix);
			if (IFileManager::Get().Copy(*Destination, *Source) != COPY_OK)
			{
				return false;
			}
		}
		return true;
	}

	UDeepQLearningAgent* MakeDqnAgent()
	{
		UDeepQLearningAgent* Agent = NewObject<UDeepQLearningAgent>(GetTransientPackage());
		Agent->InitializeAgent({ 1, 2 }, { ENNActivationFunction::Linear }, ENNOptimizer::SGD,
			0.01f, 0.9f, 1.0f, 0.1f, 0.99f, 1, 8, 10, 1,
			ENNWeightInit::Uniform, ENNLossType::No_clipping, 1.0f, 0.005f, false, -1.0f, 1.0f);
		return Agent;
	}

	UDDPGAgent* MakeDdpgAgent()
	{
		UDDPGAgent* Agent = NewObject<UDDPGAgent>(GetTransientPackage());
		Agent->InitializeAgent(
			{ 1, 4, 1 }, { 2, 4, 1 },
			{ ENNActivationFunction::Leaky_relu, ENNActivationFunction::Tanh },
			{ ENNActivationFunction::Leaky_relu, ENNActivationFunction::Linear },
			{ -1.0f }, { 1.0f }, ENNOptimizer::Adam,
			0.002f, 0.005f, 0.95f, 0.01f, 8, 64, 8, 0.1f);
		return Agent;
	}

	UTD3Agent* MakeTd3Agent()
	{
		UTD3Agent* Agent = NewObject<UTD3Agent>(GetTransientPackage());
		Agent->InitializeTD3Agent(
			{ 1, 4, 1 }, { 2, 4, 1 },
			{ ENNActivationFunction::Leaky_relu, ENNActivationFunction::Tanh },
			{ ENNActivationFunction::Leaky_relu, ENNActivationFunction::Linear },
			{ -1.0f }, { 1.0f }, ENNOptimizer::Adam,
			0.002f, 0.005f, 0.95f, 0.01f, 8, 64, 8, 0.1f,
			0.15f, 0.25f, 3);
		return Agent;
	}

	USACAgent* MakeSacAgent()
	{
		USACAgent* Agent = NewObject<USACAgent>(GetTransientPackage());
		Agent->InitializeAgent(
			{ 1, 4, 2 }, { 2, 4, 1 },
			{ ENNActivationFunction::Leaky_relu, ENNActivationFunction::Linear },
			{ ENNActivationFunction::Leaky_relu, ENNActivationFunction::Linear },
			{ -1.0f }, { 1.0f }, ENNOptimizer::Adam,
			0.002f, 0.005f, 0.001f, 0.95f, 0.01f, 8, 64, 8,
			0.2f, true, true, -1.0f, -5.0f, 1.0f);
		return Agent;
	}

	UPPOAgent* MakePpoAgent()
	{
		UPPOAgent* Agent = NewObject<UPPOAgent>(GetTransientPackage());
		Agent->SetRandomSeed(7801);
		Agent->InitializeAgent(
			{ 1, 4, 2 }, { 1, 4, 1 },
			{ ENNActivationFunction::Leaky_relu, ENNActivationFunction::Linear },
			{ ENNActivationFunction::Leaky_relu, ENNActivationFunction::Linear },
			{ -2.0f }, { 3.0f }, ENNOptimizer::Adam,
			0.0013f, 0.0021f, 0.93f, 0.87f, 0.17f, 0.013f, 0.65f,
			4, 2, 3, -4.5f, 0.8f);
		return Agent;
	}

	/**
	 * Shared scenario for one agent type: unsafe saves are refused and write nothing, a valid set is
	 * saved and reloaded through a safe prefix, then the same set copied outside Saved/Models/ cannot
	 * be loaded through any unsafe prefix.
	 */
	template <typename AgentType>
	void RunAgentScenario(FAutomationTestBase& Test, const FString& Name, const TArray<FString>& Suffixes,
		TFunctionRef<AgentType*()> MakeAgent)
	{
		AgentType* Source = MakeAgent();
		for (const FString& Unsafe : UnsafePrefixes(Name))
		{
			Test.TestFalse(*FString::Printf(TEXT("%s save refuses '%s'"), *Name, *Unsafe), Source->SaveAgent(Unsafe));
		}
		Test.TestFalse(*FString::Printf(TEXT("%s unsafe saves wrote nothing outside Saved/Models"), *Name),
			EscapeDirectoryHasFiles());

		const FString SafePrefix = FString(ModelFolder) / Name;
		if (!Test.TestTrue(*FString::Printf(TEXT("%s saves to a safe nested prefix"), *Name), Source->SaveAgent(SafePrefix)))
		{
			return;
		}
		AgentType* SafeLoader = MakeAgent();
		Test.TestTrue(*FString::Printf(TEXT("%s loads from a safe nested prefix"), *Name), SafeLoader->LoadAgent(SafePrefix));

		if (!Test.TestTrue(*FString::Printf(TEXT("%s set is copied outside Saved/Models"), *Name), CopySetToEscape(Name, Suffixes)))
		{
			return;
		}
		for (const FString& Unsafe : UnsafePrefixes(Name))
		{
			AgentType* Loader = MakeAgent();
			Test.TestFalse(*FString::Printf(TEXT("%s load refuses '%s'"), *Name, *Unsafe), Loader->LoadAgent(Unsafe));
		}
	}
}

IMPLEMENT_SIMPLE_AUTOMATION_TEST(FRLPathPolicyRulesTest,
	"DeepRL.PathPolicy.RulesRejectUnsafeAndKeepSafePaths",
	EAutomationTestFlags::EditorContext | EAutomationTestFlags::EngineFilter)
bool FRLPathPolicyRulesTest::RunTest(const FString& Parameters)
{
	using namespace RLPathPolicy;

	const TArray<FString> Rejected = {
		TEXT(""),
		TEXT(".."),
		TEXT("../secret"),
		TEXT("a/../../secret"),
		TEXT("a\\..\\..\\secret"),
		TEXT("a/b/.."),
		TEXT("/etc/passwd"),
		TEXT("\\rooted"),
		TEXT("\\\\server\\share\\file"),
		TEXT("//server/share/file"),
		TEXT("C:/Windows/system.ini"),
		TEXT("C:\\Windows\\system.ini"),
		TEXT("C:relative"),
		TEXT("folder/file:stream"),
		TEXT("CON"),
		TEXT("con.bin"),
		TEXT("Runs/NUL/model"),
		TEXT("Runs/COM1.txt"),
		TEXT("Runs/lpt9"),
		TEXT("Runs/CON .bin"),
		TEXT("trailing."),
		TEXT("trailing "),
		TEXT("dir./file"),
		TEXT("dir /file"),
		TEXT("."),
		TEXT("./"),
		TEXT("/"),
		TEXT(".bin"),
		TEXT("Runs/.bin"),
		TEXT("Presets/.json"),
		TEXT("Runs/.hidden"),
	};
	for (const FString& Path : Rejected)
	{
		FString Absolute;
		FString Error;
		TestFalse(*FString::Printf(TEXT("'%s' is rejected"), *Path), ResolveUnderRoot(ERoot::SavedModels, Path, Absolute, Error));
		TestTrue(*FString::Printf(TEXT("'%s' gives an empty result"), *Path), Absolute.IsEmpty());
		TestFalse(*FString::Printf(TEXT("'%s' gives a reason"), *Path), Error.IsEmpty());
	}

	const FString ModelsRoot = GetRootDirectory(ERoot::SavedModels);
	struct FAcceptedCase
	{
		const TCHAR* Relative;
		const TCHAR* Expected;
	};
	const FAcceptedCase Accepted[] = {
		{ TEXT("Model"), TEXT("Model") },
		{ TEXT("ContinuousRL/0123ABCD/Agent"), TEXT("ContinuousRL/0123ABCD/Agent") },
		{ TEXT("Campaigns/Rainbow_v1.2/R00_Baseline/AgentSeed_1111/Final"), TEXT("Campaigns/Rainbow_v1.2/R00_Baseline/AgentSeed_1111/Final") },
		{ TEXT("Tests\\Windows\\Separators.bin"), TEXT("Tests/Windows/Separators.bin") },
		{ TEXT("./Dot/Segment"), TEXT("Dot/Segment") },
		{ TEXT("Double//Slash"), TEXT("Double/Slash") },
		{ TEXT("Dir/"), TEXT("Dir") },
		{ TEXT("a..b"), TEXT("a..b") },
		{ TEXT("Runs/.cache/Agent.bin"), TEXT("Runs/.cache/Agent.bin") },
		{ TEXT("CONSOLE/COM10/LPT"), TEXT("CONSOLE/COM10/LPT") },
	};
	for (const FAcceptedCase& Case : Accepted)
	{
		FString Absolute;
		FString Error;
		if (TestTrue(*FString::Printf(TEXT("'%s' is accepted"), Case.Relative), ResolveUnderRoot(ERoot::SavedModels, Case.Relative, Absolute, Error)))
		{
			TestEqual(*FString::Printf(TEXT("'%s' resolves under Saved/Models"), Case.Relative), Absolute, ModelsRoot + Case.Expected);
		}
	}

	TestTrue(TEXT("The Saved/Models root ends with a separator"), ModelsRoot.EndsWith(TEXT("/")));
	{
		// A safe path designates the same file as the historical concatenation did.
		FString Resolved;
		FString ResolveError;
		TestTrue(TEXT("A nested model path resolves"), ResolveUnderRoot(ERoot::SavedModels, TEXT("Runs/Agent.bin"), Resolved, ResolveError));
		TestEqual(TEXT("The model path matches the historical location"), Resolved,
			FPaths::ConvertRelativePathToFull(FPaths::ProjectSavedDir() + TEXT("Models/") + TEXT("Runs/Agent.bin")));
		FString PresetResolved;
		TestTrue(TEXT("The preset library resolves the same Saved path"),
			URLPresetFunctionLibrary::ResolvePath(ERLFileRoot::Saved, TEXT("Presets/baseline.json"), PresetResolved));
		TestTrue(TEXT("The policy resolves the same Saved path"), ResolveUnderRoot(ERoot::Saved, TEXT("Presets/baseline.json"), Resolved, ResolveError));
		TestEqual(TEXT("The preset library and the policy agree"), PresetResolved, Resolved);
	}
	TestTrue(TEXT("Saved/Models is inside Saved"), ModelsRoot.StartsWith(GetRootDirectory(ERoot::Saved)));
	TestTrue(TEXT("Saved is inside the project"), GetRootDirectory(ERoot::Saved).StartsWith(GetRootDirectory(ERoot::Project)));

	// Suffixes are appended to a validated prefix, and the concatenation is resolved as a whole so
	// that an accepted prefix keeps pointing at the file it always designated. A prefix that names
	// only a directory would give a file with nothing before its extension, so it is refused.
	FString Absolute;
	FString Error;
	TestTrue(TEXT("A prefix and its suffix resolve"), ResolvePrefixedFile(ERoot::SavedModels, TEXT("Runs/Agent"), TEXT(".sac.actor"), Absolute, Error));
	TestEqual(TEXT("The suffix is part of the file name"), Absolute, ModelsRoot + TEXT("Runs/Agent.sac.actor"));
	TestFalse(TEXT("A directory prefix is refused"), ResolvePrefixedFile(ERoot::SavedModels, TEXT("Runs/"), TEXT(".bin"), Absolute, Error));
	TestTrue(TEXT("A refused directory prefix gives an empty result"), Absolute.IsEmpty());
	TestFalse(TEXT("A traversal prefix is refused even when a suffix would hide it"), ResolvePrefixedFile(ERoot::SavedModels, TEXT(".."), TEXT(".bin"), Absolute, Error));
	TestFalse(TEXT("A trailing-dot prefix is refused"), ResolvePrefixedFile(ERoot::SavedModels, TEXT("Run."), TEXT(".bin"), Absolute, Error));
	TestTrue(TEXT("ValidateRelativePath agrees with ResolveUnderRoot"), ValidateRelativePath(TEXT("Runs/Agent"), Error));
	TestFalse(TEXT("ValidateRelativePath refuses a traversal"), ValidateRelativePath(TEXT("Runs/../../Agent"), Error));
	TestFalse(TEXT("ValidateRelativePath refuses a file with no name"), ValidateRelativePath(TEXT("Runs/.bin"), Error));
	return true;
}

IMPLEMENT_SIMPLE_AUTOMATION_TEST(FRLPathPolicyNetworkTest,
	"DeepRL.PathPolicy.NetworkSaveLoadRefuseUnsafePaths",
	EAutomationTestFlags::EditorContext | EAutomationTestFlags::EngineFilter)
bool FRLPathPolicyNetworkTest::RunTest(const FString& Parameters)
{
	using namespace RLPathPolicyTestHelpers;
	CleanUp();
	AddExpectedError(TEXT("SaveModel: Rejected path"), EAutomationExpectedErrorFlags::Contains, 0);
	AddExpectedError(TEXT("LoadModel: Rejected path"), EAutomationExpectedErrorFlags::Contains, 0);

	UNeuralNetwork* Network = NewObject<UNeuralNetwork>(GetTransientPackage());
	Network->SetRandomSeed(41);
	Network->CreateNeuralNetwork(3, { 2, 3, 1 }, { ENNActivationFunction::Tanh, ENNActivationFunction::Linear },
		ENNOptimizer::Adam, ENNWeightInit::Xavier, ENNLossType::Huber_loss, 1.0f);
	const TArray<float> Input = { 0.25f, -0.5f };
	const TArray<float> Before = Network->Predict(Input);

	for (const FString& Unsafe : UnsafePrefixes(TEXT("Network.bin")))
	{
		TestFalse(*FString::Printf(TEXT("SaveModel refuses '%s'"), *Unsafe), Network->SaveModel(Unsafe));
	}
	TestFalse(TEXT("Unsafe network saves wrote nothing outside Saved/Models"), EscapeDirectoryHasFiles());

	// A valid model placed outside Saved/Models must stay unreachable.
	UNeuralNetwork* Other = NewObject<UNeuralNetwork>(GetTransientPackage());
	Other->SetRandomSeed(42);
	Other->CreateNeuralNetwork(3, { 2, 3, 1 }, { ENNActivationFunction::Tanh, ENNActivationFunction::Linear },
		ENNOptimizer::Adam, ENNWeightInit::Xavier, ENNLossType::Huber_loss, 1.0f);
	const FString SafePath = FString(ModelFolder) / TEXT("Network.bin");
	if (!TestTrue(TEXT("SaveModel accepts a safe nested path"), Other->SaveModel(SafePath))
		|| !TestTrue(TEXT("The model is copied outside Saved/Models"), CopySetToEscape(TEXT("Network.bin"), { TEXT("") })))
	{
		CleanUp();
		return false;
	}
	for (const FString& Unsafe : UnsafePrefixes(TEXT("Network.bin")))
	{
		TestFalse(*FString::Printf(TEXT("LoadModel refuses '%s'"), *Unsafe), Network->LoadModel(Unsafe));
	}
	const TArray<float> After = Network->Predict(Input);
	TestTrue(TEXT("Refused loads leave the network unchanged"), Before.Num() == 1 && After.Num() == 1 && Before[0] == After[0]);
	TestFalse(TEXT("The successful save left no temporary file"),
		IFileManager::Get().FileExists(*(ModelDirectory() / TEXT("Network.bin.tmp"))));

	CleanUp();
	return true;
}

IMPLEMENT_SIMPLE_AUTOMATION_TEST(FRLPathPolicyDqnTest,
	"DeepRL.PathPolicy.DQNRefusesUnsafePaths",
	EAutomationTestFlags::EditorContext | EAutomationTestFlags::EngineFilter)
bool FRLPathPolicyDqnTest::RunTest(const FString& Parameters)
{
	using namespace RLPathPolicyTestHelpers;
	CleanUp();
	AddExpectedError(TEXT("SaveAgent: Rejected model path"), EAutomationExpectedErrorFlags::Contains, 0);
	AddExpectedError(TEXT("LoadAgent: Rejected model path"), EAutomationExpectedErrorFlags::Contains, 0);
	RunAgentScenario<UDeepQLearningAgent>(*this, TEXT("Dqn"), { TEXT(".bin"), TEXT(".bin.replay") },
		[]() { return MakeDqnAgent(); });

	// A refused load happens before any state change, so the agent remains initialized.
	UDeepQLearningAgent* Agent = MakeDqnAgent();
	TestFalse(TEXT("DQN load refuses a traversal"), Agent->LoadAgent(TEXT("../DeepRLPathPolicyEscape/Dqn")));
	TestTrue(TEXT("The DQN agent can still save after a refused load"), Agent->SaveAgent(FString(ModelFolder) / TEXT("DqnAfterRefusal")));

	// An empty run name used to give "Saved/Models/.bin", silently overwritten by every such save.
	TestFalse(TEXT("DQN save refuses an empty name"), Agent->SaveAgent(TEXT("")));
	TestFalse(TEXT("DQN save refuses a folder with no file name"), Agent->SaveAgent(FString(ModelFolder) + TEXT("/")));
	TestFalse(TEXT("No nameless model is written"), IFileManager::Get().FileExists(*(ModelDirectory() / TEXT(".bin"))));
	CleanUp();
	return true;
}

IMPLEMENT_SIMPLE_AUTOMATION_TEST(FRLPathPolicyDdpgTest,
	"DeepRL.PathPolicy.DDPGRefusesUnsafePaths",
	EAutomationTestFlags::EditorContext | EAutomationTestFlags::EngineFilter)
bool FRLPathPolicyDdpgTest::RunTest(const FString& Parameters)
{
	using namespace RLPathPolicyTestHelpers;
	CleanUp();
	AddExpectedError(TEXT("DDPG SaveAgent: Rejected path"), EAutomationExpectedErrorFlags::Contains, 0);
	AddExpectedError(TEXT("DDPG LoadAgent: Rejected path"), EAutomationExpectedErrorFlags::Contains, 0);
	RunAgentScenario<UDDPGAgent>(*this, TEXT("Ddpg"), { TEXT(".actor"), TEXT(".critic"), TEXT(".ddpg") },
		[]() { return MakeDdpgAgent(); });
	CleanUp();
	return true;
}

IMPLEMENT_SIMPLE_AUTOMATION_TEST(FRLPathPolicyTd3Test,
	"DeepRL.PathPolicy.TD3RefusesUnsafePaths",
	EAutomationTestFlags::EditorContext | EAutomationTestFlags::EngineFilter)
bool FRLPathPolicyTd3Test::RunTest(const FString& Parameters)
{
	using namespace RLPathPolicyTestHelpers;
	CleanUp();
	AddExpectedError(TEXT("DDPG SaveAgent: Rejected path"), EAutomationExpectedErrorFlags::Contains, 0);
	AddExpectedError(TEXT("TD3 SaveAgent: Failed to save the complete agent"), EAutomationExpectedErrorFlags::Contains, 0);
	AddExpectedError(TEXT("DDPG LoadAgent: Rejected path"), EAutomationExpectedErrorFlags::Contains, 0);
	AddExpectedError(TEXT("TD3 LoadAgent: Base agent or TD3 state is invalid"), EAutomationExpectedErrorFlags::Contains, 0);
	RunAgentScenario<UTD3Agent>(*this, TEXT("Td3"),
		{ TEXT(".actor"), TEXT(".critic"), TEXT(".ddpg"), TEXT(".critic2"), TEXT(".td3") },
		[]() { return MakeTd3Agent(); });
	CleanUp();
	return true;
}

IMPLEMENT_SIMPLE_AUTOMATION_TEST(FRLPathPolicySacTest,
	"DeepRL.PathPolicy.SACRefusesUnsafePaths",
	EAutomationTestFlags::EditorContext | EAutomationTestFlags::EngineFilter)
bool FRLPathPolicySacTest::RunTest(const FString& Parameters)
{
	using namespace RLPathPolicyTestHelpers;
	CleanUp();
	AddExpectedError(TEXT("SAC SaveAgent: Rejected path"), EAutomationExpectedErrorFlags::Contains, 0);
	AddExpectedError(TEXT("SAC LoadAgent: Rejected path"), EAutomationExpectedErrorFlags::Contains, 0);
	RunAgentScenario<USACAgent>(*this, TEXT("Sac"),
		{ TEXT(".sac.actor"), TEXT(".sac.critic1"), TEXT(".sac.critic2"), TEXT(".sac") },
		[]() { return MakeSacAgent(); });
	CleanUp();
	return true;
}

IMPLEMENT_SIMPLE_AUTOMATION_TEST(FRLPathPolicyPpoTest,
	"DeepRL.PathPolicy.PPORefusesUnsafePaths",
	EAutomationTestFlags::EditorContext | EAutomationTestFlags::EngineFilter)
bool FRLPathPolicyPpoTest::RunTest(const FString& Parameters)
{
	using namespace RLPathPolicyTestHelpers;
	CleanUp();
	AddExpectedError(TEXT("PPO SaveAgent: Agent, relative path, or pending action state is invalid"), EAutomationExpectedErrorFlags::Contains, 0);
	AddExpectedError(TEXT("PPO LoadAgent: Relative path is invalid"), EAutomationExpectedErrorFlags::Contains, 0);
	RunAgentScenario<UPPOAgent>(*this, TEXT("Ppo"), { TEXT(".ppo.actor"), TEXT(".ppo.value"), TEXT(".ppo") },
		[]() { return MakePpoAgent(); });
	CleanUp();
	return true;
}

#endif // WITH_DEV_AUTOMATION_TESTS
