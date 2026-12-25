// Copyright (c) 2026 Génialmanos. See LICENSE.txt.

// UNeuralNetwork::LoadModel must leave its target bit-identical after every failure, and
// SaveModel must never replace a checkpoint with an incomplete file.

#include "Misc/AutomationTest.h"

#if WITH_DEV_AUTOMATION_TESTS

#include "LegacyCheckpointTestUtils.h"
#include "UNeuralNetwork.h"
#include "HAL/FileManager.h"
#include "Misc/FileHelper.h"
#include "Misc/Paths.h"

#include <limits>

namespace RLTransactionalLoadTestHelpers
{
	using namespace RLLegacyCheckpointTestUtils;

	const TCHAR* const Folder = TEXT("Tests/TransactionalLoad");

	FString Relative(const FString& Name)
	{
		return FString(Folder) / Name;
	}

	enum class ENetworkKind : uint8
	{
		Plain,
		NoisyDueling,
		DuelingC51,
		NoisyC51,
	};

	const ENetworkKind AllKinds[] = { ENetworkKind::Plain, ENetworkKind::NoisyDueling, ENetworkKind::DuelingC51, ENetworkKind::NoisyC51 };

	const TCHAR* KindName(ENetworkKind Kind)
	{
		switch (Kind)
		{
		case ENetworkKind::Plain: return TEXT("Plain");
		case ENetworkKind::NoisyDueling: return TEXT("NoisyDueling");
		case ENetworkKind::DuelingC51: return TEXT("DuelingC51");
		case ENetworkKind::NoisyC51:
		default: return TEXT("NoisyC51");
		}
	}

	/** Builds a seeded network of the requested head combination; equal seeds give identical networks. */
	UNeuralNetwork* MakeNetwork(ENetworkKind Kind, int32 Seed)
	{
		UNeuralNetwork* Network = NewObject<UNeuralNetwork>(GetTransientPackage());
		Network->SetRandomSeed(Seed);
		const TArray<int32> Sizes = { 3, 5, 2 };
		const TArray<ENNActivationFunction> Activations = { ENNActivationFunction::Leaky_relu, ENNActivationFunction::Linear };
		switch (Kind)
		{
		case ENetworkKind::Plain:
			Network->CreateNeuralNetwork(3, Sizes, Activations, ENNOptimizer::Adam, ENNWeightInit::Xavier, ENNLossType::Huber_loss, 1.0f);
			break;
		case ENetworkKind::NoisyDueling:
			Network->CreateNeuralNetworkEx(3, Sizes, Activations, ENNOptimizer::Adam, ENNWeightInit::He,
				ENNLossType::Huber_loss, 1.0f, /*Dueling*/ true, /*Noisy*/ true, 0.5f);
			break;
		case ENetworkKind::DuelingC51:
			Network->CreateNeuralNetworkEx(3, Sizes, Activations, ENNOptimizer::Rmsprop, ENNWeightInit::He,
				ENNLossType::No_clipping, 1.0f, /*Dueling*/ true, /*Noisy*/ false, 0.5f, /*C51*/ true, 11, -5.0f, 5.0f);
			break;
		case ENetworkKind::NoisyC51:
		default:
			Network->CreateNeuralNetworkEx(3, Sizes, Activations, ENNOptimizer::SGD, ENNWeightInit::He,
				ENNLossType::Gradient_clipping, 1.0f, /*Dueling*/ false, /*Noisy*/ true, 0.4f, /*C51*/ true, 7, -2.0f, 3.0f);
			break;
		}
		return Network;
	}

	/** A valid legacy v6 file of the same head combination with different parameter values. */
	FLegacyNetworkFields MakeFields(ENetworkKind Kind, int32 Seed)
	{
		switch (Kind)
		{
		case ENetworkKind::Plain:
			return MakeConsistentFields({ 3, 5, 2 }, ENNOptimizer::Adam, false, false, 0, Seed);
		case ENetworkKind::NoisyDueling:
			return MakeConsistentFields({ 3, 5, 2 }, ENNOptimizer::Adam, true, true, 0, Seed);
		case ENetworkKind::DuelingC51:
			return MakeConsistentFields({ 3, 5, 2 }, ENNOptimizer::Rmsprop, true, false, 11, Seed);
		case ENetworkKind::NoisyC51:
		default:
			return MakeConsistentFields({ 3, 5, 2 }, ENNOptimizer::SGD, false, true, 7, Seed);
		}
	}

	/** Applies the same deterministic update to any head combination. */
	void TrainOnce(UNeuralNetwork* Network)
	{
		const TArray<TArray<float>> States = { { 0.1f, -0.2f, 0.3f }, { -0.4f, 0.5f, 0.0f } };
		const TArray<int32> Actions = { 0, 1 };
		const TArray<float> SampleWeights = { 1.0f, 1.0f };
		if (Network->IsDistributional())
		{
			const int32 Atoms = Network->GetNumAtoms();
			TArray<float> Target;
			Target.Init(1.0f / static_cast<float>(Atoms), Atoms);
			Network->TrainOnDistributionalQBatch(States, Actions, { Target, Target }, SampleWeights, 0.01f);
		}
		else
		{
			Network->TrainOnQBatch(States, Actions, { 0.5f, -0.25f }, SampleWeights, 0.01f);
		}
	}

	/** Serialized state of a network, read back from a temporary file. */
	bool Snapshot(UNeuralNetwork* Network, const FString& Name, TArray<uint8>& OutBytes)
	{
		const bool bSaved = Network->SaveModel(Relative(Name));
		const FString FullPath = ModelFullPath(Folder, Name);
		const bool bRead = bSaved && FFileHelper::LoadFileToArray(OutBytes, *FullPath);
		IFileManager::Get().Delete(*FullPath, false, true, true);
		return bRead;
	}

	TArray<TArray<float>> Probe(UNeuralNetwork* Network)
	{
		return {
			Network->Predict({ 0.1f, 0.2f, 0.3f }),
			Network->Predict({ -1.0f, 0.5f, 2.0f }),
			Network->Predict({ 0.0f, 0.0f, 0.0f }),
		};
	}

	/** Exact, bitwise comparison of prediction sets. */
	bool SameBits(const TArray<TArray<float>>& A, const TArray<TArray<float>>& B)
	{
		if (A.Num() != B.Num())
		{
			return false;
		}
		for (int32 Index = 0; Index < A.Num(); ++Index)
		{
			if (A[Index].Num() == 0 || A[Index].Num() != B[Index].Num()
				|| FMemory::Memcmp(A[Index].GetData(), B[Index].GetData(), A[Index].Num() * sizeof(float)) != 0)
			{
				return false;
			}
		}
		return true;
	}

	/**
	 * Proves that Target is indistinguishable from its untouched Twin: identical serialized state,
	 * identical predictions, identical random stream (noise draws) and identical next update.
	 * Both networks are modified by the comparison itself, so call it once, last.
	 */
	void ExpectIdentical(FAutomationTestBase& Test, UNeuralNetwork* Target, UNeuralNetwork* Twin, const FString& Context)
	{
		TArray<uint8> TargetBytes;
		TArray<uint8> TwinBytes;
		Test.TestTrue(Context + TEXT(": snapshots are written"),
			Snapshot(Target, TEXT("TargetSnapshot.bin"), TargetBytes) && Snapshot(Twin, TEXT("TwinSnapshot.bin"), TwinBytes));
		Test.TestTrue(Context + TEXT(": serialized state is identical"), TargetBytes == TwinBytes);
		Test.TestTrue(Context + TEXT(": predictions are identical"), SameBits(Probe(Target), Probe(Twin)));

		Target->ResampleNoise();
		Twin->ResampleNoise();
		Test.TestTrue(Context + TEXT(": random stream is identical"), SameBits(Probe(Target), Probe(Twin)));

		TrainOnce(Target);
		TrainOnce(Twin);
		Test.TestTrue(Context + TEXT(": next update is identical"),
			Snapshot(Target, TEXT("TargetSnapshot.bin"), TargetBytes) && Snapshot(Twin, TEXT("TwinSnapshot.bin"), TwinBytes)
			&& TargetBytes == TwinBytes);
		Test.TestTrue(Context + TEXT(": predictions after the update are identical"), SameBits(Probe(Target), Probe(Twin)));
	}

	/** Target and Twin start equal and carry non-trivial optimizer state. */
	void MakePair(ENetworkKind Kind, UNeuralNetwork*& OutTarget, UNeuralNetwork*& OutTwin)
	{
		OutTarget = MakeNetwork(Kind, 9100 + static_cast<int32>(Kind));
		OutTwin = MakeNetwork(Kind, 9100 + static_cast<int32>(Kind));
		TrainOnce(OutTarget);
		TrainOnce(OutTwin);
	}

	/** Writes Bytes, tries to load them into Target and reports whether the load was refused. */
	bool LoadIsRefused(UNeuralNetwork* Target, const TArray<uint8>& Bytes)
	{
		if (!WriteModelFile(Folder, TEXT("Candidate.bin"), Bytes))
		{
			return false;
		}
		return !Target->LoadModel(Relative(TEXT("Candidate.bin")));
	}
}

IMPLEMENT_SIMPLE_AUTOMATION_TEST(FRLTransactionalLoadValidFixtureTest,
	"DeepRL.TransactionalLoad.LegacyFixturesLoad",
	EAutomationTestFlags::EditorContext | EAutomationTestFlags::EngineFilter)
bool FRLTransactionalLoadValidFixtureTest::RunTest(const FString& Parameters)
{
	using namespace RLTransactionalLoadTestHelpers;
	DeleteModelFolder(Folder);

	// The corruption tests below start from these fixtures, so each one must load when intact.
	for (const ENetworkKind Kind : AllKinds)
	{
		const FLegacyNetworkFields Fields = MakeFields(Kind, 77);
		UNeuralNetwork* Loaded = NewObject<UNeuralNetwork>(GetTransientPackage());
		TestTrue(FString::Printf(TEXT("%s v6 fixture is written"), KindName(Kind)), WriteModelFile(Folder, TEXT("Fixture.bin"), WriteLegacy(Fields)));
		if (!TestTrue(FString::Printf(TEXT("%s v6 fixture loads"), KindName(Kind)), Loaded->LoadModel(Relative(TEXT("Fixture.bin")))))
		{
			continue;
		}
		TestEqual(FString::Printf(TEXT("%s keeps the action count"), KindName(Kind)), Loaded->GetOutputLayerSize(), 2);
		TestTrue(FString::Printf(TEXT("%s keeps the dueling flag"), KindName(Kind)), Loaded->IsDuelingHead() == (Fields.Dueling != 0));
		TestTrue(FString::Printf(TEXT("%s keeps the noisy flag"), KindName(Kind)), Loaded->IsNoisy() == (Fields.Noisy != 0));
		TestTrue(FString::Printf(TEXT("%s keeps the C51 flag"), KindName(Kind)), Loaded->IsDistributional() == (Fields.Distributional != 0));
		TestEqual(FString::Printf(TEXT("%s keeps the first mean weight"), KindName(Kind)), Loaded->GetMeanWeight(0, 0, 0), Fields.Weights[0]);
		TestEqual(FString::Printf(TEXT("%s keeps the last mean bias"), KindName(Kind)),
			Loaded->GetMeanBias(1, Fields.Sizes.Last() - 1), Fields.Biases.Last());
		if (Fields.Noisy != 0)
		{
			TestEqual(FString::Printf(TEXT("%s keeps the first sigma"), KindName(Kind)), Loaded->GetNoisySigmaWeight(0, 0, 0), Fields.SigmaWeights[0]);
		}
		TestEqual(FString::Printf(TEXT("%s predicts two values"), KindName(Kind)), Loaded->Predict({ 0.1f, 0.2f, 0.3f }).Num(), 2);
	}

	// Versions 1 to 5 keep loading, with the defaults the previous loader applied.
	{
		FLegacyNetworkFields V1 = MakeConsistentFields({ 2, 1 }, ENNOptimizer::Adam, false, false, 0, 5);
		V1.Version = 1;
		V1.Activations = { static_cast<uint8>(ENNActivationFunction::Linear) };
		V1.Weights = { 0.5f, -0.25f };
		V1.Biases = { 0.125f };
		UNeuralNetwork* Loaded = NewObject<UNeuralNetwork>(GetTransientPackage());
		WriteModelFile(Folder, TEXT("V1.bin"), WriteLegacy(V1));
		if (TestTrue(TEXT("A v1 Adam model loads"), Loaded->LoadModel(Relative(TEXT("V1.bin")))))
		{
			const TArray<float> Output = Loaded->Predict({ 2.0f, 4.0f });
			TestTrue(TEXT("The v1 model predicts w.x + b"), Output.Num() == 1 && Output[0] == 0.5f * 2.0f - 0.25f * 4.0f + 0.125f);
			// Version 1 stores no moments: the loader sizes them, so an Adam update runs and stays finite.
			Loaded->TrainOnQBatch({ { 2.0f, 4.0f } }, { 0 }, { 1.0f }, { 1.0f }, 0.01f);
			const TArray<float> AfterUpdate = Loaded->Predict({ 2.0f, 4.0f });
			TestTrue(TEXT("The v1 model trains after load"), AfterUpdate.Num() == 1 && FMath::IsFinite(AfterUpdate[0]) && AfterUpdate[0] != Output[0]);
		}
	}
	for (int32 Version = 2; Version <= 5; ++Version)
	{
		const bool bNoisy = Version >= 4;
		const int32 Atoms = Version >= 5 ? 5 : 0;
		FLegacyNetworkFields Fields = MakeConsistentFields({ 2, 3, 2 }, ENNOptimizer::Rmsprop, Version >= 3, bNoisy, Atoms, 30 + Version);
		Fields.Version = Version;
		UNeuralNetwork* Loaded = NewObject<UNeuralNetwork>(GetTransientPackage());
		WriteModelFile(Folder, TEXT("Versioned.bin"), WriteLegacy(Fields));
		if (TestTrue(FString::Printf(TEXT("A v%d model loads"), Version), Loaded->LoadModel(Relative(TEXT("Versioned.bin")))))
		{
			TestTrue(FString::Printf(TEXT("v%d dueling flag"), Version), Loaded->IsDuelingHead() == (Version >= 3));
			TestTrue(FString::Printf(TEXT("v%d noisy flag"), Version), Loaded->IsNoisy() == bNoisy);
			TestEqual(FString::Printf(TEXT("v%d atom count"), Version), Loaded->GetNumAtoms(), Atoms);
			TestEqual(FString::Printf(TEXT("v%d action count"), Version), Loaded->GetOutputLayerSize(), 2);
			if (Atoms > 0)
			{
				TestTrue(TEXT("v5 support bounds are restored"), Loaded->GetAtomSupport().Num() == Atoms
					&& Loaded->GetAtomSupport()[0] == -5.0f && Loaded->GetAtomSupport().Last() == 5.0f);
			}
		}
	}
	DeleteModelFolder(Folder);
	return true;
}

IMPLEMENT_SIMPLE_AUTOMATION_TEST(FRLTransactionalLoadTruncationTest,
	"DeepRL.TransactionalLoad.TruncatedFileLeavesNetworkUnchanged",
	EAutomationTestFlags::EditorContext | EAutomationTestFlags::EngineFilter)
bool FRLTransactionalLoadTruncationTest::RunTest(const FString& Parameters)
{
	using namespace RLTransactionalLoadTestHelpers;
	DeleteModelFolder(Folder);
	AddExpectedError(TEXT("LoadModel:"), EAutomationExpectedErrorFlags::Contains, 0);

	for (const ENetworkKind Kind : AllKinds)
	{
		UNeuralNetwork* Target = nullptr;
		UNeuralNetwork* Twin = nullptr;
		MakePair(Kind, Target, Twin);
		const TArray<uint8> Valid = WriteLegacy(MakeFields(Kind, 501));

		TArray<int32> Lengths;
		for (int32 Length = 0; Length < FMath::Min(Valid.Num(), 96); ++Length)
		{
			Lengths.Add(Length);
		}
		for (int32 Length = 96; Length < Valid.Num(); Length += 11)
		{
			Lengths.Add(Length);
		}
		for (int32 Length = FMath::Max(0, Valid.Num() - 9); Length < Valid.Num(); ++Length)
		{
			Lengths.AddUnique(Length);
		}

		int32 Accepted = 0;
		for (const int32 Length : Lengths)
		{
			const TArray<uint8> Truncated(Valid.GetData(), Length);
			Accepted += LoadIsRefused(Target, Truncated) ? 0 : 1;
		}
		TestEqual(FString::Printf(TEXT("%s: every truncated file is refused"), KindName(Kind)), Accepted, 0);
		ExpectIdentical(*this, Target, Twin, FString::Printf(TEXT("%s after truncated loads"), KindName(Kind)));
	}
	DeleteModelFolder(Folder);
	return true;
}

IMPLEMENT_SIMPLE_AUTOMATION_TEST(FRLTransactionalLoadBitFlipTest,
	"DeepRL.TransactionalLoad.CorruptedFieldLeavesNetworkUnchanged",
	EAutomationTestFlags::EditorContext | EAutomationTestFlags::EngineFilter)
bool FRLTransactionalLoadBitFlipTest::RunTest(const FString& Parameters)
{
	using namespace RLTransactionalLoadTestHelpers;
	DeleteModelFolder(Folder);
	AddExpectedError(TEXT("LoadModel:"), EAutomationExpectedErrorFlags::Contains, 0);

	const uint32 NaNBits = 0x7FC00000u;
	const uint32 InfinityBits = 0x7F800000u;
	for (const ENetworkKind Kind : AllKinds)
	{
		UNeuralNetwork* Target = nullptr;
		UNeuralNetwork* Twin = nullptr;
		MakePair(Kind, Target, Twin);
		const FLegacyNetworkFields Fields = MakeFields(Kind, 733);
		FLegacyFieldOffsets At;
		const TArray<uint8> Valid = WriteLegacy(Fields, &At);

		struct FCorruption
		{
			const TCHAR* Name;
			TFunction<void(TArray<uint8>&)> Apply;
		};
		TArray<FCorruption> Corruptions = {
			{ TEXT("unknown version"), [&](TArray<uint8>& B) { PatchInt32(B, At.Version, 127); } },
			{ TEXT("layer count"), [&](TArray<uint8>& B) { PatchInt32(B, At.NumLayers, Fields.NumLayers + 1); } },
			{ TEXT("huge size count"), [&](TArray<uint8>& B) { PatchInt32(B, At.SizesCount, MAX_int32); } },
			{ TEXT("negative size count"), [&](TArray<uint8>& B) { PatchInt32(B, At.SizesCount, -1); } },
			{ TEXT("layer size"), [&](TArray<uint8>& B) { PatchInt32(B, At.SizesCount + 8, ReadInt32(B, At.SizesCount + 8) + 1); } },
			{ TEXT("zero layer size"), [&](TArray<uint8>& B) { PatchInt32(B, At.SizesCount + 4, 0); } },
			{ TEXT("activation"), [&](TArray<uint8>& B) { B[At.Activations] = 0x7F; } },
			{ TEXT("optimizer"), [&](TArray<uint8>& B) { B[At.Optimizer] = 9; } },
			{ TEXT("loss"), [&](TArray<uint8>& B) { B[At.Loss] = 9; } },
			{ TEXT("clipping"), [&](TArray<uint8>& B) { PatchFloatBits(B, At.Clipping, NaNBits); } },
			{ TEXT("weight initialization"), [&](TArray<uint8>& B) { B[At.WeightInit] = 9; } },
			{ TEXT("dueling flag"), [&](TArray<uint8>& B) { B[At.Dueling] = 2; } },
			{ TEXT("noisy flag"), [&](TArray<uint8>& B) { B[At.Noisy] = 2; } },
			{ TEXT("distributional flag"), [&](TArray<uint8>& B) { B[At.Distributional] = 2; } },
			{ TEXT("weight count"), [&](TArray<uint8>& B) { PatchInt32(B, At.WeightsCount, ReadInt32(B, At.WeightsCount) + 1); } },
			{ TEXT("huge weight count"), [&](TArray<uint8>& B) { PatchInt32(B, At.WeightsCount, 0x40000000); } },
			{ TEXT("non-finite weight"), [&](TArray<uint8>& B) { PatchFloatBits(B, At.WeightsCount + 4, NaNBits); } },
			{ TEXT("infinite weight"), [&](TArray<uint8>& B) { PatchFloatBits(B, At.WeightsCount + 8, InfinityBits); } },
			{ TEXT("weight offset"), [&](TArray<uint8>& B) { PatchInt32(B, At.WeightOffsets, 1); } },
			{ TEXT("moment count"), [&](TArray<uint8>& B) { PatchInt32(B, At.MomentumWeightsCount, 0x20000000); } },
			{ TEXT("negative optimizer step"), [&](TArray<uint8>& B) { PatchInt32(B, At.OptimizerStep, -1); } },
			{ TEXT("sigma count"), [&](TArray<uint8>& B) { PatchInt32(B, At.SigmaWeightsCount, ReadInt32(B, At.SigmaWeightsCount) + 1); } },
		};
		if (Fields.Distributional != 0)
		{
			Corruptions.Add({ TEXT("atom count"), [&](TArray<uint8>& B) { PatchInt32(B, At.NumAtoms, 1); } });
		}
		if (Fields.Noisy != 0)
		{
			Corruptions.Add({ TEXT("non-finite sigma"), [&](TArray<uint8>& B) { PatchFloatBits(B, At.SigmaWeightsCount + 4, InfinityBits); } });
		}

		for (const FCorruption& Corruption : Corruptions)
		{
			TArray<uint8> Bytes = Valid;
			Corruption.Apply(Bytes);
			TestTrue(FString::Printf(TEXT("%s: corrupted %s is refused"), KindName(Kind), Corruption.Name), LoadIsRefused(Target, Bytes));
		}
		ExpectIdentical(*this, Target, Twin, FString::Printf(TEXT("%s after corrupted loads"), KindName(Kind)));
	}
	DeleteModelFolder(Folder);
	return true;
}

IMPLEMENT_SIMPLE_AUTOMATION_TEST(FRLTransactionalLoadWrongLayoutTest,
	"DeepRL.TransactionalLoad.WrongLayoutLeavesNetworkUnchanged",
	EAutomationTestFlags::EditorContext | EAutomationTestFlags::EngineFilter)
bool FRLTransactionalLoadWrongLayoutTest::RunTest(const FString& Parameters)
{
	using namespace RLTransactionalLoadTestHelpers;
	DeleteModelFolder(Folder);
	AddExpectedError(TEXT("LoadModel:"), EAutomationExpectedErrorFlags::Contains, 0);

	UNeuralNetwork* Target = nullptr;
	UNeuralNetwork* Twin = nullptr;
	MakePair(ENetworkKind::NoisyDueling, Target, Twin);

	struct FLayoutCase
	{
		const TCHAR* Name;
		FLegacyNetworkFields Fields;
	};
	TArray<FLayoutCase> Cases;
	{
		FLegacyNetworkFields F = MakeConsistentFields({ 3, 4, 1 }, ENNOptimizer::Adam, false, false, 0, 1);
		F.Dueling = 1; // A dueling head needs at least a value and one advantage.
		Cases.Add({ TEXT("dueling head without advantages"), F });
	}
	{
		FLegacyNetworkFields F = MakeConsistentFields({ 3, 4, 2 }, ENNOptimizer::Adam, false, false, 5, 2);
		F.Sizes.Last() += 1; // No longer a multiple of the atom count.
		Cases.Add({ TEXT("C51 output not a multiple of the atoms"), F });
	}
	{
		FLegacyNetworkFields F = MakeConsistentFields({ 3, 4, 2 }, ENNOptimizer::Adam, false, true, 0, 3);
		F.SigmaWeights.Reset();
		Cases.Add({ TEXT("noisy flag without sigma parameters"), F });
	}
	{
		FLegacyNetworkFields F = MakeConsistentFields({ 3, 4, 2 }, ENNOptimizer::Adam, false, false, 0, 4);
		F.SigmaWeights = { 0.1f };
		Cases.Add({ TEXT("sigma parameters without the noisy flag"), F });
	}
	{
		FLegacyNetworkFields F = MakeConsistentFields({ 3, 4, 2 }, ENNOptimizer::Adam, false, false, 0, 5);
		F.VelocityBiases.Pop();
		Cases.Add({ TEXT("Adam moments of the wrong size"), F });
	}
	{
		FLegacyNetworkFields F = MakeConsistentFields({ 3, 4, 2 }, ENNOptimizer::Adam, false, false, 0, 6);
		F.Weights.Pop();
		Cases.Add({ TEXT("weights of the wrong size"), F });
	}
	{
		FLegacyNetworkFields F = MakeConsistentFields({ 3, 4, 2 }, ENNOptimizer::Adam, false, false, 0, 7);
		F.Activations.Pop();
		Cases.Add({ TEXT("missing activation"), F });
	}
	{
		FLegacyNetworkFields F = MakeConsistentFields({ 3, 4, 2 }, ENNOptimizer::Adam, false, false, 0, 8);
		F.BiasOffsets[1] += 1;
		Cases.Add({ TEXT("bias offset"), F });
	}
	{
		FLegacyNetworkFields F = MakeConsistentFields({ 3, 4, 2 }, ENNOptimizer::Adam, false, false, 0, 9);
		F.NumLayers = 1;
		F.Sizes = { 3 };
		F.Activations.Reset();
		F.Weights.Reset();
		F.Biases.Reset();
		F.WeightOffsets.Reset();
		F.BiasOffsets.Reset();
		F.MomentumWeights.Reset();
		F.MomentumBiases.Reset();
		F.VelocityWeights.Reset();
		F.VelocityBiases.Reset();
		Cases.Add({ TEXT("single layer"), F });
	}
	for (const FLayoutCase& Case : Cases)
	{
		TestTrue(FString::Printf(TEXT("Layout '%s' is refused"), Case.Name), LoadIsRefused(Target, WriteLegacy(Case.Fields)));
	}

	TestTrue(TEXT("A missing file is refused"), !Target->LoadModel(Relative(TEXT("DoesNotExist.bin"))));
	TestTrue(TEXT("An empty file is refused"), LoadIsRefused(Target, {}));
	TestTrue(TEXT("A traversal path is refused"), !Target->LoadModel(TEXT("../Tests/TransactionalLoad/Candidate.bin")));

	ExpectIdentical(*this, Target, Twin, TEXT("NoisyDueling after wrong layouts"));
	DeleteModelFolder(Folder);
	return true;
}

IMPLEMENT_SIMPLE_AUTOMATION_TEST(FRLAtomicSaveTest,
	"DeepRL.TransactionalLoad.FailedSaveKeepsPreviousFile",
	EAutomationTestFlags::EditorContext | EAutomationTestFlags::EngineFilter)
bool FRLAtomicSaveTest::RunTest(const FString& Parameters)
{
	using namespace RLTransactionalLoadTestHelpers;
	DeleteModelFolder(Folder);
	AddExpectedError(TEXT("SaveModel: Failed to save file"), EAutomationExpectedErrorFlags::Contains, 1);

	UNeuralNetwork* First = MakeNetwork(ENetworkKind::Plain, 11);
	UNeuralNetwork* Second = MakeNetwork(ENetworkKind::Plain, 12);
	const FString Name = TEXT("Atomic.bin");
	const FString FullPath = ModelFullPath(Folder, Name);
	if (!TestTrue(TEXT("The first save succeeds"), First->SaveModel(Relative(Name))))
	{
		return false;
	}
	TestFalse(TEXT("A successful save leaves no temporary file"), IFileManager::Get().FileExists(*(FullPath + TEXT(".tmp"))));
	TArray<uint8> FirstBytes;
	FFileHelper::LoadFileToArray(FirstBytes, *FullPath);

	// A directory where the temporary file must go makes the staged write fail.
	IFileManager::Get().MakeDirectory(*(FullPath + TEXT(".tmp")), /*Tree*/ true);
	TestFalse(TEXT("A save whose temporary file cannot be written fails"), Second->SaveModel(Relative(Name)));
	TArray<uint8> AfterBytes;
	FFileHelper::LoadFileToArray(AfterBytes, *FullPath);
	TestTrue(TEXT("The previous checkpoint is intact"), FirstBytes.Num() > 0 && FirstBytes == AfterBytes);

	UNeuralNetwork* Reloaded = NewObject<UNeuralNetwork>(GetTransientPackage());
	TestTrue(TEXT("The previous checkpoint still loads"), Reloaded->LoadModel(Relative(Name)));
	TestTrue(TEXT("The previous checkpoint still holds the first network"), SameBits(Probe(Reloaded), Probe(First)));

	IFileManager::Get().DeleteDirectory(*(FullPath + TEXT(".tmp")), false, true);
	TestTrue(TEXT("Saving over an existing checkpoint succeeds once the obstacle is gone"), Second->SaveModel(Relative(Name)));
	TestTrue(TEXT("The replaced checkpoint holds the second network"),
		Reloaded->LoadModel(Relative(Name)) && SameBits(Probe(Reloaded), Probe(Second)));
	DeleteModelFolder(Folder);
	return true;
}

IMPLEMENT_SIMPLE_AUTOMATION_TEST(FRLTemporaryFileRecoveryTest,
	"DeepRL.TransactionalLoad.TemporaryFileIsRecoveredWhenTargetIsMissing",
	EAutomationTestFlags::EditorContext | EAutomationTestFlags::EngineFilter)
bool FRLTemporaryFileRecoveryTest::RunTest(const FString& Parameters)
{
	using namespace RLTransactionalLoadTestHelpers;
	DeleteModelFolder(Folder);
	AddExpectedError(TEXT("LoadModel:"), EAutomationExpectedErrorFlags::Contains, 0);

	UNeuralNetwork* Source = MakeNetwork(ENetworkKind::Plain, 21);
	TArray<uint8> Bytes;
	if (!TestTrue(TEXT("The reference checkpoint is written"), Snapshot(Source, TEXT("Interrupted.bin"), Bytes)))
	{
		return false;
	}

	// The state left by a crash between the deletion and the rename of the final replace step.
	const FString TargetPath = ModelFullPath(Folder, TEXT("Interrupted.bin"));
	TestTrue(TEXT("A complete temporary file is staged"), WriteModelFile(Folder, TEXT("Interrupted.bin.tmp"), Bytes));
	TestFalse(TEXT("The target is missing"), IFileManager::Get().FileExists(*TargetPath));

	UNeuralNetwork* Recovered = NewObject<UNeuralNetwork>(GetTransientPackage());
	TestTrue(TEXT("The load falls back to the temporary file"), Recovered->LoadModel(Relative(TEXT("Interrupted.bin"))));
	TestTrue(TEXT("The recovered network equals the saved one"), SameBits(Probe(Recovered), Probe(Source)));
	TestTrue(TEXT("The temporary file is left in place"), IFileManager::Get().FileExists(*(TargetPath + TEXT(".tmp"))));

	// With a valid target present, a stale temporary file is never used.
	UNeuralNetwork* Other = MakeNetwork(ENetworkKind::Plain, 22);
	TestTrue(TEXT("A target is saved next to the stale temporary file"), Other->SaveModel(Relative(TEXT("Interrupted.bin"))));
	UNeuralNetwork* FromTarget = NewObject<UNeuralNetwork>(GetTransientPackage());
	TestTrue(TEXT("The target loads"), FromTarget->LoadModel(Relative(TEXT("Interrupted.bin"))));
	TestTrue(TEXT("The target wins over the temporary file"), SameBits(Probe(FromTarget), Probe(Other)));
	DeleteModelFolder(Folder);
	return true;
}

IMPLEMENT_SIMPLE_AUTOMATION_TEST(FRLTruncatedTemporaryFileTest,
	"DeepRL.TransactionalLoad.TruncatedTemporaryFileIsRefused",
	EAutomationTestFlags::EditorContext | EAutomationTestFlags::EngineFilter)
bool FRLTruncatedTemporaryFileTest::RunTest(const FString& Parameters)
{
	using namespace RLTransactionalLoadTestHelpers;
	DeleteModelFolder(Folder);
	AddExpectedError(TEXT("LoadModel:"), EAutomationExpectedErrorFlags::Contains, 0);

	UNeuralNetwork* Source = MakeNetwork(ENetworkKind::Plain, 31);
	TArray<uint8> Bytes;
	if (!TestTrue(TEXT("The reference checkpoint is written"), Snapshot(Source, TEXT("Partial.bin"), Bytes)))
	{
		return false;
	}

	UNeuralNetwork* Target = nullptr;
	UNeuralNetwork* Twin = nullptr;
	MakePair(ENetworkKind::Plain, Target, Twin);
	const TArray<uint8> Half(Bytes.GetData(), Bytes.Num() / 2);
	TestTrue(TEXT("A truncated temporary file is staged"), WriteModelFile(Folder, TEXT("Partial.bin.tmp"), Half));
	TestFalse(TEXT("A truncated temporary file is refused"), Target->LoadModel(Relative(TEXT("Partial.bin"))));
	ExpectIdentical(*this, Target, Twin, TEXT("Network after a refused temporary file"));
	DeleteModelFolder(Folder);
	return true;
}

#endif // WITH_DEV_AUTOMATION_TESTS
