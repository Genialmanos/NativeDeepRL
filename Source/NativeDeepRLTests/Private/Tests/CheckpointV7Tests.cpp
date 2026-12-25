// Copyright (c) 2026 Génialmanos. See LICENSE.txt.

// Tests of checkpoint format 7 (extension contract 4) and of the legacy formats it must keep reading.

#include "Misc/AutomationTest.h"

#if WITH_DEV_AUTOMATION_TESTS

#include "IO/RLCheckpointFormat.h"
#include "LegacyCheckpointTestUtils.h"
#include "UNeuralNetwork.h"
#include "V6CheckpointFixtures.h"
#include "HAL/FileManager.h"
#include "Misc/Crc.h"
#include "Misc/FileHelper.h"
#include "Misc/Paths.h"

namespace RLCheckpointV7TestHelpers
{
	const TCHAR* const Folder = TEXT("Tests/CheckpointV7");

	FString Relative(const FString& Name)
	{
		return FString(Folder) / Name;
	}

	FString FullPath(const FString& Name)
	{
		return RLLegacyCheckpointTestUtils::ModelFullPath(Folder, Name);
	}

	bool SameBits(const TArray<float>& A, const TArray<float>& B)
	{
		return A.Num() > 0 && A.Num() == B.Num() && FMemory::Memcmp(A.GetData(), B.GetData(), A.Num() * sizeof(float)) == 0;
	}

	struct FHeadCombination
	{
		const TCHAR* Name;
		bool bDueling;
		bool bNoisy;
		bool bDistributional;
	};

	const FHeadCombination HeadCombinations[] = {
		{ TEXT("Plain"), false, false, false },
		{ TEXT("Dueling"), true, false, false },
		{ TEXT("Noisy"), false, true, false },
		{ TEXT("C51"), false, false, true },
		{ TEXT("DuelingC51"), true, false, true },
		{ TEXT("NoisyC51"), false, true, true },
	};

	const ENNOptimizer Optimizers[] = { ENNOptimizer::SGD, ENNOptimizer::Adam, ENNOptimizer::Rmsprop };

	const TCHAR* OptimizerName(ENNOptimizer Optimizer)
	{
		return Optimizer == ENNOptimizer::SGD ? TEXT("SGD") : (Optimizer == ENNOptimizer::Adam ? TEXT("Adam") : TEXT("RMSprop"));
	}

	UNeuralNetwork* MakeNetwork(const FHeadCombination& Head, ENNOptimizer Optimizer, int32 Seed)
	{
		UNeuralNetwork* Network = NewObject<UNeuralNetwork>(GetTransientPackage());
		Network->SetRandomSeed(Seed);
		Network->CreateNeuralNetworkEx(3, { 3, 5, 2 }, { ENNActivationFunction::Leaky_relu, ENNActivationFunction::Linear },
			Optimizer, ENNWeightInit::Xavier, ENNLossType::Huber_loss, 1.0f, Head.bDueling, Head.bNoisy, 0.4f,
			Head.bDistributional, 5, -3.0f, 3.0f);
		return Network;
	}

	/** The same deterministic update for any head combination. */
	void TrainOnce(UNeuralNetwork* Network)
	{
		const TArray<TArray<float>> States = { { 0.1f, -0.2f, 0.3f }, { -0.4f, 0.5f, 0.0f } };
		if (Network->IsDistributional())
		{
			const int32 Atoms = Network->GetNumAtoms();
			TArray<float> Target;
			Target.Init(1.0f / static_cast<float>(Atoms), Atoms);
			Network->TrainOnDistributionalQBatch(States, { 0, 1 }, { Target, Target }, { 1.0f, 1.0f }, 0.02f);
		}
		else
		{
			Network->TrainOnQBatch(States, { 0, 1 }, { 0.5f, -0.25f }, { 1.0f, 1.0f }, 0.02f);
		}
	}

	TArray<float> Probe(UNeuralNetwork* Network, int32 Index)
	{
		return Index == 0 ? Network->Predict({ 0.25f, -0.5f, 0.75f }) : Network->Predict({ -1.0f, 0.0f, 1.0f });
	}

	bool ReadModel(const FString& Name, TArray<uint8>& OutBytes)
	{
		return FFileHelper::LoadFileToArray(OutBytes, *FullPath(Name));
	}

	bool Snapshot(UNeuralNetwork* Network, const FString& Name, TArray<uint8>& OutBytes)
	{
		const bool bRead = Network->SaveModel(Relative(Name)) && ReadModel(Name, OutBytes);
		IFileManager::Get().Delete(*FullPath(Name), false, true, true);
		return bRead;
	}

	/** Target is indistinguishable from Twin: serialized state, predictions, noise draws and next update. */
	void ExpectIdentical(FAutomationTestBase& Test, UNeuralNetwork* Target, UNeuralNetwork* Twin, const FString& Context)
	{
		TArray<uint8> TargetBytes;
		TArray<uint8> TwinBytes;
		Test.TestTrue(Context + TEXT(": serialized state is identical"),
			Snapshot(Target, TEXT("Target.bin"), TargetBytes) && Snapshot(Twin, TEXT("Twin.bin"), TwinBytes) && TargetBytes == TwinBytes);
		Test.TestTrue(Context + TEXT(": predictions are identical"), SameBits(Probe(Target, 0), Probe(Twin, 0)));
		Target->ResampleNoise();
		Twin->ResampleNoise();
		Test.TestTrue(Context + TEXT(": random stream is identical"), SameBits(Probe(Target, 1), Probe(Twin, 1)));
		TrainOnce(Target);
		TrainOnce(Twin);
		Test.TestTrue(Context + TEXT(": next update is identical"),
			Snapshot(Target, TEXT("Target.bin"), TargetBytes) && Snapshot(Twin, TEXT("Twin.bin"), TwinBytes) && TargetBytes == TwinBytes);
	}

	// --- Test-side view of the container, to build corrupted or extended files with valid CRCs ---

	struct FTestChunk
	{
		uint32 Code = 0;
		uint32 Flags = 0;
		TArray<uint8> Payload;
	};

	struct FTestContainer
	{
		int32 Version = 0;
		uint32 Flags = 0;
		uint8 Kind = 0;
		TArray<FTestChunk> Chunks;
	};

	uint32 Code(const char (&Text)[5])
	{
		return static_cast<uint32>(static_cast<uint8>(Text[0])) | (static_cast<uint32>(static_cast<uint8>(Text[1])) << 8)
			| (static_cast<uint32>(static_cast<uint8>(Text[2])) << 16) | (static_cast<uint32>(static_cast<uint8>(Text[3])) << 24);
	}

	template <typename T>
	T ReadAt(const TArray<uint8>& Bytes, int32& Offset)
	{
		T Value;
		FMemory::Memcpy(&Value, Bytes.GetData() + Offset, sizeof(T));
		Offset += sizeof(T);
		return Value;
	}

	template <typename T>
	void Append(TArray<uint8>& Bytes, T Value)
	{
		Bytes.Append(reinterpret_cast<const uint8*>(&Value), sizeof(T));
	}

	/** Splits a well-formed container written by SaveModel. */
	FTestContainer Split(const TArray<uint8>& Bytes)
	{
		FTestContainer Container;
		int32 Offset = 4;
		Container.Version = ReadAt<int32>(Bytes, Offset);
		Container.Flags = ReadAt<uint32>(Bytes, Offset);
		Container.Kind = ReadAt<uint8>(Bytes, Offset);
		const uint32 Count = ReadAt<uint32>(Bytes, Offset);
		for (uint32 Index = 0; Index < Count; ++Index)
		{
			FTestChunk& Chunk = Container.Chunks.AddDefaulted_GetRef();
			Chunk.Code = ReadAt<uint32>(Bytes, Offset);
			Chunk.Flags = ReadAt<uint32>(Bytes, Offset);
			const uint64 Length = ReadAt<uint64>(Bytes, Offset);
			ReadAt<uint32>(Bytes, Offset);
			Chunk.Payload.Append(Bytes.GetData() + Offset, static_cast<int32>(Length));
			Offset += static_cast<int32>(Length);
		}
		return Container;
	}

	TArray<uint8> Join(const FTestContainer& Container)
	{
		TArray<uint8> Bytes = { 'D', 'R', 'L', 'N' };
		Append<int32>(Bytes, Container.Version);
		Append<uint32>(Bytes, Container.Flags);
		Append<uint8>(Bytes, Container.Kind);
		Append<uint32>(Bytes, static_cast<uint32>(Container.Chunks.Num()));
		for (const FTestChunk& Chunk : Container.Chunks)
		{
			Append<uint32>(Bytes, Chunk.Code);
			Append<uint32>(Bytes, Chunk.Flags);
			Append<uint64>(Bytes, static_cast<uint64>(Chunk.Payload.Num()));
			Append<uint32>(Bytes, FCrc::MemCrc32(Chunk.Payload.GetData(), Chunk.Payload.Num()));
			Bytes.Append(Chunk.Payload);
		}
		return Bytes;
	}

	int32 FindChunk(const FTestContainer& Container, uint32 ChunkCode)
	{
		return Container.Chunks.IndexOfByPredicate([ChunkCode](const FTestChunk& Chunk) { return Chunk.Code == ChunkCode; });
	}

	bool LoadIsRefused(UNeuralNetwork* Target, const TArray<uint8>& Bytes)
	{
		return RLLegacyCheckpointTestUtils::WriteModelFile(Folder, TEXT("Candidate.bin"), Bytes)
			&& !Target->LoadModel(Relative(TEXT("Candidate.bin")));
	}
}

IMPLEMENT_SIMPLE_AUTOMATION_TEST(FRLCheckpointV7RoundTripTest,
	"DeepRL.CheckpointV7.RoundTripEveryHeadAndOptimizer",
	EAutomationTestFlags::EditorContext | EAutomationTestFlags::EngineFilter)
bool FRLCheckpointV7RoundTripTest::RunTest(const FString& Parameters)
{
	using namespace RLCheckpointV7TestHelpers;
	RLLegacyCheckpointTestUtils::DeleteModelFolder(Folder);
	int32 Seed = 100;
	for (const FHeadCombination& Head : HeadCombinations)
	{
		for (const ENNOptimizer Optimizer : Optimizers)
		{
			const FString Label = FString::Printf(TEXT("%s/%s"), Head.Name, OptimizerName(Optimizer));
			UNeuralNetwork* Source = MakeNetwork(Head, Optimizer, ++Seed);
			TrainOnce(Source);
			TrainOnce(Source);
			if (!TestTrue(Label + TEXT(": saves"), Source->SaveModel(Relative(TEXT("Source.bin")))))
			{
				continue;
			}
			TArray<uint8> SourceBytes;
			ReadModel(TEXT("Source.bin"), SourceBytes);
			FRLNetworkCheckpointData Parsed;
			FString Error;
			TestTrue(Label + TEXT(": the file is a container"), RLCheckpointFormat::HasContainerMagic(SourceBytes));
			TestTrue(Label + TEXT(": the container parses"), RLCheckpointFormat::Parse(SourceBytes, Parsed, Error));
			TestEqual(Label + TEXT(": the writer emits format 7"), Parsed.FormatVersion, 7);

			// Deterministic writer: saving again gives the same bytes.
			TArray<uint8> AgainBytes;
			TestTrue(Label + TEXT(": the same network gives the same bytes"), Snapshot(Source, TEXT("Again.bin"), AgainBytes) && AgainBytes == SourceBytes);

			UNeuralNetwork* Loaded = NewObject<UNeuralNetwork>(GetTransientPackage());
			if (!TestTrue(Label + TEXT(": loads"), Loaded->LoadModel(Relative(TEXT("Source.bin")))))
			{
				continue;
			}
			TestTrue(Label + TEXT(": head flags survive"), Loaded->IsDuelingHead() == Head.bDueling
				&& Loaded->IsNoisy() == Head.bNoisy && Loaded->IsDistributional() == Head.bDistributional);
			TArray<uint8> LoadedBytes;
			TestTrue(Label + TEXT(": a loaded network saves the same bytes"), Snapshot(Loaded, TEXT("Loaded.bin"), LoadedBytes) && LoadedBytes == SourceBytes);

			// Predictions at the mean weights, then continued training from the same random state.
			Source->SetNoiseEnabled(false);
			Loaded->SetNoiseEnabled(false);
			TestTrue(Label + TEXT(": predictions are identical"), SameBits(Probe(Source, 0), Probe(Loaded, 0)) && SameBits(Probe(Source, 1), Probe(Loaded, 1)));
			Source->SetNoiseEnabled(true);
			Loaded->SetNoiseEnabled(true);
			Source->SetRandomSeed(4242);
			Loaded->SetRandomSeed(4242);
			Source->ResampleNoise();
			Loaded->ResampleNoise();
			for (int32 Step = 0; Step < 3; ++Step)
			{
				TrainOnce(Source);
				TrainOnce(Loaded);
			}
			TArray<uint8> SourceAfter;
			TArray<uint8> LoadedAfter;
			TestTrue(Label + TEXT(": continued training is identical"),
				Snapshot(Source, TEXT("SourceAfter.bin"), SourceAfter) && Snapshot(Loaded, TEXT("LoadedAfter.bin"), LoadedAfter) && SourceAfter == LoadedAfter);
			TestTrue(Label + TEXT(": predictions after training are identical"), SameBits(Probe(Source, 0), Probe(Loaded, 0)));
		}
	}
	RLLegacyCheckpointTestUtils::DeleteModelFolder(Folder);
	return true;
}

IMPLEMENT_SIMPLE_AUTOMATION_TEST(FRLCheckpointV6FixtureTest,
	"DeepRL.CheckpointV7.FormatSixFilesWrittenBeforeV7StillLoad",
	EAutomationTestFlags::EditorContext | EAutomationTestFlags::EngineFilter)
bool FRLCheckpointV6FixtureTest::RunTest(const FString& Parameters)
{
	using namespace RLCheckpointV7TestHelpers;
	using namespace RLLegacyCheckpointTestUtils;
	DeleteModelFolder(Folder);
	for (const RLV6CheckpointFixtures::FV6FixtureCase& Fixture : RLV6CheckpointFixtures::V6FixtureCases())
	{
		const FString Label = Fixture.Name;
		const TArray<uint8> Bytes(Fixture.Bytes, Fixture.NumBytes);
		TestFalse(Label + TEXT(": a format-6 file is not taken for a container"), RLCheckpointFormat::HasContainerMagic(Bytes));

		// The test-only legacy writer reproduces the real format-6 bytes field for field.
		FRLNetworkCheckpointData Parsed;
		FString Error;
		if (TestTrue(Label + TEXT(": the legacy parser reads it"), RLCheckpointFormat::ParseLegacy(Bytes, Parsed, Error)))
		{
			FLegacyNetworkFields Fields;
			Fields.Version = Parsed.FormatVersion;
			Fields.NumLayers = Parsed.NumLayers;
			Fields.Sizes = Parsed.Sizes;
			for (const ENNActivationFunction Activation : Parsed.Activations)
			{
				Fields.Activations.Add(static_cast<uint8>(Activation));
			}
			Fields.Optimizer = static_cast<uint8>(Parsed.Optimizer);
			Fields.Loss = static_cast<uint8>(Parsed.LossType);
			Fields.Clipping = Parsed.GradientClippingValue;
			Fields.WeightInit = static_cast<uint8>(Parsed.WeightInitialization);
			Fields.Dueling = Parsed.bDuelingHead ? 1 : 0;
			Fields.Noisy = Parsed.bNoisy ? 1 : 0;
			Fields.Sigma0 = Parsed.NoisySigma0;
			Fields.Distributional = Parsed.bDistributional ? 1 : 0;
			Fields.NumAtoms = Parsed.NumAtoms;
			Fields.VMin = Parsed.DistVMin;
			Fields.VMax = Parsed.DistVMax;
			Fields.Weights = Parsed.FlatWeights;
			Fields.WeightOffsets = Parsed.WeightOffsetsPerLayer;
			Fields.Biases = Parsed.FlatBiases;
			Fields.BiasOffsets = Parsed.BiasOffsetsPerLayer;
			Fields.MomentumWeights = Parsed.MomentumWeights;
			Fields.MomentumBiases = Parsed.MomentumBiases;
			Fields.VelocityWeights = Parsed.VelocityWeights;
			Fields.VelocityBiases = Parsed.VelocityBiases;
			Fields.OptimizerStep = Parsed.OptimizerStep;
			Fields.SigmaWeights = Parsed.NoisySigmaWeights;
			Fields.SigmaBiases = Parsed.NoisySigmaBiases;
			Fields.MomentumSigmaWeights = Parsed.MomentumNoisySigmaWeights;
			Fields.MomentumSigmaBiases = Parsed.MomentumNoisySigmaBiases;
			Fields.VelocitySigmaWeights = Parsed.VelocityNoisySigmaWeights;
			Fields.VelocitySigmaBiases = Parsed.VelocityNoisySigmaBiases;
			TestTrue(Label + TEXT(": the test-only writer copies the format-6 layout"), WriteLegacy(Fields) == Bytes);
		}

		WriteModelFile(Folder, TEXT("V6.bin"), Bytes);
		UNeuralNetwork* Loaded = NewObject<UNeuralNetwork>(GetTransientPackage());
		if (!TestTrue(Label + TEXT(": loads"), Loaded->LoadModel(Relative(TEXT("V6.bin")))))
		{
			continue;
		}
		TestTrue(Label + TEXT(": head flags survive"), Loaded->IsDuelingHead() == Fixture.bDueling
			&& Loaded->IsNoisy() == Fixture.bNoisy && Loaded->IsDistributional() == Fixture.bDistributional);
		Loaded->SetNoiseEnabled(false);
		TArray<float> Expected;
		for (int32 Index = 0; Index < 4; ++Index)
		{
			float Value = 0.0f;
			FMemory::Memcpy(&Value, &Fixture.Predictions[Index], sizeof(float));
			Expected.Add(Value);
		}
		TArray<float> Observed = Probe(Loaded, 0);
		Observed.Append(Probe(Loaded, 1));
		TestTrue(Label + TEXT(": predictions equal those recorded by the format-6 code"), SameBits(Observed, Expected));

		// Migration: re-saving writes format 7, which reloads to the same predictions.
		TArray<uint8> Migrated;
		TestTrue(Label + TEXT(": re-saving writes a container"), Snapshot(Loaded, TEXT("Migrated.bin"), Migrated) && RLCheckpointFormat::HasContainerMagic(Migrated));
		WriteModelFile(Folder, TEXT("Migrated.bin"), Migrated);
		UNeuralNetwork* Reloaded = NewObject<UNeuralNetwork>(GetTransientPackage());
		TestTrue(Label + TEXT(": the migrated file loads"), Reloaded->LoadModel(Relative(TEXT("Migrated.bin"))));
		Reloaded->SetNoiseEnabled(false);
		TArray<float> AfterMigration = Probe(Reloaded, 0);
		AfterMigration.Append(Probe(Reloaded, 1));
		TestTrue(Label + TEXT(": the migrated file predicts the same values"), SameBits(AfterMigration, Expected));
	}

	// No legacy version can be mistaken for the magic: its first byte is the version, 1 to 6.
	for (int32 Version = 1; Version <= 6; ++Version)
	{
		FLegacyNetworkFields Fields = MakeConsistentFields({ 2, 3, 1 }, ENNOptimizer::Adam, false, false, 0, Version);
		Fields.Version = Version;
		TestFalse(FString::Printf(TEXT("A format-%d file is not taken for a container"), Version),
			RLCheckpointFormat::HasContainerMagic(WriteLegacy(Fields)));
	}
	DeleteModelFolder(Folder);
	return true;
}

IMPLEMENT_SIMPLE_AUTOMATION_TEST(FRLCheckpointV7CorruptionTest,
	"DeepRL.CheckpointV7.CorruptedContainerLeavesNetworkUnchanged",
	EAutomationTestFlags::EditorContext | EAutomationTestFlags::EngineFilter)
bool FRLCheckpointV7CorruptionTest::RunTest(const FString& Parameters)
{
	using namespace RLCheckpointV7TestHelpers;
	RLLegacyCheckpointTestUtils::DeleteModelFolder(Folder);
	AddExpectedError(TEXT("LoadModel:"), EAutomationExpectedErrorFlags::Contains, 0);

	const FHeadCombination Head = { TEXT("NoisyDueling"), true, true, false };
	UNeuralNetwork* Source = MakeNetwork(Head, ENNOptimizer::Adam, 700);
	TrainOnce(Source);
	TArray<uint8> Valid;
	if (!TestTrue(TEXT("The source container is written"), Snapshot(Source, TEXT("Valid.bin"), Valid)))
	{
		return false;
	}
	UNeuralNetwork* Target = MakeNetwork(Head, ENNOptimizer::Adam, 701);
	UNeuralNetwork* Twin = MakeNetwork(Head, ENNOptimizer::Adam, 701);
	TrainOnce(Target);
	TrainOnce(Twin);

	const FTestContainer Base = Split(Valid);
	TestEqual(TEXT("The split container has six chunks"), Base.Chunks.Num(), 6);
	TestTrue(TEXT("Splitting and joining is lossless"), Join(Base) == Valid);

	TArray<TPair<FString, TArray<uint8>>> Cases;
	const auto AddCase = [&Cases](const TCHAR* Name, const TArray<uint8>& Bytes) { Cases.Emplace(Name, Bytes); };
	{
		FTestContainer C = Base;
		C.Chunks.Add({ Code("XTRA"), RLCheckpointFormat::ChunkFlagRequired, { 1, 2, 3 } });
		AddCase(TEXT("unknown required chunk"), Join(C));
	}
	{
		FTestContainer C = Base;
		C.Kind = 9;
		AddCase(TEXT("unknown network kind"), Join(C));
		C.Kind = static_cast<uint8>(ERLNetworkKind::Conv2D);
		AddCase(TEXT("known but unsupported network kind"), Join(C));
	}
	{
		FTestContainer C = Base;
		C.Version = 8;
		AddCase(TEXT("newer container version"), Join(C));
		C = Base;
		C.Flags = 1;
		AddCase(TEXT("unknown container flag"), Join(C));
	}
	{
		FTestContainer C = Base;
		const FTestChunk Duplicate = C.Chunks[FindChunk(C, Code("WGHT"))];
		C.Chunks.Add(Duplicate);
		AddCase(TEXT("duplicate chunk"), Join(C));
	}
	const TPair<uint32, const TCHAR*> MandatoryChunks[] = {
		{ Code("META"), TEXT("META") }, { Code("HEAD"), TEXT("HEAD") }, { Code("WGHT"), TEXT("WGHT") },
		{ Code("BIAS"), TEXT("BIAS") }, { Code("NOIS"), TEXT("NOIS") },
	};
	for (const TPair<uint32, const TCHAR*>& Mandatory : MandatoryChunks)
	{
		FTestContainer C = Base;
		C.Chunks.RemoveAt(FindChunk(C, Mandatory.Key));
		AddCase(*FString::Printf(TEXT("missing %s"), Mandatory.Value), Join(C));
	}
	{
		FTestContainer C = Base;
		C.Chunks.Add({ Code("LAYR"), RLCheckpointFormat::ChunkFlagRequired, {} });
		AddCase(TEXT("layer descriptors in a dense file"), Join(C));
	}
	{
		FTestContainer C = Base;
		C.Chunks[FindChunk(C, Code("WGHT"))].Payload.Pop();
		AddCase(TEXT("partial float in WGHT"), Join(C));
		C = Base;
		C.Chunks[FindChunk(C, Code("BIAS"))].Payload.Append({ 0, 0, 0, 0 });
		AddCase(TEXT("extra bias"), Join(C));
	}
	{
		// A count that would need gigabytes must be refused before any allocation.
		FTestContainer C = Base;
		TArray<uint8>& Optimizer = C.Chunks[FindChunk(C, Code("OPTM"))].Payload;
		const int32 Huge = 0x3FFFFFFF;
		FMemory::Memcpy(Optimizer.GetData() + 4, &Huge, sizeof(int32));
		AddCase(TEXT("huge moment count"), Join(C));
		C = Base;
		TArray<uint8>& Meta = C.Chunks[FindChunk(C, Code("META"))].Payload;
		const int32 Layers = 100000;
		FMemory::Memcpy(Meta.GetData(), &Layers, sizeof(int32));
		AddCase(TEXT("layer count above the bound"), Join(C));
	}
	{
		TArray<uint8> Bytes = Valid;
		const uint32 HugeCount = 0xFFFFFFFFu;
		FMemory::Memcpy(Bytes.GetData() + 13, &HugeCount, sizeof(uint32));
		AddCase(TEXT("chunk count above the bound"), Bytes);
		Bytes = Valid;
		const uint64 HugeLength = 0xFFFFFFFFFFFFull;
		FMemory::Memcpy(Bytes.GetData() + 25, &HugeLength, sizeof(uint64));
		AddCase(TEXT("chunk length beyond the file"), Bytes);
		Bytes = Valid;
		// Header: magic 0-3, version 4-7, flags 8-11, kind 12, count 13-16. First chunk: code 17,
		// flags 21, length 25, CRC 33.
		Bytes[33] ^= 0x01;
		AddCase(TEXT("CRC field"), Bytes);
		Bytes = Valid;
		Bytes[Bytes.Num() - 1] ^= 0x40;
		AddCase(TEXT("payload bit"), Bytes);
		Bytes = Valid;
		Bytes.Add(0);
		AddCase(TEXT("trailing byte"), Bytes);
	}
	for (int32 Length = 0; Length < Valid.Num(); Length += FMath::Max(1, Valid.Num() / 60))
	{
		AddCase(*FString::Printf(TEXT("truncated to %d bytes"), Length), TArray<uint8>(Valid.GetData(), Length));
	}
	AddCase(TEXT("truncated by one byte"), TArray<uint8>(Valid.GetData(), Valid.Num() - 1));

	for (const TPair<FString, TArray<uint8>>& Case : Cases)
	{
		TestTrue(FString::Printf(TEXT("Refused: %s"), *Case.Key), LoadIsRefused(Target, Case.Value));
	}
	ExpectIdentical(*this, Target, Twin, TEXT("After every refused container"));

	// An unknown optional chunk is skipped and the network loads as if it were absent.
	FTestContainer WithOptional = Base;
	WithOptional.Chunks.Insert({ Code("NOTE"), 0u, { 'h', 'i' } }, 2);
	UNeuralNetwork* Reader = NewObject<UNeuralNetwork>(GetTransientPackage());
	RLLegacyCheckpointTestUtils::WriteModelFile(Folder, TEXT("Optional.bin"), Join(WithOptional));
	TestTrue(TEXT("An unknown optional chunk is skipped"), Reader->LoadModel(Relative(TEXT("Optional.bin"))));
	TArray<uint8> ReaderBytes;
	TestTrue(TEXT("Skipping it loses nothing"), Snapshot(Reader, TEXT("Reader.bin"), ReaderBytes) && ReaderBytes == Valid);
	RLLegacyCheckpointTestUtils::DeleteModelFolder(Folder);
	return true;
}

IMPLEMENT_SIMPLE_AUTOMATION_TEST(FRLCheckpointV7BitFlipTest,
	"DeepRL.CheckpointV7.EverySingleBitFlipIsRefused",
	EAutomationTestFlags::EditorContext | EAutomationTestFlags::EngineFilter)
bool FRLCheckpointV7BitFlipTest::RunTest(const FString& Parameters)
{
	using namespace RLCheckpointV7TestHelpers;
	RLLegacyCheckpointTestUtils::DeleteModelFolder(Folder);

	// Parsed in memory, without files or logs, so every byte can be tried.
	const FHeadCombination Head = { TEXT("NoisyC51"), false, true, true };
	UNeuralNetwork* Source = MakeNetwork(Head, ENNOptimizer::Rmsprop, 900);
	TrainOnce(Source);
	TArray<uint8> Valid;
	if (!TestTrue(TEXT("The source container is written"), Snapshot(Source, TEXT("Valid.bin"), Valid)))
	{
		return false;
	}
	FRLNetworkCheckpointData Parsed;
	FString Error;
	TestTrue(TEXT("The intact container parses"), RLCheckpointFormat::Parse(Valid, Parsed, Error));

	int32 Accepted = 0;
	int32 FirstAcceptedOffset = INDEX_NONE;
	for (const uint8 Mask : { static_cast<uint8>(0x10), static_cast<uint8>(0x80), static_cast<uint8>(0x02) })
	{
		for (int32 Offset = 0; Offset < Valid.Num(); ++Offset)
		{
			TArray<uint8> Bytes = Valid;
			Bytes[Offset] ^= Mask;
			if (RLCheckpointFormat::Parse(Bytes, Parsed, Error))
			{
				++Accepted;
				FirstAcceptedOffset = FirstAcceptedOffset == INDEX_NONE ? Offset : FirstAcceptedOffset;
			}
		}
	}
	TestEqual(TEXT("No single-bit corruption is accepted"), Accepted, 0);
	if (Accepted > 0)
	{
		AddInfo(FString::Printf(TEXT("First accepted corruption at byte %d"), FirstAcceptedOffset));
	}
	RLLegacyCheckpointTestUtils::DeleteModelFolder(Folder);
	return true;
}

#endif // WITH_DEV_AUTOMATION_TESTS
