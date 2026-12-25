// Copyright (c) 2026 Génialmanos. See LICENSE.txt.

#include "Misc/AutomationTest.h"

#if WITH_DEV_AUTOMATION_TESTS
#include "Experience/RLExperienceStore.h"
#include "Misc/Crc.h"

#include <limits>

// Helpers live in a uniquely named namespace because the module compiles as a unity build.
namespace DeepRLExperiencePersistenceHelpers
{
	TArray<float> MakeValues(FRandomStream& Random, int32 Size, bool bUnit)
	{
		TArray<float> Values;
		Values.SetNumUninitialized(Size);
		for (float& Value : Values)
		{
			Value = bUnit ? Random.FRand() : Random.FRandRange(-2.0f, 2.0f);
		}
		return Values;
	}

	FRLExperienceLayout MakeLayout(int32 Capacity, int32 ObsSize, bool bDiscrete, bool bUnit, bool bTracksNext, int32 ExtraChannels)
	{
		FRLExperienceLayout Layout;
		Layout.Capacity = Capacity;
		Layout.ObservationSize = ObsSize;
		Layout.ObservationStorage = bUnit ? ERLObservationStorage::UInt8Unit : ERLObservationStorage::Float32;
		Layout.bDiscreteAction = bDiscrete;
		Layout.ActionSize = bDiscrete ? 1 : 2;
		Layout.DiscreteActionCount = bDiscrete ? 5 : 0;
		Layout.bTracksNextObservation = bTracksNext;
		for (int32 I = 0; I < ExtraChannels; ++I)
		{
			Layout.ExtraChannelSizes.Add(1 + I);
		}
		return Layout;
	}

	/** Fills a store with several episodes of every end kind, leaving the last one running. */
	void FillStore(FRLExperienceStore& Store, FRandomStream& Random, int32 Steps)
	{
		const FRLExperienceLayout& Layout = Store.GetLayout();
		const bool bUnit = Layout.ObservationStorage == ERLObservationStorage::UInt8Unit;
		const int32 ExtraTotal = Layout.GetExtraTotalSize();
		TArray<float> Current = MakeValues(Random, Layout.ObservationSize, bUnit);
		int32 InEpisode = 0;
		FString Error;
		for (int32 Step = 0; Step < Steps; ++Step)
		{
			TArray<float> Next = MakeValues(Random, Layout.ObservationSize, bUnit);
			TArray<float> Action;
			if (Layout.bDiscreteAction)
			{
				Action.Add(static_cast<float>(Random.RandRange(0, Layout.DiscreteActionCount - 1)));
			}
			else
			{
				Action = MakeValues(Random, Layout.ActionSize, false);
			}
			TArray<float> Extras = MakeValues(Random, ExtraTotal, false);
			FRLExperienceStepInput Input;
			Input.Observation = Current;
			Input.Action = Action;
			Input.Reward = Random.FRandRange(-1.0f, 1.0f);
			++InEpisode;
			const bool bEnd = InEpisode >= 6 && Step != Steps - 1 && Random.FRand() < 0.4f;
			const int32 Kind = bEnd ? Random.RandRange(0, 2) : -1;
			Input.bTerminated = Kind == 0;
			Input.bTruncated = Kind == 1;
			if (Layout.bTracksNextObservation)
			{
				Input.NextObservation = Next;
			}
			Input.Extras = Extras;
			Store.AppendStep(Input, Error);
			if (Kind == 2)
			{
				Store.MarkBoundary();
			}
			if (bEnd)
			{
				InEpisode = 0;
				Current = MakeValues(Random, Layout.ObservationSize, bUnit);
			}
			else
			{
				Current = Next;
			}
		}
	}

	bool SameContent(FAutomationTestBase& Test, const FRLExperienceStore& A, const FRLExperienceStore& B)
	{
		if (!Test.TestEqual(TEXT("Counts match"), A.GetCount(), B.GetCount())
			|| !Test.TestEqual(TEXT("Total appended match"), A.GetTotalAppended(), B.GetTotalAppended())
			|| !Test.TestEqual(TEXT("Next episode ids match"), A.GetNextEpisodeId(), B.GetNextEpisodeId())
			|| !Test.TestEqual(TEXT("Open state matches"), A.IsEpisodeOpen(), B.IsEpisodeOpen())
			|| !Test.TestTrue(TEXT("Layouts match"), A.GetLayout() == B.GetLayout()))
		{
			return false;
		}
		for (int32 Logical = 0; Logical < A.GetCount(); ++Logical)
		{
			FRLExperienceStepInfo InfoA, InfoB;
			A.GetStepInfo(Logical, InfoA);
			B.GetStepInfo(Logical, InfoB);
			TArray<float> ObsA, ObsB, ActA, ActB, NextA, NextB;
			A.CopyObservation(Logical, ObsA);
			B.CopyObservation(Logical, ObsB);
			A.CopyAction(Logical, ActA);
			B.CopyAction(Logical, ActB);
			const bool bNextA = A.CopyNextObservation(Logical, NextA);
			const bool bNextB = B.CopyNextObservation(Logical, NextB);
			bool bSameExtras = true;
			for (int32 Channel = 0; Channel < A.GetLayout().ExtraChannelSizes.Num(); ++Channel)
			{
				TArray<float> ExA, ExB;
				A.CopyExtraChannel(Logical, Channel, ExA);
				B.CopyExtraChannel(Logical, Channel, ExB);
				bSameExtras &= ExA == ExB;
			}
			if (!Test.TestTrue(TEXT("Step content matches"),
				InfoA.Reward == InfoB.Reward && InfoA.Flags == InfoB.Flags && InfoA.EpisodeId == InfoB.EpisodeId
				&& InfoA.StepIndex == InfoB.StepIndex && ObsA == ObsB && ActA == ActB && bNextA == bNextB
				&& (!bNextA || NextA == NextB) && bSameExtras))
			{
				return false;
			}
		}
		return true;
	}

	/** Serializes a store, failing the test when it cannot. */
	TArray<uint8> Snapshot(FAutomationTestBase& Test, const FRLExperienceStore& Store)
	{
		TArray<uint8> Bytes;
		FString Error;
		Test.TestTrue(TEXT("The store serializes"), Store.SerializeToBytes(Bytes, Error));
		return Bytes;
	}
}

// --- Round trips ------------------------------------------------------------------------------------

IMPLEMENT_SIMPLE_AUTOMATION_TEST(FDeepRLExpPersistenceRoundTrip, "DeepRL.Experience.PersistenceRoundTrip",
	EAutomationTestFlags::EditorContext | EAutomationTestFlags::EngineFilter)
bool FDeepRLExpPersistenceRoundTrip::RunTest(const FString& Parameters)
{
	using namespace DeepRLExperiencePersistenceHelpers;
	struct FCase
	{
		const TCHAR* Name;
		FRLExperienceLayout Layout;
		int32 Steps;
		bool bPriorities;
	};
	const FCase Cases[] = {
		{ TEXT("discrete float"), MakeLayout(40, 3, true, false, true, 0), 25, false },
		{ TEXT("continuous with extras"), MakeLayout(40, 4, false, false, true, 3), 30, false },
		{ TEXT("UInt8Unit"), MakeLayout(32, 5, true, true, true, 0), 28, false },
		{ TEXT("wrapped ring"), MakeLayout(12, 3, true, false, true, 1), 50, false },
		{ TEXT("with priorities"), MakeLayout(24, 3, true, false, true, 0), 40, true },
		{ TEXT("ordered rollout"), MakeLayout(16, 3, false, false, false, 5), 16, false },
		{ TEXT("empty store"), MakeLayout(10, 2, true, false, true, 2), 0, false },
		{ TEXT("empty with priorities"), MakeLayout(10, 2, true, false, true, 0), 0, true },
		{ TEXT("one step"), MakeLayout(10, 2, false, false, true, 0), 1, false },
	};
	FString Error;
	for (const FCase& Case : Cases)
	{
		FRLExperienceStore Source;
		if (!TestTrue(*FString::Printf(TEXT("%s: layout is valid"), Case.Name), Source.Initialize(Case.Layout, Error)))
		{
			return false;
		}
		Source.SetSeed(7);
		FRandomStream Random(500);
		FillStore(Source, Random, Case.Steps);
		if (Case.bPriorities)
		{
			Source.SetPriorityAlpha(0.7f);
			FRLExperienceBatch Batch;
			if (Source.GetCount() > 0)
			{
				// Terminate the running episode so every step can be drawn.
				Source.MarkBoundary();
				Source.SamplePrioritized(8, 1, 0.9f, 0.4f, Batch, Error);
				TArray<int32> Ids = { 0, 1, 2, 3 };
				TArray<float> Errors = { 2.5f, 0.1f, 1.7f, 0.0f };
				Source.UpdatePriorities(Ids, Errors);
			}
			else
			{
				Source.SamplePrioritized(1, 1, 0.9f, 0.4f, Batch, Error); // empty: fails, but the tree stays unallocated
			}
		}
		const TArray<uint8> Bytes = Snapshot(*this, Source);
		TestTrue(*FString::Printf(TEXT("%s: the container starts with DRLX"), Case.Name),
			Bytes.Num() > 4 && Bytes[0] == 'D' && Bytes[1] == 'R' && Bytes[2] == 'L' && Bytes[3] == 'X');

		FRLExperienceStore Loaded;
		if (!TestTrue(*FString::Printf(TEXT("%s: the container loads"), Case.Name), Loaded.DeserializeFromBytes(Bytes, Error)))
		{
			AddError(Error);
			return false;
		}
		if (!SameContent(*this, Source, Loaded))
		{
			AddError(FString::Printf(TEXT("%s: content differs after the round trip"), Case.Name));
			return false;
		}
		TestEqual(*FString::Printf(TEXT("%s: the tree exists exactly when it existed"), Case.Name),
			Loaded.IsPriorityTreeAllocated(), Source.IsPriorityTreeAllocated());
		if (Source.IsPriorityTreeAllocated())
		{
			TestEqual(TEXT("Priority alpha is restored"), Loaded.GetPriorityAlpha(), Source.GetPriorityAlpha());
			TestEqual(TEXT("Total priority is restored"), Loaded.GetTotalPriority(), Source.GetTotalPriority(), 1.e-4f);
			for (int32 Slot = 0; Slot < Source.GetCapacity(); ++Slot)
			{
				if (!TestEqual(TEXT("Every priority is restored"), Loaded.GetSlotPriority(Slot), Source.GetSlotPriority(Slot)))
				{
					return false;
				}
			}
		}
		TestTrue(*FString::Printf(TEXT("%s: equal stores give equal bytes"), Case.Name), Snapshot(*this, Loaded) == Bytes);

		// The loaded store keeps working: the same data appended to both stays identical.
		if (Case.Layout.bTracksNextObservation && Source.GetCount() > 0)
		{
			Source.SetSeed(99);
			Loaded.SetSeed(99);
			FRLExperienceBatch BatchA, BatchB;
			const bool bA = Source.SampleUniform(16, 3, 0.9f, BatchA, Error);
			const bool bB = Loaded.SampleUniform(16, 3, 0.9f, BatchB, Error);
			TestEqual(TEXT("Both stores agree on whether they can sample"), bA, bB);
			if (bA && bB)
			{
				TestTrue(TEXT("The same seed draws the same rows from the loaded store"),
					BatchA.RowIds == BatchB.RowIds && BatchA.Rewards == BatchB.Rewards && BatchA.Observations == BatchB.Observations);
			}
		}
		FRandomStream More(600);
		FRandomStream MoreCopy(600);
		FillStore(Source, More, 10);
		FillStore(Loaded, MoreCopy, 10);
		TestTrue(*FString::Printf(TEXT("%s: appending after a load behaves like appending to the original"), Case.Name),
			SameContent(*this, Source, Loaded));
	}
	return true;
}

// --- Damage -------------------------------------------------------------------------------------------

IMPLEMENT_SIMPLE_AUTOMATION_TEST(FDeepRLExpPersistenceDamage, "DeepRL.Experience.PersistenceRejectsDamage",
	EAutomationTestFlags::EditorContext | EAutomationTestFlags::EngineFilter)
bool FDeepRLExpPersistenceDamage::RunTest(const FString& Parameters)
{
	using namespace DeepRLExperiencePersistenceHelpers;
	FString Error;
	FRLExperienceLayout Layout = MakeLayout(8, 2, false, false, true, 2);
	FRLExperienceStore Source;
	Source.Initialize(Layout, Error);
	FRandomStream Random(77);
	FillStore(Source, Random, 12);
	Source.SetPriorityAlpha(0.5f);
	{
		FRLExperienceBatch Batch;
		Source.MarkBoundary();
		Source.SamplePrioritized(4, 1, 0.9f, 0.4f, Batch, Error);
	}
	const TArray<uint8> Good = Snapshot(*this, Source);

	// The target of every failed load: a different, valid store whose state must survive untouched.
	FRLExperienceStore Target;
	Target.Initialize(Layout, Error);
	Target.SetSeed(5);
	FRandomStream TargetRandom(78);
	FillStore(Target, TargetRandom, 9);
	const TArray<uint8> TargetBytes = Snapshot(*this, Target);
	const auto ExpectRefusedAndUntouched = [&](const TCHAR* What, const TArray<uint8>& Damaged, const FRLExperienceLayout* Expected = nullptr)
	{
		FString LoadError;
		const bool bLoaded = Target.DeserializeFromBytes(Damaged, LoadError, Expected);
		if (bLoaded)
		{
			AddError(FString::Printf(TEXT("%s was accepted"), What));
			return false;
		}
		if (LoadError.IsEmpty())
		{
			AddError(FString::Printf(TEXT("%s was refused without a reason"), What));
			return false;
		}
		TArray<uint8> After;
		Target.SerializeToBytes(After, LoadError);
		if (After != TargetBytes || !Target.IsSeeded() || Target.GetSeed() != 5)
		{
			AddError(FString::Printf(TEXT("%s changed the target store"), What));
			return false;
		}
		return true;
	};

	// Truncation at every length.
	for (int32 Length = 0; Length < Good.Num(); ++Length)
	{
		TArray<uint8> Cut;
		Cut.Append(Good.GetData(), Length);
		if (!ExpectRefusedAndUntouched(*FString::Printf(TEXT("The container cut at %d bytes"), Length), Cut))
		{
			return false;
		}
	}

	// A flipped bit anywhere: header, chunk headers, payloads.
	for (int32 Byte = 0; Byte < Good.Num(); ++Byte)
	{
		for (int32 Bit = 0; Bit < 8; ++Bit)
		{
			TArray<uint8> Flipped = Good;
			Flipped[Byte] ^= static_cast<uint8>(1u << Bit);
			if (!ExpectRefusedAndUntouched(*FString::Printf(TEXT("Bit %d of byte %d flipped"), Bit, Byte), Flipped))
			{
				return false;
			}
		}
	}

	// Extra bytes after the last chunk.
	{
		TArray<uint8> Longer = Good;
		Longer.Add(0);
		ExpectRefusedAndUntouched(TEXT("A trailing byte"), Longer);
	}

	// Unknown chunks: an Optional one is skipped, a Required one is refused.
	const auto AppendChunk = [&Good](uint32 Flags, bool bBadCrc)
	{
		TArray<uint8> Extended = Good;
		const uint32 NewCount = *reinterpret_cast<const uint32*>(Extended.GetData() + 12) + 1;
		FMemory::Memcpy(Extended.GetData() + 12, &NewCount, 4);
		const uint32 Code = 'Z' | ('Z' << 8) | ('Z' << 16) | ('Z' << 24);
		const uint8 Payload[3] = { 1, 2, 3 };
		const uint64 Length = 3;
		uint32 Crc = FCrc::MemCrc32(Payload, 3);
		if (bBadCrc)
		{
			Crc ^= 1u;
		}
		Extended.Append(reinterpret_cast<const uint8*>(&Code), 4);
		Extended.Append(reinterpret_cast<const uint8*>(&Flags), 4);
		Extended.Append(reinterpret_cast<const uint8*>(&Length), 8);
		Extended.Append(reinterpret_cast<const uint8*>(&Crc), 4);
		Extended.Append(Payload, 3);
		return Extended;
	};
	ExpectRefusedAndUntouched(TEXT("An unknown Required chunk"), AppendChunk(1u, false));
	ExpectRefusedAndUntouched(TEXT("An unknown chunk with a bad CRC"), AppendChunk(0u, true));
	ExpectRefusedAndUntouched(TEXT("An unknown chunk with unknown flags"), AppendChunk(2u, false));
	{
		FRLExperienceStore Skipping;
		TestTrue(TEXT("An unknown Optional chunk is skipped"), Skipping.DeserializeFromBytes(AppendChunk(0u, false), Error));
		TestTrue(TEXT("The skipped chunk changes nothing"), SameContent(*this, Skipping, Source));
	}

	// Well-framed containers with a valid CRC but wrong contents: only the semantic checks can refuse them.
	const auto RewriteChunk = [&Good](const char (&CodeText)[5], const TFunction<void(TArray<uint8>&)>& Edit)
	{
		const uint32 Code = static_cast<uint32>(CodeText[0]) | (static_cast<uint32>(CodeText[1]) << 8)
			| (static_cast<uint32>(CodeText[2]) << 16) | (static_cast<uint32>(CodeText[3]) << 24);
		TArray<uint8> Result;
		Result.Append(Good.GetData(), 16);
		int32 Offset = 16;
		while (Offset < Good.Num())
		{
			uint32 ChunkCode, Flags;
			uint64 OriginalLength;
			FMemory::Memcpy(&ChunkCode, Good.GetData() + Offset, 4);
			FMemory::Memcpy(&Flags, Good.GetData() + Offset + 4, 4);
			FMemory::Memcpy(&OriginalLength, Good.GetData() + Offset + 8, 8);
			TArray<uint8> Payload;
			Payload.Append(Good.GetData() + Offset + 20, static_cast<int32>(OriginalLength));
			if (ChunkCode == Code)
			{
				Edit(Payload);
			}
			const uint64 Length = static_cast<uint64>(Payload.Num());
			const uint32 Crc = FCrc::MemCrc32(Payload.GetData(), Payload.Num());
			Result.Append(reinterpret_cast<const uint8*>(&ChunkCode), 4);
			Result.Append(reinterpret_cast<const uint8*>(&Flags), 4);
			Result.Append(reinterpret_cast<const uint8*>(&Length), 8);
			Result.Append(reinterpret_cast<const uint8*>(&Crc), 4);
			Result.Append(Payload);
			Offset += 20 + static_cast<int32>(OriginalLength);
		}
		return Result;
	};
	ExpectRefusedAndUntouched(TEXT("A shortened observation column with a valid CRC"),
		RewriteChunk("OBSV", [](TArray<uint8>& Payload) { Payload.SetNum(Payload.Num() - 4); }));
	ExpectRefusedAndUntouched(TEXT("A lengthened reward column with a valid CRC"),
		RewriteChunk("RWRD", [](TArray<uint8>& Payload) { Payload.AddZeroed(4); }));
	ExpectRefusedAndUntouched(TEXT("A step count larger than the columns with a valid CRC"),
		RewriteChunk("CNTR", [](TArray<uint8>& Payload) { int32 Count; FMemory::Memcpy(&Count, Payload.GetData(), 4); ++Count; FMemory::Memcpy(Payload.GetData(), &Count, 4); }));
	ExpectRefusedAndUntouched(TEXT("A NaN reward with a valid CRC"),
		RewriteChunk("RWRD", [](TArray<uint8>& Payload) { const float NanValue = std::numeric_limits<float>::quiet_NaN(); FMemory::Memcpy(Payload.GetData(), &NanValue, 4); }));
	ExpectRefusedAndUntouched(TEXT("Unknown step flags with a valid CRC"),
		RewriteChunk("FLAG", [](TArray<uint8>& Payload) { Payload[0] = 0x80; }));

	// A mismatched layout is refused: another observation size, storage, action kind or extra channels.
	{
		FRLExperienceLayout Other = Layout;
		Other.ObservationSize = 3;
		ExpectRefusedAndUntouched(TEXT("A different observation size"), Good, &Other);
		Other = Layout;
		Other.ObservationStorage = ERLObservationStorage::UInt8Unit;
		ExpectRefusedAndUntouched(TEXT("A different observation storage"), Good, &Other);
		Other = Layout;
		Other.ActionSize = 3;
		ExpectRefusedAndUntouched(TEXT("A different action size"), Good, &Other);
		Other = Layout;
		Other.bTracksNextObservation = false;
		ExpectRefusedAndUntouched(TEXT("A different tracking mode"), Good, &Other);
		Other = Layout;
		Other.ExtraChannelSizes = { 1, 3 };
		ExpectRefusedAndUntouched(TEXT("Different extra channels"), Good, &Other);
		Other = Layout;
		Other.Capacity = 0;
		ExpectRefusedAndUntouched(TEXT("An invalid expected layout"), Good, &Other);
	}

	// Garbage that is not a container at all.
	{
		TArray<uint8> Garbage;
		for (int32 I = 0; I < 200; ++I)
		{
			Garbage.Add(static_cast<uint8>(I * 37));
		}
		ExpectRefusedAndUntouched(TEXT("Garbage bytes"), Garbage);
		ExpectRefusedAndUntouched(TEXT("An empty buffer"), TArray<uint8>());
	}
	return true;
}

// --- Different capacity on load --------------------------------------------------------------------

IMPLEMENT_SIMPLE_AUTOMATION_TEST(FDeepRLExpPersistenceCapacity, "DeepRL.Experience.PersistenceKeepsRecentStepsOnResize",
	EAutomationTestFlags::EditorContext | EAutomationTestFlags::EngineFilter)
bool FDeepRLExpPersistenceCapacity::RunTest(const FString& Parameters)
{
	using namespace DeepRLExperiencePersistenceHelpers;
	FString Error;
	FRLExperienceLayout Layout = MakeLayout(10, 3, true, false, true, 1);
	FRLExperienceStore Source;
	Source.Initialize(Layout, Error);
	FRandomStream Random(88);
	FillStore(Source, Random, 27); // wraps: capacity 10
	Source.SetPriorityAlpha(0.6f);
	{
		FRLExperienceBatch Batch;
		Source.MarkBoundary();
		Source.SamplePrioritized(4, 1, 0.9f, 0.4f, Batch, Error);
		TArray<int32> Ids = { 0, 3, 7 };
		TArray<float> Errors = { 4.0f, 0.5f, 1.0f };
		Source.UpdatePriorities(Ids, Errors);
	}
	const TArray<uint8> Bytes = Snapshot(*this, Source);

	// Smaller: keeps the newest steps, in order.
	FRLExperienceLayout Smaller = Layout;
	Smaller.Capacity = 6;
	FRLExperienceStore Small;
	if (!TestTrue(TEXT("A smaller capacity loads"), Small.DeserializeFromBytes(Bytes, Error, &Smaller)))
	{
		AddError(Error);
		return false;
	}
	TestEqual(TEXT("The configured capacity is kept"), Small.GetCapacity(), 6);
	TestEqual(TEXT("The most recent steps that fit are kept"), Small.GetCount(), 6);
	bool bSame = true;
	for (int32 I = 0; I < 6; ++I)
	{
		TArray<float> A, B;
		Source.CopyObservation(4 + I, A);
		Small.CopyObservation(I, B);
		FRLExperienceStepInfo InfoA, InfoB;
		Source.GetStepInfo(4 + I, InfoA);
		Small.GetStepInfo(I, InfoB);
		bSame &= A == B && InfoA.Reward == InfoB.Reward && InfoA.EpisodeId == InfoB.EpisodeId && InfoA.StepIndex == InfoB.StepIndex
			&& InfoA.Flags == InfoB.Flags;
		TArray<float> NextA, NextB;
		bSame &= Source.CopyNextObservation(4 + I, NextA) == Small.CopyNextObservation(I, NextB);
		bSame &= NextA == NextB;
		bSame &= Small.GetSlotPriority(I) == Source.GetSlotPriority(Source.LogicalToSlot(4 + I));
	}
	TestTrue(TEXT("Steps, successors, episodes and priorities of the kept steps are unchanged"), bSame);
	FRLExperienceBatch Batch;
	TestTrue(TEXT("The resized store samples"), Small.SampleUniform(8, 2, 0.9f, Batch, Error));
	TestTrue(TEXT("The resized store keeps a priority tree of its own capacity"), Small.IsPriorityTreeAllocated());

	// Larger: keeps everything and has room to grow.
	FRLExperienceLayout Larger = Layout;
	Larger.Capacity = 50;
	FRLExperienceStore Big;
	if (!TestTrue(TEXT("A larger capacity loads"), Big.DeserializeFromBytes(Bytes, Error, &Larger)))
	{
		AddError(Error);
		return false;
	}
	TestEqual(TEXT("A larger capacity keeps every step"), Big.GetCount(), 10);
	TestEqual(TEXT("And the larger capacity"), Big.GetCapacity(), 50);
	bool bBigSame = true;
	for (int32 I = 0; I < 10; ++I)
	{
		TArray<float> A, B;
		Source.CopyObservation(I, A);
		Big.CopyObservation(I, B);
		bBigSame &= A == B;
	}
	TestTrue(TEXT("Every step is preserved"), bBigSame);
	FRandomStream More(89);
	FillStore(Big, More, 20);
	TestEqual(TEXT("The larger store grows past the old capacity"), Big.GetCount(), 30);

	// A failed resize leaves the target untouched.
	FRLExperienceStore Target;
	Target.Initialize(Layout, Error);
	FRandomStream TargetRandom(90);
	FillStore(Target, TargetRandom, 5);
	const TArray<uint8> Before = Snapshot(*this, Target);
	FRLExperienceLayout Wrong = Smaller;
	Wrong.ObservationSize = 9;
	TestFalse(TEXT("A resize with a mismatched layout is refused"), Target.DeserializeFromBytes(Bytes, Error, &Wrong));
	TestTrue(TEXT("The target is untouched"), Snapshot(*this, Target) == Before);
	return true;
}

#endif // WITH_DEV_AUTOMATION_TESTS
