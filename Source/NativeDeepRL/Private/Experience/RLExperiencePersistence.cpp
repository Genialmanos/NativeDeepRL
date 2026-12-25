// Copyright (c) 2026 Génialmanos. See LICENSE.txt.

#include "Experience/RLExperienceStore.h"

#include "Misc/Crc.h"

#include <type_traits>

// Unity builds merge anonymous namespaces across translation units, so the helpers live in a
// uniquely named namespace with prefixed names. The container follows the style of the network
// checkpoint format (RLCheckpointFormat.cpp): magic, version, flags, a chunk count, then chunks that
// each carry a code, flags, a length and a CRC-32 of their payload.
namespace RLExperiencePersistencePrivate
{
	const uint8 RLExpMagic[4] = { 'D', 'R', 'L', 'X' };
	constexpr uint32 RLExpChunkFlagRequired = 1u;
	constexpr uint32 RLExpMaxChunkCount = 32;

	uint32 RLExpFourCC(const char (&Code)[5])
	{
		return static_cast<uint32>(static_cast<uint8>(Code[0]))
			| (static_cast<uint32>(static_cast<uint8>(Code[1])) << 8)
			| (static_cast<uint32>(static_cast<uint8>(Code[2])) << 16)
			| (static_cast<uint32>(static_cast<uint8>(Code[3])) << 24);
	}

	const uint32 RLExpChunkLayout = RLExpFourCC("LAYT");
	const uint32 RLExpChunkCounters = RLExpFourCC("CNTR");
	const uint32 RLExpChunkObservations = RLExpFourCC("OBSV");
	const uint32 RLExpChunkActions = RLExpFourCC("ACTN");
	const uint32 RLExpChunkRewards = RLExpFourCC("RWRD");
	const uint32 RLExpChunkFlags = RLExpFourCC("FLAG");
	const uint32 RLExpChunkEpisodes = RLExpFourCC("EPSD");
	const uint32 RLExpChunkStepIndices = RLExpFourCC("STEP");
	const uint32 RLExpChunkExtras = RLExpFourCC("EXTR");
	const uint32 RLExpChunkFinals = RLExpFourCC("FINL");
	const uint32 RLExpChunkPending = RLExpFourCC("PEND");
	const uint32 RLExpChunkPriorities = RLExpFourCC("PRIO");

	FString RLExpFourCCToString(uint32 Code)
	{
		FString Text;
		for (int32 Shift = 0; Shift < 32; Shift += 8)
		{
			const TCHAR Character = static_cast<TCHAR>((Code >> Shift) & 0xFF);
			Text.AppendChar(FChar::IsPrint(Character) ? Character : TEXT('?'));
		}
		return Text;
	}

	/** Bounds-checked little-endian reader. Every count is checked against the remaining bytes in int64. */
	class FRLExpByteReader
	{
	public:
		FRLExpByteReader(const uint8* InData, int64 InSize)
			: Data(InData)
			, Size(InSize)
		{
		}

		int64 Remaining() const { return Size - Offset; }
		const uint8* Current() const { return Data + Offset; }

		bool ReadRaw(void* Destination, int64 ByteCount)
		{
			if (ByteCount < 0 || ByteCount > Remaining())
			{
				return false;
			}
			if (ByteCount > 0)
			{
				FMemory::Memcpy(Destination, Data + Offset, static_cast<SIZE_T>(ByteCount));
			}
			Offset += ByteCount;
			return true;
		}

		bool Skip(int64 ByteCount)
		{
			if (ByteCount < 0 || ByteCount > Remaining())
			{
				return false;
			}
			Offset += ByteCount;
			return true;
		}

		bool ReadInt32(int32& OutValue) { return ReadRaw(&OutValue, sizeof(int32)); }
		bool ReadInt64(int64& OutValue) { return ReadRaw(&OutValue, sizeof(int64)); }
		bool ReadUInt32(uint32& OutValue) { return ReadRaw(&OutValue, sizeof(uint32)); }
		bool ReadUInt64(uint64& OutValue) { return ReadRaw(&OutValue, sizeof(uint64)); }
		bool ReadUInt8(uint8& OutValue) { return ReadRaw(&OutValue, sizeof(uint8)); }
		bool ReadFloat(float& OutValue) { return ReadRaw(&OutValue, sizeof(float)); }

	private:
		const uint8* Data = nullptr;
		int64 Size = 0;
		int64 Offset = 0;
	};

	class FRLExpByteWriter
	{
	public:
		explicit FRLExpByteWriter(TArray<uint8>& InBytes)
			: Bytes(InBytes)
		{
		}

		void WriteRaw(const void* Source, int64 ByteCount)
		{
			if (ByteCount > 0)
			{
				Bytes.Append(static_cast<const uint8*>(Source), static_cast<int32>(ByteCount));
			}
		}

		void WriteInt32(int32 Value) { WriteRaw(&Value, sizeof(Value)); }
		void WriteInt64(int64 Value) { WriteRaw(&Value, sizeof(Value)); }
		void WriteUInt32(uint32 Value) { WriteRaw(&Value, sizeof(Value)); }
		void WriteUInt64(uint64 Value) { WriteRaw(&Value, sizeof(Value)); }
		void WriteUInt8(uint8 Value) { WriteRaw(&Value, sizeof(Value)); }
		void WriteFloat(float Value) { WriteRaw(&Value, sizeof(Value)); }

	private:
		TArray<uint8>& Bytes;
	};

	void RLExpWriteChunk(FRLExpByteWriter& Writer, uint32 Code, const TArray<uint8>& Payload)
	{
		Writer.WriteUInt32(Code);
		Writer.WriteUInt32(RLExpChunkFlagRequired);
		Writer.WriteUInt64(static_cast<uint64>(Payload.Num()));
		Writer.WriteUInt32(FCrc::MemCrc32(Payload.GetData(), Payload.Num()));
		Writer.WriteRaw(Payload.GetData(), Payload.Num());
	}

	struct FRLExpChunkView
	{
		const uint8* Data = nullptr;
		int64 Length = 0;
	};

	bool RLExpAllFinite(const float* Values, int64 Count)
	{
		for (int64 I = 0; I < Count; ++I)
		{
			if (!FMath::IsFinite(Values[I]))
			{
				return false;
			}
		}
		return true;
	}
}

// --- Writing -------------------------------------------------------------------------------------

bool FRLExperienceStore::SerializeToBytes(TArray<uint8>& OutBytes, FString& OutError) const
{
	using namespace RLExperiencePersistencePrivate;
	OutBytes.Reset();
	if (!bInitialized)
	{
		OutError = TEXT("the store is not initialized");
		return false;
	}

	const int64 StepCount = Count;
	const int32 ExtraTotal = Layout.GetExtraTotalSize();
	const int64 ObsBytesPerValue = Layout.ObservationStorage == ERLObservationStorage::UInt8Unit ? 1 : 4;
	const int64 LargestChunk = StepCount * static_cast<int64>(Layout.ObservationSize) * ObsBytesPerValue;
	if (LargestChunk > static_cast<int64>(MAX_int32) - 4096)
	{
		OutError = TEXT("the observation column is too large for one container chunk (2 GB limit)");
		return false;
	}

	TArray<uint8> LayoutChunk;
	{
		FRLExpByteWriter Writer(LayoutChunk);
		Writer.WriteInt32(Layout.Capacity);
		Writer.WriteInt32(Layout.ObservationSize);
		Writer.WriteUInt8(static_cast<uint8>(Layout.ObservationStorage));
		Writer.WriteInt32(Layout.ActionSize);
		Writer.WriteUInt8(Layout.bDiscreteAction ? 1 : 0);
		Writer.WriteInt32(Layout.DiscreteActionCount);
		Writer.WriteUInt8(Layout.bTracksNextObservation ? 1 : 0);
		Writer.WriteInt32(Layout.ExtraChannelSizes.Num());
		for (const int32 Size : Layout.ExtraChannelSizes)
		{
			Writer.WriteInt32(Size);
		}
	}
	TArray<uint8> CounterChunk;
	{
		FRLExpByteWriter Writer(CounterChunk);
		Writer.WriteInt32(Count);
		Writer.WriteInt32(Head);
		Writer.WriteInt64(TotalAppended);
		Writer.WriteInt64(NextEpisodeId);
		Writer.WriteInt64(CurrentEpisodeId);
		Writer.WriteInt32(NextStepIndex);
		Writer.WriteUInt8(bEpisodeOpen ? 1 : 0);
		Writer.WriteFloat(PriorityAlpha);
		Writer.WriteFloat(MaxRawPriority);
		Writer.WriteUInt8(PriorityTree.Num() != 0 ? 1 : 0);
	}

	// Columns are written in slot order, so row ids and priority leaves keep their meaning.
	TArray<uint8> ObservationChunk, ActionChunk, RewardChunk, FlagChunk, EpisodeChunk, StepChunk, ExtraChunk;
	ObservationChunk.Reserve(static_cast<int32>(LargestChunk));
	for (int32 Slot = 0; Slot < Count; ++Slot)
	{
		if (Layout.ObservationStorage == ERLObservationStorage::UInt8Unit)
		{
			ObservationChunk.Append(ObservationsByte.GetStep(Slot), Layout.ObservationSize);
		}
		else
		{
			ObservationChunk.Append(reinterpret_cast<const uint8*>(ObservationsFloat.GetStep(Slot)),
				static_cast<int32>(static_cast<int64>(Layout.ObservationSize) * sizeof(float)));
		}
		ActionChunk.Append(reinterpret_cast<const uint8*>(Actions.GetStep(Slot)),
			static_cast<int32>(static_cast<int64>(Layout.ActionSize) * sizeof(float)));
		RewardChunk.Append(reinterpret_cast<const uint8*>(Rewards.GetStep(Slot)), sizeof(float));
		FlagChunk.Append(StepFlags.GetStep(Slot), 1);
		EpisodeChunk.Append(reinterpret_cast<const uint8*>(EpisodeIds.GetStep(Slot)), sizeof(int64));
		StepChunk.Append(reinterpret_cast<const uint8*>(StepIndices.GetStep(Slot)), sizeof(int32));
		if (ExtraTotal > 0)
		{
			ExtraChunk.Append(reinterpret_cast<const uint8*>(Extras.GetStep(Slot)),
				static_cast<int32>(static_cast<int64>(ExtraTotal) * sizeof(float)));
		}
	}

	// Final observations, sorted by slot so equal stores give equal bytes.
	TArray<int32> FinalSlots;
	FinalObservations.GetKeys(FinalSlots);
	FinalSlots.Sort();
	TArray<uint8> FinalChunk;
	{
		FRLExpByteWriter Writer(FinalChunk);
		Writer.WriteInt32(FinalSlots.Num());
		for (const int32 Slot : FinalSlots)
		{
			const TArray<uint8>& Entry = FinalObservations[Slot];
			Writer.WriteInt32(Slot);
			Writer.WriteRaw(Entry.GetData(), Entry.Num());
		}
	}
	TArray<uint8> PendingChunk;
	const bool bWritePending = bEpisodeOpen && Layout.bTracksNextObservation;
	if (bWritePending)
	{
		PendingChunk.Append(reinterpret_cast<const uint8*>(PendingNextObservation.GetData()),
			static_cast<int32>(static_cast<int64>(Layout.ObservationSize) * sizeof(float)));
	}
	TArray<uint8> PriorityChunk;
	const bool bWritePriorities = PriorityTree.Num() != 0;
	if (bWritePriorities)
	{
		for (int32 Slot = 0; Slot < Count; ++Slot)
		{
			PriorityChunk.Append(reinterpret_cast<const uint8*>(&PriorityTree[Layout.Capacity + Slot]), sizeof(float));
		}
	}

	uint32 ChunkCount = 9; // LAYT CNTR OBSV ACTN RWRD FLAG EPSD STEP FINL
	ChunkCount += ExtraTotal > 0 ? 1 : 0;
	ChunkCount += bWritePending ? 1 : 0;
	ChunkCount += bWritePriorities ? 1 : 0;

	FRLExpByteWriter Writer(OutBytes);
	Writer.WriteRaw(RLExpMagic, 4);
	Writer.WriteInt32(ContainerVersion);
	Writer.WriteUInt32(0u);
	Writer.WriteUInt32(ChunkCount);
	RLExpWriteChunk(Writer, RLExpChunkLayout, LayoutChunk);
	RLExpWriteChunk(Writer, RLExpChunkCounters, CounterChunk);
	RLExpWriteChunk(Writer, RLExpChunkObservations, ObservationChunk);
	RLExpWriteChunk(Writer, RLExpChunkActions, ActionChunk);
	RLExpWriteChunk(Writer, RLExpChunkRewards, RewardChunk);
	RLExpWriteChunk(Writer, RLExpChunkFlags, FlagChunk);
	RLExpWriteChunk(Writer, RLExpChunkEpisodes, EpisodeChunk);
	RLExpWriteChunk(Writer, RLExpChunkStepIndices, StepChunk);
	if (ExtraTotal > 0)
	{
		RLExpWriteChunk(Writer, RLExpChunkExtras, ExtraChunk);
	}
	RLExpWriteChunk(Writer, RLExpChunkFinals, FinalChunk);
	if (bWritePending)
	{
		RLExpWriteChunk(Writer, RLExpChunkPending, PendingChunk);
	}
	if (bWritePriorities)
	{
		RLExpWriteChunk(Writer, RLExpChunkPriorities, PriorityChunk);
	}
	return true;
}

// --- Reading -------------------------------------------------------------------------------------

bool FRLExperienceStore::LoadContainerInto(const TArray<uint8>& Bytes, FString& OutError)
{
	using namespace RLExperiencePersistencePrivate;
	FRLExpByteReader Reader(Bytes.GetData(), Bytes.Num());

	uint8 Magic[4] = {};
	int32 Version = 0;
	uint32 ContainerFlags = 0;
	uint32 ChunkCount = 0;
	if (!Reader.ReadRaw(Magic, 4) || !Reader.ReadInt32(Version) || !Reader.ReadUInt32(ContainerFlags) || !Reader.ReadUInt32(ChunkCount))
	{
		OutError = TEXT("the container is truncated");
		return false;
	}
	if (FMemory::Memcmp(Magic, RLExpMagic, 4) != 0)
	{
		OutError = TEXT("not an experience container");
		return false;
	}
	if (Version != ContainerVersion)
	{
		OutError = FString::Printf(TEXT("unsupported container version %d; this build reads version %d"), Version, ContainerVersion);
		return false;
	}
	if (ContainerFlags != 0)
	{
		OutError = FString::Printf(TEXT("unknown container flags 0x%08X"), ContainerFlags);
		return false;
	}
	if (ChunkCount > RLExpMaxChunkCount)
	{
		OutError = FString::Printf(TEXT("chunk count %u exceeds the bound %u"), ChunkCount, RLExpMaxChunkCount);
		return false;
	}

	// First pass: frame, checksum and index every chunk before interpreting any of them.
	TMap<uint32, FRLExpChunkView> Chunks;
	const TSet<uint32> KnownCodes = { RLExpChunkLayout, RLExpChunkCounters, RLExpChunkObservations, RLExpChunkActions,
		RLExpChunkRewards, RLExpChunkFlags, RLExpChunkEpisodes, RLExpChunkStepIndices, RLExpChunkExtras,
		RLExpChunkFinals, RLExpChunkPending, RLExpChunkPriorities };
	for (uint32 ChunkIndex = 0; ChunkIndex < ChunkCount; ++ChunkIndex)
	{
		uint32 Code = 0;
		uint32 Flags = 0;
		uint64 Length = 0;
		uint32 StoredCrc = 0;
		if (!Reader.ReadUInt32(Code) || !Reader.ReadUInt32(Flags) || !Reader.ReadUInt64(Length) || !Reader.ReadUInt32(StoredCrc))
		{
			OutError = TEXT("the container is truncated");
			return false;
		}
		const FString CodeText = RLExpFourCCToString(Code);
		if ((Flags & ~RLExpChunkFlagRequired) != 0)
		{
			OutError = FString::Printf(TEXT("chunk %s has unknown flags 0x%08X"), *CodeText, Flags);
			return false;
		}
		if (Length > static_cast<uint64>(Reader.Remaining()))
		{
			OutError = FString::Printf(TEXT("chunk %s length %llu exceeds the remaining %lld bytes"), *CodeText, Length, Reader.Remaining());
			return false;
		}
		if (Chunks.Contains(Code))
		{
			OutError = FString::Printf(TEXT("duplicate chunk %s"), *CodeText);
			return false;
		}
		const uint8* Payload = Reader.Current();
		Reader.Skip(static_cast<int64>(Length));
		if (FCrc::MemCrc32(Payload, static_cast<int32>(Length)) != StoredCrc)
		{
			OutError = FString::Printf(TEXT("chunk %s fails its CRC check"), *CodeText);
			return false;
		}
		if (KnownCodes.Contains(Code))
		{
			if ((Flags & RLExpChunkFlagRequired) == 0)
			{
				OutError = FString::Printf(TEXT("chunk %s must be marked Required"), *CodeText);
				return false;
			}
			FRLExpChunkView& View = Chunks.Add(Code);
			View.Data = Payload;
			View.Length = static_cast<int64>(Length);
		}
		else if ((Flags & RLExpChunkFlagRequired) != 0)
		{
			OutError = FString::Printf(TEXT("unknown required chunk %s"), *CodeText);
			return false;
		}
		// An unknown optional chunk is skipped.
	}
	if (Reader.Remaining() != 0)
	{
		OutError = FString::Printf(TEXT("%lld bytes follow the last chunk"), Reader.Remaining());
		return false;
	}
	for (const uint32 Mandatory : { RLExpChunkLayout, RLExpChunkCounters, RLExpChunkObservations, RLExpChunkActions,
		RLExpChunkRewards, RLExpChunkFlags, RLExpChunkEpisodes, RLExpChunkStepIndices, RLExpChunkFinals })
	{
		if (!Chunks.Contains(Mandatory))
		{
			OutError = FString::Printf(TEXT("missing mandatory chunk %s"), *RLExpFourCCToString(Mandatory));
			return false;
		}
	}

	// Layout.
	FRLExperienceLayout LoadedLayout;
	{
		const FRLExpChunkView& View = Chunks[RLExpChunkLayout];
		FRLExpByteReader Chunk(View.Data, View.Length);
		uint8 StorageByte = 0, DiscreteByte = 0, TracksByte = 0;
		int32 ExtraCount = 0;
		if (!Chunk.ReadInt32(LoadedLayout.Capacity) || !Chunk.ReadInt32(LoadedLayout.ObservationSize)
			|| !Chunk.ReadUInt8(StorageByte) || !Chunk.ReadInt32(LoadedLayout.ActionSize) || !Chunk.ReadUInt8(DiscreteByte)
			|| !Chunk.ReadInt32(LoadedLayout.DiscreteActionCount) || !Chunk.ReadUInt8(TracksByte) || !Chunk.ReadInt32(ExtraCount))
		{
			OutError = TEXT("the layout chunk is truncated");
			return false;
		}
		if (StorageByte > static_cast<uint8>(ERLObservationStorage::UInt8Unit) || DiscreteByte > 1 || TracksByte > 1
			|| ExtraCount < 0 || ExtraCount > RLExperienceLimits::MaxExtraChannels
			|| Chunk.Remaining() != static_cast<int64>(ExtraCount) * static_cast<int64>(sizeof(int32)))
		{
			OutError = TEXT("the layout chunk is malformed");
			return false;
		}
		LoadedLayout.ObservationStorage = static_cast<ERLObservationStorage>(StorageByte);
		LoadedLayout.bDiscreteAction = DiscreteByte != 0;
		LoadedLayout.bTracksNextObservation = TracksByte != 0;
		LoadedLayout.ExtraChannelSizes.SetNumUninitialized(ExtraCount);
		for (int32 I = 0; I < ExtraCount; ++I)
		{
			Chunk.ReadInt32(LoadedLayout.ExtraChannelSizes[I]);
		}
		FString LayoutError;
		if (!LoadedLayout.Validate(LayoutError))
		{
			OutError = TEXT("invalid layout: ") + LayoutError;
			return false;
		}
	}

	// Counters.
	int32 LoadedCount = 0, LoadedHead = 0, LoadedNextStepIndex = 0;
	int64 LoadedTotal = 0, LoadedNextEpisode = 0, LoadedCurrentEpisode = 0;
	uint8 OpenByte = 0, HasPriorityByte = 0;
	float LoadedAlpha = 0.0f, LoadedMaxRaw = 1.0f;
	{
		const FRLExpChunkView& View = Chunks[RLExpChunkCounters];
		FRLExpByteReader Chunk(View.Data, View.Length);
		if (!Chunk.ReadInt32(LoadedCount) || !Chunk.ReadInt32(LoadedHead) || !Chunk.ReadInt64(LoadedTotal)
			|| !Chunk.ReadInt64(LoadedNextEpisode) || !Chunk.ReadInt64(LoadedCurrentEpisode) || !Chunk.ReadInt32(LoadedNextStepIndex)
			|| !Chunk.ReadUInt8(OpenByte) || !Chunk.ReadFloat(LoadedAlpha) || !Chunk.ReadFloat(LoadedMaxRaw)
			|| !Chunk.ReadUInt8(HasPriorityByte) || Chunk.Remaining() != 0)
		{
			OutError = TEXT("the counter chunk is malformed");
			return false;
		}
		const bool bCountersValid = LoadedCount >= 0 && LoadedCount <= LoadedLayout.Capacity
			&& LoadedHead >= 0 && LoadedHead < LoadedLayout.Capacity
			&& (LoadedCount == LoadedLayout.Capacity || LoadedHead == 0)
			&& LoadedTotal >= LoadedCount && LoadedNextEpisode >= 0 && LoadedCurrentEpisode >= 0
			&& LoadedCurrentEpisode <= LoadedNextEpisode && LoadedNextStepIndex >= 0
			&& OpenByte <= 1 && HasPriorityByte <= 1
			&& FMath::IsFinite(LoadedAlpha) && LoadedAlpha >= 0.0f && LoadedAlpha <= 1.0f
			&& FMath::IsFinite(LoadedMaxRaw) && LoadedMaxRaw > 0.0f;
		if (!bCountersValid)
		{
			OutError = TEXT("the counters are inconsistent");
			return false;
		}
	}

	const int32 ExtraTotal = LoadedLayout.GetExtraTotalSize();
	if (Chunks.Contains(RLExpChunkExtras) != (ExtraTotal > 0))
	{
		OutError = ExtraTotal > 0 ? TEXT("missing mandatory chunk EXTR") : TEXT("EXTR chunk in a layout without extra channels");
		return false;
	}
	const bool bExpectPending = OpenByte != 0 && LoadedLayout.bTracksNextObservation;
	if (Chunks.Contains(RLExpChunkPending) != bExpectPending)
	{
		OutError = bExpectPending ? TEXT("missing mandatory chunk PEND") : TEXT("PEND chunk without a running episode");
		return false;
	}
	if (Chunks.Contains(RLExpChunkPriorities) != (HasPriorityByte != 0))
	{
		OutError = HasPriorityByte != 0 ? TEXT("missing mandatory chunk PRIO") : TEXT("PRIO chunk without priorities");
		return false;
	}

	// Column sizes, checked in int64 against the chunk lengths before any allocation.
	const int64 StepCount = LoadedCount;
	const int64 ObsBytesPerValue = LoadedLayout.ObservationStorage == ERLObservationStorage::UInt8Unit ? 1 : 4;
	const auto ExpectLength = [&](uint32 Code, int64 PerStepBytes, const TCHAR* Name)
	{
		int64 Expected = 0;
		if (!RLExperienceMath::CheckedMultiply(StepCount, PerStepBytes, Expected) || Chunks[Code].Length != Expected)
		{
			OutError = FString::Printf(TEXT("the %s chunk has the wrong length"), Name);
			return false;
		}
		return true;
	};
	if (!ExpectLength(RLExpChunkObservations, static_cast<int64>(LoadedLayout.ObservationSize) * ObsBytesPerValue, TEXT("observation"))
		|| !ExpectLength(RLExpChunkActions, static_cast<int64>(LoadedLayout.ActionSize) * 4, TEXT("action"))
		|| !ExpectLength(RLExpChunkRewards, 4, TEXT("reward"))
		|| !ExpectLength(RLExpChunkFlags, 1, TEXT("flag"))
		|| !ExpectLength(RLExpChunkEpisodes, 8, TEXT("episode"))
		|| !ExpectLength(RLExpChunkStepIndices, 4, TEXT("step index"))
		|| (ExtraTotal > 0 && !ExpectLength(RLExpChunkExtras, static_cast<int64>(ExtraTotal) * 4, TEXT("extra")))
		|| (HasPriorityByte != 0 && !ExpectLength(RLExpChunkPriorities, 4, TEXT("priority"))))
	{
		return false;
	}
	if (bExpectPending && Chunks[RLExpChunkPending].Length != static_cast<int64>(LoadedLayout.ObservationSize) * 4)
	{
		OutError = TEXT("the pending observation chunk has the wrong length");
		return false;
	}

	// Install the layout and fill the columns.
	if (!Initialize(LoadedLayout, OutError))
	{
		return false;
	}
	Count = LoadedCount;
	Head = LoadedHead;
	TotalAppended = LoadedTotal;
	NextEpisodeId = LoadedNextEpisode;
	CurrentEpisodeId = LoadedCurrentEpisode;
	NextStepIndex = LoadedNextStepIndex;
	bEpisodeOpen = OpenByte != 0;
	PriorityAlpha = LoadedAlpha;
	MaxRawPriority = LoadedMaxRaw;

	const FRLExpChunkView& ObsView = Chunks[RLExpChunkObservations];
	const FRLExpChunkView& ActionView = Chunks[RLExpChunkActions];
	const FRLExpChunkView& RewardView = Chunks[RLExpChunkRewards];
	const FRLExpChunkView& FlagView = Chunks[RLExpChunkFlags];
	const FRLExpChunkView& EpisodeView = Chunks[RLExpChunkEpisodes];
	const FRLExpChunkView& StepView = Chunks[RLExpChunkStepIndices];
	const int32 ObsSize = LoadedLayout.ObservationSize;
	for (int32 Slot = 0; Slot < Count; ++Slot)
	{
		ObservationsFloat.EnsureSlot(Slot);
		ObservationsByte.EnsureSlot(Slot);
		Actions.EnsureSlot(Slot);
		Rewards.EnsureSlot(Slot);
		StepFlags.EnsureSlot(Slot);
		EpisodeIds.EnsureSlot(Slot);
		StepIndices.EnsureSlot(Slot);
		Extras.EnsureSlot(Slot);

		if (LoadedLayout.ObservationStorage == ERLObservationStorage::UInt8Unit)
		{
			FMemory::Memcpy(ObservationsByte.GetStep(Slot), ObsView.Data + static_cast<int64>(Slot) * ObsSize, static_cast<SIZE_T>(ObsSize));
		}
		else
		{
			FMemory::Memcpy(ObservationsFloat.GetStep(Slot), ObsView.Data + static_cast<int64>(Slot) * ObsSize * 4, static_cast<SIZE_T>(ObsSize) * 4);
			if (!RLExpAllFinite(ObservationsFloat.GetStep(Slot), ObsSize))
			{
				OutError = TEXT("an observation is not finite");
				return false;
			}
		}
		FMemory::Memcpy(Actions.GetStep(Slot), ActionView.Data + static_cast<int64>(Slot) * LoadedLayout.ActionSize * 4,
			static_cast<SIZE_T>(LoadedLayout.ActionSize) * 4);
		FMemory::Memcpy(Rewards.GetStep(Slot), RewardView.Data + static_cast<int64>(Slot) * 4, 4);
		*StepFlags.GetStep(Slot) = FlagView.Data[Slot];
		FMemory::Memcpy(EpisodeIds.GetStep(Slot), EpisodeView.Data + static_cast<int64>(Slot) * 8, 8);
		FMemory::Memcpy(StepIndices.GetStep(Slot), StepView.Data + static_cast<int64>(Slot) * 4, 4);
		if (ExtraTotal > 0)
		{
			FMemory::Memcpy(Extras.GetStep(Slot), Chunks[RLExpChunkExtras].Data + static_cast<int64>(Slot) * ExtraTotal * 4,
				static_cast<SIZE_T>(ExtraTotal) * 4);
			if (!RLExpAllFinite(Extras.GetStep(Slot), ExtraTotal))
			{
				OutError = TEXT("an extra channel value is not finite");
				return false;
			}
		}
		if (!RLExpAllFinite(Actions.GetStep(Slot), LoadedLayout.ActionSize) || !FMath::IsFinite(*Rewards.GetStep(Slot)))
		{
			OutError = TEXT("an action or reward is not finite");
			return false;
		}
		if ((*StepFlags.GetStep(Slot) & ~RLExperienceFlags::All) != 0)
		{
			OutError = TEXT("a step carries unknown flags");
			return false;
		}
		if (LoadedLayout.bDiscreteAction)
		{
			const float ActionValue = *Actions.GetStep(Slot);
			if (ActionValue < 0.0f || ActionValue >= static_cast<float>(LoadedLayout.DiscreteActionCount)
				|| ActionValue != FMath::FloorToFloat(ActionValue))
			{
				OutError = TEXT("a discrete action is out of range");
				return false;
			}
		}
	}

	// Episode structure, checked in write order (oldest first).
	int64 PreviousEpisode = -1;
	int32 PreviousIndex = 0;
	uint8 PreviousFlags = 0;
	for (int32 Logical = 0; Logical < Count; ++Logical)
	{
		const int32 Slot = SlotOfLogicalUnchecked(Logical);
		const int64 Episode = *EpisodeIds.GetStep(Slot);
		const int32 StepIndex = *StepIndices.GetStep(Slot);
		const uint8 Flags = *StepFlags.GetStep(Slot);
		if (Episode < 0 || Episode >= LoadedNextEpisode || StepIndex < 0)
		{
			OutError = TEXT("an episode id or step index is out of range");
			return false;
		}
		if (Logical > 0)
		{
			const bool bPreviousEnded = (PreviousFlags & RLExperienceFlags::EpisodeEnd) != 0;
			if (Episode == PreviousEpisode)
			{
				if (bPreviousEnded || StepIndex != PreviousIndex + 1)
				{
					OutError = TEXT("the step order inside an episode is inconsistent");
					return false;
				}
			}
			else if (Episode <= PreviousEpisode || StepIndex != 0 || !bPreviousEnded)
			{
				OutError = TEXT("an episode starts without the previous one ending");
				return false;
			}
		}
		PreviousEpisode = Episode;
		PreviousIndex = StepIndex;
		PreviousFlags = Flags;
	}
	if (Count > 0)
	{
		const bool bNewestOpen = (PreviousFlags & RLExperienceFlags::EpisodeEnd) == 0;
		if (bEpisodeOpen != bNewestOpen || CurrentEpisodeId != PreviousEpisode
			|| NextStepIndex != (bNewestOpen ? PreviousIndex + 1 : 0))
		{
			OutError = TEXT("the open-episode state does not match the newest step");
			return false;
		}
	}
	else if (bEpisodeOpen)
	{
		OutError = TEXT("an empty store cannot have a running episode");
		return false;
	}

	// Final observations: exactly one per step that ended an episode, none without successor tracking.
	{
		const FRLExpChunkView& View = Chunks[RLExpChunkFinals];
		FRLExpByteReader Chunk(View.Data, View.Length);
		int32 EntryCount = 0;
		if (!Chunk.ReadInt32(EntryCount) || EntryCount < 0)
		{
			OutError = TEXT("the final-observation chunk is malformed");
			return false;
		}
		const int64 EntryBytes = sizeof(int32) + static_cast<int64>(ObsSize) * ObsBytesPerValue;
		int64 ExpectedBytes = 0;
		if (!RLExperienceMath::CheckedMultiply(EntryCount, EntryBytes, ExpectedBytes) || ExpectedBytes != Chunk.Remaining())
		{
			OutError = TEXT("the final-observation chunk has the wrong length");
			return false;
		}
		int32 EndedSteps = 0;
		for (int32 Slot = 0; Slot < Count; ++Slot)
		{
			EndedSteps += (*StepFlags.GetStep(Slot) & RLExperienceFlags::EpisodeEnd) != 0 ? 1 : 0;
		}
		if (EntryCount != (LoadedLayout.bTracksNextObservation ? EndedSteps : 0))
		{
			OutError = TEXT("the final observations do not match the steps that ended an episode");
			return false;
		}
		for (int32 Entry = 0; Entry < EntryCount; ++Entry)
		{
			int32 Slot = 0;
			Chunk.ReadInt32(Slot);
			if (Slot < 0 || Slot >= Count || (*StepFlags.GetStep(Slot) & RLExperienceFlags::EpisodeEnd) == 0
				|| FinalObservations.Contains(Slot))
			{
				OutError = TEXT("a final observation names a step that did not end an episode");
				return false;
			}
			TArray<uint8>& FinalBytes = FinalObservations.Add(Slot);
			FinalBytes.SetNumUninitialized(static_cast<int32>(static_cast<int64>(ObsSize) * ObsBytesPerValue));
			Chunk.ReadRaw(FinalBytes.GetData(), FinalBytes.Num());
			if (LoadedLayout.ObservationStorage == ERLObservationStorage::Float32
				&& !RLExpAllFinite(reinterpret_cast<const float*>(FinalBytes.GetData()), ObsSize))
			{
				OutError = TEXT("a final observation is not finite");
				return false;
			}
		}
	}

	// Pending next observation of the running episode.
	if (bExpectPending)
	{
		PendingNextObservation.SetNumUninitialized(ObsSize);
		FMemory::Memcpy(PendingNextObservation.GetData(), Chunks[RLExpChunkPending].Data, static_cast<SIZE_T>(ObsSize) * 4);
		if (!RLExpAllFinite(PendingNextObservation.GetData(), ObsSize))
		{
			OutError = TEXT("the pending observation is not finite");
			return false;
		}
		if (LoadedLayout.ObservationStorage == ERLObservationStorage::UInt8Unit)
		{
			for (const float Value : PendingNextObservation)
			{
				if (Value < 0.0f || Value > 1.0f)
				{
					OutError = TEXT("the pending observation is outside [0, 1]");
					return false;
				}
			}
		}
	}

	// Priorities.
	if (HasPriorityByte != 0)
	{
		PriorityTree.SetNumZeroed(2 * LoadedLayout.Capacity);
		const uint8* Leaves = Chunks[RLExpChunkPriorities].Data;
		for (int32 Slot = 0; Slot < Count; ++Slot)
		{
			float Leaf = 0.0f;
			FMemory::Memcpy(&Leaf, Leaves + static_cast<int64>(Slot) * 4, 4);
			if (!FMath::IsFinite(Leaf) || Leaf < 0.0f)
			{
				OutError = TEXT("a priority is not a finite non-negative number");
				return false;
			}
			PriorityTree[LoadedLayout.Capacity + Slot] = Leaf;
		}
		RebuildPriorityTreeInternalNodes();
	}
	return true;
}

void FRLExperienceStore::ImportStepFrom(const FRLExperienceStore& Source, int32 SourceLogical)
{
	const int32 SourceSlot = Source.SlotOfLogicalUnchecked(SourceLogical);
	const int32 Slot = Count;
	++Count;
	ObservationsFloat.EnsureSlot(Slot);
	ObservationsByte.EnsureSlot(Slot);
	Actions.EnsureSlot(Slot);
	Rewards.EnsureSlot(Slot);
	StepFlags.EnsureSlot(Slot);
	EpisodeIds.EnsureSlot(Slot);
	StepIndices.EnsureSlot(Slot);
	Extras.EnsureSlot(Slot);
	const int32 ObsSize = Layout.ObservationSize;
	if (Layout.ObservationStorage == ERLObservationStorage::UInt8Unit)
	{
		FMemory::Memcpy(ObservationsByte.GetStep(Slot), Source.ObservationsByte.GetStep(SourceSlot), static_cast<SIZE_T>(ObsSize));
	}
	else
	{
		FMemory::Memcpy(ObservationsFloat.GetStep(Slot), Source.ObservationsFloat.GetStep(SourceSlot), static_cast<SIZE_T>(ObsSize) * sizeof(float));
	}
	FMemory::Memcpy(Actions.GetStep(Slot), Source.Actions.GetStep(SourceSlot), static_cast<SIZE_T>(Layout.ActionSize) * sizeof(float));
	*Rewards.GetStep(Slot) = *Source.Rewards.GetStep(SourceSlot);
	*StepFlags.GetStep(Slot) = *Source.StepFlags.GetStep(SourceSlot);
	*EpisodeIds.GetStep(Slot) = *Source.EpisodeIds.GetStep(SourceSlot);
	*StepIndices.GetStep(Slot) = *Source.StepIndices.GetStep(SourceSlot);
	const int32 ExtraTotal = Layout.GetExtraTotalSize();
	if (ExtraTotal > 0)
	{
		FMemory::Memcpy(Extras.GetStep(Slot), Source.Extras.GetStep(SourceSlot), static_cast<SIZE_T>(ExtraTotal) * sizeof(float));
	}
	if (const TArray<uint8>* Final = Source.FinalObservations.Find(SourceSlot))
	{
		FinalObservations.Add(Slot, *Final);
	}
	if (PriorityTree.Num() != 0)
	{
		SetLeafPriority(Slot, Source.PriorityTree[Source.Layout.Capacity + SourceSlot]);
	}
}

bool FRLExperienceStore::DeserializeFromBytes(const TArray<uint8>& Bytes, FString& OutError, const FRLExperienceLayout* ExpectedLayout, int32* OutStoredCapacity)
{
	// Everything happens on candidates; this store changes only in the last statement.
	FRLExperienceStore Candidate;
	if (!Candidate.LoadContainerInto(Bytes, OutError))
	{
		return false;
	}
	if (OutStoredCapacity)
	{
		*OutStoredCapacity = Candidate.Layout.Capacity;
	}
	if (ExpectedLayout)
	{
		FRLExperienceLayout Comparable = Candidate.Layout;
		Comparable.Capacity = ExpectedLayout->Capacity;
		FString LayoutError;
		if (!ExpectedLayout->Validate(LayoutError))
		{
			OutError = TEXT("the expected layout is invalid: ") + LayoutError;
			return false;
		}
		if (Comparable != *ExpectedLayout)
		{
			OutError = TEXT("the stored layout does not match the expected layout");
			return false;
		}
		if (ExpectedLayout->Capacity != Candidate.Layout.Capacity)
		{
			// Keep the most recent steps that fit, in write order.
			FRLExperienceStore Resized;
			if (!Resized.Initialize(*ExpectedLayout, OutError))
			{
				return false;
			}
			if (Candidate.PriorityTree.Num() != 0)
			{
				Resized.EnsurePriorityTree();
			}
			const int32 Retained = FMath::Min(Candidate.Count, ExpectedLayout->Capacity);
			for (int32 Logical = Candidate.Count - Retained; Logical < Candidate.Count; ++Logical)
			{
				Resized.ImportStepFrom(Candidate, Logical);
			}
			Resized.TotalAppended = Candidate.TotalAppended;
			Resized.NextEpisodeId = Candidate.NextEpisodeId;
			Resized.CurrentEpisodeId = Candidate.CurrentEpisodeId;
			Resized.NextStepIndex = Candidate.NextStepIndex;
			Resized.bEpisodeOpen = Candidate.bEpisodeOpen;
			Resized.PendingNextObservation = Candidate.PendingNextObservation;
			Resized.PriorityAlpha = Candidate.PriorityAlpha;
			Resized.MaxRawPriority = Candidate.MaxRawPriority;
			Candidate = MoveTemp(Resized);
		}
	}
	Candidate.RandomStream = RandomStream;
	Candidate.Seed = Seed;
	Candidate.bSeeded = bSeeded;
	*this = MoveTemp(Candidate);
	return true;
}
