// Copyright (c) 2026 Génialmanos. See LICENSE.txt.

#include "Experience/RLExperienceStore.h"

#include "NativeDeepRL.h"

// Unity builds merge anonymous namespaces across translation units, so the helpers live in a
// uniquely named namespace with prefixed names.
namespace RLExperienceStorePrivate
{
	bool RLExpAllFinite(TConstArrayView<float> Values)
	{
		for (const float Value : Values)
		{
			if (!FMath::IsFinite(Value))
			{
				return false;
			}
		}
		return true;
	}

	/** Value comparison (not bitwise), as the agents compared states before: -0 equals 0. */
	bool RLExpSameValues(const float* A, const float* B, int32 Size)
	{
		for (int32 I = 0; I < Size; ++I)
		{
			if (A[I] != B[I])
			{
				return false;
			}
		}
		return true;
	}

	uint8 RLExpQuantizeUnit(float Value)
	{
		return static_cast<uint8>(FMath::Clamp(FMath::RoundToInt(Value * 255.0f), 0, 255));
	}

	float RLExpDequantizeUnit(uint8 Value)
	{
		return static_cast<float>(Value) / 255.0f;
	}

	/** Effective discount of a window of Steps steps. Steps == 1 keeps gamma exactly. */
	float RLExpEffectiveDiscount(float Gamma, int32 Steps)
	{
		return Steps == 1 ? Gamma : FMath::Pow(Gamma, static_cast<float>(Steps));
	}
}

// --- Layout --------------------------------------------------------------------------------------

int32 FRLExperienceLayout::GetExtraTotalSize() const
{
	int64 Total = 0;
	for (const int32 Size : ExtraChannelSizes)
	{
		if (Size <= 0 || Size > RLExperienceLimits::MaxExtraChannelSize)
		{
			return INDEX_NONE;
		}
		Total += Size;
	}
	return Total <= static_cast<int64>(RLExperienceLimits::MaxExtraChannels) * RLExperienceLimits::MaxExtraChannelSize
		? static_cast<int32>(Total) : INDEX_NONE;
}

int64 FRLExperienceLayout::EstimateColumnBytes(int64 Steps) const
{
	const int32 ExtraTotal = GetExtraTotalSize();
	if (Steps < 0 || ObservationSize <= 0 || ActionSize <= 0 || ExtraTotal == INDEX_NONE)
	{
		return INDEX_NONE;
	}
	const int64 BytesPerValue = ObservationStorage == ERLObservationStorage::UInt8Unit ? 1 : 4;
	const int64 BytesPerStep = static_cast<int64>(ObservationSize) * BytesPerValue
		+ static_cast<int64>(ActionSize) * 4
		+ 4 /* reward */ + 1 /* flags */ + 8 /* episode id */ + 4 /* step index */
		+ static_cast<int64>(ExtraTotal) * 4;
	int64 Bytes = 0;
	return RLExperienceMath::CheckedMultiply(Steps, BytesPerStep, Bytes) ? Bytes : INDEX_NONE;
}

bool FRLExperienceLayout::Validate(FString& OutError) const
{
	if (Capacity < 1 || Capacity > RLExperienceLimits::MaxCapacity)
	{
		OutError = FString::Printf(TEXT("capacity %d is outside [1, %d]"), Capacity, RLExperienceLimits::MaxCapacity);
		return false;
	}
	if (ObservationSize < 1 || ObservationSize > RLExperienceLimits::MaxObservationSize)
	{
		OutError = FString::Printf(TEXT("observation size %d is outside [1, %d]"), ObservationSize, RLExperienceLimits::MaxObservationSize);
		return false;
	}
	if (ObservationStorage != ERLObservationStorage::Float32 && ObservationStorage != ERLObservationStorage::UInt8Unit)
	{
		OutError = TEXT("unknown observation storage");
		return false;
	}
	if (ActionSize < 1 || ActionSize > RLExperienceLimits::MaxActionSize)
	{
		OutError = FString::Printf(TEXT("action size %d is outside [1, %d]"), ActionSize, RLExperienceLimits::MaxActionSize);
		return false;
	}
	if (bDiscreteAction)
	{
		if (ActionSize != 1)
		{
			OutError = TEXT("a discrete action is stored as one float index, so the action size must be 1");
			return false;
		}
		if (DiscreteActionCount < 1 || DiscreteActionCount > RLExperienceLimits::MaxActionSize * 16)
		{
			OutError = FString::Printf(TEXT("discrete action count %d is outside [1, %d]"), DiscreteActionCount, RLExperienceLimits::MaxActionSize * 16);
			return false;
		}
	}
	else if (DiscreteActionCount != 0)
	{
		OutError = TEXT("a continuous layout must not declare a discrete action count");
		return false;
	}
	if (ExtraChannelSizes.Num() > RLExperienceLimits::MaxExtraChannels)
	{
		OutError = FString::Printf(TEXT("%d extra channels exceed the maximum %d"), ExtraChannelSizes.Num(), RLExperienceLimits::MaxExtraChannels);
		return false;
	}
	for (const int32 Size : ExtraChannelSizes)
	{
		if (Size < 1 || Size > RLExperienceLimits::MaxExtraChannelSize)
		{
			OutError = FString::Printf(TEXT("extra channel size %d is outside [1, %d]"), Size, RLExperienceLimits::MaxExtraChannelSize);
			return false;
		}
	}
	if (GetExtraTotalSize() == INDEX_NONE)
	{
		OutError = TEXT("the extra channels are too large");
		return false;
	}
	if (EstimateColumnBytes(Capacity) == INDEX_NONE)
	{
		OutError = TEXT("the column storage size overflows");
		return false;
	}
	return true;
}

bool FRLExperienceLayout::operator==(const FRLExperienceLayout& Other) const
{
	return Capacity == Other.Capacity
		&& ObservationSize == Other.ObservationSize
		&& ObservationStorage == Other.ObservationStorage
		&& ActionSize == Other.ActionSize
		&& bDiscreteAction == Other.bDiscreteAction
		&& DiscreteActionCount == Other.DiscreteActionCount
		&& ExtraChannelSizes == Other.ExtraChannelSizes
		&& bTracksNextObservation == Other.bTracksNextObservation;
}

// --- Setup ---------------------------------------------------------------------------------------

bool FRLExperienceStore::Initialize(const FRLExperienceLayout& InLayout, FString& OutError)
{
	if (!InLayout.Validate(OutError))
	{
		return false;
	}
	Layout = InLayout;
	bInitialized = true;
	AllocateColumns();
	Count = 0;
	Head = 0;
	TotalAppended = 0;
	FinalObservations.Reset();
	bEpisodeOpen = false;
	CurrentEpisodeId = 0;
	NextEpisodeId = 0;
	NextStepIndex = 0;
	PendingNextObservation.Reset();
	PriorityTree.Reset();
	MaxRawPriority = 1.0f;
	return true;
}

void FRLExperienceStore::AllocateColumns()
{
	const bool bBytes = Layout.ObservationStorage == ERLObservationStorage::UInt8Unit;
	ObservationsFloat.Configure(bBytes ? 0 : Layout.ObservationSize);
	ObservationsByte.Configure(bBytes ? Layout.ObservationSize : 0);
	Actions.Configure(Layout.ActionSize);
	Rewards.Configure(1);
	StepFlags.Configure(1);
	EpisodeIds.Configure(1);
	StepIndices.Configure(1);
	Extras.Configure(FMath::Max(0, Layout.GetExtraTotalSize()));
}

void FRLExperienceStore::Reset()
{
	*this = FRLExperienceStore();
}

void FRLExperienceStore::SetSeed(int32 InSeed)
{
	Seed = InSeed;
	bSeeded = true;
	RandomStream.Initialize(InSeed);
}

int32 FRLExperienceStore::RandIntRange(int32 Min, int32 Max)
{
	return bSeeded ? RandomStream.RandRange(Min, Max) : FMath::RandRange(Min, Max);
}

float FRLExperienceStore::RandFloatRange(float Min, float Max)
{
	return bSeeded ? RandomStream.FRandRange(Min, Max) : FMath::FRandRange(Min, Max);
}

void FRLExperienceBatch::Reset()
{
	BatchSize = 0;
	RowIds.Reset();
	Observations.Reset();
	Actions.Reset();
	Rewards.Reset();
	NextObservations.Reset();
	Discounts.Reset();
	StepsUsed.Reset();
	Terminated.Reset();
	Flags.Reset();
	Weights.Reset();
	Extras.Reset();
}

void FRLExperienceSequenceBatch::Reset()
{
	NumSequences = 0;
	SequenceSteps = 0;
	BurnIn = 0;
	Length = 0;
	RowIds.Reset();
	Observations.Reset();
	NextObservations.Reset();
	Actions.Reset();
	Rewards.Reset();
	Mask.Reset();
	Flags.Reset();
	EpisodeIds.Reset();
	StepIndices.Reset();
}

// --- Slots and storage ---------------------------------------------------------------------------

int32 FRLExperienceStore::SlotOfLogicalUnchecked(int32 LogicalIndex) const
{
	return static_cast<int32>((static_cast<int64>(Head) + LogicalIndex) % Layout.Capacity);
}

int32 FRLExperienceStore::LogicalToSlot(int32 LogicalIndex) const
{
	return bInitialized && LogicalIndex >= 0 && LogicalIndex < Count ? SlotOfLogicalUnchecked(LogicalIndex) : INDEX_NONE;
}

int32 FRLExperienceStore::SlotToLogical(int32 Slot) const
{
	// Slots are filled in order, so only the slots below Count exist until the ring is full.
	if (!bInitialized || Slot < 0 || Slot >= Count)
	{
		return INDEX_NONE;
	}
	return static_cast<int32>((static_cast<int64>(Slot) - Head + Layout.Capacity) % Layout.Capacity);
}

void FRLExperienceStore::ReadObservation(int32 Slot, float* Out) const
{
	const int32 Size = Layout.ObservationSize;
	if (Layout.ObservationStorage == ERLObservationStorage::UInt8Unit)
	{
		const uint8* Source = ObservationsByte.GetStep(Slot);
		for (int32 I = 0; I < Size; ++I)
		{
			Out[I] = RLExperienceStorePrivate::RLExpDequantizeUnit(Source[I]);
		}
	}
	else
	{
		FMemory::Memcpy(Out, ObservationsFloat.GetStep(Slot), static_cast<SIZE_T>(Size) * sizeof(float));
	}
}

void FRLExperienceStore::WriteObservation(int32 Slot, const float* Values)
{
	const int32 Size = Layout.ObservationSize;
	if (Layout.ObservationStorage == ERLObservationStorage::UInt8Unit)
	{
		uint8* Target = ObservationsByte.GetStep(Slot);
		for (int32 I = 0; I < Size; ++I)
		{
			Target[I] = RLExperienceStorePrivate::RLExpQuantizeUnit(Values[I]);
		}
	}
	else
	{
		FMemory::Memcpy(ObservationsFloat.GetStep(Slot), Values, static_cast<SIZE_T>(Size) * sizeof(float));
	}
}

void FRLExperienceStore::ReadSideObservation(int32 Slot, float* Out) const
{
	const TArray<uint8>* Bytes = FinalObservations.Find(Slot);
	const int32 Size = Layout.ObservationSize;
	if (!Bytes)
	{
		FMemory::Memzero(Out, static_cast<SIZE_T>(Size) * sizeof(float));
		return;
	}
	if (Layout.ObservationStorage == ERLObservationStorage::UInt8Unit)
	{
		for (int32 I = 0; I < Size; ++I)
		{
			Out[I] = RLExperienceStorePrivate::RLExpDequantizeUnit((*Bytes)[I]);
		}
	}
	else
	{
		FMemory::Memcpy(Out, Bytes->GetData(), static_cast<SIZE_T>(Size) * sizeof(float));
	}
}

void FRLExperienceStore::StoreSideObservation(int32 Slot, const float* Values)
{
	const int32 Size = Layout.ObservationSize;
	TArray<uint8>& Bytes = FinalObservations.FindOrAdd(Slot);
	if (Layout.ObservationStorage == ERLObservationStorage::UInt8Unit)
	{
		Bytes.SetNumUninitialized(Size);
		for (int32 I = 0; I < Size; ++I)
		{
			Bytes[I] = RLExperienceStorePrivate::RLExpQuantizeUnit(Values[I]);
		}
	}
	else
	{
		Bytes.SetNumUninitialized(Size * static_cast<int32>(sizeof(float)));
		FMemory::Memcpy(Bytes.GetData(), Values, static_cast<SIZE_T>(Size) * sizeof(float));
	}
}

int64 FRLExperienceStore::GetAllocatedBytes() const
{
	int64 Bytes = ObservationsFloat.GetAllocatedBytes() + ObservationsByte.GetAllocatedBytes() + Actions.GetAllocatedBytes()
		+ Rewards.GetAllocatedBytes() + StepFlags.GetAllocatedBytes() + EpisodeIds.GetAllocatedBytes()
		+ StepIndices.GetAllocatedBytes() + Extras.GetAllocatedBytes();
	for (const TPair<int32, TArray<uint8>>& Entry : FinalObservations)
	{
		Bytes += Entry.Value.Num();
	}
	Bytes += static_cast<int64>(PendingNextObservation.Num()) * sizeof(float);
	Bytes += static_cast<int64>(PriorityTree.Num()) * sizeof(float);
	return Bytes;
}

// --- Writing -------------------------------------------------------------------------------------

bool FRLExperienceStore::AppendStep(const FRLExperienceStepInput& Step, FString& OutError)
{
	using namespace RLExperienceStorePrivate;
	if (!bInitialized)
	{
		OutError = TEXT("the store is not initialized");
		return false;
	}
	if (Step.Observation.Num() != Layout.ObservationSize)
	{
		OutError = FString::Printf(TEXT("observation has %d values, expected %d"), Step.Observation.Num(), Layout.ObservationSize);
		return false;
	}
	if (Step.Action.Num() != Layout.ActionSize)
	{
		OutError = FString::Printf(TEXT("action has %d values, expected %d"), Step.Action.Num(), Layout.ActionSize);
		return false;
	}
	const int32 ExtraTotal = Layout.GetExtraTotalSize();
	if (Step.Extras.Num() != ExtraTotal)
	{
		OutError = FString::Printf(TEXT("extras have %d values, expected %d"), Step.Extras.Num(), ExtraTotal);
		return false;
	}
	if (Layout.bTracksNextObservation)
	{
		if (Step.NextObservation.Num() != Layout.ObservationSize)
		{
			OutError = FString::Printf(TEXT("next observation has %d values, expected %d"), Step.NextObservation.Num(), Layout.ObservationSize);
			return false;
		}
	}
	else if (Step.NextObservation.Num() != 0)
	{
		OutError = TEXT("this layout does not track the next observation; pass an empty view");
		return false;
	}
	if (!FMath::IsFinite(Step.Reward) || !RLExpAllFinite(Step.Observation) || !RLExpAllFinite(Step.Action)
		|| !RLExpAllFinite(Step.NextObservation) || !RLExpAllFinite(Step.Extras))
	{
		OutError = TEXT("a reward, observation, action or extra value is not finite");
		return false;
	}
	if (Layout.bDiscreteAction)
	{
		const float ActionValue = Step.Action[0];
		if (ActionValue < 0.0f || ActionValue >= static_cast<float>(Layout.DiscreteActionCount)
			|| ActionValue != FMath::FloorToFloat(ActionValue))
		{
			OutError = FString::Printf(TEXT("discrete action %g is outside [0, %d)"), ActionValue, Layout.DiscreteActionCount);
			return false;
		}
	}
	if (Layout.ObservationStorage == ERLObservationStorage::UInt8Unit)
	{
		for (const float Value : Step.Observation)
		{
			if (Value < 0.0f || Value > 1.0f)
			{
				OutError = TEXT("an observation value is outside [0, 1], which UInt8Unit storage requires");
				return false;
			}
		}
		for (const float Value : Step.NextObservation)
		{
			if (Value < 0.0f || Value > 1.0f)
			{
				OutError = TEXT("a next observation value is outside [0, 1], which UInt8Unit storage requires");
				return false;
			}
		}
	}

	// Continuity with the previous step. The previous step is the newest stored one.
	bool bContinues = false;
	if (bEpisodeOpen)
	{
		bContinues = !Layout.bTracksNextObservation
			|| RLExpSameValues(PendingNextObservation.GetData(), Step.Observation.GetData(), Layout.ObservationSize);
		if (!bContinues)
		{
			// Implicit boundary: the previous step is cut and its next observation becomes final.
			MarkBoundary();
		}
	}

	// Choose the slot. Growth is on demand until the ring is full.
	int32 Slot;
	if (Count < Layout.Capacity)
	{
		Slot = SlotOfLogicalUnchecked(Count);
		++Count;
	}
	else
	{
		Slot = Head;
		Head = (Head + 1) % Layout.Capacity;
		FinalObservations.Remove(Slot);
	}
	ObservationsFloat.EnsureSlot(Slot);
	ObservationsByte.EnsureSlot(Slot);
	Actions.EnsureSlot(Slot);
	Rewards.EnsureSlot(Slot);
	StepFlags.EnsureSlot(Slot);
	EpisodeIds.EnsureSlot(Slot);
	StepIndices.EnsureSlot(Slot);
	Extras.EnsureSlot(Slot);

	const int64 EpisodeId = bContinues ? CurrentEpisodeId : NextEpisodeId++;
	const int32 StepIndex = bContinues ? NextStepIndex : 0;
	CurrentEpisodeId = EpisodeId;

	WriteObservation(Slot, Step.Observation.GetData());
	FMemory::Memcpy(Actions.GetStep(Slot), Step.Action.GetData(), static_cast<SIZE_T>(Layout.ActionSize) * sizeof(float));
	*Rewards.GetStep(Slot) = Step.Reward;
	uint8 Flags = 0;
	if (Step.bTerminated)
	{
		Flags |= RLExperienceFlags::Terminated;
	}
	if (Step.bTruncated)
	{
		Flags |= RLExperienceFlags::Truncated;
	}
	*StepFlags.GetStep(Slot) = Flags;
	*EpisodeIds.GetStep(Slot) = EpisodeId;
	*StepIndices.GetStep(Slot) = StepIndex;
	if (ExtraTotal > 0)
	{
		FMemory::Memcpy(Extras.GetStep(Slot), Step.Extras.GetData(), static_cast<SIZE_T>(ExtraTotal) * sizeof(float));
	}

	if ((Flags & RLExperienceFlags::EpisodeEnd) != 0)
	{
		// The episode ends here: keep the final observation in the side table.
		if (Layout.bTracksNextObservation)
		{
			StoreSideObservation(Slot, Step.NextObservation.GetData());
		}
		bEpisodeOpen = false;
		NextStepIndex = 0;
		PendingNextObservation.Reset();
	}
	else
	{
		bEpisodeOpen = true;
		NextStepIndex = StepIndex + 1;
		if (Layout.bTracksNextObservation)
		{
			PendingNextObservation.SetNumUninitialized(Layout.ObservationSize);
			FMemory::Memcpy(PendingNextObservation.GetData(), Step.NextObservation.GetData(),
				static_cast<SIZE_T>(Layout.ObservationSize) * sizeof(float));
		}
	}
	++TotalAppended;

	// New steps receive the maximum raw priority.
	if (PriorityTree.Num() != 0)
	{
		SetLeafPriority(Slot, FMath::Pow(MaxRawPriority, PriorityAlpha));
	}
	return true;
}

bool FRLExperienceStore::MarkBoundary()
{
	if (!bInitialized || Count == 0 || !bEpisodeOpen)
	{
		return false;
	}
	const int32 Slot = SlotOfLogicalUnchecked(Count - 1);
	*StepFlags.GetStep(Slot) |= RLExperienceFlags::Boundary;
	if (Layout.bTracksNextObservation && PendingNextObservation.Num() == Layout.ObservationSize)
	{
		StoreSideObservation(Slot, PendingNextObservation.GetData());
	}
	bEpisodeOpen = false;
	NextStepIndex = 0;
	PendingNextObservation.Reset();
	return true;
}

void FRLExperienceStore::Clear()
{
	if (!bInitialized)
	{
		return;
	}
	Count = 0;
	Head = 0;
	TotalAppended = 0;
	FinalObservations.Reset();
	bEpisodeOpen = false;
	CurrentEpisodeId = 0;
	NextEpisodeId = 0;
	NextStepIndex = 0;
	PendingNextObservation.Reset();
	if (PriorityTree.Num() != 0)
	{
		FMemory::Memzero(PriorityTree.GetData(), static_cast<SIZE_T>(PriorityTree.Num()) * sizeof(float));
	}
	MaxRawPriority = 1.0f;
}

// --- Inspection ----------------------------------------------------------------------------------

bool FRLExperienceStore::GetStepInfo(int32 LogicalIndex, FRLExperienceStepInfo& OutInfo) const
{
	const int32 Slot = LogicalToSlot(LogicalIndex);
	if (Slot == INDEX_NONE)
	{
		return false;
	}
	OutInfo.Reward = *Rewards.GetStep(Slot);
	OutInfo.Flags = *StepFlags.GetStep(Slot);
	OutInfo.EpisodeId = *EpisodeIds.GetStep(Slot);
	OutInfo.StepIndex = *StepIndices.GetStep(Slot);
	OutInfo.Slot = Slot;
	return true;
}

bool FRLExperienceStore::CopyObservation(int32 LogicalIndex, TArray<float>& OutObservation) const
{
	const int32 Slot = LogicalToSlot(LogicalIndex);
	if (Slot == INDEX_NONE)
	{
		return false;
	}
	OutObservation.SetNumUninitialized(Layout.ObservationSize);
	ReadObservation(Slot, OutObservation.GetData());
	return true;
}

bool FRLExperienceStore::CopyAction(int32 LogicalIndex, TArray<float>& OutAction) const
{
	const int32 Slot = LogicalToSlot(LogicalIndex);
	if (Slot == INDEX_NONE)
	{
		return false;
	}
	OutAction.SetNumUninitialized(Layout.ActionSize);
	FMemory::Memcpy(OutAction.GetData(), Actions.GetStep(Slot), static_cast<SIZE_T>(Layout.ActionSize) * sizeof(float));
	return true;
}

bool FRLExperienceStore::CopyNextObservation(int32 LogicalIndex, TArray<float>& OutObservation) const
{
	const int32 Slot = LogicalToSlot(LogicalIndex);
	if (Slot == INDEX_NONE || !Layout.bTracksNextObservation)
	{
		return false;
	}
	OutObservation.SetNumUninitialized(Layout.ObservationSize);
	if ((*StepFlags.GetStep(Slot) & RLExperienceFlags::EpisodeEnd) != 0)
	{
		ReadSideObservation(Slot, OutObservation.GetData());
		return true;
	}
	if (LogicalIndex + 1 < Count)
	{
		ReadObservation(SlotOfLogicalUnchecked(LogicalIndex + 1), OutObservation.GetData());
		return true;
	}
	OutObservation.Reset();
	return false;
}

bool FRLExperienceStore::CopyExtraChannel(int32 LogicalIndex, int32 Channel, TArray<float>& OutValues) const
{
	const int32 Slot = LogicalToSlot(LogicalIndex);
	if (Slot == INDEX_NONE || !Layout.ExtraChannelSizes.IsValidIndex(Channel))
	{
		return false;
	}
	int32 Offset = 0;
	for (int32 I = 0; I < Channel; ++I)
	{
		Offset += Layout.ExtraChannelSizes[I];
	}
	OutValues.SetNumUninitialized(Layout.ExtraChannelSizes[Channel]);
	FMemory::Memcpy(OutValues.GetData(), Extras.GetStep(Slot) + Offset, static_cast<SIZE_T>(OutValues.Num()) * sizeof(float));
	return true;
}

bool FRLExperienceStore::SetExtraChannel(int32 LogicalIndex, int32 Channel, TConstArrayView<float> Values)
{
	const int32 Slot = LogicalToSlot(LogicalIndex);
	if (Slot == INDEX_NONE || !Layout.ExtraChannelSizes.IsValidIndex(Channel)
		|| Values.Num() != Layout.ExtraChannelSizes[Channel] || !RLExperienceStorePrivate::RLExpAllFinite(Values))
	{
		return false;
	}
	int32 Offset = 0;
	for (int32 I = 0; I < Channel; ++I)
	{
		Offset += Layout.ExtraChannelSizes[I];
	}
	FMemory::Memcpy(Extras.GetStep(Slot) + Offset, Values.GetData(), static_cast<SIZE_T>(Values.Num()) * sizeof(float));
	return true;
}

// --- Windows and sampling ------------------------------------------------------------------------

int32 FRLExperienceStore::EffectiveNStep(int32 NStep) const
{
	return FMath::Clamp(NStep, 1, FMath::Max(1, Layout.Capacity - 1));
}

int32 FRLExperienceStore::CountIneligibleTail(int32 EffectiveN) const
{
	if (Count == 0)
	{
		return 0;
	}
	// Only the trailing running episode can hold steps whose window is not known yet. Its steps
	// carry no end flag, so scan back until a flagged step, at most EffectiveN steps.
	int32 OpenLength = 0;
	for (int32 Logical = Count - 1; Logical >= 0 && OpenLength < EffectiveN; --Logical)
	{
		if ((*StepFlags.GetStep(SlotOfLogicalUnchecked(Logical)) & RLExperienceFlags::EpisodeEnd) != 0)
		{
			break;
		}
		++OpenLength;
	}
	return OpenLength;
}

int32 FRLExperienceStore::CountSampleableSteps(int32 NStep) const
{
	if (!bInitialized || !Layout.bTracksNextObservation || NStep < 1)
	{
		return 0;
	}
	return Count - CountIneligibleTail(EffectiveNStep(NStep));
}

bool FRLExperienceStore::ValidateSampling(int32 BatchSize, int32 NStep, float Gamma, FString& OutError) const
{
	if (!bInitialized)
	{
		OutError = TEXT("the store is not initialized");
		return false;
	}
	if (!Layout.bTracksNextObservation)
	{
		OutError = TEXT("this layout does not track the next observation, so it cannot be sampled for training rows");
		return false;
	}
	if (BatchSize < 1 || BatchSize > RLExperienceLimits::MaxBatchRows)
	{
		OutError = FString::Printf(TEXT("batch size %d is outside [1, %d]"), BatchSize, RLExperienceLimits::MaxBatchRows);
		return false;
	}
	if (NStep < 1 || NStep > RLExperienceLimits::MaxNStep)
	{
		OutError = FString::Printf(TEXT("n-step %d is outside [1, %d]"), NStep, RLExperienceLimits::MaxNStep);
		return false;
	}
	if (!FMath::IsFinite(Gamma) || Gamma < 0.0f || Gamma > 1.0f)
	{
		OutError = TEXT("gamma must be finite and inside [0, 1]");
		return false;
	}
	return true;
}

void FRLExperienceStore::ComputeWindow(int32 Logical, int32 EffectiveN, float Gamma, FWindow& OutWindow) const
{
	OutWindow = FWindow();
	float Aggregated = 0.0f;
	float Discount = 1.0f;
	for (int32 K = 0; K < EffectiveN; ++K)
	{
		const int32 Position = Logical + K;
		const int32 Slot = SlotOfLogicalUnchecked(Position);
		const uint8 Flags = *StepFlags.GetStep(Slot);
		Aggregated += Discount * *Rewards.GetStep(Slot);
		Discount *= Gamma;
		OutWindow.Steps = K + 1;
		if ((Flags & RLExperienceFlags::Terminated) != 0)
		{
			OutWindow.bTerminated = true;
			OutWindow.BootstrapSideSlot = Slot;
			break;
		}
		if ((Flags & (RLExperienceFlags::Truncated | RLExperienceFlags::Boundary)) != 0)
		{
			OutWindow.BootstrapSideSlot = Slot;
			break;
		}
		if (K == EffectiveN - 1)
		{
			// Full window: the bootstrap observation is the observation of the step that follows.
			OutWindow.BootstrapLogical = Position + 1;
		}
	}
	OutWindow.Return = Aggregated;
	OutWindow.Discount = OutWindow.bTerminated ? 0.0f : RLExperienceStorePrivate::RLExpEffectiveDiscount(Gamma, OutWindow.Steps);
}

void FRLExperienceStore::PrepareBatch(int32 BatchSize, FRLExperienceBatch& OutBatch) const
{
	OutBatch.Reset();
	OutBatch.BatchSize = BatchSize;
	OutBatch.RowIds.SetNumUninitialized(BatchSize);
	OutBatch.Observations.SetNumUninitialized(static_cast<int64>(BatchSize) * Layout.ObservationSize);
	OutBatch.Actions.SetNumUninitialized(static_cast<int64>(BatchSize) * Layout.ActionSize);
	OutBatch.Rewards.SetNumUninitialized(BatchSize);
	OutBatch.NextObservations.SetNumUninitialized(static_cast<int64>(BatchSize) * Layout.ObservationSize);
	OutBatch.Discounts.SetNumUninitialized(BatchSize);
	OutBatch.StepsUsed.SetNumUninitialized(BatchSize);
	OutBatch.Terminated.SetNumUninitialized(BatchSize);
	OutBatch.Flags.SetNumUninitialized(BatchSize);
	const int32 ExtraTotal = Layout.GetExtraTotalSize();
	if (ExtraTotal > 0)
	{
		OutBatch.Extras.SetNumUninitialized(static_cast<int64>(BatchSize) * ExtraTotal);
	}
}

void FRLExperienceStore::FillRow(int32 Logical, int32 EffectiveN, float Gamma, int32 Row, FRLExperienceBatch& OutBatch) const
{
	const int32 Slot = SlotOfLogicalUnchecked(Logical);
	const int32 ObsSize = Layout.ObservationSize;
	FWindow Window;
	ComputeWindow(Logical, EffectiveN, Gamma, Window);

	OutBatch.RowIds[Row] = Slot;
	ReadObservation(Slot, OutBatch.Observations.GetData() + static_cast<int64>(Row) * ObsSize);
	FMemory::Memcpy(OutBatch.Actions.GetData() + static_cast<int64>(Row) * Layout.ActionSize, Actions.GetStep(Slot),
		static_cast<SIZE_T>(Layout.ActionSize) * sizeof(float));
	OutBatch.Rewards[Row] = Window.Return;
	float* NextTarget = OutBatch.NextObservations.GetData() + static_cast<int64>(Row) * ObsSize;
	if (Window.BootstrapLogical != INDEX_NONE)
	{
		ReadObservation(SlotOfLogicalUnchecked(Window.BootstrapLogical), NextTarget);
	}
	else
	{
		ReadSideObservation(Window.BootstrapSideSlot, NextTarget);
	}
	OutBatch.Discounts[Row] = Window.Discount;
	OutBatch.StepsUsed[Row] = Window.Steps;
	OutBatch.Terminated[Row] = Window.bTerminated ? 1 : 0;
	OutBatch.Flags[Row] = *StepFlags.GetStep(Slot);
	const int32 ExtraTotal = Layout.GetExtraTotalSize();
	if (ExtraTotal > 0)
	{
		FMemory::Memcpy(OutBatch.Extras.GetData() + static_cast<int64>(Row) * ExtraTotal, Extras.GetStep(Slot),
			static_cast<SIZE_T>(ExtraTotal) * sizeof(float));
	}
}

bool FRLExperienceStore::SampleUniform(int32 BatchSize, int32 NStep, float Gamma, FRLExperienceBatch& OutBatch, FString& OutError)
{
	OutBatch.Reset();
	if (!ValidateSampling(BatchSize, NStep, Gamma, OutError))
	{
		return false;
	}
	const int32 EffectiveN = EffectiveNStep(NStep);
	const int32 Eligible = Count - CountIneligibleTail(EffectiveN);
	if (Eligible <= 0)
	{
		OutError = TEXT("no step can be sampled yet");
		return false;
	}
	PrepareBatch(BatchSize, OutBatch);
	for (int32 Row = 0; Row < BatchSize; ++Row)
	{
		FillRow(RandIntRange(0, Eligible - 1), EffectiveN, Gamma, Row, OutBatch);
	}
	return true;
}

// --- Prioritized replay --------------------------------------------------------------------------

void FRLExperienceStore::RebuildPriorityTreeInternalNodes()
{
	const int32 Capacity = Layout.Capacity;
	for (int32 Node = Capacity - 1; Node >= 1; --Node)
	{
		PriorityTree[Node] = PriorityTree[2 * Node] + PriorityTree[2 * Node + 1];
	}
}

void FRLExperienceStore::EnsurePriorityTree()
{
	if (!bInitialized || PriorityTree.Num() == 2 * Layout.Capacity)
	{
		return;
	}
	// Allocated lazily so the 2 * Capacity float cost is paid only when PER is used.
	PriorityTree.SetNumZeroed(2 * Layout.Capacity);
	MaxRawPriority = FMath::Max(MaxRawPriority, 1.0f);
	const float InitialLeaf = FMath::Pow(MaxRawPriority, PriorityAlpha);
	for (int32 Slot = 0; Slot < Count; ++Slot)
	{
		PriorityTree[Layout.Capacity + Slot] = InitialLeaf;
	}
	RebuildPriorityTreeInternalNodes();
}

void FRLExperienceStore::SetLeafPriority(int32 Slot, float AlphaAppliedPriority)
{
	if (PriorityTree.Num() != 2 * Layout.Capacity || Slot < 0 || Slot >= Layout.Capacity)
	{
		return;
	}
	int32 Node = Layout.Capacity + Slot;
	PriorityTree[Node] = AlphaAppliedPriority;
	Node /= 2;
	while (Node >= 1)
	{
		PriorityTree[Node] = PriorityTree[2 * Node] + PriorityTree[2 * Node + 1];
		Node /= 2;
	}
}

int32 FRLExperienceStore::SampleLeafIndex(float Value) const
{
	// Prefix descent: choose the left subtree only when it is occupied and contains the value. If the
	// right subtree is empty, the left subtree remains the only valid choice.
	int32 Node = 1;
	while (Node < Layout.Capacity)
	{
		const int32 Left = 2 * Node;
		if ((PriorityTree[Left] > 0.0f && Value <= PriorityTree[Left]) || PriorityTree[Left + 1] <= 0.0f)
		{
			Node = Left;
		}
		else
		{
			Value -= PriorityTree[Left];
			Node = Left + 1;
		}
	}
	return Node - Layout.Capacity;
}

void FRLExperienceStore::SetPriorityAlpha(float Alpha)
{
	const float NewAlpha = FMath::Clamp(Alpha, 0.0f, 1.0f);
	if (NewAlpha == PriorityAlpha)
	{
		return;
	}
	PriorityAlpha = NewAlpha;
	if (!bInitialized || PriorityTree.Num() != 2 * Layout.Capacity)
	{
		return;
	}
	const float RebuiltLeaf = FMath::Pow(MaxRawPriority, PriorityAlpha);
	for (int32 Slot = 0; Slot < Layout.Capacity; ++Slot)
	{
		PriorityTree[Layout.Capacity + Slot] = Slot < Count ? RebuiltLeaf : 0.0f;
	}
	RebuildPriorityTreeInternalNodes();
}

float FRLExperienceStore::GetTotalPriority() const
{
	return PriorityTree.Num() >= 2 ? PriorityTree[1] : 0.0f;
}

float FRLExperienceStore::GetSlotPriority(int32 Slot) const
{
	if (!bInitialized || PriorityTree.Num() != 2 * Layout.Capacity || Slot < 0 || Slot >= Layout.Capacity)
	{
		return 0.0f;
	}
	return PriorityTree[Layout.Capacity + Slot];
}

bool FRLExperienceStore::SamplePrioritized(int32 BatchSize, int32 NStep, float Gamma, float Beta, FRLExperienceBatch& OutBatch, FString& OutError)
{
	OutBatch.Reset();
	if (!ValidateSampling(BatchSize, NStep, Gamma, OutError))
	{
		return false;
	}
	const int32 EffectiveN = EffectiveNStep(NStep);
	const int32 IneligibleCount = CountIneligibleTail(EffectiveN);
	const int32 Eligible = Count - IneligibleCount;
	if (Eligible <= 0)
	{
		OutError = TEXT("no step can be sampled yet");
		return false;
	}
	EnsurePriorityTree();

	// Steps that cannot be sampled yet must not receive probability mass: zero their leaves for the
	// duration of the draw and restore them afterwards.
	TArray<TPair<int32, float>, TInlineAllocator<16>> Saved;
	for (int32 Offset = 0; Offset < IneligibleCount; ++Offset)
	{
		const int32 Slot = SlotOfLogicalUnchecked(Count - 1 - Offset);
		Saved.Emplace(Slot, PriorityTree[Layout.Capacity + Slot]);
		SetLeafPriority(Slot, 0.0f);
	}
	const auto RestoreLeaves = [this, &Saved]()
	{
		for (int32 Index = Saved.Num() - 1; Index >= 0; --Index)
		{
			SetLeafPriority(Saved[Index].Key, Saved[Index].Value);
		}
	};

	PrepareBatch(BatchSize, OutBatch);
	OutBatch.Weights.SetNumUninitialized(BatchSize);
	const float TotalPriority = GetTotalPriority();
	if (TotalPriority <= UE_SMALL_NUMBER || !FMath::IsFinite(TotalPriority))
	{
		// Degenerate distribution: uniform sampling with neutral weights.
		for (int32 Row = 0; Row < BatchSize; ++Row)
		{
			FillRow(RandIntRange(0, Eligible - 1), EffectiveN, Gamma, Row, OutBatch);
			OutBatch.Weights[Row] = 1.0f;
		}
		RestoreLeaves();
		return true;
	}

	const float ClampedBeta = FMath::Clamp(Beta, 0.0f, 1.0f);
	float MaxWeight = 0.0f;
	for (int32 Row = 0; Row < BatchSize; ++Row)
	{
		// Stratified sampling draws once from each segment of [0, TotalPriority).
		const float SegmentStart = TotalPriority * static_cast<float>(Row) / static_cast<float>(BatchSize);
		const float SegmentEnd = TotalPriority * static_cast<float>(Row + 1) / static_cast<float>(BatchSize);
		const float Value = RandFloatRange(SegmentStart, SegmentEnd);
		int32 Slot = FMath::Clamp(SampleLeafIndex(Value), 0, Count - 1);
		int32 Logical = SlotToLogical(Slot);
		if (Logical == INDEX_NONE || Logical >= Eligible)
		{
			// Float rounding landed on a zeroed leaf; fall back to a uniform eligible step.
			Logical = RandIntRange(0, Eligible - 1);
			Slot = SlotOfLogicalUnchecked(Logical);
		}
		FillRow(Logical, EffectiveN, Gamma, Row, OutBatch);

		// Importance-sampling weight: w = (N * P(i))^-beta.
		const float LeafPriority = FMath::Max(PriorityTree[Layout.Capacity + Slot], UE_SMALL_NUMBER);
		const float SampleProbability = LeafPriority / TotalPriority;
		const float Weight = FMath::Pow(static_cast<float>(Eligible) * SampleProbability, -ClampedBeta);
		OutBatch.Weights[Row] = Weight;
		MaxWeight = FMath::Max(MaxWeight, Weight);
	}
	RestoreLeaves();

	// Normalize by the batch maximum so weights remain in (0, 1].
	if (MaxWeight > 0.0f)
	{
		for (float& Weight : OutBatch.Weights)
		{
			Weight /= MaxWeight;
		}
	}
	return true;
}

void FRLExperienceStore::UpdatePriorities(TConstArrayView<int32> RowIds, TConstArrayView<float> TDErrors)
{
	if (!bInitialized || PriorityTree.Num() != 2 * Layout.Capacity)
	{
		return;
	}
	if (RowIds.Num() != TDErrors.Num())
	{
		UE_LOG(LogDeepRL, Warning, TEXT("UpdatePriorities: Indices/TDErrors size mismatch (%d vs %d)."), RowIds.Num(), TDErrors.Num());
		return;
	}
	for (int32 I = 0; I < RowIds.Num(); ++I)
	{
		const int32 Slot = RowIds[I];
		if (Slot < 0 || Slot >= Count)
		{
			continue;
		}
		const float RawPriority = FMath::IsFinite(TDErrors[I]) ? FMath::Abs(TDErrors[I]) + PriorityEpsilonValue : PriorityEpsilonValue;
		MaxRawPriority = FMath::Max(MaxRawPriority, RawPriority);
		SetLeafPriority(Slot, FMath::Pow(RawPriority, PriorityAlpha));
	}
}

// --- Sequences and ordered reads -----------------------------------------------------------------

bool FRLExperienceStore::IsRealSequenceStep(int32 Logical, int32 EffectiveN) const
{
	return Logical >= 0 && Logical < Count - CountIneligibleTail(EffectiveN);
}

bool FRLExperienceStore::SampleSequences(int32 NumSequences, int32 Length, int32 BurnIn, int32 Stride, FRLExperienceSequenceBatch& OutBatch, FString& OutError)
{
	OutBatch.Reset();
	if (!bInitialized)
	{
		OutError = TEXT("the store is not initialized");
		return false;
	}
	if (!Layout.bTracksNextObservation)
	{
		OutError = TEXT("this layout does not track the next observation, so it cannot be sampled for sequences");
		return false;
	}
	if (NumSequences < 1 || NumSequences > RLExperienceLimits::MaxBatchRows || Length < 1 || BurnIn < 0 || Stride < 1
		|| static_cast<int64>(Length) + BurnIn > RLExperienceLimits::MaxSequenceSteps)
	{
		OutError = TEXT("sequence count, length, burn-in or stride is outside its documented range");
		return false;
	}
	const int32 SequenceSteps = Length + BurnIn;
	const int32 Eligible = Count - CountIneligibleTail(1);
	if (Eligible <= 0)
	{
		OutError = TEXT("no step can be sampled yet");
		return false;
	}

	// A start is valid when its step index is a multiple of Stride and BurnIn + 1 real steps follow
	// (itself included) inside its episode.
	const auto RealLengthFrom = [this, Eligible, SequenceSteps](int32 StartLogical)
	{
		// Every episode end carries a flag, so stopping at the first flagged step keeps a sequence inside its episode.
		int32 Real = 0;
		for (int32 Offset = 0; Offset < SequenceSteps; ++Offset)
		{
			const int32 Logical = StartLogical + Offset;
			if (Logical >= Eligible)
			{
				break;
			}
			++Real;
			if ((*StepFlags.GetStep(SlotOfLogicalUnchecked(Logical)) & RLExperienceFlags::EpisodeEnd) != 0)
			{
				break;
			}
		}
		return Real;
	};
	const auto IsValidStart = [this, Stride, BurnIn, &RealLengthFrom](int32 StartLogical)
	{
		return (*StepIndices.GetStep(SlotOfLogicalUnchecked(StartLogical)) % Stride) == 0 && RealLengthFrom(StartLogical) >= BurnIn + 1;
	};

	TArray<int32> StartLogicals;
	StartLogicals.Reserve(NumSequences);
	TArray<int32> Candidates;
	bool bCandidatesBuilt = false;
	for (int32 Sequence = 0; Sequence < NumSequences; ++Sequence)
	{
		int32 Start = INDEX_NONE;
		for (int32 Attempt = 0; Attempt < 64 && Start == INDEX_NONE; ++Attempt)
		{
			const int32 Draw = RandIntRange(0, Eligible - 1);
			if (IsValidStart(Draw))
			{
				Start = Draw;
			}
		}
		if (Start == INDEX_NONE)
		{
			// Rare valid starts: enumerate them once so a valid start is never missed.
			if (!bCandidatesBuilt)
			{
				for (int32 Logical = 0; Logical < Eligible; ++Logical)
				{
					if (IsValidStart(Logical))
					{
						Candidates.Add(Logical);
					}
				}
				bCandidatesBuilt = true;
			}
			if (Candidates.IsEmpty())
			{
				OutBatch.Reset();
				OutError = TEXT("no sequence start satisfies the stride and burn-in constraints");
				return false;
			}
			Start = Candidates[RandIntRange(0, Candidates.Num() - 1)];
		}
		StartLogicals.Add(Start);
	}

	const int32 ObsSize = Layout.ObservationSize;
	const int64 TotalSteps = static_cast<int64>(NumSequences) * SequenceSteps;
	OutBatch.NumSequences = NumSequences;
	OutBatch.SequenceSteps = SequenceSteps;
	OutBatch.BurnIn = BurnIn;
	OutBatch.Length = Length;
	OutBatch.RowIds.SetNumUninitialized(NumSequences);
	OutBatch.Observations.SetNumZeroed(TotalSteps * ObsSize);
	OutBatch.NextObservations.SetNumZeroed(TotalSteps * ObsSize);
	OutBatch.Actions.SetNumZeroed(TotalSteps * Layout.ActionSize);
	OutBatch.Rewards.SetNumZeroed(TotalSteps);
	OutBatch.Mask.SetNumZeroed(TotalSteps);
	OutBatch.Flags.SetNumZeroed(TotalSteps);
	OutBatch.EpisodeIds.SetNumZeroed(TotalSteps);
	OutBatch.StepIndices.SetNumZeroed(TotalSteps);
	for (int32 Sequence = 0; Sequence < NumSequences; ++Sequence)
	{
		const int32 Start = StartLogicals[Sequence];
		OutBatch.RowIds[Sequence] = SlotOfLogicalUnchecked(Start);
		const int32 Real = RealLengthFrom(Start);
		for (int32 Offset = 0; Offset < Real; ++Offset)
		{
			const int64 Cell = static_cast<int64>(Sequence) * SequenceSteps + Offset;
			const int32 Logical = Start + Offset;
			const int32 Slot = SlotOfLogicalUnchecked(Logical);
			OutBatch.Mask[Cell] = 1;
			ReadObservation(Slot, OutBatch.Observations.GetData() + Cell * ObsSize);
			TArray<float>& Next = ScratchObservation;
			if (CopyNextObservation(Logical, Next))
			{
				FMemory::Memcpy(OutBatch.NextObservations.GetData() + Cell * ObsSize, Next.GetData(), static_cast<SIZE_T>(ObsSize) * sizeof(float));
			}
			FMemory::Memcpy(OutBatch.Actions.GetData() + Cell * Layout.ActionSize, Actions.GetStep(Slot), static_cast<SIZE_T>(Layout.ActionSize) * sizeof(float));
			OutBatch.Rewards[Cell] = *Rewards.GetStep(Slot);
			OutBatch.Flags[Cell] = *StepFlags.GetStep(Slot);
			OutBatch.EpisodeIds[Cell] = *EpisodeIds.GetStep(Slot);
			OutBatch.StepIndices[Cell] = *StepIndices.GetStep(Slot);
		}
	}
	return true;
}

bool FRLExperienceStore::GetOrdered(FRLExperienceBatch& OutBatch, FString& OutError) const
{
	OutBatch.Reset();
	if (!bInitialized)
	{
		OutError = TEXT("the store is not initialized");
		return false;
	}
	const int32 ObsSize = Layout.ObservationSize;
	const int32 ExtraTotal = Layout.GetExtraTotalSize();
	OutBatch.BatchSize = Count;
	OutBatch.RowIds.SetNumUninitialized(Count);
	OutBatch.Observations.SetNumUninitialized(static_cast<int64>(Count) * ObsSize);
	OutBatch.Actions.SetNumUninitialized(static_cast<int64>(Count) * Layout.ActionSize);
	OutBatch.Rewards.SetNumUninitialized(Count);
	OutBatch.Terminated.SetNumUninitialized(Count);
	OutBatch.Flags.SetNumUninitialized(Count);
	if (ExtraTotal > 0)
	{
		OutBatch.Extras.SetNumUninitialized(static_cast<int64>(Count) * ExtraTotal);
	}
	for (int32 Logical = 0; Logical < Count; ++Logical)
	{
		const int32 Slot = SlotOfLogicalUnchecked(Logical);
		OutBatch.RowIds[Logical] = Slot;
		ReadObservation(Slot, OutBatch.Observations.GetData() + static_cast<int64>(Logical) * ObsSize);
		FMemory::Memcpy(OutBatch.Actions.GetData() + static_cast<int64>(Logical) * Layout.ActionSize, Actions.GetStep(Slot),
			static_cast<SIZE_T>(Layout.ActionSize) * sizeof(float));
		OutBatch.Rewards[Logical] = *Rewards.GetStep(Slot);
		const uint8 Flags = *StepFlags.GetStep(Slot);
		OutBatch.Flags[Logical] = Flags;
		OutBatch.Terminated[Logical] = (Flags & RLExperienceFlags::Terminated) != 0 ? 1 : 0;
		if (ExtraTotal > 0)
		{
			FMemory::Memcpy(OutBatch.Extras.GetData() + static_cast<int64>(Logical) * ExtraTotal, Extras.GetStep(Slot),
				static_cast<SIZE_T>(ExtraTotal) * sizeof(float));
		}
	}
	return true;
}
