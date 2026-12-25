// Copyright (c) 2026 Génialmanos. See LICENSE.txt.

#pragma once

#include "CoreMinimal.h"

/**
 * Plain data types of the experience store (Contract 6). Nothing here is reflected: the store is
 * native C++ and is not visible to Blueprint.
 */

/** How the observation column is stored. */
enum class ERLObservationStorage : uint8
{
	/** One 32-bit float per value. Exact. */
	Float32 = 0,
	/** One byte per value, for values in [0, 1] quantized to the nearest 1/255. Lossy by design. */
	UInt8Unit = 1,
};

/** Documented maximums. Every one is checked with int64 arithmetic before any allocation. */
namespace RLExperienceLimits
{
	/** Steps held by the ring. Positions and the sum tree (2 * Capacity entries) stay inside int32. */
	constexpr int32 MaxCapacity = 16777216;
	/** Values per observation. */
	constexpr int32 MaxObservationSize = 1048576;
	/** Floats per action. */
	constexpr int32 MaxActionSize = 4096;
	/** Distinct extra per-step channels. */
	constexpr int32 MaxExtraChannels = 16;
	/** Floats per extra channel. */
	constexpr int32 MaxExtraChannelSize = 4096;
	/** Largest n-step horizon accepted by a sampling call. */
	constexpr int32 MaxNStep = 256;
	/** Largest number of rows (or sequences) drawn by one sampling call. */
	constexpr int32 MaxBatchRows = 1048576;
	/** Largest sequence length plus burn-in. */
	constexpr int32 MaxSequenceSteps = 4096;
}

/** Per-step flags, stored in one byte. */
namespace RLExperienceFlags
{
	/** The task ended physically. The target has no bootstrap term. */
	constexpr uint8 Terminated = 1u << 0;
	/** A time limit cut a continuing task. The bootstrap is kept. */
	constexpr uint8 Truncated = 1u << 1;
	/** The episode was cut without either (an implicit discontinuity or an explicit boundary). The bootstrap is kept. */
	constexpr uint8 Boundary = 1u << 2;
	constexpr uint8 EpisodeEnd = Terminated | Truncated | Boundary;
	constexpr uint8 All = EpisodeEnd;
}

/** Checked int64 helpers. They return false instead of overflowing. */
namespace RLExperienceMath
{
	inline bool CheckedMultiply(int64 A, int64 B, int64& OutResult)
	{
		if (A < 0 || B < 0)
		{
			return false;
		}
		if (A != 0 && B > MAX_int64 / A)
		{
			return false;
		}
		OutResult = A * B;
		return true;
	}

	inline bool CheckedAdd(int64 A, int64 B, int64& OutResult)
	{
		if (A < 0 || B < 0 || A > MAX_int64 - B)
		{
			return false;
		}
		OutResult = A + B;
		return true;
	}
}

/**
 * Fixed-size pages of one column. A page holds a power-of-two number of steps and stays under about
 * four megabytes, so the column grows one page at a time (no doubling copy, no int32 limit on the
 * whole column) and a large observation never forces a large allocation for a few steps.
 */
template <typename ElementType>
class TRLExperiencePagedColumn
{
public:
	/** Drops every page and fixes the number of elements per step. Zero makes the column inactive. */
	void Configure(int32 InElementsPerStep)
	{
		Pages.Reset();
		ElementsPerStep = InElementsPerStep;
		PageShift = 8;
		while (PageShift > 0
			&& (static_cast<int64>(1) << PageShift) * static_cast<int64>(FMath::Max(1, ElementsPerStep)) * static_cast<int64>(sizeof(ElementType))
				> static_cast<int64>(4 * 1024 * 1024))
		{
			--PageShift;
		}
	}

	bool IsActive() const { return ElementsPerStep > 0; }
	int32 GetElementsPerStep() const { return ElementsPerStep; }

	/** Allocates, zero-filled, every page up to the one holding Slot. */
	void EnsureSlot(int32 Slot)
	{
		if (ElementsPerStep <= 0)
		{
			return;
		}
		const int32 PageIndex = Slot >> PageShift;
		while (Pages.Num() <= PageIndex)
		{
			TArray<ElementType>& Page = Pages.AddDefaulted_GetRef();
			Page.SetNumZeroed(static_cast<int32>((static_cast<int64>(1) << PageShift) * ElementsPerStep));
		}
	}

	ElementType* GetStep(int32 Slot)
	{
		return Pages[Slot >> PageShift].GetData()
			+ static_cast<int64>(Slot & ((1 << PageShift) - 1)) * static_cast<int64>(ElementsPerStep);
	}

	const ElementType* GetStep(int32 Slot) const
	{
		return Pages[Slot >> PageShift].GetData()
			+ static_cast<int64>(Slot & ((1 << PageShift) - 1)) * static_cast<int64>(ElementsPerStep);
	}

	int64 GetAllocatedBytes() const
	{
		int64 Bytes = 0;
		for (const TArray<ElementType>& Page : Pages)
		{
			Bytes += static_cast<int64>(Page.Num()) * static_cast<int64>(sizeof(ElementType));
		}
		return Bytes;
	}

	void ReleasePages()
	{
		Pages.Reset();
	}

private:
	TArray<TArray<ElementType>> Pages;
	int32 ElementsPerStep = 0;
	int32 PageShift = 8;
};

/** Shape of an experience store. */
struct NATIVEDEEPRL_API FRLExperienceLayout
{
	/** Steps held by the ring, in [1, RLExperienceLimits::MaxCapacity]. Storage grows on demand up to this. */
	int32 Capacity = 0;

	/** Values per observation. */
	int32 ObservationSize = 0;

	ERLObservationStorage ObservationStorage = ERLObservationStorage::Float32;

	/** Floats per action. A discrete action is one float holding the index. */
	int32 ActionSize = 1;

	bool bDiscreteAction = false;

	/** Number of discrete actions. Required (> 0) for a discrete layout, zero otherwise. */
	int32 DiscreteActionCount = 0;

	/** Named per-step float channels, in order. Their sizes are the floats each step carries for that channel. */
	TArray<int32> ExtraChannelSizes;

	/**
	 * True when the caller supplies the observation that follows every step. The store then takes the
	 * successor of a step from the next step and detects implicit episode boundaries. False is for an
	 * Ordered rollout that never needs a successor (on-policy PPO): the next observation must be empty
	 * and only the explicit flags end an episode.
	 */
	bool bTracksNextObservation = true;

	/** Sum of the extra channel sizes, or INDEX_NONE for an invalid description. */
	int32 GetExtraTotalSize() const;

	/** Bytes of column storage once Steps steps are held, or INDEX_NONE on overflow. Side tables and the sum tree are not counted. */
	int64 EstimateColumnBytes(int64 Steps) const;

	/** Checks every field against the documented maximums with checked int64 arithmetic. */
	bool Validate(FString& OutError) const;

	bool operator==(const FRLExperienceLayout& Other) const;
	bool operator!=(const FRLExperienceLayout& Other) const { return !(*this == Other); }
};

/** One step handed to the store. The views must stay valid for the call only. */
struct FRLExperienceStepInput
{
	TConstArrayView<float> Observation;
	TConstArrayView<float> Action;
	float Reward = 0.0f;
	bool bTerminated = false;
	bool bTruncated = false;
	/** The observation that follows the step. Empty when the layout does not track it. */
	TConstArrayView<float> NextObservation;
	/** Every extra channel, concatenated in layout order. Empty when the layout has none. */
	TConstArrayView<float> Extras;
};

/** Read-only description of a stored step. */
struct FRLExperienceStepInfo
{
	float Reward = 0.0f;
	uint8 Flags = 0;
	int64 EpisodeId = 0;
	int32 StepIndex = 0;
	int32 Slot = INDEX_NONE;
};

/**
 * Flat batch returned by the Uniform, Prioritized and Ordered samplers. Arrays are row-major:
 * Observations holds BatchSize * ObservationSize values, and so on.
 */
struct NATIVEDEEPRL_API FRLExperienceBatch
{
	int32 BatchSize = 0;

	/** Ring slot of the first step of every row. Stable until that slot is overwritten. */
	TArray<int32> RowIds;
	TArray<float> Observations;
	TArray<float> Actions;
	/** n-step discounted return for Uniform and Prioritized rows, the raw reward for Ordered rows. */
	TArray<float> Rewards;
	/** Observation to bootstrap from (the successor of the last step used). Empty for Ordered batches. */
	TArray<float> NextObservations;
	/** Effective discount of the bootstrap term: gamma^StepsUsed, or 0 when the window ended in a termination. Empty for Ordered batches. */
	TArray<float> Discounts;
	/** Steps aggregated into each row. Empty for Ordered batches. */
	TArray<int32> StepsUsed;
	/** 1 when the window ended in a termination (Uniform, Prioritized) or the step is terminated (Ordered). */
	TArray<uint8> Terminated;
	/** Raw RLExperienceFlags of the first step of every row. */
	TArray<uint8> Flags;
	/** Normalized importance weights in (0, 1]. Empty unless the batch is Prioritized. */
	TArray<float> Weights;
	/** The extra channels of the first step of every row, concatenated. Empty when the layout has none. */
	TArray<float> Extras;

	void Reset();
};

/** Batch of fixed-length sequences. Padded steps are zero-filled and have Mask 0. */
struct NATIVEDEEPRL_API FRLExperienceSequenceBatch
{
	int32 NumSequences = 0;
	/** BurnIn + Length. */
	int32 SequenceSteps = 0;
	int32 BurnIn = 0;
	int32 Length = 0;

	/** Ring slot of the first step of every sequence. */
	TArray<int32> RowIds;
	/** NumSequences * SequenceSteps * ObservationSize. */
	TArray<float> Observations;
	TArray<float> NextObservations;
	TArray<float> Actions;
	TArray<float> Rewards;
	/** 1 for a real step, 0 for a padded one. NumSequences * SequenceSteps. */
	TArray<uint8> Mask;
	/** Raw RLExperienceFlags of each real step, 0 for a padded one. */
	TArray<uint8> Flags;
	TArray<int64> EpisodeIds;
	TArray<int32> StepIndices;

	void Reset();
};

