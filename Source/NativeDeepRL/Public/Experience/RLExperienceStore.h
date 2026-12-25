// Copyright (c) 2026 Génialmanos. See LICENSE.txt.

#pragma once

#include "CoreMinimal.h"
#include "Experience/RLExperienceTypes.h"
#include "Math/RandomStream.h"

/**
 * One shared, column-based experience store for every agent (Contract 6).
 *
 * Plain C++, no UObject. Deterministic given its seed. Storage is one paged column per field, indexed
 * by a ring slot, and grows on demand up to the layout capacity (nothing is allocated for the full
 * capacity at initialization).
 *
 * Episodes and flags. Every step carries Terminated, Truncated and Boundary flags, an episode id and a
 * step index. Terminated removes the bootstrap term; Truncated and Boundary keep it. Termination and
 * truncation end the episode when they are appended. A step whose observation is not exactly the
 * previous step's next observation cuts the previous episode with a Boundary (the implicit-boundary
 * case), and MarkBoundary() does the same on request.
 *
 * Observations are stored once. The successor of a step is the observation of the next step of the same
 * episode. When a step ends an episode, its final observation is kept in a small side table keyed by
 * ring slot and freed when the slot is overwritten.
 *
 * Sampleable steps. A step can be sampled once its n-step window is fully known: either the window
 * reaches an episode end, or the observation after its n-th step exists. The newest steps of a running
 * episode wait. n is an argument of the sampling call and is clamped to Capacity - 1 (at least 1),
 * because a full window needs the step that follows it.
 *
 * n-step at sampling time. A row aggregates the discounted rewards of up to n steps, stops at the first
 * step that ends the episode, and reports the effective discount gamma^StepsUsed (0 after a termination)
 * and the observation to bootstrap from.
 *
 * Not thread safe. All calls belong to one thread (the game thread, for the agents).
 */
class NATIVEDEEPRL_API FRLExperienceStore
{
public:
	FRLExperienceStore() = default;
	FRLExperienceStore(const FRLExperienceStore&) = delete;
	FRLExperienceStore& operator=(const FRLExperienceStore&) = delete;
	FRLExperienceStore(FRLExperienceStore&&) = default;
	FRLExperienceStore& operator=(FRLExperienceStore&&) = default;

	// --- Setup ---------------------------------------------------------------------------------

	/**
	 * Validates the layout and installs an empty store. On failure the store is left as it was.
	 * The seeded random stream, when installed, is kept.
	 */
	bool Initialize(const FRLExperienceLayout& InLayout, FString& OutError);

	/** Returns to the uninitialized state and releases the storage. */
	void Reset();

	bool IsInitialized() const { return bInitialized; }
	const FRLExperienceLayout& GetLayout() const { return Layout; }

	/** Seeds the store-owned random stream. Without a seed the engine-global stream is used. */
	void SetSeed(int32 InSeed);
	bool IsSeeded() const { return bSeeded; }
	int32 GetSeed() const { return Seed; }

	// --- Writing -------------------------------------------------------------------------------

	/** Appends one step. Rejects wrong sizes, non-finite values and an out-of-range discrete action. */
	bool AppendStep(const FRLExperienceStepInput& Step, FString& OutError);

	/** Ends the running episode with a Boundary. Returns false when there is none (idempotent). */
	bool MarkBoundary();

	/** Drops every step, keeping the layout, the seed, the allocated pages and the priority configuration. */
	void Clear();

	// --- Inspection ----------------------------------------------------------------------------

	/** Steps currently stored (never more than the capacity). Includes steps that cannot be sampled yet. */
	int32 GetCount() const { return Count; }
	int32 GetCapacity() const { return Layout.Capacity; }

	/** Steps appended since Initialize or Clear, counting overwritten ones. */
	int64 GetTotalAppended() const { return TotalAppended; }

	/** Id the next new episode will receive. */
	int64 GetNextEpisodeId() const { return NextEpisodeId; }

	/** True while the newest step has not ended its episode. */
	bool IsEpisodeOpen() const { return bEpisodeOpen; }

	/** Bytes held by the columns, the side table, the pending observation and the sum tree. */
	int64 GetAllocatedBytes() const;

	/** Description of the step at LogicalIndex (0 = oldest). */
	bool GetStepInfo(int32 LogicalIndex, FRLExperienceStepInfo& OutInfo) const;
	bool CopyObservation(int32 LogicalIndex, TArray<float>& OutObservation) const;
	bool CopyAction(int32 LogicalIndex, TArray<float>& OutAction) const;
	/** The observation that follows the step, when it is known. False for the newest step of a running episode. */
	bool CopyNextObservation(int32 LogicalIndex, TArray<float>& OutObservation) const;
	bool CopyExtraChannel(int32 LogicalIndex, int32 Channel, TArray<float>& OutValues) const;
	bool SetExtraChannel(int32 LogicalIndex, int32 Channel, TConstArrayView<float> Values);

	/** Ring slot of a logical index, or INDEX_NONE. */
	int32 LogicalToSlot(int32 LogicalIndex) const;
	/** Logical index of a ring slot, or INDEX_NONE for an empty slot. */
	int32 SlotToLogical(int32 Slot) const;

	// --- Sampling ------------------------------------------------------------------------------

	/** Number of steps SampleUniform and SamplePrioritized can draw from for this horizon. */
	int32 CountSampleableSteps(int32 NStep) const;

	/**
	 * Draws BatchSize steps uniformly, with replacement, from the store-owned random stream, and returns
	 * their n-step rows.
	 */
	bool SampleUniform(int32 BatchSize, int32 NStep, float Gamma, FRLExperienceBatch& OutBatch, FString& OutError);

	/**
	 * Prioritized variant: proportional sampling from the sum tree with one draw per stratum, and
	 * importance weights (N * P)^-Beta normalized by the batch maximum. The tree is allocated on first
	 * use. New steps receive the maximum raw priority.
	 */
	bool SamplePrioritized(int32 BatchSize, int32 NStep, float Gamma, float Beta, FRLExperienceBatch& OutBatch, FString& OutError);

	/** Sets the priority exponent in [0, 1]. A change rebuilds an allocated tree with uniform leaves. */
	void SetPriorityAlpha(float Alpha);
	float GetPriorityAlpha() const { return PriorityAlpha; }

	/** Priority = (|TDError| + 0.01)^alpha for every row id (slot). Invalid ids are skipped. */
	void UpdatePriorities(TConstArrayView<int32> RowIds, TConstArrayView<float> TDErrors);

	bool IsPriorityTreeAllocated() const { return PriorityTree.Num() != 0; }
	/** Alpha-applied priority of a slot, or 0 when no tree exists. */
	float GetSlotPriority(int32 Slot) const;
	float GetTotalPriority() const;

	/**
	 * Sequences of BurnIn + Length steps that never cross an episode. Start candidates are the
	 * sampleable steps whose step index is a multiple of Stride; a sequence needs at least BurnIn + 1
	 * real steps. Steps after the end of the episode (or of the sampleable region) are padded and
	 * marked in the mask.
	 */
	bool SampleSequences(int32 NumSequences, int32 Length, int32 BurnIn, int32 Stride, FRLExperienceSequenceBatch& OutBatch, FString& OutError);

	/** Every stored step in write order, with its raw reward, flags and extra channels. */
	bool GetOrdered(FRLExperienceBatch& OutBatch, FString& OutError) const;

	// --- Persistence (RLExperiencePersistence.cpp) ---------------------------------------------

	/** Version written by SerializeToBytes. */
	static constexpr int32 ContainerVersion = 1;

	/**
	 * Serializes the complete state as a DRLX container: a header, then one CRC-checked chunk per column
	 * (plus the layout, the counters, the final observations, the running episode's pending observation
	 * and the priority leaves). Equal stores give equal bytes. No path is involved: the agents embed the
	 * bytes in their sidecars and resolve those paths through RLPathPolicy. A chunk is limited to 2 GB.
	 */
	bool SerializeToBytes(TArray<uint8>& OutBytes, FString& OutError) const;

	/**
	 * Replaces this store with the content of a DRLX container. The container is framed, checksummed,
	 * parsed and validated into a candidate first; this store (its steps, layout and counters) changes
	 * only when everything is valid. The seeded stream installed on this store is kept. When an expected
	 * layout is given it must equal the stored one except for the capacity; a different capacity keeps
	 * the most recent steps that fit. OutStoredCapacity, when given, receives the capacity found in the container.
	 */
	bool DeserializeFromBytes(const TArray<uint8>& Bytes, FString& OutError, const FRLExperienceLayout* ExpectedLayout = nullptr, int32* OutStoredCapacity = nullptr);

private:
	struct FWindow
	{
		float Return = 0.0f;
		float Discount = 0.0f;
		int32 Steps = 0;
		bool bTerminated = false;
		/** Logical index whose observation is the bootstrap observation, or INDEX_NONE when the side table holds it. */
		int32 BootstrapLogical = INDEX_NONE;
		/** Slot whose side-table entry is the bootstrap observation (when BootstrapLogical is INDEX_NONE). */
		int32 BootstrapSideSlot = INDEX_NONE;
	};

	int32 SlotOfLogicalUnchecked(int32 LogicalIndex) const;
	int32 EffectiveNStep(int32 NStep) const;
	/** Newest logical steps that cannot be sampled for this (already effective) horizon. */
	int32 CountIneligibleTail(int32 EffectiveN) const;
	bool ValidateSampling(int32 BatchSize, int32 NStep, float Gamma, FString& OutError) const;
	void ComputeWindow(int32 Logical, int32 EffectiveN, float Gamma, FWindow& OutWindow) const;
	void FillRow(int32 Logical, int32 EffectiveN, float Gamma, int32 Row, FRLExperienceBatch& OutBatch) const;
	void PrepareBatch(int32 BatchSize, FRLExperienceBatch& OutBatch) const;
	void ReadObservation(int32 Slot, float* Out) const;
	void WriteObservation(int32 Slot, const float* Values);
	void ReadSideObservation(int32 Slot, float* Out) const;
	void StoreSideObservation(int32 Slot, const float* Values);
	int32 RandIntRange(int32 Min, int32 Max);
	float RandFloatRange(float Min, float Max);
	bool IsRealSequenceStep(int32 Logical, int32 EffectiveN) const;

	// Sum tree (priorities).
	void EnsurePriorityTree();
	void SetLeafPriority(int32 Slot, float AlphaAppliedPriority);
	int32 SampleLeafIndex(float Value) const;
	void RebuildPriorityTreeInternalNodes();

	void AllocateColumns();
	bool LoadContainerInto(const TArray<uint8>& Bytes, FString& OutError);
	void ImportStepFrom(const FRLExperienceStore& Source, int32 SourceLogical);

	FRLExperienceLayout Layout;
	bool bInitialized = false;

	// Ring.
	int32 Count = 0;
	int32 Head = 0;
	int64 TotalAppended = 0;

	// Columns.
	TRLExperiencePagedColumn<float> ObservationsFloat;
	TRLExperiencePagedColumn<uint8> ObservationsByte;
	TRLExperiencePagedColumn<float> Actions;
	TRLExperiencePagedColumn<float> Rewards;
	TRLExperiencePagedColumn<uint8> StepFlags;
	TRLExperiencePagedColumn<int64> EpisodeIds;
	TRLExperiencePagedColumn<int32> StepIndices;
	TRLExperiencePagedColumn<float> Extras;

	/** Final observations of steps that ended an episode, raw bytes in the storage format, keyed by slot. */
	TMap<int32, TArray<uint8>> FinalObservations;

	// Episode tracking.
	bool bEpisodeOpen = false;
	int64 CurrentEpisodeId = 0;
	int64 NextEpisodeId = 0;
	int32 NextStepIndex = 0;
	/** Next observation of the newest step while its episode is open, in float form. */
	TArray<float> PendingNextObservation;

	// Random stream.
	FRandomStream RandomStream;
	int32 Seed = 0;
	bool bSeeded = false;

	// Prioritized replay.
	float PriorityAlpha = 0.6f;
	float MaxRawPriority = 1.0f;
	TArray<float> PriorityTree;
	static constexpr float PriorityEpsilonValue = 0.01f;

	// Scratch buffers reused by the samplers.
	mutable TArray<float> ScratchObservation;
};
