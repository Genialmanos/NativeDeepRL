// Copyright (c) 2026 Génialmanos. See LICENSE.txt.

#pragma once

#include "CoreMinimal.h"
#include "UObject/NoExportTypes.h"
#include "ReplayBufferTypes.h" // FTransition definition
#include "Experience/RLExperienceStore.h"
#include "ReplayBuffer.generated.h"

class FArchive;

/**
 * Replay memory of the DQN agent. Since the experience store (Contract 6) it is a thin facade: the steps,
 * the n-step windows, the sum tree and the persistence live in an FRLExperienceStore, reached through
 * GetStore(). The Blueprint-callable surface is unchanged.
 */
UCLASS(Blueprintable, BlueprintType, Category = "Deep Learning | Reinforcement Learning")
class NATIVEDEEPRL_API UReplayBuffer : public UObject
{
	GENERATED_BODY()

public:
	// Default constructor.
	UReplayBuffer();

	/**
	 * Sets the capacity and clears any stored step and priority. The observation size is taken from the
	 * first AddTransition (or fixed earlier with ConfigureLayout), and any discrete action index below
	 * 65536 is accepted until then.
	 *
	 * @param Size Maximum number of steps, in [1, 16777216]. Anything else is refused and leaves the buffer unconfigured.
	 */
	UFUNCTION(BlueprintCallable, Category = "Replay Buffer")
	void InitializeBuffer(int32 Size);

	/**
	 * Appends one step, overwriting the oldest one once the buffer is full. A State that does not equal the
	 * previous NextState cuts the previous episode, so unrelated transitions can be added one by one.
	 *
	 * @param State     Observation before the action.
	 * @param Action    Action index that was executed.
	 * @param Reward    Immediate reward, already clipped by the caller when applicable.
	 * @param NextState Observation after the action.
	 * @param bIsDone   True when the episode ended on this transition (a termination: no bootstrap).
	 */
	UFUNCTION(BlueprintCallable, Category = "Replay Buffer")
	void AddTransition(const TArray<float>& State, int32 Action, float Reward, const TArray<float>& NextState, bool bIsDone);

	/** Fixes the observation size and the number of discrete actions, using the capacity of InitializeBuffer. */
	bool ConfigureLayout(int32 ObservationSize, int32 NumActions, FString& OutError);

	/** The experience store behind this facade. */
	FRLExperienceStore& GetStore() { return Store; }
	const FRLExperienceStore& GetStore() const { return Store; }

	/** Returns the current number of stored steps (steps whose n-step window is not known yet included). */
	/**
	 * Steps currently stored, capped by the configured capacity.
	 */
	UFUNCTION(BlueprintPure, Category = "Replay Buffer")
	int32 GetCurrentSize() const;

	/** Returns the configured maximum capacity. */
	/**
	 * Configured capacity, as passed to InitializeBuffer.
	 */
	UFUNCTION(BlueprintPure, Category = "Replay Buffer")
	int32 GetMaxSize() const;

	/** Returns whether the buffer can sample the requested positive batch size. */
	/**
	 * Whether a batch of the requested size can be drawn right now.
	 *
	 * @param BatchSize Requested batch size. Zero or less always returns false.
	 * @return          True when the stored step count reaches BatchSize.
	 */
	UFUNCTION(BlueprintPure, Category = "Replay Buffer")
	bool IsReadyForSampling(int32 BatchSize) const;

	/** Writes the complete store as a DRLX container to an existing archive. */
	bool SaveToArchive(FArchive& Archive) const;

	/**
	 * Restores the store from an archive written by SaveToArchive. The configured layout and capacity are
	 * kept: a container with another capacity loads its most recent steps that fit. A legacy replay payload
	 * (versions 1 and 2) is refused. On any failure the buffer is unchanged.
	 */
	bool LoadFromArchive(FArchive& Archive);

	/** Seeds the buffer-owned random stream for reproducible uniform and PER sampling. */
	UFUNCTION(BlueprintCallable, Category = "Replay Buffer|Random")
	void SetRandomSeed(int32 InSeed);

private:
	/** The shared experience store. */
	FRLExperienceStore Store;

	/** Seed to reinstall after the store is rebuilt. */
	int32 StoreSeed = 0;
	bool bStoreSeeded = false;

	/** Maximum buffer capacity. */
	UPROPERTY(VisibleAnywhere, Category = "Replay Buffer|Config") // Visible but not directly editable after initialization.
	int32 MaxSize = 0;
};
