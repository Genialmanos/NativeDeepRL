// Copyright (c) 2026 Génialmanos. See LICENSE.txt.

#pragma once

#include "CoreMinimal.h"
#include "Containers/Array.h" // For TArray
#include "ReplayBufferTypes.generated.h"

// DEPRECATED since the experience store (Contract 6): no agent or replay buffer uses FTransition any more.
// It stays as a data type in case a Blueprint references it, and is removed in the next major version.
// Holds a single experience transition (state, action, reward, next state, done).
USTRUCT(BlueprintType)
struct FTransition
{
	GENERATED_BODY()

	// The state observed by the agent. Flattened array.
	UPROPERTY(BlueprintReadWrite, Category="Transition") // BlueprintReadWrite in case Blueprint needs access
	TArray<float> State;

	// The action taken by the agent in this state (index for discrete actions).
	UPROPERTY(BlueprintReadWrite, Category="Transition")
	int32 Action;

	// The reward received after taking the action in this state.
	UPROPERTY(BlueprintReadWrite, Category="Transition")
	float Reward;

	// The state reached after taking the action. Flattened array.
	UPROPERTY(BlueprintReadWrite, Category="Transition")
	TArray<float> NextState;

	// Whether this next state was terminal (end of the episode).
	UPROPERTY(BlueprintReadWrite, Category="Transition")
	bool bIsDone;

	// Number of steps aggregated in this transition (1 = classic transition, >1 = n-step return).
	// The training target uses gamma^NSteps for the bootstrap.
	UPROPERTY(BlueprintReadWrite, Category="Transition")
	int32 NSteps = 1;

	// Default constructor
	FTransition() : Action(0), Reward(0.0f), bIsDone(false), NSteps(1) {}

	// Constructeur pratique (optionnel)
	FTransition(const TArray<float>& InState, int32 InAction, float InReward, const TArray<float>& InNextState, bool InbIsDone, int32 InNSteps = 1)
		: State(InState), Action(InAction), Reward(InReward), NextState(InNextState), bIsDone(InbIsDone), NSteps(InNSteps)
	{}
};