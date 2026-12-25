// Copyright (c) 2026 Génialmanos. See LICENSE.txt.

#pragma once

#include "CoreMinimal.h"
#include "Experiment/RLEnvironment.h"
#include "UObject/Object.h"
#include "RLTestEnvironments.generated.h"

/** What URLScriptedTestEnvironment does wrong, and when. */
enum class ERLTestEnvironmentFault : uint8
{
	None,
	/** The spec declares no observation. */
	InvalidSpec,
	RefuseSpec,
	RefuseControl,
	RefuseReset,
	/** The reset observation has one value too many. */
	WrongSizeOnReset,
	RefuseStep,
	NaNObservation,
	WrongSizeObservation,
	NaNReward,
};

/**
 * Test double: a continuous environment with two observation values and one action in [-1, 1] that
 * records every call and can be told to misbehave. The observation is [episode index, step index];
 * the reward is the action. An episode truncates after EpisodeLength steps, or terminates at
 * TerminateAtStep when that is set.
 */
UCLASS()
class URLScriptedTestEnvironment : public UObject, public IRLEnvironment
{
	GENERATED_BODY()

public:
	virtual bool GetRLEnvironmentSpec_Implementation(FRLEnvironmentSpec& OutSpec) override;
	virtual bool SetRLExternalControl_Implementation(bool bEnabled) override;
	virtual bool ApplyRLEnvironmentParameters_Implementation(const TMap<FName, float>& Parameters, FString& OutError) override;
	virtual bool ResetRLEnvironment_Implementation(const FRLEnvironmentResetRequest& Request, TArray<float>& OutObservation) override;
	virtual bool StepRLEnvironment_Implementation(const FRLEnvironmentAction& Action, FRLEnvironmentStepResult& OutResult) override;

	// Script.
	ERLTestEnvironmentFault Fault = ERLTestEnvironmentFault::None;
	/** Total step count (0-based) at which a step fault fires. */
	int32 FaultAtStep = 0;
	int32 EpisodeLength = 5;
	/** Step index inside an episode (1-based) that terminates it; 0 never terminates. */
	int32 TerminateAtStep = 0;
	int32 ExplicitStateSize = 0;

	// Record.
	TArray<FRLEnvironmentResetRequest> Resets;
	TArray<float> Actions;
	TArray<bool> ControlCalls;
	TMap<FName, float> AppliedParameters;
	int32 TotalSteps = 0;

private:
	int32 EpisodeIndex = 0;
	int32 StepInEpisode = 0;
	bool bActive = false;
};
