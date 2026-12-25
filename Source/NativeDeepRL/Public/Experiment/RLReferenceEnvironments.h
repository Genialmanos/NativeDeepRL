// Copyright (c) 2026 Génialmanos. See LICENSE.txt.

#pragma once

#include "CoreMinimal.h"
#include "CartPoleDynamics.h"
#include "Experiment/RLEnvironment.h"
#include "UObject/Object.h"
#include "RLReferenceEnvironments.generated.h"

/**
 * Native reference environments (Experimental tier). They need no asset, no world and no Blueprint,
 * so a campaign can run on them in any build: they exist to validate the campaign engine and to
 * give a headless machine a smoke campaign. They are not the demo environments: the Blueprint
 * cart-pole actors remain the reference for the recorded studies.
 */

/**
 * Cart-pole swing-up on the plugin's data-only dynamics helper (UCartPoleSwingUpDynamics).
 *
 * State [x, v, theta, omega] in metres, seconds and radians; theta = 0 is upright, pi is downward.
 * Observation [x / (track / 2), v / 3, sin(theta), cos(theta), omega / 6]. One action in [-1, 1],
 * scaled by the maximum force. 20 ms per step; leaving the rail terminates with reward -1; 1000
 * steps truncate. Rewards follow Docs/DeepRL/CartPoleSwingUp.md ("Reward research and candidates"),
 * computed on the physical state after the step.
 *
 * A seeded reset draws x, v, the tilt about pi and omega uniformly in [-0.05, 0.05] from
 * FRandomStream(Seed + EpisodeIndex * 7919), in that order. An explicit-state reset takes
 * [x, v, theta, omega].
 *
 * Parameters: RewardProfile (0 DeepMindSwingUp, 1 HeightAndCapture), TrackLengthMeters,
 * PoleLengthMeters, MaxForceNewtons, with the ranges of FCartPoleParameters.
 */
UCLASS(BlueprintType)
class NATIVEDEEPRL_API URLCartPoleSwingUpReferenceEnvironment : public UObject, public IRLEnvironment
{
	GENERATED_BODY()

public:
	static constexpr int32 ObservationSize = 5;
	static constexpr int32 StateSize = 4;
	static constexpr int32 EpisodeStepLimit = 1000;
	static constexpr float StepSeconds = 0.02f;

	virtual bool GetRLEnvironmentSpec_Implementation(FRLEnvironmentSpec& OutSpec) override;
	/** Nothing but the caller ever steps this object. */
	virtual bool SetRLExternalControl_Implementation(bool bEnabled) override { return true; }
	virtual bool ApplyRLEnvironmentParameters_Implementation(const TMap<FName, float>& InParameters, FString& OutError) override;
	virtual bool ResetRLEnvironment_Implementation(const FRLEnvironmentResetRequest& Request, TArray<float>& OutObservation) override;
	virtual bool StepRLEnvironment_Implementation(const FRLEnvironmentAction& Action, FRLEnvironmentStepResult& OutResult) override;

	/** Reward of a valid, non-terminal post-step state for a normalized action. */
	static double ComputeReward(int32 Profile, const FCartPoleState& State, double NormalizedAction);

	static TArray<float> MakeObservation(const FCartPoleState& State, const FCartPoleParameters& Parameters);

	const FCartPoleState& GetState() const { return State; }
	const FCartPoleParameters& GetParameters() const { return Parameters; }
	int32 GetRewardProfile() const { return RewardProfile; }

private:
	FCartPoleParameters Parameters;
	FCartPoleState State;
	int32 RewardProfile = 0;
	int32 ElapsedSteps = 0;
	bool bEpisodeActive = false;
};

/**
 * A corridor of Length cells. Action 0 moves left (blocked at cell 0), action 1 moves right.
 * Reaching the last cell terminates with reward 1; every other step costs 0.01; MaxEpisodeSteps
 * steps truncate. The observation is the one-hot cell. A seeded reset starts in a cell of the left
 * half drawn from FRandomStream(Seed + EpisodeIndex * 7919); an explicit-state reset takes [cell].
 *
 * Parameters: Length (3 to 64, default 8), MaxEpisodeSteps (1 to 10000, default 50).
 */
UCLASS(BlueprintType)
class NATIVEDEEPRL_API URLChainReferenceEnvironment : public UObject, public IRLEnvironment
{
	GENERATED_BODY()

public:
	virtual bool GetRLEnvironmentSpec_Implementation(FRLEnvironmentSpec& OutSpec) override;
	/** Nothing but the caller ever steps this object. */
	virtual bool SetRLExternalControl_Implementation(bool bEnabled) override { return true; }
	virtual bool ApplyRLEnvironmentParameters_Implementation(const TMap<FName, float>& InParameters, FString& OutError) override;
	virtual bool ResetRLEnvironment_Implementation(const FRLEnvironmentResetRequest& Request, TArray<float>& OutObservation) override;
	virtual bool StepRLEnvironment_Implementation(const FRLEnvironmentAction& Action, FRLEnvironmentStepResult& OutResult) override;

	int32 GetCell() const { return Cell; }
	int32 GetLength() const { return Length; }

private:
	TArray<float> MakeObservation() const;

	int32 Length = 8;
	int32 MaxEpisodeSteps = 50;
	int32 Cell = 0;
	int32 ElapsedSteps = 0;
	bool bEpisodeActive = false;
};
