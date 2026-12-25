// Copyright (c) 2026 Génialmanos. See LICENSE.txt.

#pragma once

#include "CoreMinimal.h"
#include "Config/RLConfigTypes.h"
#include "Contracts/RLPolicy.h"
#include "Contracts/RLSpecs.h"

/**
 * Builds a native agent and its policy adapter from the native configuration (extension
 * contract 7, Experimental tier). It calls only the agents' existing public functions; the
 * InitializeFromConfig members that contract 7 plans for the agents can later delegate here.
 */

/** Layer sizes (input and output included) and one activation per connection. */
struct FRLNetworkLayout
{
	TArray<int32> LayerSizes;
	TArray<ENNActivationFunction> Activations;
};

/**
 * The networks of one agent. Primary is the Q-network (DQN) or the actor; Secondary is the critic
 * (DDPG, TD3, SAC) or the value network (PPO) and stays empty for DQN.
 */
struct FRLAgentNetworkLayouts
{
	FRLNetworkLayout Primary;
	FRLNetworkLayout Secondary;
};

/** A built agent. The caller must keep Agent in a UPROPERTY: the policy holds it weakly. */
struct FRLBuiltAgent
{
	UObject* Agent = nullptr;
	TSharedPtr<IRLLearnablePolicy> Policy;
	ERLAlgorithm Algorithm = ERLAlgorithm::SAC;

	/** Replay steps before learning starts; 0 for algorithms without replay warmup. */
	int32 WarmupSteps = 0;

	/** The runner draws uniform actions while the replay holds fewer than WarmupSteps steps. */
	bool bUniformWarmupActions = false;

	/** Steps currently stored in the agent's replay; unset for PPO. */
	TFunction<int32()> GetStoredSteps;
};

namespace RLAgentBuilder
{
	/**
	 * Derives the layer lists by the documented rules:
	 * DQN [obs, hidden..., actions] with a Linear output; DDPG and TD3 actor [obs, hidden..., A] with
	 * Tanh and critic [obs + A, hidden..., 1] with Linear; SAC actor [obs, hidden..., 2A] and critic
	 * [obs + A, hidden..., 1], both Linear; PPO actor [obs, hidden..., 2A] and value [obs, hidden..., 1],
	 * both Linear. Hidden connections use the configured hidden activation.
	 * Fails when the algorithm and the action kind do not go together.
	 */
	NATIVEDEEPRL_API bool DeriveNetworkLayouts(const FRLExperimentConfig& Config, int32 ObservationSize,
		const FRLActionSpec& ActionSpec, FRLAgentNetworkLayouts& OutLayouts, FString& OutError);

	/**
	 * Validates the configuration and the specs, then creates the agent with its seed installed
	 * before initialization, and its adapter. On failure nothing is created and OutAgent is untouched.
	 *
	 * @param Outer Outer of the agent object; the transient package when null.
	 */
	NATIVEDEEPRL_API bool Build(const FRLExperimentConfig& Config, const FRLObservationSpec& ObservationSpec,
		const FRLActionSpec& ActionSpec, int32 Seed, UObject* Outer, FRLBuiltAgent& OutAgent, FString& OutError);

	/** The network spec of the algorithm selected in Config.Common. */
	NATIVEDEEPRL_API const FRLNetworkSpec& GetSelectedNetworkSpec(const FRLExperimentConfig& Config);
}
