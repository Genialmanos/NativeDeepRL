// Copyright (c) 2026 Génialmanos. See LICENSE.txt.

#pragma once

// Shared helpers of the native experiment tests: small, fast configurations and runners built on
// the native reference environments.

#include "CoreMinimal.h"
#include "Config/RLConfigTypes.h"
#include "Experiment/RLExperimentRunner.h"
#include "Experiment/RLReferenceEnvironments.h"
#include "UObject/Package.h"

namespace RLExperimentTestHelpers
{
	inline const TCHAR* CartPoleClassPath()
	{
		return TEXT("/Script/NativeDeepRL.RLCartPoleSwingUpReferenceEnvironment");
	}

	inline const TCHAR* ChainClassPath()
	{
		return TEXT("/Script/NativeDeepRL.RLChainReferenceEnvironment");
	}

	/**
	 * A configuration that trains in well under a second: one hidden layer of 16 units, warmup 100,
	 * batch 32, PPO rollout 64. DQN runs on the chain, the other algorithms on the cart-pole.
	 * No evaluation unless the caller adds some.
	 */
	inline FRLExperimentConfig MakeSmallConfig(ERLAlgorithm Algorithm, int32 Budget)
	{
		FRLExperimentConfig Config;
		Config.Common.Algorithm = Algorithm;
		Config.Environment.ClassPath = Algorithm == ERLAlgorithm::DQN ? ChainClassPath() : CartPoleClassPath();
		Config.Stop.MaxTotalSteps = Budget;
		Config.Evaluation.bEvaluateAtEnd = false;
		Config.Evaluation.EpisodeCount = 2;
		Config.Evaluation.MaxStepsPerEpisode = 40;

		for (FRLNetworkSpec* Network : { &Config.Dqn.Network, &Config.Ddpg.Network, &Config.Td3.Network, &Config.Sac.Network, &Config.Ppo.Network })
		{
			Network->HiddenLayerSizes = { 16 };
		}
		for (FRLDDPGConfig* Ddpg : { &Config.Ddpg, static_cast<FRLDDPGConfig*>(&Config.Td3) })
		{
			Ddpg->BatchSize = 32;
			Ddpg->ReplayBufferSize = 2000;
			Ddpg->WarmupSteps = 100;
		}
		Config.Sac.BatchSize = 32;
		Config.Sac.ReplayBufferSize = 2000;
		Config.Sac.WarmupSteps = 100;
		Config.Ppo.RolloutSize = 64;
		Config.Ppo.MinibatchSize = 32;
		Config.Ppo.UpdateEpochs = 2;
		Config.Dqn.BatchSize = 16;
		Config.Dqn.ReplayBufferSize = 2000;
		Config.Dqn.MinExperienceToTrain = 32;
		Config.Dqn.EpsilonDecay = 0.99f;
		return Config;
	}

	inline UObject* MakeReferenceEnvironment(ERLAlgorithm Algorithm)
	{
		return Algorithm == ERLAlgorithm::DQN
			? static_cast<UObject*>(NewObject<URLChainReferenceEnvironment>(GetTransientPackage()))
			: static_cast<UObject*>(NewObject<URLCartPoleSwingUpReferenceEnvironment>(GetTransientPackage()));
	}

	/** A runner on two fresh reference environments, or null with OutError set. */
	inline URLExperimentRunner* MakeRunner(const FRLExperimentConfig& Config, int32 Seed, FString& OutError)
	{
		URLExperimentRunner* Runner = NewObject<URLExperimentRunner>(GetTransientPackage());
		UObject* TrainingEnvironment = MakeReferenceEnvironment(Config.Common.Algorithm);
		UObject* EvaluationEnvironment = MakeReferenceEnvironment(Config.Common.Algorithm);
		return Runner->Initialize(Config, Seed, TrainingEnvironment, EvaluationEnvironment, OutError) ? Runner : nullptr;
	}

	/** Runs to the end in slices of SliceSteps; returns the total of the values RunSteps returned. */
	inline int32 RunToEnd(URLExperimentRunner* Runner, int32 SliceSteps = 1000)
	{
		int32 Total = 0;
		for (int32 Guard = 0; Guard < 1000000 && !Runner->IsFinished(); ++Guard)
		{
			Total += Runner->RunSteps(SliceSteps);
		}
		return Total;
	}

	inline FString Fingerprint(URLExperimentRunner* Runner)
	{
		FString Hash;
		FString Error;
		return Runner->ComputePolicyFingerprint(Hash, Error) ? Hash : TEXT("fingerprint failed: ") + Error;
	}
}
