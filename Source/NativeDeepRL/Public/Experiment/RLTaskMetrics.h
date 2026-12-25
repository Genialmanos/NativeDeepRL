// Copyright (c) 2026 Génialmanos. See LICENSE.txt.

#pragma once

#include "CoreMinimal.h"
#include "Config/RLConfigTypes.h"
#include "Experiment/RLEnvironment.h"

/**
 * Task metrics of evaluation episodes (Experimental tier).
 *
 * The runner always reports the generic values of an episode (return, length, termination,
 * truncation). Task metrics add what only a given task can define, such as "the pole was balanced
 * for the last five seconds". They are selected by name in the evaluation configuration and see
 * exactly what the runner sees: the observations, actions, rewards and end flags of the episode.
 * Evaluation start-state protocols are registered the same way.
 */
class NATIVEDEEPRL_API IRLTaskMetrics
{
public:
	virtual ~IRLTaskMetrics() = default;

	/**
	 * Starts a new episode and forgets the previous one. Also called once at run start to check
	 * that the metrics fit the environment.
	 * @return False, with OutError set, when the environment's spec or parameters do not fit.
	 */
	virtual bool BeginEpisode(const FRLEnvironmentSpec& Spec, const TMap<FName, float>& EnvironmentParameters, FString& OutError) = 0;

	/** One executed step: the observation after it, the action that led to it, and its outcome. */
	virtual void AddStep(const TArray<float>& NextObservation, const FRLEnvironmentAction& Action, float Reward,
		bool bTerminated, bool bTruncated) = 0;

	/**
	 * Writes the episode's values by name. Flags are 0 or 1. A value that does not exist for this
	 * episode (a time to balance without a capture) is left out, not written as 0.
	 */
	virtual void FinishEpisode(TMap<FName, double>& OutValues) = 0;
};

namespace RLTaskMetrics
{
	using FMetricsFactory = TFunction<TSharedPtr<IRLTaskMetrics>()>;
	using FProtocolFactory = TFunction<TArray<FRLEvaluationStart>()>;

	/** Registers or replaces task metrics under a name. Game thread only. */
	NATIVEDEEPRL_API void RegisterMetrics(FName Name, FMetricsFactory Factory);

	/** A new instance, or null for an unknown name. */
	NATIVEDEEPRL_API TSharedPtr<IRLTaskMetrics> CreateMetrics(FName Name);

	/** Registered names, sorted, for error messages. */
	NATIVEDEEPRL_API TArray<FName> GetMetricsNames();

	/** Registers or replaces an evaluation start-state protocol under a name. Game thread only. */
	NATIVEDEEPRL_API void RegisterProtocol(FName Name, FProtocolFactory Factory);

	/** @return False for an unknown name. */
	NATIVEDEEPRL_API bool GetProtocolStarts(FName Name, TArray<FRLEvaluationStart>& OutStarts);

	NATIVEDEEPRL_API TArray<FName> GetProtocolNames();
}
