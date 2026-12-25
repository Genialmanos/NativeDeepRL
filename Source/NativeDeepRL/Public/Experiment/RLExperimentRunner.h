// Copyright (c) 2026 Génialmanos. See LICENSE.txt.

#pragma once

#include "CoreMinimal.h"
#include "Config/RLAgentBuilder.h"
#include "Config/RLConfigTypes.h"
#include "Config/RLPresetEnvelope.h"
#include "Experiment/RLEnvironment.h"
#include "Experiment/RLTaskMetrics.h"
#include "UObject/Object.h"
#include "RLExperimentRunner.generated.h"

/** Counters of one training run. */
USTRUCT(BlueprintType)
struct NATIVEDEEPRL_API FRLRunCounters
{
	GENERATED_BODY()

	/** Training transitions executed. Evaluation steps are never counted here. */
	UPROPERTY(BlueprintReadOnly, Category = "Experimental|RL|Experiment")
	int32 TotalSteps = 0;

	/** Training episodes that ended. */
	UPROPERTY(BlueprintReadOnly, Category = "Experimental|RL|Experiment")
	int32 Episodes = 0;

	UPROPERTY(BlueprintReadOnly, Category = "Experimental|RL|Experiment")
	int32 TerminatedEpisodes = 0;

	UPROPERTY(BlueprintReadOnly, Category = "Experimental|RL|Experiment")
	int32 TruncatedEpisodes = 0;

	/** Update calls made to the policy. */
	UPROPERTY(BlueprintReadOnly, Category = "Experimental|RL|Experiment")
	int32 UpdateRequests = 0;

	/** Update calls that changed parameters: one minibatch for replay learners, one rollout for PPO. */
	UPROPERTY(BlueprintReadOnly, Category = "Experimental|RL|Experiment")
	int32 Updates = 0;

	/** Steps whose action was a uniform warmup draw instead of a policy decision. */
	UPROPERTY(BlueprintReadOnly, Category = "Experimental|RL|Experiment")
	int32 WarmupActions = 0;

	/** Wall time spent inside RunSteps, evaluation blocks included. */
	UPROPERTY(BlueprintReadOnly, Category = "Experimental|RL|Experiment")
	double ElapsedSeconds = 0.0;
};

USTRUCT(BlueprintType)
struct NATIVEDEEPRL_API FRLEvaluationEpisode
{
	GENERATED_BODY()

	UPROPERTY(BlueprintReadOnly, Category = "Experimental|RL|Experiment")
	int32 Index = 0;

	/** Explicit start state, empty for a seeded start. */
	UPROPERTY(BlueprintReadOnly, Category = "Experimental|RL|Experiment")
	TArray<float> StartState;

	UPROPERTY(BlueprintReadOnly, Category = "Experimental|RL|Experiment")
	int32 Steps = 0;

	UPROPERTY(BlueprintReadOnly, Category = "Experimental|RL|Experiment")
	double Return = 0.0;

	UPROPERTY(BlueprintReadOnly, Category = "Experimental|RL|Experiment")
	bool bTerminated = false;

	UPROPERTY(BlueprintReadOnly, Category = "Experimental|RL|Experiment")
	bool bTruncated = false;

	/** The evaluation step cap ended the episode before the environment did. */
	UPROPERTY(BlueprintReadOnly, Category = "Experimental|RL|Experiment")
	bool bCapped = false;

	/** Values produced by the task metrics named in the evaluation config. */
	UPROPERTY(BlueprintReadOnly, Category = "Experimental|RL|Experiment")
	TMap<FName, double> TaskMetrics;

	/** Number of values per step in Trace; 0 when traces are off. */
	UPROPERTY(BlueprintReadOnly, Category = "Experimental|RL|Experiment")
	int32 TraceWidth = 0;

	/** Per step: next observation, action values, reward, terminated, truncated. Only with bSaveTraces. */
	UPROPERTY(BlueprintReadOnly, Category = "Experimental|RL|Experiment")
	TArray<float> Trace;
};

USTRUCT(BlueprintType)
struct NATIVEDEEPRL_API FRLEvaluationBlock
{
	GENERATED_BODY()

	/** Training steps completed when the block ran. */
	UPROPERTY(BlueprintReadOnly, Category = "Experimental|RL|Experiment")
	int32 AtStep = 0;

	UPROPERTY(BlueprintReadOnly, Category = "Experimental|RL|Experiment")
	TArray<FRLEvaluationEpisode> Episodes;

	UPROPERTY(BlueprintReadOnly, Category = "Experimental|RL|Experiment")
	double MeanReturn = 0.0;

	UPROPERTY(BlueprintReadOnly, Category = "Experimental|RL|Experiment")
	double MeanSteps = 0.0;

	UPROPERTY(BlueprintReadOnly, Category = "Experimental|RL|Experiment")
	int32 TerminatedCount = 0;

	UPROPERTY(BlueprintReadOnly, Category = "Experimental|RL|Experiment")
	int32 TruncatedCount = 0;

	/** The saved policy was compared before and after the block and found identical. */
	UPROPERTY(BlueprintReadOnly, Category = "Experimental|RL|Experiment")
	bool bIsolationVerified = false;

	/** Sums of the task metrics over the episodes that produced them, by name. */
	UPROPERTY(BlueprintReadOnly, Category = "Experimental|RL|Experiment")
	TMap<FName, double> TaskMetricSums;

	/** Number of episodes that produced each task metric; a conditional metric can have fewer than the block. */
	UPROPERTY(BlueprintReadOnly, Category = "Experimental|RL|Experiment")
	TMap<FName, int32> TaskMetricCounts;
};

/** Written beside a saved policy so that a later load can check it is given the same model shape. */
USTRUCT()
struct NATIVEDEEPRL_API FRLSavedPolicyInfo
{
	GENERATED_BODY()

	UPROPERTY()
	int32 SchemaVersion = 1;

	UPROPERTY()
	int32 ObservationSize = 0;

	UPROPERTY()
	ERLActionKind ActionKind = ERLActionKind::Discrete;

	/** Action count for a discrete spec, dimension for a continuous box. */
	UPROPERTY()
	int32 ActionSize = 0;

	UPROPERTY()
	int32 Seed = 0;

	UPROPERTY()
	FRLPresetEnvelope Experiment;
};

/**
 * Runs one experiment: a policy built from a native configuration, trained on an environment for an
 * exact budget, with evaluation blocks (Experimental tier).
 *
 * The runner has no dependency on a world, a level or Tick. It is driven by plain calls on the
 * game thread: Initialize, then RunSteps until IsFinished. It never sleeps or waits for wall time,
 * and the size of the RunSteps slices has no influence on the results.
 *
 * One training step is: choose an action (a seeded uniform draw during replay warmup, else the
 * policy), step the environment, validate what it returned, record the transition, then request
 * UpdatesPerStep updates. The stop conditions are checked before every step, so the step budget is
 * never exceeded. An invalid environment output, a refused transition or a failed update stops the
 * run with a message; nothing invalid is recorded.
 *
 * An evaluation block runs on the second environment instance, with the policy in evaluation mode:
 * no exploration, no recorded transition, no update. The training episode in progress is not
 * touched. With bVerifyIsolation the policy is saved before and after the block and the two saved
 * sets must be identical.
 */
UCLASS(BlueprintType)
class NATIVEDEEPRL_API URLExperimentRunner : public UObject
{
	GENERATED_BODY()

public:
	/**
	 * @param InTrainingEnvironment   Object implementing the RL Environment interface.
	 * @param InEvaluationEnvironment A second instance of the same environment; may be null only when
	 *                                the configuration asks for no evaluation.
	 * @return False, with the runner left uninitialized, when anything is refused.
	 */
	bool Initialize(const FRLExperimentConfig& InConfig, int32 InSeed, UObject* InTrainingEnvironment,
		UObject* InEvaluationEnvironment, FString& OutError);

	/**
	 * Executes at most MaxSteps training steps, plus the evaluation blocks that fall due.
	 * @return The number of training steps executed by this call.
	 */
	int32 RunSteps(int32 MaxSteps);

	/** Runs one evaluation block now and returns it without adding it to the run's blocks. */
	bool Evaluate(FRLEvaluationBlock& OutBlock, FString& OutError);

	/** Saves the policy under Saved/Models and a description of its shape beside it. */
	bool SavePolicy(const FString& Prefix, FString& OutError);

	/**
	 * Loads a policy saved by SavePolicy. The saved description must match this run's algorithm,
	 * hidden layers and environment sizes. The load goes into a candidate agent first: on failure the
	 * current policy is unchanged.
	 */
	bool LoadPolicy(const FString& Prefix, FString& OutError);

	/**
	 * Saves the policy to a temporary folder and returns a hash of every saved file (networks,
	 * optimizer state, replay or rollout), then deletes the folder. Two runners in the same learner
	 * state give the same value.
	 */
	bool ComputePolicyFingerprint(FString& OutFingerprint, FString& OutError);

	/** Stops the run without a final evaluation. Reason becomes the stop reason. */
	void RequestStop(const FString& Reason);

	/** Releases external control of both environments. The runner cannot step afterwards. */
	void Shutdown();

	/** Folder under Saved/Models used for the temporary saves of the isolation check. */
	void SetScratchPrefix(const FString& InScratchPrefix) { ScratchPrefix = InScratchPrefix; }

	bool IsInitialized() const { return bInitialized; }
	bool IsFinished() const { return bFinished; }
	bool HasFailed() const { return bFailed; }

	/** "MaxEpisodes", "MaxTotalSteps", "MaxWallClock", "Failed", or the reason given to RequestStop. */
	const FString& GetStopReason() const { return StopReason; }
	const FString& GetLastError() const { return LastError; }
	const FRLRunCounters& GetCounters() const { return Counters; }
	const TArray<FRLEvaluationBlock>& GetEvaluationBlocks() const { return EvaluationBlocks; }
	const TArray<float>& GetTrainingEpisodeReturns() const { return TrainingEpisodeReturns; }
	const TArray<int32>& GetTrainingEpisodeSteps() const { return TrainingEpisodeSteps; }
	/** The explicit evaluation starts in use; empty when evaluation uses seeded starts. */
	const TArray<FRLEvaluationStart>& GetEvaluationStarts() const { return EvaluationStarts; }
	const FRLExperimentConfig& GetConfig() const { return Config; }
	const FRLEnvironmentSpec& GetEnvironmentSpec() const { return EnvironmentSpec; }
	int32 GetSeed() const { return Seed; }
	IRLLearnablePolicy* GetPolicy() const { return BuiltAgent.Policy.Get(); }
	UObject* GetAgent() const { return Agent; }

	/** Suffix of the description file written beside a saved policy. */
	static const TCHAR* GetPolicyInfoSuffix() { return TEXT(".policy.json"); }

private:
	bool StepOnce();
	bool RunDueEvaluation();
	void Finish(const FString& Reason);
	void Fail(const FString& Error);
	bool CheckStop(FString& OutReason) const;
	static bool PrepareEnvironment(UObject* Environment, const TCHAR* Label, const TMap<FName, float>& Parameters,
		FRLEnvironmentSpec& OutSpec, FString& OutError);
	bool RunEvaluationBlock(FRLEvaluationBlock& OutBlock, FString& OutError);
	bool RunEvaluationEpisode(int32 Index, const FRLEvaluationStart* Start, FRLEvaluationEpisode& OutEpisode, FString& OutError);
	bool ChooseAction(const TArray<float>& Observation, bool bAllowWarmup, FRLEnvironmentAction& OutAction, FString& OutError);
	bool HashSavedPolicy(const TCHAR* Tag, FString& OutHash, FString& OutError);
	void DeleteScratch() const;
	FRLSavedPolicyInfo MakePolicyInfo() const;

	UPROPERTY()
	TObjectPtr<UObject> Agent;

	UPROPERTY()
	TObjectPtr<UObject> TrainingEnvironment;

	UPROPERTY()
	TObjectPtr<UObject> EvaluationEnvironment;

	FRLBuiltAgent BuiltAgent;
	FRLExperimentConfig Config;
	/** Explicit evaluation starts: the configured ones or those of the named protocol. */
	TArray<FRLEvaluationStart> EvaluationStarts;
	TSharedPtr<IRLTaskMetrics> TaskMetrics;
	FRLEnvironmentSpec EnvironmentSpec;
	FRLRunCounters Counters;
	TArray<FRLEvaluationBlock> EvaluationBlocks;
	TArray<float> TrainingEpisodeReturns;
	TArray<int32> TrainingEpisodeSteps;
	TArray<float> CurrentObservation;
	FString StopReason;
	FString LastError;
	FString ScratchPrefix;
	double EpisodeReturn = 0.0;
	int32 Seed = 0;
	int32 EpisodeIndex = 0;
	int32 EpisodeSteps = 0;
	int32 NextCheckpointIndex = 0;
	bool bEpisodeActive = false;
	bool bInitialized = false;
	bool bFinished = false;
	bool bFailed = false;
	bool bShutDown = false;
};
