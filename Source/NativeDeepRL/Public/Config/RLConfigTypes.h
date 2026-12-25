// Copyright (c) 2026 Génialmanos. See LICENSE.txt.

#pragma once

#include "CoreMinimal.h"
#include "UNeuralNetwork.h" // ENNActivationFunction, ENNOptimizer, ENNWeightInit, ENNLossType
#include "RLConfigTypes.generated.h"

/**
 * Native experiment configuration (extension contract 7, Experimental tier).
 *
 * This is the subset of contract 7 that a native campaign row needs. The structs are the source of
 * truth for native campaigns; the User Defined Structs of the demo content and the Grid World
 * campaign path are not affected. Adding a property later is additive: existing JSON files and
 * Blueprints take the new property's default.
 *
 * Defaults are the configuration of the recorded cart-pole studies (two 64-unit Leaky ReLU hidden
 * layers, Adam, replay capacity 100000, warmup 1000), not the default arguments of the agents'
 * InitializeAgent functions. See Docs/UserGuide/Algorithms.md, "Starting settings versus measured
 * settings". Validation is in Config/RLConfigValidation.h; it never changes a value.
 */

UENUM(BlueprintType)
enum class ERLAlgorithm : uint8
{
	/** Deep Q-Learning with the optional Rainbow extensions. Discrete actions. */
	DQN UMETA(DisplayName = "DQN"),
	DDPG UMETA(DisplayName = "DDPG"),
	TD3 UMETA(DisplayName = "TD3"),
	SAC UMETA(DisplayName = "SAC"),
	PPO UMETA(DisplayName = "PPO"),
};

/**
 * Hidden part of a dense network. Input and output sizes come from the environment, and each
 * algorithm fixes its own output activation (DQN Linear; DDPG and TD3 actor Tanh, critic Linear;
 * SAC and PPO Linear), so neither is configurable here.
 */
USTRUCT(BlueprintType)
struct NATIVEDEEPRL_API FRLNetworkSpec
{
	GENERATED_BODY()

	/** Units of each hidden layer, input side first. At least one layer. */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Experimental|RL|Config")
	TArray<int32> HiddenLayerSizes = { 64, 64 };

	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Experimental|RL|Config")
	ENNActivationFunction HiddenActivation = ENNActivationFunction::Leaky_relu;

	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Experimental|RL|Config")
	ENNOptimizer Optimizer = ENNOptimizer::Adam;
};

USTRUCT(BlueprintType)
struct NATIVEDEEPRL_API FRLCommonConfig
{
	GENERATED_BODY()

	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Experimental|RL|Config")
	ERLAlgorithm Algorithm = ERLAlgorithm::SAC;

	/** Update requests made after each recorded environment step. */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Experimental|RL|Config", meta = (ClampMin = "1", ClampMax = "1000"))
	int32 UpdatesPerStep = 1;
};

/**
 * When a training run stops. A limit of 0 disables its criterion; at least one of the supported
 * criteria must be active. MaxWin and MaxLose mirror the legacy configuration and are refused by
 * validation: native environments report no win or loss.
 */
USTRUCT(BlueprintType)
struct NATIVEDEEPRL_API FRLStopConditions
{
	GENERATED_BODY()

	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Experimental|RL|Config", meta = (ClampMin = "0"))
	int32 MaxEpisodes = 0;

	/** Exact training budget in environment steps; a run never executes more. */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Experimental|RL|Config", meta = (ClampMin = "0"))
	int32 MaxTotalSteps = 50000;

	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Experimental|RL|Config", meta = (ClampMin = "0"))
	int32 MaxWin = 0;

	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Experimental|RL|Config", meta = (ClampMin = "0"))
	int32 MaxLose = 0;

	/** Wall-clock limit in seconds. A run stopped by it is not reproducible. */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Experimental|RL|Config", meta = (ClampMin = "0.0"))
	float MaxWallClockSeconds = 0.0f;
};

/** One explicit start state of an evaluation episode, in the environment's own state layout. */
USTRUCT(BlueprintType)
struct NATIVEDEEPRL_API FRLEvaluationStart
{
	GENERATED_BODY()

	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Experimental|RL|Config")
	TArray<float> State;
};

/**
 * Evaluation blocks of a run. A block runs one episode per start, without exploration, recording or
 * updates. The starts come from, in this order: StartStates, the named Protocol, or EpisodeCount
 * seeded resets (seed EvaluationSeed + episode index).
 */
USTRUCT(BlueprintType)
struct NATIVEDEEPRL_API FRLEvaluationConfig
{
	GENERATED_BODY()

	/** Training step counts at which a block runs, strictly increasing. 0 evaluates the untrained policy. */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Experimental|RL|Config")
	TArray<int32> CheckpointSteps;

	/** Runs a block when training stops, unless a checkpoint already ran at that step count. */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Experimental|RL|Config")
	bool bEvaluateAtEnd = true;

	/** Explicit start states. Needs an environment that supports explicit-state resets. */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Experimental|RL|Config")
	TArray<FRLEvaluationStart> StartStates;

	/** Name of a registered start-state protocol, for example CartPoleSwingUp12. Exclusive with StartStates. */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Experimental|RL|Config")
	FName Protocol;

	/** Episodes per block when neither StartStates nor Protocol is given. */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Experimental|RL|Config", meta = (ClampMin = "0"))
	int32 EpisodeCount = 10;

	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Experimental|RL|Config")
	int32 EvaluationSeed = 20261006;

	/** Step cap per evaluation episode; 0 leaves the environment's own limit. */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Experimental|RL|Config", meta = (ClampMin = "0"))
	int32 MaxStepsPerEpisode = 0;

	/** Name of registered task metrics, for example CartPole. None keeps the generic metrics only. */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Experimental|RL|Config")
	FName TaskMetrics;

	/** Compares the saved policy before and after each block and fails the run on a difference. */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Experimental|RL|Config")
	bool bVerifyIsolation = true;

	/** Writes every evaluation step to the result file. Large. */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Experimental|RL|Config")
	bool bSaveTraces = false;
};

/** Which environment a run uses and its named settings. */
USTRUCT(BlueprintType)
struct NATIVEDEEPRL_API FRLEnvironmentConfig
{
	GENERATED_BODY()

	/**
	 * Class implementing the environment interface: a Blueprint class path such as
	 * /Plugin/Folder/BP_Environment.BP_Environment_C, or a native one such as /Script/Module.Class.
	 */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Experimental|RL|Config")
	FString ClassPath;

	/** Named settings handed to the environment before the run. Unknown names are the environment's to refuse. */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Experimental|RL|Config")
	TMap<FName, float> Parameters;
};

USTRUCT(BlueprintType)
struct NATIVEDEEPRL_API FRLDQNConfig
{
	GENERATED_BODY()

	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Experimental|RL|Config")
	FRLNetworkSpec Network;

	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Experimental|RL|Config")
	ENNWeightInit WeightInit = ENNWeightInit::He;

	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Experimental|RL|Config")
	ENNLossType LossType = ENNLossType::Gradient_clipping;

	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Experimental|RL|Config")
	float GradientClipping = 1.0f;

	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Experimental|RL|Config")
	float LearningRate = 0.001f;

	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Experimental|RL|Config")
	float Gamma = 0.99f;

	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Experimental|RL|Config")
	float EpsilonStart = 1.0f;

	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Experimental|RL|Config")
	float EpsilonEnd = 0.05f;

	/** Multiplier applied to epsilon after each recorded training step. */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Experimental|RL|Config")
	float EpsilonDecay = 0.9999f;

	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Experimental|RL|Config")
	int32 BatchSize = 64;

	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Experimental|RL|Config")
	int32 ReplayBufferSize = 100000;

	/** Successful updates between hard target copies; used when Tau is 0. */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Experimental|RL|Config")
	int32 TargetUpdateFrequency = 100;

	/** Stored steps required before the first update. */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Experimental|RL|Config")
	int32 MinExperienceToTrain = 1000;

	/** Soft target update rate; 0 selects hard copies every TargetUpdateFrequency updates. */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Experimental|RL|Config")
	float Tau = 0.005f;

	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Experimental|RL|Config")
	bool bUseRewardClipping = false;

	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Experimental|RL|Config")
	float RewardClipMin = -1.0f;

	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Experimental|RL|Config")
	float RewardClipMax = 1.0f;

	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Experimental|RL|Config")
	int32 TrainEveryNSteps = 1;

	// Rainbow extensions; all off with NStepReturns 1 is plain DQN.

	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Experimental|RL|Config|Rainbow")
	bool bUseDoubleDQN = false;

	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Experimental|RL|Config|Rainbow")
	bool bUseDuelingArchitecture = false;

	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Experimental|RL|Config|Rainbow")
	bool bUseNoisyNetworks = false;

	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Experimental|RL|Config|Rainbow")
	bool bUseDistributionalRL = false;

	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Experimental|RL|Config|Rainbow")
	int32 NStepReturns = 1;

	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Experimental|RL|Config|Rainbow")
	bool bUsePrioritizedReplay = false;

	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Experimental|RL|Config|Rainbow")
	float PriorityAlpha = 0.6f;

	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Experimental|RL|Config|Rainbow")
	float PriorityBetaStart = 0.4f;

	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Experimental|RL|Config|Rainbow")
	float PriorityBetaIncrement = 0.0001f;

	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Experimental|RL|Config|Rainbow")
	float NoisySigma0 = 0.5f;

	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Experimental|RL|Config|Rainbow")
	int32 DistributionalAtoms = 51;

	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Experimental|RL|Config|Rainbow")
	float DistributionalVMin = -10.0f;

	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Experimental|RL|Config|Rainbow")
	float DistributionalVMax = 10.0f;
};

USTRUCT(BlueprintType)
struct NATIVEDEEPRL_API FRLDDPGConfig
{
	GENERATED_BODY()

	/** Hidden layers of both the actor and the critic. */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Experimental|RL|Config")
	FRLNetworkSpec Network;

	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Experimental|RL|Config")
	float ActorLearningRate = 0.0001f;

	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Experimental|RL|Config")
	float CriticLearningRate = 0.001f;

	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Experimental|RL|Config")
	float Gamma = 0.99f;

	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Experimental|RL|Config")
	float Tau = 0.005f;

	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Experimental|RL|Config")
	int32 BatchSize = 64;

	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Experimental|RL|Config")
	int32 ReplayBufferSize = 100000;

	/** Stored steps required before the first update (the agent's MinExperienceToTrain). */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Experimental|RL|Config")
	int32 WarmupSteps = 1000;

	/** During warmup the runner draws seeded uniform actions instead of asking the policy. */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Experimental|RL|Config")
	bool bUniformWarmupActions = true;

	/** Standard deviation of the Gaussian behavior noise, in normalized action space. */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Experimental|RL|Config")
	float ExplorationNoise = 0.1f;
};

USTRUCT(BlueprintType)
struct NATIVEDEEPRL_API FRLTD3Config : public FRLDDPGConfig
{
	GENERATED_BODY()

	/** Standard deviation of the target smoothing noise, in normalized action space. */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Experimental|RL|Config")
	float TargetPolicyNoise = 0.2f;

	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Experimental|RL|Config")
	float TargetNoiseClip = 0.5f;

	/** Critic updates between two actor and target updates. */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Experimental|RL|Config")
	int32 PolicyDelay = 2;
};

USTRUCT(BlueprintType)
struct NATIVEDEEPRL_API FRLSACConfig
{
	GENERATED_BODY()

	/** Hidden layers of the actor and of both critics. */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Experimental|RL|Config")
	FRLNetworkSpec Network;

	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Experimental|RL|Config")
	float ActorLearningRate = 0.0003f;

	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Experimental|RL|Config")
	float CriticLearningRate = 0.0003f;

	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Experimental|RL|Config")
	float AlphaLearningRate = 0.0003f;

	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Experimental|RL|Config")
	float Gamma = 0.99f;

	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Experimental|RL|Config")
	float Tau = 0.005f;

	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Experimental|RL|Config")
	int32 BatchSize = 64;

	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Experimental|RL|Config")
	int32 ReplayBufferSize = 100000;

	/** Stored steps required before the first update (the agent's MinExperienceToTrain). */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Experimental|RL|Config")
	int32 WarmupSteps = 1000;

	/** During warmup the runner draws seeded uniform actions instead of asking the policy. */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Experimental|RL|Config")
	bool bUniformWarmupActions = true;

	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Experimental|RL|Config")
	float InitialAlpha = 0.2f;

	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Experimental|RL|Config")
	bool bAutoTuneEntropy = true;

	/** Uses minus the action dimension as target entropy and ignores TargetEntropy. */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Experimental|RL|Config")
	bool bUseDefaultTargetEntropy = true;

	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Experimental|RL|Config")
	float TargetEntropy = -1.0f;

	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Experimental|RL|Config")
	float LogStdMin = -5.0f;

	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Experimental|RL|Config")
	float LogStdMax = 1.0f;
};

USTRUCT(BlueprintType)
struct NATIVEDEEPRL_API FRLPPOConfig
{
	GENERATED_BODY()

	/** Hidden layers of the actor and of the value network. */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Experimental|RL|Config")
	FRLNetworkSpec Network;

	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Experimental|RL|Config")
	float ActorLearningRate = 0.0003f;

	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Experimental|RL|Config")
	float ValueLearningRate = 0.0003f;

	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Experimental|RL|Config")
	float Gamma = 0.99f;

	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Experimental|RL|Config")
	float GaeLambda = 0.95f;

	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Experimental|RL|Config")
	float ClipEpsilon = 0.2f;

	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Experimental|RL|Config")
	float EntropyCoefficient = 0.0f;

	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Experimental|RL|Config")
	float ValueLossCoefficient = 0.5f;

	/** Transitions collected before each update. */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Experimental|RL|Config")
	int32 RolloutSize = 512;

	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Experimental|RL|Config")
	int32 MinibatchSize = 64;

	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Experimental|RL|Config")
	int32 UpdateEpochs = 10;

	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Experimental|RL|Config")
	float LogStdMin = -5.0f;

	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Experimental|RL|Config")
	float LogStdMax = 1.0f;
};

/**
 * One complete experiment: what to train, on what, for how long and how to evaluate it. Only the
 * settings of the algorithm named in Common are used and validated.
 */
USTRUCT(BlueprintType)
struct NATIVEDEEPRL_API FRLExperimentConfig
{
	GENERATED_BODY()

	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Experimental|RL|Config")
	FRLCommonConfig Common;

	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Experimental|RL|Config")
	FRLStopConditions Stop;

	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Experimental|RL|Config")
	FRLEvaluationConfig Evaluation;

	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Experimental|RL|Config")
	FRLEnvironmentConfig Environment;

	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Experimental|RL|Config", meta = (DisplayName = "DQN"))
	FRLDQNConfig Dqn;

	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Experimental|RL|Config", meta = (DisplayName = "DDPG"))
	FRLDDPGConfig Ddpg;

	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Experimental|RL|Config", meta = (DisplayName = "TD3"))
	FRLTD3Config Td3;

	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Experimental|RL|Config", meta = (DisplayName = "SAC"))
	FRLSACConfig Sac;

	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Experimental|RL|Config", meta = (DisplayName = "PPO"))
	FRLPPOConfig Ppo;
};
