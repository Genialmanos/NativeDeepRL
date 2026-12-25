// Copyright (c) 2026 Génialmanos. See LICENSE.txt.

#pragma once

#include "CoreMinimal.h"
#include "UObject/NoExportTypes.h"
#include "UNeuralNetwork.h" // Network definition.
#include "ReplayBuffer.h"   // Replay-buffer definition.
#include "DeepQLearningAgent.generated.h"

UCLASS(Blueprintable, BlueprintType, Category = "Deep Learning | Reinforcement Learning")
class NATIVEDEEPRL_API UDeepQLearningAgent : public UObject
{
	GENERATED_BODY()

public:
	UDeepQLearningAgent();

	// --- Configuration (Blueprint or C++) ----------------------------------------------------

	/**
	 * Initializes networks, replay memory, and DQL hyperparameters.
	 *
	 * @param NetworkLayerSizes       Every layer size including input and output, for example [102, 128, 64, 4].
	 * @param NetworkActivations      One activation per connection, so NetworkLayerSizes.Num() - 1 entries. The last one must be Linear: DQL targets are unbounded.
	 * @param InOptimizer             Parameter update rule. Adam is the usual choice; SGD ignores the momentum state.
	 * @param InLearningRate          Optimizer step size. Must be strictly positive.
	 * @param InGamma                 Discount factor for future rewards, strictly between 0 and 1.
	 * @param InEpsilonStart          Exploration rate at the first step. Forced to 0 when Noisy Networks are enabled.
	 * @param InEpsilonEnd            Floor below which epsilon never decays.
	 * @param InEpsilonDecay          Multiplier applied to epsilon by each UpdateEpsilon call, in ]0, 1]. Decay is decoupled from TrainAgent.
	 * @param InBatchSize             Transitions sampled per training step.
	 * @param InReplayBufferSize      Replay capacity. Older transitions are overwritten in a circular buffer.
	 * @param InTargetUpdateFrequency Training steps between hard target-network copies. Used only when InTau is 0.
	 * @param InMinExperienceToTrain  Transitions that must be stored before TrainAgent starts updating anything.
	 * @param InWeightInit            Initial weight distribution. He suits ReLU, Xavier suits Tanh and Sigmoid.
	 * @param InLossType              Gradient stabilization. Gradient Clipping bounds each parameter gradient; Huber Loss bounds the output error instead.
	 * @param InGradientClipping      Bound used by InLossType. Also the Huber delta. Ignored when InLossType is No Clipping.
	 * @param InTau                   0 selects periodic hard target updates driven by InTargetUpdateFrequency; a value in ]0, 1[ selects Polyak soft updates on every training step.
	 * @param InUseRewardClipping     Clamps rewards on the way into replay memory, before any n-step aggregation.
	 * @param InRewardClipMin         Lower reward bound when clipping is enabled.
	 * @param InRewardClipMax         Upper reward bound when clipping is enabled.
	 */
	UFUNCTION(BlueprintCallable, Category = "DQL Agent|Setup")
	void InitializeAgent(
		const TArray<int32>& NetworkLayerSizes,
		const TArray<ENNActivationFunction>& NetworkActivations,
		ENNOptimizer InOptimizer = ENNOptimizer::Adam,
		float InLearningRate = 0.001f,
		float InGamma = 0.99f,
		float InEpsilonStart = 1.0f,
		float InEpsilonEnd = 0.1f,
		float InEpsilonDecay = 0.999f,
		int32 InBatchSize = 64,
		int32 InReplayBufferSize = 100000,
		int32 InTargetUpdateFrequency = 100,
		int32 InMinExperienceToTrain = 1000,
		ENNWeightInit InWeightInit = ENNWeightInit::He,
		ENNLossType InLossType = ENNLossType::Gradient_clipping,
		float InGradientClipping = 1.0f,
		float InTau = 0.005f,
		bool InUseRewardClipping = false,
		float InRewardClipMin = -1.0f,
		float InRewardClipMax = 1.0f
	);

	/**
	 * Configures Rainbow extensions in one node. Set structural Dueling, Noisy, and Distributional
	 * options before InitializeAgent; Double DQN, n-step, and PER remain runtime-configurable.
	 * Leaving every pin untouched reproduces classic DQN.
	 *
	 * @param bInUseDoubleDQN            Picks the bootstrap action with the online network and evaluates it with the target network, which reduces Q-value overestimation.
	 * @param bInUseDuelingArchitecture  STRUCTURAL. Decomposes Q into a state value and centred advantages. Read only when the networks are created.
	 * @param bInUseNoisyNetworks        STRUCTURAL. Replaces epsilon-greedy with learned parameter noise; epsilon is then forced to 0 and ignored.
	 * @param bInUseDistributionalRL     STRUCTURAL. Predicts a categorical return distribution per action instead of a scalar Q-value.
	 * @param InNStepReturns             Steps aggregated per stored transition, clamped to 1..16. 1 is classic DQN. Above 1, call NotifyEpisodeEnd on episodes that end without bIsDone. The window is computed when a batch is sampled, not when a step is stored.
	 * @param bInUsePrioritizedReplay    Samples transitions proportionally to their TD error instead of uniformly.
	 * @param InPriorityAlpha            Priority exponent, clamped to 0..1. 0 degenerates to uniform sampling even with PER enabled; 1 is fully proportional.
	 * @param InPriorityBetaStart        Initial importance-sampling correction, clamped to 0..1. 0 applies no bias correction at all.
	 * @param InPriorityBetaIncrement    Added to beta on every training step until it reaches 1. 0 disables annealing and freezes the correction at its starting value.
	 * @param InNoisySigma0              Scale of the initial noise standard deviation. Fortunato et al. use 0.5.
	 * @param InDistributionalAtoms      Support resolution, clamped to 2..501. The C51 paper uses 51.
	 * @param InDistributionalVMin       Lower support bound. Returns outside the support are clamped, so it must cover the real discounted returns, n-step sums included.
	 * @param InDistributionalVMax       Upper support bound. Must be strictly greater than VMin.
	 */
	UFUNCTION(BlueprintCallable, Category = "DQL Agent|Setup")
	void ConfigureRainbow(
		bool bInUseDoubleDQN = false,
		bool bInUseDuelingArchitecture = false,
		bool bInUseNoisyNetworks = false,
		bool bInUseDistributionalRL = false,
		int32 InNStepReturns = 1,
		bool bInUsePrioritizedReplay = false,
		float InPriorityAlpha = 0.6f,
		float InPriorityBetaStart = 0.4f,
		float InPriorityBetaIncrement = 0.0001f,
		float InNoisySigma0 = 0.5f,
		int32 InDistributionalAtoms = 51,
		float InDistributionalVMin = -10.0f,
		float InDistributionalVMax = 10.0f);

	/**
	 * Seeds all agent-owned randomness. Call before InitializeAgent to reproduce initial weights;
	 * derived seeds keep Q, target, and replay streams independent. Environment randomness is separate.
	 */
	UFUNCTION(BlueprintCallable, Category = "DQL Agent|Setup")
	void SetRandomSeed(int32 InSeed);

	/** Seed installed by SetRandomSeed, or zero when unset. */
	UFUNCTION(BlueprintPure, Category = "DQL Agent|Setup")
	int32 GetRandomSeed() const { return RandomSeed; }

	/** Whether the agent uses its seeded stream instead of engine-global randomness. */
	UFUNCTION(BlueprintPure, Category = "DQL Agent|Setup")
	bool IsRandomSeeded() const { return bUseSeededRandom; }

	// --- Interaction (Blueprint or C++) ------------------------------------------------------

	/**
	 * Selects an epsilon-greedy action for the current state.
	 *
	 * @param State                   Observation vector. Its length must equal the network input size, otherwise the call is refused.
	 * @param OutActionProbabilities  Raw Q-values predicted for each action. These are NOT softmax probabilities and do not sum to 1.
	 * @return                        Index of the chosen action, or 0 when the agent is not initialized.
	 */
    UFUNCTION(BlueprintCallable, Category = "DQL Agent|Action")
    int32 SelectAction(const TArray<float>& State, TArray<float>& OutActionProbabilities);

	/**
	 * Stores one environment transition in replay memory.
	 * Transitions with a wrong state size, an out-of-range action or a non-finite reward are rejected.
	 *
	 * @param State      Observation before the action.
	 * @param Action     Action index actually executed. It must be the one returned by SelectAction.
	 * @param Reward     Immediate reward. Clamped here when reward clipping is enabled, before n-step aggregation.
	 * @param NextState  Observation after the action, captured before any map reset.
	 * @param bIsDone    True when this transition ends the episode, which removes the bootstrap term from its target.
	 */
	UFUNCTION(BlueprintCallable, Category = "DQL Agent|Memory")
	void StoreTransition(const TArray<float>& State, int32 Action, float Reward, const TArray<float>& NextState, bool bIsDone);

	/**
	 * Attempts one DQL training step.
	 * Does nothing while replay memory holds fewer than MinExperienceToTrain transitions, while
	 * training is disabled, or on steps skipped by TrainEveryNSteps.
	 *
	 * @return True only when an optimizer update actually ran.
	 */
	UFUNCTION(BlueprintCallable, Category = "DQL Agent|Training")
	bool TrainAgent();

  // --- Debug and control -------------------------------------------------------------------
  /** Epsilon is zero and unused in Noisy Networks mode. */
  UFUNCTION(BlueprintPure, Category = "DQL Agent|Debug")
  float GetEpsilon() const;

  /** Number of steps currently stored in replay memory (n-step windows are computed when a batch is sampled). */
  UFUNCTION(BlueprintPure, Category = "DQL Agent|Memory")
  int32 GetReplayBufferSize() const;

  /** Read-only C++ replay-buffer access for native code and tests. */
  UReplayBuffer* GetReplayBufferPtr() const { return ReplayBuffer; }

  /**
   * Sets epsilon, for example when switching between training and evaluation.
   *
   * @param NewValue Exploration rate, clamped to 0..1. Ignored in Noisy Networks mode, where epsilon stays 0.
   */
  UFUNCTION(BlueprintCallable, Category = "DQL Agent|Debug")
  void SetEpsilon(float NewValue);

  /** Manually decays epsilon; call after each action because this is decoupled from TrainAgent. */
  UFUNCTION(BlueprintCallable, Category = "DQL Agent|Training")
  void UpdateEpsilon();

  /**
   * Switches between training and deterministic evaluation.
   *
   * Evaluation stops learning, forces epsilon to zero and freezes NoisyNet at its mean weights.
   * Zeroing epsilon alone is not enough: a NoisyNet ignores epsilon entirely and explores through
   * weight noise resampled on every action, so it stays stochastic until that noise is disabled.
   * Dueling, C51, Double DQN, PER and n-step need nothing here; the first two are deterministic
   * given the weights and the last three only affect training.
   *
   * Leaving evaluation restores the epsilon that was active when it was entered.
   *
   * Call this after InitializeAgent or LoadAgent, never before: both return the agent to training.
   *
   * @param bInEvaluationMode True freezes the policy for measurement, false resumes training.
   */
  UFUNCTION(BlueprintCallable, Category = "DQL Agent|Training")
  void SetEvaluationMode(bool bInEvaluationMode);

  /** Whether the agent is frozen for deterministic evaluation. */
  UFUNCTION(BlueprintPure, Category = "DQL Agent|Training")
  bool IsEvaluationMode() const { return bEvaluationMode; }

  /** Whether TrainAgent still performs updates. Always false while in evaluation mode. */
  UFUNCTION(BlueprintPure, Category = "DQL Agent|Training")
  bool IsTraining() const { return bTraining; }

  /** Ends the running episode with a Boundary when it ends without bIsDone=true, so n-step returns stop there and keep their bootstrap. */
  UFUNCTION(BlueprintCallable, Category = "DQL Agent|Memory")
  void NotifyEpisodeEnd();

	// --- Rainbow algorithm extensions, disabled by default -----------------------------------

	/** Double DQN selects bootstrap actions online and evaluates them with the target network. */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "DQL Agent|Algorithm")
	bool bUseDoubleDQN = false;

	/** Structural Dueling DQN option; set before InitializeAgent and restored by LoadAgent. */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "DQL Agent|Algorithm")
	bool bUseDuelingArchitecture = false;

	/** Structural factorized Noisy Networks option; replaces epsilon-greedy exploration. */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "DQL Agent|Algorithm")
	bool bUseNoisyNetworks = false;

	/** Sigma0 scale used to initialize Noisy layers. */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "DQL Agent|Algorithm", meta = (EditCondition = "bUseNoisyNetworks", ClampMin = "0.0"))
	float NoisySigma0 = 0.5f;

	/** Number of steps aggregated per replay transition; one selects classic DQN. */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "DQL Agent|Algorithm", meta = (ClampMin = "1", ClampMax = "16"))
	int32 NStepReturns = 1;

	/** Prioritized Experience Replay samples transitions proportionally to TD error. */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "DQL Agent|Algorithm")
	bool bUsePrioritizedReplay = false;

	/** Priority exponent alpha. */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "DQL Agent|Algorithm", meta = (EditCondition = "bUsePrioritizedReplay", ClampMin = "0.0", ClampMax = "1.0"))
	float PriorityAlpha = 0.6f;

	/** Initial importance-sampling beta, annealed toward one. */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "DQL Agent|Algorithm", meta = (EditCondition = "bUsePrioritizedReplay", ClampMin = "0.0", ClampMax = "1.0"))
	float PriorityBetaStart = 0.4f;

	/** Beta increment per training update. */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "DQL Agent|Algorithm", meta = (EditCondition = "bUsePrioritizedReplay", ClampMin = "0.0"))
	float PriorityBetaIncrement = 0.0001f;

	/** Current beta value persisted in the replay sidecar. */
	UPROPERTY(VisibleAnywhere, BlueprintReadOnly, Category = "DQL Agent|Algorithm")
	float CurrentPriorityBeta = 0.4f;

	/** Structural C51 option predicting categorical return distributions per action. */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "DQL Agent|Algorithm")
	bool bUseDistributionalRL = false;

	/** Number of categorical support atoms. */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "DQL Agent|Algorithm", meta = (EditCondition = "bUseDistributionalRL", ClampMin = "2", ClampMax = "501"))
	int32 DistributionalAtoms = 51;

	/** Lower support bound; out-of-range returns are clamped. */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "DQL Agent|Algorithm", meta = (EditCondition = "bUseDistributionalRL"))
	float DistributionalVMin = -10.0f;

	/** Upper support bound. */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "DQL Agent|Algorithm", meta = (EditCondition = "bUseDistributionalRL"))
	float DistributionalVMax = 10.0f;

	/** C51 Bellman projection onto fixed atom support, exposed statically for direct testing. */
	static TArray<float> ProjectCategoricalDistribution(float Reward, float EffectiveGamma, bool bIsTerminal, const TArray<float>& NextActionProbabilities, const TArray<float>& AtomSupport);


  // --- Result logging ----------------------------------------------------------------------
  
  /**
   * Appends one episode result to the experiment CSV, creating it on first use.
   * Columns are Episode, Result, Steps, TotalReward, Epsilon, BufferSize, Comment.
   *
   * @param bWin        Win flag, written as W or L in the Result column.
   * @param Steps       Environment steps in the episode. Read it before any counter reset, otherwise the column is wrong.
   * @param TotalReward Cumulated reward over the episode.
   * @param Comment     Free-form end-of-episode cause such as Bonus, Lava, Repeat or Timeout. Quoted and escaped automatically.
   */
  UFUNCTION(BlueprintCallable, Category = "DQL Agent|Logging")
  void LogEpisodeResult(bool bWin, int32 Steps, float TotalReward, const FString& Comment);
  
  /**
   * Configures the run identifier shared by the CSV, the model and the replay sidecar.
   * The CSV is always created under Saved/Logs, whatever the name given here.
   *
   * @param InExperimentName Free-form name. Spaces and characters invalid in a file name become underscores; an empty name falls back to DQL_Experiment.
   * @param bAppendTimestamp Appends _YYYY.MM.DD-HH.MM.SS. Leave it off when the name already carries one, otherwise it is added twice.
   */
  UFUNCTION(BlueprintCallable, Category = "DQL Agent|Logging")
  void SetExperimentName(const FString& InExperimentName, bool bAppendTimestamp = true);

  /** Sanitized run identifier suitable for SaveAgent. */
  UFUNCTION(BlueprintPure, Category = "DQL Agent|Logging")
  FString GetExperimentRunName() const { return ExperimentRunName; }

  /** Absolute CSV path for the current run. */
  UFUNCTION(BlueprintPure, Category = "DQL Agent|Logging")
  FString GetExperimentLogPath() const { return LogFilePath; }

	/** When enabled, LoadAgent fails if the normalized model path has no replay sidecar. */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "DQL Agent|Persistence")
	bool bRequireReplayOnLoad = false;

	/**
	 * Saves the Q-Network, the optimizer state and, beside it, a replay sidecar holding epsilon,
	 * the training counters and replay memory.
	 *
	 * @param FilePath Path relative to Saved/Models/. A .bin extension is added when missing, and the sidecar becomes <FilePath>.bin.replay.
	 * @return         True only when both the model and its sidecar were written.
	 */
	UFUNCTION(BlueprintCallable, Category = "DQL Agent|Persistence")
	bool SaveAgent(const FString& FilePath);

	/**
	 * Loads the Q-Network from a file and synchronizes the Target Network. Structural options
	 * (Dueling, Noisy, Distributional) are restored from the file. Hyperparameters and the
	 * configured replay capacity are not replaced.
	 *
	 * @param FilePath Path relative to Saved/Models/, with or without the .bin extension. The extensionless name is tried as a fallback for older files.
	 * @return         True when the load succeeds. See bRequireReplayOnLoad for the missing-sidecar case.
	 */
	UFUNCTION(BlueprintCallable, Category = "DQL Agent|Persistence")
	bool LoadAgent(const FString& FilePath);
  
private:
  int64 DiagnosticTrainingCalls = 0;
  int64 DiagnosticUpdates = 0;
  FString DiagnosticBuffer;
  bool bDiagnosticHeaderWritten = false;
  void FlushTrainingDiagnostics();
  FString ExperimentRunName;
  FString LogFilePath;
  int32 EpisodeCounter = 0;
  bool bLogFileInitialized = false;

	/** Saves epsilon, training counters and replay memory beside the model file. */
	bool SaveTrainingState(const FString& FilePath) const;

	/** Restores epsilon, training counters and replay memory. */
	bool LoadTrainingState(const FString& FilePath);


protected:
	// --- Neural networks ---------------------------------------------------------------------
	UPROPERTY(VisibleAnywhere, BlueprintReadOnly, Category = "DQL Agent|Networks")
	TObjectPtr<UNeuralNetwork> QNetwork;

	UPROPERTY(VisibleAnywhere, BlueprintReadOnly, Category = "DQL Agent|Networks")
	TObjectPtr<UNeuralNetwork> TargetNetwork;

	// --- Memory ------------------------------------------------------------------------------
	UPROPERTY(VisibleAnywhere, BlueprintReadOnly, Category = "DQL Agent|Memory")
	TObjectPtr<UReplayBuffer> ReplayBuffer;

	// --- Hyperparameters configured by InitializeAgent --------------------------------------

	UPROPERTY(VisibleAnywhere, BlueprintReadOnly, Category = "DQL Agent|Hyperparameters")
	float LearningRate;

	UPROPERTY(VisibleAnywhere, BlueprintReadOnly, Category = "DQL Agent|Hyperparameters")
	float Gamma; // Facteur d'actualisation

	UPROPERTY(VisibleAnywhere, BlueprintReadOnly, Category = "DQL Agent|Hyperparameters")
	float Epsilon; // Current exploration epsilon.

	UPROPERTY(VisibleAnywhere, BlueprintReadOnly, Category = "DQL Agent|Hyperparameters")
	float EpsilonStart;

	UPROPERTY(VisibleAnywhere, BlueprintReadOnly, Category = "DQL Agent|Hyperparameters")
	float EpsilonEnd;

	UPROPERTY(VisibleAnywhere, BlueprintReadOnly, Category = "DQL Agent|Hyperparameters")
	float EpsilonDecay;

	UPROPERTY(VisibleAnywhere, BlueprintReadOnly, Category = "DQL Agent|Hyperparameters")
	int32 BatchSize;

	UPROPERTY(VisibleAnywhere, BlueprintReadOnly, Category = "DQL Agent|Hyperparameters")
	int32 TargetUpdateFrequency; // In training steps

	UPROPERTY(VisibleAnywhere, BlueprintReadOnly, Category = "DQL Agent|Hyperparameters")
	int32 MinExperienceToTrain;
	
	UPROPERTY(VisibleAnywhere, BlueprintReadOnly, Category = "DQL Agent|Hyperparameters")
	float Tau;
	
	// --- Optional reward clipping ------------------------------------------------------------
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "DQL Agent|Hyperparameters")
	bool bUseRewardClipping = false;
	
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "DQL Agent|Hyperparameters", meta=(EditCondition="bUseRewardClipping"))
	float RewardClipMin = -1.0f;
	
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "DQL Agent|Hyperparameters", meta=(EditCondition="bUseRewardClipping"))
	float RewardClipMax = 1.0f;
	
	// --- Performance -------------------------------------------------------------------------
	/** Training interval in environment steps; every eligible TrainAgent call counts, including replay warm-up calls. */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "DQL Agent|Performance", meta=(ClampMin="1", ClampMax="100"))
	int32 TrainEveryNSteps = 1;
	
	/** Internal training-interval counter. */
	UPROPERTY(VisibleAnywhere, BlueprintReadOnly, Category = "DQL Agent|Performance")
	int32 StepsSinceLastTrain = 0;

	// --- Internal state ----------------------------------------------------------------------
	UPROPERTY()
	int32 TrainingStepsCounter = 0; // Target-network update counter.

	UPROPERTY()
	bool bIsInitialized = false;

  // --- Training control and logs -----------------------------------------------------------

  /** Enables or disables training from Blueprint ticks. */
  UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "DQL Agent|Training")
  bool bTraining = true;

  /** Runtime evaluation switch owned by SetEvaluationMode; deliberately not serialized. */
  bool bEvaluationMode = false;

  /** Epsilon captured on entering evaluation, restored on leaving it. */
  float EpsilonBeforeEvaluation = 0.0f;

  /** Enables detailed per-step logging. */
  UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "DQL Agent|Debug")
  bool bLogStepInfo = false;

	// --- Internal functions ------------------------------------------------------------------

	/** Hard-updates target weights and returns false on structural mismatch. */
	bool UpdateTargetNetwork();
	
	/** Soft-updates target weights. */
	void SoftUpdateTargetNetwork();

	/** Updates epsilon. */
	void DecayEpsilon();

	/** Uniform draw in [0, 1), using the seeded stream when available. */
	float RandUnit();

	/** Uniform integer draw in [Min, Max], using the seeded stream when available. */
	int32 RandIntRange(int32 Min, int32 Max);

	// --- Random source -----------------------------------------------------------------------

	/** Agent-owned epsilon-greedy random stream. */
	FRandomStream RandomStream;

	/** Seed installed by SetRandomSeed. */
	int32 RandomSeed = 0;

	/** True after a seed is installed. */
	bool bUseSeededRandom = false;

	friend class FDeepRLTrainEveryNStepsTest;

};
