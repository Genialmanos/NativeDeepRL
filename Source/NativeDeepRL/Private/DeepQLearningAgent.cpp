// Copyright (c) 2026 Génialmanos. See LICENSE.txt.

#include "DeepQLearningAgent.h"
#include "RLTrainingDiagnostics.h"
#include "NativeDeepRL.h"
#include "IO/RLPathPolicy.h"
#include "Math/UnrealMathUtility.h" // FMath::FRand and Max.
#include "Containers/UnrealString.h" // FString::Printf.
#include "Logging/LogMacros.h"
#include "Misc/FileHelper.h"
#include "Misc/Paths.h"
#include "HAL/PlatformFileManager.h"
#include "Serialization/BufferArchive.h"
#include "Serialization/MemoryReader.h"

namespace
{
	constexpr uint32 TrainingStateMagic = 0x44514C52; // DQLR
	// v1 and v2 embedded the old per-transition replay payload (legacy, its replay is ignored); v3 embeds a DRLX container.
	constexpr int32 TrainingStateVersion = 3;
	constexpr int32 MaxLegacyTrainingStateVersion = 2;
	constexpr int32 MinSupportedTrainingStateVersion = 1;
	constexpr int32 MaxRunNameLength = 80;

	FString NormalizeModelFilePath(const FString& ModelFilePath)
	{
		return ModelFilePath.EndsWith(TEXT(".bin"), ESearchCase::IgnoreCase)
			? ModelFilePath
			: ModelFilePath + TEXT(".bin");
	}

	// Both helpers resolve through the shared path policy and return an empty string for a rejected
	// path, which no file operation can open.
	FString GetModelFullPath(const FString& ModelFilePath)
	{
		FString FullPath;
		FString PathError;
		RLPathPolicy::ResolveUnderRoot(RLPathPolicy::ERoot::SavedModels, ModelFilePath, FullPath, PathError);
		return FullPath;
	}

	FString GetTrainingStatePath(const FString& ModelFilePath)
	{
		FString FullPath;
		FString PathError;
		RLPathPolicy::ResolvePrefixedFile(RLPathPolicy::ERoot::SavedModels, ModelFilePath, TEXT(".replay"),
			FullPath, PathError);
		return FullPath;
	}

	FString EscapeCsvComment(const FString& Comment)
	{
		FString Escaped = Comment;
		Escaped.ReplaceInline(TEXT("\r"), TEXT(" "));
		Escaped.ReplaceInline(TEXT("\n"), TEXT(" "));
		Escaped.ReplaceInline(TEXT("\""), TEXT("\"\""));
		return FString::Printf(TEXT("\"%s\""), *Escaped);
	}
}

UDeepQLearningAgent::UDeepQLearningAgent()
{
	// Initialize pointers and defaults.
	QNetwork = nullptr;
	TargetNetwork = nullptr;
	ReplayBuffer = nullptr;
	LearningRate = 0.001f;
	Gamma = 0.99f;
	Epsilon = 1.0f;
	EpsilonStart = 1.0f;
	EpsilonEnd = 0.1f;
	EpsilonDecay = 0.999f;
	BatchSize = 64;
	TargetUpdateFrequency = 100;
	MinExperienceToTrain = 1000;
	TrainingStepsCounter = 0;
	bIsInitialized = false;
    bTraining = true;
    bEvaluationMode = false;
    EpsilonBeforeEvaluation = 0.0f;
    bLogStepInfo = false;
	TrainEveryNSteps = 1;
	StepsSinceLastTrain = 0;
	EpisodeCounter = 0;
	bLogFileInitialized = false;
}

void UDeepQLearningAgent::InitializeAgent(
	const TArray<int32>& NetworkLayerSizes,
	const TArray<ENNActivationFunction>& NetworkActivations,
	ENNOptimizer InOptimizer,
	float InLearningRate,
	float InGamma,
	float InEpsilonStart,
	float InEpsilonEnd,
	float InEpsilonDecay,
	int32 InBatchSize,
	int32 InReplayBufferSize,
	int32 InTargetUpdateFrequency,
	int32 InMinExperienceToTrain,
	ENNWeightInit InWeightInit,
	ENNLossType InLossType,
	float InGradientClipping,
	float InTau,
	bool InUseRewardClipping,
	float InRewardClipMin,
	float InRewardClipMax)
{
	FlushTrainingDiagnostics();
	DiagnosticTrainingCalls = 0;
	DiagnosticUpdates = 0;
	UE_LOG(LogDeepRL, Log, TEXT("Initializing DQL Agent..."));

	// --- Parameter validation ----------------------------------------------------------------
    if (NetworkLayerSizes.Num() < 2 || NetworkActivations.Num() != NetworkLayerSizes.Num() - 1)
    {
        UE_LOG(LogDeepRL, Error, TEXT("InitializeAgent: Invalid network configuration provided (wrong number of layer)."));
        bIsInitialized = false;
        return;
    }
    // Reject invalid layer sizes before CreateNeuralNetwork can leave an empty network.
    for (int32 LayerIndex = 0; LayerIndex < NetworkLayerSizes.Num(); ++LayerIndex)
    {
        if (NetworkLayerSizes[LayerIndex] <= 0)
        {
            UE_LOG(LogDeepRL, Error, TEXT("InitializeAgent: Layer %d has a non-positive size (%d). Layer sizes must all be > 0. Received: %s"),
                LayerIndex, NetworkLayerSizes[LayerIndex], *FString::JoinBy(NetworkLayerSizes, TEXT(", "), [](int32 Value) { return FString::FromInt(Value); }));
            bIsInitialized = false;
            return;
        }
    }
    if (InLearningRate <= 0 || InGamma <= 0 || InGamma >= 1 || InEpsilonStart < InEpsilonEnd || InEpsilonDecay <= 0 || InEpsilonDecay > 1 || InBatchSize <= 0 || InReplayBufferSize <= 0 || InTargetUpdateFrequency <= 0 || InMinExperienceToTrain < 0)
    {
        UE_LOG(LogDeepRL, Error, TEXT("InitializeAgent: Invalid hyperparameter values provided (wrong value for a parameter)."));
        bIsInitialized = false;
        return;
    }
     if (InReplayBufferSize < InBatchSize || InMinExperienceToTrain < InBatchSize)
    {
        UE_LOG(LogDeepRL, Warning, TEXT("InitializeAgent: Replay buffer size or MinExperienceToTrain is smaller than BatchSize. Ensure enough samples can be stored before training."));
        // Warn without aborting initialization.
    }
    if (NetworkActivations.Last() != ENNActivationFunction::Linear)
    {
        // DQL targets are unbounded, so a bounded output activation commonly prevents convergence.
        UE_LOG(LogDeepRL, Warning, TEXT("InitializeAgent: Output activation is not Linear. Q-value targets are unbounded, so a bounded output activation usually breaks DQL convergence."));
    }


	// --- Hyperparameter storage ---------------------------------------------------------------
	LearningRate = InLearningRate;
	Gamma = InGamma;
	EpsilonStart = InEpsilonStart;
	Epsilon = InEpsilonStart; // Start at EpsilonStart.
	EpsilonEnd = InEpsilonEnd;
	EpsilonDecay = InEpsilonDecay;
	BatchSize = InBatchSize;
	TargetUpdateFrequency = InTargetUpdateFrequency;
	MinExperienceToTrain = InMinExperienceToTrain;
	Tau = InTau;
	bUseRewardClipping = InUseRewardClipping;
	RewardClipMin = InRewardClipMin;
	RewardClipMax = InRewardClipMax;
	if (bUseNoisyNetworks)
	{
		if (!FMath::IsFinite(NoisySigma0) || NoisySigma0 < 0.0f)
		{
			NoisySigma0 = 0.5f;
		}
		Epsilon = 0.0f;
		UE_LOG(LogDeepRL, Warning, TEXT("InitializeAgent: Noisy Networks enabled; epsilon-greedy is disabled and epsilon is forced to 0."));
	}
	if (bUseDistributionalRL)
	{
		DistributionalAtoms = FMath::Clamp(DistributionalAtoms, 2, 501);
		if (!FMath::IsFinite(DistributionalVMin) || !FMath::IsFinite(DistributionalVMax) || DistributionalVMax <= DistributionalVMin)
		{
			UE_LOG(LogDeepRL, Warning, TEXT("InitializeAgent: Invalid distributional support [VMin, VMax]. Falling back to [-10, 10]."));
			DistributionalVMin = -10.0f;
			DistributionalVMax = 10.0f;
		}
		// Actual accumulated returns, including n-step returns, must fit in the support.
		UE_LOG(LogDeepRL, Log, TEXT("InitializeAgent: Distributional RL (C51) enabled: %d atoms on [%.2f, %.2f]. Returns outside this range are clamped."),
			DistributionalAtoms, DistributionalVMin, DistributionalVMax);
	}

	// --- Component creation ------------------------------------------------------------------
	// Structural Q-Network options are consumed here and must be set before InitializeAgent.
	QNetwork = NewObject<UNeuralNetwork>(this, TEXT("QNetwork"));
	// Install derived seeds before creation because CreateNeuralNetworkEx draws initial weights.
	if (bUseSeededRandom)
	{
		QNetwork->SetRandomSeed(RandomSeed + 1);
	}
	QNetwork->CreateNeuralNetworkEx(NetworkLayerSizes.Num(), NetworkLayerSizes, NetworkActivations, InOptimizer, InWeightInit, InLossType,
		InGradientClipping, bUseDuelingArchitecture, bUseNoisyNetworks, NoisySigma0,
		bUseDistributionalRL, DistributionalAtoms, DistributionalVMin, DistributionalVMax);

	// Target network.
	TargetNetwork = NewObject<UNeuralNetwork>(this, TEXT("TargetNetwork"));
	if (bUseSeededRandom)
	{
		TargetNetwork->SetRandomSeed(RandomSeed + 2);
	}
	TargetNetwork->CreateNeuralNetworkEx(NetworkLayerSizes.Num(), NetworkLayerSizes, NetworkActivations, InOptimizer, InWeightInit, InLossType,
		InGradientClipping, bUseDuelingArchitecture, bUseNoisyNetworks, NoisySigma0,
		bUseDistributionalRL, DistributionalAtoms, DistributionalVMin, DistributionalVMax);

	// Replay buffer.
	ReplayBuffer = NewObject<UReplayBuffer>(this, TEXT("ReplayBuffer"));
	if (bUseSeededRandom)
	{
		ReplayBuffer->SetRandomSeed(RandomSeed + 3);
	}
	ReplayBuffer->InitializeBuffer(InReplayBufferSize);
	{
		FString LayoutError;
		if (!ReplayBuffer->ConfigureLayout(QNetwork->GetInputLayerSize(), QNetwork->GetOutputLayerSize(), LayoutError))
		{
			UE_LOG(LogDeepRL, Error, TEXT("InitializeAgent: Cannot create the replay memory (%s)."), *LayoutError);
			bIsInitialized = false;
			return;
		}
	}
	ReplayBuffer->GetStore().SetPriorityAlpha(PriorityAlpha);

	// --- Initial synchronization --------------------------------------------------------------
	UpdateTargetNetwork(); // Copy initial Q parameters to the target.

	TrainingStepsCounter = 0;
	CurrentPriorityBeta = FMath::Clamp(PriorityBetaStart, 0.0f, 1.0f);
	bIsInitialized = true;
	UE_LOG(LogDeepRL, Log, TEXT("DQL Agent Initialized Successfully."));
	UE_LOG(LogDeepRL, Log, TEXT("  Input Size: %d, Output Size: %d"), NetworkLayerSizes[0], NetworkLayerSizes.Last());
    UE_LOG(LogDeepRL, Log, TEXT("  Hyperparameters: LR=%.4f, Gamma=%.2f, Epsilon=%.2f->%.2f (Decay: %.4f), Batch=%d, Buffer=%d, TargetUpdate=%d, MinExp=%d"),
            LearningRate, Gamma, EpsilonStart, EpsilonEnd, EpsilonDecay, BatchSize, InReplayBufferSize, TargetUpdateFrequency, MinExperienceToTrain);

}

void UDeepQLearningAgent::ConfigureRainbow(
	bool bInUseDoubleDQN,
	bool bInUseDuelingArchitecture,
	bool bInUseNoisyNetworks,
	bool bInUseDistributionalRL,
	int32 InNStepReturns,
	bool bInUsePrioritizedReplay,
	float InPriorityAlpha,
	float InPriorityBetaStart,
	float InPriorityBetaIncrement,
	float InNoisySigma0,
	int32 InDistributionalAtoms,
	float InDistributionalVMin,
	float InDistributionalVMax)
{
	bUseDoubleDQN = bInUseDoubleDQN;
	bUseDuelingArchitecture = bInUseDuelingArchitecture;
	bUseNoisyNetworks = bInUseNoisyNetworks;
	bUseDistributionalRL = bInUseDistributionalRL;
	NStepReturns = FMath::Clamp(InNStepReturns, 1, 16);
	bUsePrioritizedReplay = bInUsePrioritizedReplay;
	PriorityAlpha = FMath::Clamp(InPriorityAlpha, 0.0f, 1.0f);
	PriorityBetaStart = FMath::Clamp(InPriorityBetaStart, 0.0f, 1.0f);
	PriorityBetaIncrement = FMath::Max(0.0f, InPriorityBetaIncrement);
	NoisySigma0 = (FMath::IsFinite(InNoisySigma0) && InNoisySigma0 >= 0.0f) ? InNoisySigma0 : 0.5f;
	DistributionalAtoms = FMath::Clamp(InDistributionalAtoms, 2, 501);
	DistributionalVMin = InDistributionalVMin;
	DistributionalVMax = InDistributionalVMax;
	// InitializeAgent performs detailed support and consistency validation after this call.

	if (bIsInitialized)
	{
		// Existing networks accept only runtime Double DQN, n-step, and PER changes immediately.
		UE_LOG(LogDeepRL, Warning, TEXT("ConfigureRainbow: called after InitializeAgent. Structural options (Dueling/Noisy/Distributional) will only apply on the next InitializeAgent or LoadAgent; runtime options (Double DQN, n-step, PER) are applied immediately."));
	}
}

int32 UDeepQLearningAgent::SelectAction(const TArray<float>& State, TArray<float>& OutActionProbabilities)
{
    OutActionProbabilities.Empty();
    if (!bIsInitialized || !QNetwork)
	{
		UE_LOG(LogDeepRL, Error, TEXT("SelectAction: Agent not initialized."));
		return 0; // Return the default action index.
	}

    // Expose raw predicted Q-values to Blueprint; these are not softmax probabilities.
	// Evaluation keeps the frozen zero noise installed by SetEvaluationMode, so it must not redraw.
	if (QNetwork->IsNoisy() && !bEvaluationMode)
	{
		QNetwork->ResampleNoise();
	}

    TArray<float> QValues = QNetwork->Predict(State);
    if (QValues.IsEmpty())
    {
        UE_LOG(LogDeepRL, Error, TEXT("SelectAction: Network returned empty output."));
        return 0;
    }
    OutActionProbabilities = QValues; // Return raw network Q-values.

    // Epsilon-greedy policy.
	// Frozen inference must not advance the exploration stream, even when epsilon is zero.
	if (!bEvaluationMode && !QNetwork->IsNoisy() && RandUnit() < Epsilon)
	{
		// Exploration selects a random action.
        const int32 RandomAction = RandIntRange(0, QValues.Num() - 1);
        if (bLogStepInfo)
        {
            UE_LOG(LogDeepRL, Verbose, TEXT("[DQL] action=random(%d), epsilon=%.4f"), RandomAction, Epsilon);
        }
        return RandomAction;
	}
	else
	{
        int32 BestAction = 0;
        float MaxQValue = QValues[0];
		for (int32 i = 1; i < QValues.Num(); ++i)
		{
			if (QValues[i] > MaxQValue)
			{
				MaxQValue = QValues[i];
				BestAction = i;
			}
		}
        if (bLogStepInfo)
        {
            FString QStr;
            for (int32 i = 0; i < QValues.Num(); ++i)
            {
                QStr += FString::Printf(TEXT("%.3f%s"), QValues[i], (i + 1 < QValues.Num() ? TEXT(", ") : TEXT("")));
            }
            UE_LOG(LogDeepRL, Verbose, TEXT("[DQL] action=greedy(%d), epsilon=%.4f, q=[%s]"), BestAction, Epsilon, *QStr);
        }
		return BestAction;
	}
}

void UDeepQLearningAgent::StoreTransition(const TArray<float>& State, int32 Action, float Reward, const TArray<float>& NextState, bool bIsDone)
{
	if (!bIsInitialized || !ReplayBuffer)
	{
		UE_LOG(LogDeepRL, Warning, TEXT("StoreTransition: Agent or ReplayBuffer not initialized."));
		return;
	}

	// Reject invalid transitions before they can contaminate replay memory.
	if (!FMath::IsFinite(Reward))
	{
		UE_LOG(LogDeepRL, Warning, TEXT("StoreTransition: Non-finite reward (%f) rejected."), Reward);
		return;
	}

	const int32 ExpectedStateSize = QNetwork ? QNetwork->GetInputLayerSize() : 0;
	if (ExpectedStateSize > 0 && (State.Num() != ExpectedStateSize || NextState.Num() != ExpectedStateSize))
	{
		UE_LOG(LogDeepRL, Warning, TEXT("StoreTransition: State/NextState size mismatch (expected %d, got %d/%d). Transition rejected."),
			ExpectedStateSize, State.Num(), NextState.Num());
		return;
	}

	const int32 NumActions = QNetwork ? QNetwork->GetOutputLayerSize() : 0;
	if (NumActions > 0 && (Action < 0 || Action >= NumActions))
	{
		UE_LOG(LogDeepRL, Warning, TEXT("StoreTransition: Action index %d out of range [0, %d). Transition rejected."), Action, NumActions);
		return;
	}

	// Apply reward clipping when enabled.
	float ClippedReward = Reward;
	if (bUseRewardClipping)
	{
		ClippedReward = FMath::Clamp(Reward, RewardClipMin, RewardClipMax);
	}
	
    if (bLogStepInfo)
    {
        UE_LOG(LogDeepRL, Verbose, TEXT("[DQL] store: action=%d, reward=%.3f%s, done=%s"),
			Action, ClippedReward,
			bUseRewardClipping && ClippedReward != Reward ? TEXT(" (clipped)") : TEXT(""),
			bIsDone ? TEXT("true") : TEXT("false"));
    }

	// The store detects an implicit episode boundary (a State that does not continue the previous
	// NextState), which makes NotifyEpisodeEnd optional for callers, and computes n-step returns when sampling.
	const float ActionValue = static_cast<float>(Action);
	FRLExperienceStepInput Step;
	Step.Observation = State;
	Step.Action = MakeArrayView(&ActionValue, 1);
	Step.Reward = ClippedReward;
	Step.bTerminated = bIsDone;
	Step.NextObservation = NextState;
	FString StoreError;
	if (!ReplayBuffer->GetStore().AppendStep(Step, StoreError))
	{
		UE_LOG(LogDeepRL, Warning, TEXT("StoreTransition: The replay memory refused the transition (%s)."), *StoreError);
	}
}

void UDeepQLearningAgent::NotifyEpisodeEnd()
{
	if (ReplayBuffer)
	{
		// The next transition starts a new episode; shortened n-step returns keep their bootstrap.
		ReplayBuffer->GetStore().MarkBoundary();
	}
}

void UDeepQLearningAgent::SetRandomSeed(int32 InSeed)
{
	RandomSeed = InSeed;
	bUseSeededRandom = true;
	RandomStream.Initialize(InSeed);

	// Seeding existing components restores reproducible exploration and sampling, but cannot
	// retroactively reproduce weights that were already initialized.
	if (QNetwork)
	{
		QNetwork->SetRandomSeed(InSeed + 1);
	}
	if (TargetNetwork)
	{
		TargetNetwork->SetRandomSeed(InSeed + 2);
	}
	if (ReplayBuffer)
	{
		ReplayBuffer->SetRandomSeed(InSeed + 3);
	}

	UE_LOG(LogDeepRL, Log, TEXT("DQL Agent: random seed set to %d."), InSeed);
}

float UDeepQLearningAgent::RandUnit()
{
	return bUseSeededRandom ? RandomStream.FRand() : FMath::FRand();
}

int32 UDeepQLearningAgent::RandIntRange(int32 Min, int32 Max)
{
	return bUseSeededRandom ? RandomStream.RandRange(Min, Max) : FMath::RandRange(Min, Max);
}

TArray<float> UDeepQLearningAgent::ProjectCategoricalDistribution(float Reward, float EffectiveGamma, bool bIsTerminal, const TArray<float>& NextActionProbabilities, const TArray<float>& AtomSupport)
{
	if (FRLTrainingDiagnosticsScope* Trace = FRLTrainingDiagnosticsScope::Current())
	{
		Trace->ObserveProjection(Reward, EffectiveGamma, bIsTerminal, NextActionProbabilities, AtomSupport);
	}
	TArray<float> Projected;
	const int32 NumAtoms = AtomSupport.Num();
	if (NumAtoms < 2)
	{
		return Projected;
	}
	Projected.SetNumZeroed(NumAtoms);

	const float VMin = AtomSupport[0];
	const float VMax = AtomSupport.Last();
	const float DeltaZ = (VMax - VMin) / static_cast<float>(NumAtoms - 1);

	// Distribute probability mass linearly between the atoms surrounding Tz.
	const auto DistributeMass = [&Projected, VMin, VMax, DeltaZ, NumAtoms](float Tz, float Mass)
	{
		if (Mass <= 0.0f || !FMath::IsFinite(Tz))
		{
			return;
		}
		const float ClampedTz = FMath::Clamp(Tz, VMin, VMax);
		const float AtomPosition = (ClampedTz - VMin) / DeltaZ;
		const int32 Lower = FMath::Clamp(FMath::FloorToInt32(AtomPosition), 0, NumAtoms - 1);
		const int32 Upper = FMath::Clamp(FMath::CeilToInt32(AtomPosition), 0, NumAtoms - 1);
		if (Lower == Upper)
		{
			// An exact atom position receives the full mass, avoiding the l == u mass-loss case.
			Projected[Lower] += Mass;
		}
		else
		{
			Projected[Lower] += Mass * (static_cast<float>(Upper) - AtomPosition);
			Projected[Upper] += Mass * (AtomPosition - static_cast<float>(Lower));
		}
	};

	if (bIsTerminal || NextActionProbabilities.Num() != NumAtoms)
	{
		// Terminal or unavailable next distributions place all mass on the reward without bootstrap.
		DistributeMass(Reward, 1.0f);
		return Projected;
	}

	for (int32 j = 0; j < NumAtoms; ++j)
	{
		DistributeMass(Reward + EffectiveGamma * AtomSupport[j], NextActionProbabilities[j]);
	}
	return Projected;
}

bool UDeepQLearningAgent::TrainAgent()
{
    if (!bIsInitialized || !ReplayBuffer || !QNetwork || !TargetNetwork)
	{
		return false;
	}

    if (!bTraining)
    {
        return false;
    }
	++DiagnosticTrainingCalls;

	// Count every eligible environment-step call, including warm-up calls before replay is ready.
	StepsSinceLastTrain++;

	// Training still requires enough replay experience.
	if (!ReplayBuffer->IsReadyForSampling(BatchSize) || ReplayBuffer->GetCurrentSize() < MinExperienceToTrain)
	{
		return false;
	}
	
	// Train only on each configured environment-step interval.
	if (StepsSinceLastTrain < TrainEveryNSteps)
	{
		return false;
	}
	StepsSinceLastTrain = 0;

	// --- Step 1: Sample a uniform or prioritized mini-batch of n-step rows ------------------
	FRLExperienceStore& Store = ReplayBuffer->GetStore();
	const int32 Horizon = FMath::Clamp(NStepReturns, 1, RLExperienceLimits::MaxNStep);
	if (Store.CountSampleableSteps(Horizon) == 0)
	{
		return false; // Every stored step is still waiting for its n-step window.
	}
	FRLExperienceBatch Batch;
	FString SampleError;
	bool bPrioritizedBatch = false;
	if (bUsePrioritizedReplay)
	{
		Store.SetPriorityAlpha(PriorityAlpha);
		const float Beta = FMath::Clamp(CurrentPriorityBeta, 0.0f, 1.0f);
		if (!Store.SamplePrioritized(BatchSize, Horizon, Gamma, Beta, Batch, SampleError))
		{
			UE_LOG(LogDeepRL, Warning, TEXT("TrainAgent: Prioritized sampling failed (%s), falling back to uniform sampling."), *SampleError);
			if (!Store.SampleUniform(BatchSize, Horizon, Gamma, Batch, SampleError))
			{
				return false;
			}
		}
		else
		{
			bPrioritizedBatch = true;
			// Anneal beta toward one for full sampling-bias correction late in training.
			CurrentPriorityBeta = FMath::Min(1.0f, CurrentPriorityBeta + FMath::Max(0.0f, PriorityBetaIncrement));
		}
	}
	else if (!Store.SampleUniform(BatchSize, Horizon, Gamma, Batch, SampleError))
	{
		UE_LOG(LogDeepRL, Warning, TEXT("TrainAgent: Failed to sample batch (%s)."), *SampleError);
		return false;
	}
	const int32 NumRows = Batch.BatchSize;
	const int32 StateSize = Store.GetLayout().ObservationSize;
	TArray<float> SampleWeights = Batch.Weights; // PER importance weights; empty means all ones.

	// --- Step 2: Compute targets ---------------------------------------------------------------
	// Scalar targets use n-step bootstrap; C51 projects the selected target distribution onto support.
	if (TargetNetwork->IsNoisy())
	{
		TargetNetwork->ResampleNoise();
	}

	TArray<TArray<float>> BatchStates;
	TArray<int32> BatchActions;
	BatchStates.Reserve(NumRows);
	BatchActions.Reserve(NumRows);

	int32 NumMissingNextPredictions = 0;
	int32 NumNonFiniteTargets = 0;
	TArray<int32> NeutralizedSamples;

	const bool bDistributionalTraining = QNetwork->IsDistributional();
	const bool bRecordDiagnostics = FRLTrainingDiagnosticsScope::IsEnabled();
	FRLTrainingDiagnosticsScope DiagnosticScope(bRecordDiagnostics, bDistributionalTraining, Batch);
	TArray<float> BatchTargets;                       // Cibles scalaires (chemin classique)
	TArray<TArray<float>> BatchTargetDistributions;   // Projected targets (C51 path)

	if (bDistributionalTraining)
	{
		const TArray<float>& Support = QNetwork->GetAtomSupport();
		const int32 NumAtoms = Support.Num();
		BatchTargetDistributions.Reserve(NumRows);

		TArray<float> TargetProbs;
		TArray<float> OnlineProbs;

		for (int32 i = 0; i < NumRows; ++i)
		{
			DiagnosticScope.SetProjectionSample(i);
			const TArray<float> RowState(Batch.Observations.GetData() + static_cast<int64>(i) * StateSize, StateSize);
			const TArray<float> RowNextState(Batch.NextObservations.GetData() + static_cast<int64>(i) * StateSize, StateSize);
			const int32 RowAction = FMath::RoundToInt(Batch.Actions[i]);
			const float RowReward = Batch.Rewards[i];
			const bool bRowTerminal = Batch.Terminated[i] != 0;
			const int32 TransitionSteps = FMath::Max(1, Batch.StepsUsed[i]);
			const float EffectiveGamma = (TransitionSteps == 1) ? Gamma : FMath::Pow(Gamma, static_cast<float>(TransitionSteps));

			TArray<float> ProjectedTarget;
			if (bRowTerminal)
			{
				ProjectedTarget = ProjectCategoricalDistribution(RowReward, EffectiveGamma, /*bIsTerminal*/ true, TArray<float>(), Support);
			}
			else if (!TargetNetwork->PredictDistributions(RowNextState, TargetProbs))
			{
				// Preserve the historical terminal fallback while reporting failed predictions.
				NumMissingNextPredictions++;
				ProjectedTarget = ProjectCategoricalDistribution(RowReward, EffectiveGamma, true, TArray<float>(), Support);
			}
			else
			{
				// Select a* from expected returns using online values for Double DQN or target values otherwise.
				const int32 NumActions = (NumAtoms > 0) ? TargetProbs.Num() / NumAtoms : 0;
				const TArray<float>* SelectorProbs = &TargetProbs;
				if (bUseDoubleDQN && QNetwork->PredictDistributions(RowNextState, OnlineProbs) && OnlineProbs.Num() == TargetProbs.Num())
				{
					SelectorProbs = &OnlineProbs;
				}
				int32 BestNextAction = 0;
				float BestExpectedReturn = TNumericLimits<float>::Lowest();
				for (int32 a = 0; a < NumActions; ++a)
				{
					float ExpectedReturn = 0.0f;
					for (int32 z = 0; z < NumAtoms; ++z)
					{
						ExpectedReturn += Support[z] * (*SelectorProbs)[a * NumAtoms + z];
					}
					if (ExpectedReturn > BestExpectedReturn)
					{
						BestExpectedReturn = ExpectedReturn;
						BestNextAction = a;
					}
				}

				// The projected distribution always comes from the target network.
				TArray<float> NextActionProbs;
				NextActionProbs.Append(TargetProbs.GetData() + BestNextAction * NumAtoms, NumAtoms);
				ProjectedTarget = ProjectCategoricalDistribution(RowReward, EffectiveGamma, false, NextActionProbs, Support);
			}

			bool bTargetIsValid = NumAtoms > 0 && ProjectedTarget.Num() == NumAtoms;
			if (bTargetIsValid)
			{
				for (const float& Probability : ProjectedTarget)
				{
					if (!FMath::IsFinite(Probability))
					{
						bTargetIsValid = false;
						break;
					}
				}
			}
			if (!bTargetIsValid)
			{
				// A zero weight neutralizes a corrupted distribution.
				NumNonFiniteTargets++;
				NeutralizedSamples.Add(i);
				ProjectedTarget.Init(0.0f, FMath::Max(NumAtoms, 1));
				ProjectedTarget[0] = 1.0f;
			}

			BatchStates.Add(RowState);
			BatchActions.Add(RowAction);
			BatchTargetDistributions.Add(MoveTemp(ProjectedTarget));
		}
	}
	else
	{
		BatchTargets.Reserve(NumRows);

		for (int32 i = 0; i < NumRows; ++i)
		{
			const TArray<float> RowState(Batch.Observations.GetData() + static_cast<int64>(i) * StateSize, StateSize);
			const TArray<float> RowNextState(Batch.NextObservations.GetData() + static_cast<int64>(i) * StateSize, StateSize);
			const int32 RowAction = FMath::RoundToInt(Batch.Actions[i]);
			const float RowReward = Batch.Rewards[i];
			const bool bRowTerminal = Batch.Terminated[i] != 0;
			float TargetQValue;

			if (bRowTerminal)
			{
				TargetQValue = RowReward; // Terminal target is the reward only.
			}
			else
			{
				const TArray<float> TargetNextQ = TargetNetwork->Predict(RowNextState);
				if (TargetNextQ.IsEmpty())
				{
					// Failed next-state predictions use the historical terminal fallback and are reported.
					NumMissingNextPredictions++;
					TargetQValue = RowReward;
				}
				else
				{
					int32 BestNextAction = 0;
					if (bUseDoubleDQN)
					{
						// Double DQN selects with the online network and evaluates with the target network.
						const TArray<float> OnlineNextQ = QNetwork->Predict(RowNextState);
						const TArray<float>& Selector = (OnlineNextQ.Num() == TargetNextQ.Num()) ? OnlineNextQ : TargetNextQ;
						for (int32 a = 1; a < Selector.Num(); ++a)
						{
							if (Selector[a] > Selector[BestNextAction])
							{
								BestNextAction = a;
							}
						}
					}
					else
					{
						for (int32 a = 1; a < TargetNextQ.Num(); ++a)
						{
							if (TargetNextQ[a] > TargetNextQ[BestNextAction])
							{
								BestNextAction = a;
							}
						}
					}

					// Discount n-step bootstrap by gamma^n.
					const int32 TransitionSteps = FMath::Max(1, Batch.StepsUsed[i]);
					const float EffectiveGamma = (TransitionSteps == 1) ? Gamma : FMath::Pow(Gamma, static_cast<float>(TransitionSteps));
					TargetQValue = RowReward + EffectiveGamma * TargetNextQ[BestNextAction];
				}
			}

			if (!FMath::IsFinite(TargetQValue))
			{
				// Neutralize non-finite targets with zero weight instead of corrupting network parameters.
				NumNonFiniteTargets++;
				NeutralizedSamples.Add(i);
				TargetQValue = 0.0f;
			}

			BatchStates.Add(RowState);
			BatchActions.Add(RowAction);
			BatchTargets.Add(TargetQValue);
		}
	}

	if (NeutralizedSamples.Num() > 0)
	{
		if (SampleWeights.Num() != NumRows)
		{
			SampleWeights.Init(1.0f, NumRows);
		}
		for (const int32 SampleIdx : NeutralizedSamples)
		{
			SampleWeights[SampleIdx] = 0.0f;
		}
	}

	if (NumMissingNextPredictions > 0)
	{
		UE_LOG(LogDeepRL, Warning, TEXT("TrainAgent: %d/%d next-state predictions failed (state size mismatch or NaN); those samples were treated as terminal."), NumMissingNextPredictions, NumRows);
	}
	if (NumNonFiniteTargets > 0)
	{
		UE_LOG(LogDeepRL, Warning, TEXT("TrainAgent: %d/%d targets were invalid and were neutralized. Check rewards and network stability."), NumNonFiniteTargets, NumRows);
	}

	// --- Step 3: Train the Q-Network with one averaged optimizer update -----------------------
	TArray<float> TDErrors = bDistributionalTraining
		? QNetwork->TrainOnDistributionalQBatch(BatchStates, BatchActions, BatchTargetDistributions, SampleWeights, LearningRate)
		: QNetwork->TrainOnQBatch(BatchStates, BatchActions, BatchTargets, SampleWeights, LearningRate);
	if (TDErrors.Num() != NumRows)
	{
		UE_LOG(LogDeepRL, Error, TEXT("TrainAgent: Batch training failed (see errors above)."));
		return false;
	}
	++DiagnosticUpdates;
	if (bRecordDiagnostics && !ExperimentRunName.IsEmpty())
	{
		DiagnosticBuffer += DiagnosticScope.CsvRow(DiagnosticTrainingCalls, DiagnosticUpdates,
			NumMissingNextPredictions, NumNonFiniteTargets);
		if (DiagnosticBuffer.Len() >= 65536) { FlushTrainingDiagnostics(); }
	}

	// --- Step 4: Update replay priorities ------------------------------------------------------
	if (bPrioritizedBatch && Batch.RowIds.Num() == NumRows)
	{
		for (const int32 SampleIdx : NeutralizedSamples)
		{
			// Neutralized samples must not distort priorities.
			TDErrors[SampleIdx] = 0.0f;
		}
		Store.UpdatePriorities(Batch.RowIds, TDErrors);
	}

	// --- Step 5: Update the target network ----------------------------------------------------
	if (Tau > 0.0f && Tau < 1.0f)
	{
		SoftUpdateTargetNetwork();
	}
	else
	{
		TrainingStepsCounter++;
		if (TrainingStepsCounter >= TargetUpdateFrequency)
		{
			UpdateTargetNetwork();
			TrainingStepsCounter = 0;
		}
	}

	// Epsilon decay is intentionally decoupled; Blueprint calls UpdateEpsilon after each action.

	return true;
}

bool UDeepQLearningAgent::SaveAgent(const FString& FilePath)
{
	FlushTrainingDiagnostics();
	if (!bIsInitialized || !QNetwork || !ReplayBuffer)
	{
		UE_LOG(LogDeepRL, Error, TEXT("SaveAgent: Agent or replay buffer not initialized."));
		return false;
	}

	const FString NormalizedFilePath = NormalizeModelFilePath(FilePath);
	FString PathError;
	if (!RLPathPolicy::ValidateRelativePath(NormalizedFilePath, PathError))
	{
		UE_LOG(LogDeepRL, Error, TEXT("SaveAgent: Rejected model path '%s' (%s)."), *FilePath, *PathError);
		return false;
	}
	if (!QNetwork->SaveModel(NormalizedFilePath))
	{
		return false;
	}

	if (!SaveTrainingState(NormalizedFilePath))
	{
		// The model was already replaced; do not leave an older, mismatched sidecar.
		IFileManager::Get().Delete(*GetTrainingStatePath(NormalizedFilePath), false, true, true);
		UE_LOG(LogDeepRL, Error, TEXT("SaveAgent: Model saved, but training state failed to save."));
		return false;
	}
	return true;
}

bool UDeepQLearningAgent::LoadAgent(const FString& FilePath)
{
	// Loading requires the Q-Network instance created by InitializeAgent.
	if (!QNetwork)
	{
        UE_LOG(LogDeepRL, Error, TEXT("LoadAgent: QNetwork is null. Initialize the agent before loading."));
		return false;
	}
	const FString NormalizedFilePath = NormalizeModelFilePath(FilePath);
	FString PathError;
	if (!RLPathPolicy::ValidateRelativePath(NormalizedFilePath, PathError))
	{
		// Rejected before any state changes, so the agent stays usable.
		UE_LOG(LogDeepRL, Error, TEXT("LoadAgent: Rejected model path '%s' (%s)."), *FilePath, *PathError);
		return false;
	}
	FString ModelPathToLoad = NormalizedFilePath;
	if (!FPaths::FileExists(GetModelFullPath(NormalizedFilePath)))
	{
		const FString LegacyFilePath = NormalizedFilePath.LeftChop(4);
		if (FPaths::FileExists(GetModelFullPath(LegacyFilePath)))
		{
			ModelPathToLoad = LegacyFilePath;
		}
	}

	UE_LOG(LogDeepRL, Log, TEXT("Loading agent model from: %s"), *ModelPathToLoad);
	if (QNetwork->LoadModel(ModelPathToLoad))
	{
		// Synchronize the target network after the model load succeeds.
		if (TargetNetwork)
		{
            UE_LOG(LogDeepRL, Log, TEXT("Synchronizing Target Network after loading."));
			bool bTargetSynced = UpdateTargetNetwork();
			if (!bTargetSynced)
			{
				// A structure mismatch prevents a direct weight copy. Load the same model into the
				// target network so both structures and parameters remain identical.
				UE_LOG(LogDeepRL, Warning, TEXT("LoadAgent: Loaded model structure differs from the initialized one. Reloading the file into the Target Network."));
				bTargetSynced = TargetNetwork->LoadModel(ModelPathToLoad);
			}
			if (!bTargetSynced)
			{
				UE_LOG(LogDeepRL, Error, TEXT("LoadAgent: Failed to synchronize the Target Network. Aborting load."));
				bIsInitialized = false;
				return false;
			}
			// Network heads are persisted model metadata; mirror the loaded values on the agent.
			bUseDuelingArchitecture = QNetwork->IsDuelingHead();
			bUseNoisyNetworks = QNetwork->IsNoisy();
			bUseDistributionalRL = QNetwork->IsDistributional();
			if (bUseDistributionalRL)
			{
				DistributionalAtoms = QNetwork->GetNumAtoms();
				const TArray<float>& LoadedSupport = QNetwork->GetAtomSupport();
				if (LoadedSupport.Num() >= 2)
				{
					DistributionalVMin = LoadedSupport[0];
					DistributionalVMax = LoadedSupport.Last();
				}
			}
			bIsInitialized = true;

			const FString TrainingStatePath = GetTrainingStatePath(NormalizedFilePath);
			if (FPaths::FileExists(TrainingStatePath))
			{
				if (!ReplayBuffer || !LoadTrainingState(NormalizedFilePath))
				{
					UE_LOG(LogDeepRL, Error, TEXT("LoadAgent: Model loaded, but training state is invalid."));
					return false;
				}
			}
			else
			{
				if (bRequireReplayOnLoad)
				{
					UE_LOG(LogDeepRL, Error, TEXT("LoadAgent: No .replay file found and bRequireReplayOnLoad is enabled."));
					bIsInitialized = false;
					return false;
				}
				UE_LOG(LogDeepRL, Log, TEXT("LoadAgent: No .replay file found; loaded model weights only."));
			}
			// A freshly loaded agent is always in training mode, matching InitializeAgent. Freezing it
			// for measurement is an explicit SetEvaluationMode call by the caller, so that the epsilon
			// just restored from the checkpoint is never silently overridden.
			bEvaluationMode = false;
			bTraining = true;
			if (QNetwork)
			{
				QNetwork->SetNoiseEnabled(true);
			}
			if (TargetNetwork)
			{
				TargetNetwork->SetNoiseEnabled(true);
			}
			if (bUseNoisyNetworks)
			{
				Epsilon = 0.0f;
			}
			return true;
		}
		else
		{
			// This should not occur after a valid InitializeAgent call.
			UE_LOG(LogDeepRL, Error, TEXT("LoadAgent: QNetwork loaded but TargetNetwork is null!"));
			bIsInitialized = false;
			return false;
		}
	}
	else
	{
        UE_LOG(LogDeepRL, Error, TEXT("LoadAgent: Failed to load model into QNetwork."));
		// The Q-Network state is uncertain after a failed model load.
        bIsInitialized = false;
		return false;
	}
}

bool UDeepQLearningAgent::SaveTrainingState(const FString& FilePath) const
{
	if (!ReplayBuffer)
	{
		return false;
	}

	FBufferArchive Archive;
	uint32 Magic = TrainingStateMagic;
	int32 Version = TrainingStateVersion;
	float SavedEpsilon = Epsilon;
	int32 SavedTrainingStepsCounter = TrainingStepsCounter;
	int32 SavedStepsSinceLastTrain = StepsSinceLastTrain;
	int32 SavedEpisodeCounter = EpisodeCounter;
	float SavedPriorityBeta = CurrentPriorityBeta;
	Archive << Magic;
	Archive << Version;
	Archive << SavedEpsilon;
	Archive << SavedTrainingStepsCounter;
	Archive << SavedStepsSinceLastTrain;
	Archive << SavedEpisodeCounter;
	Archive << SavedPriorityBeta;

	if (!ReplayBuffer->SaveToArchive(Archive))
	{
		return false;
	}

	const FString FullPath = GetTrainingStatePath(FilePath);
	const bool bSaved = FFileHelper::SaveArrayToFile(Archive, *FullPath);
	Archive.FlushCache();
	Archive.Empty();
	if (bSaved)
	{
		UE_LOG(LogDeepRL, Log, TEXT("Training state saved to: %s"), *FullPath);
	}
	return bSaved;
}

bool UDeepQLearningAgent::LoadTrainingState(const FString& FilePath)
{
	if (!ReplayBuffer)
	{
		return false;
	}

	const FString FullPath = GetTrainingStatePath(FilePath);
	TArray<uint8> BinaryData;
	if (!FFileHelper::LoadFileToArray(BinaryData, *FullPath) || BinaryData.IsEmpty())
	{
		return false;
	}

	FMemoryReader Archive(BinaryData, true);
	uint32 Magic = 0;
	int32 Version = 0;
	float LoadedEpsilon = 0.0f;
	int32 LoadedTrainingStepsCounter = 0;
	int32 LoadedStepsSinceLastTrain = 0;
	int32 LoadedEpisodeCounter = 0;
	float LoadedPriorityBeta = CurrentPriorityBeta;
	Archive << Magic;
	Archive << Version;
	Archive << LoadedEpsilon;
	Archive << LoadedTrainingStepsCounter;
	Archive << LoadedStepsSinceLastTrain;
	Archive << LoadedEpisodeCounter;
	if (Version >= 2)
	{
		Archive << LoadedPriorityBeta; // v2 and later: current PER beta.
	}

	const bool bStateHeaderIsValid =
		!Archive.IsError()
		&& Magic == TrainingStateMagic
		&& Version >= MinSupportedTrainingStateVersion
		&& Version <= TrainingStateVersion
		&& FMath::IsFinite(LoadedEpsilon)
		&& LoadedEpsilon >= 0.0f
		&& LoadedEpsilon <= 1.0f
		&& LoadedTrainingStepsCounter >= 0
		&& LoadedStepsSinceLastTrain >= 0
		&& LoadedEpisodeCounter >= 0
		&& FMath::IsFinite(LoadedPriorityBeta)
		&& LoadedPriorityBeta >= 0.0f
		&& LoadedPriorityBeta <= 1.0f;
	if (!bStateHeaderIsValid)
	{
		UE_LOG(LogDeepRL, Error, TEXT("LoadTrainingState: Invalid training state file: %s"), *FullPath);
		return false;
	}

	if (Version <= MaxLegacyTrainingStateVersion)
	{
		// A sidecar written before the experience store: its replay payload is not read. The counters stay valid
		// agent state, so they are applied; the replay memory restarts empty.
		if (bRequireReplayOnLoad)
		{
			UE_LOG(LogDeepRL, Error, TEXT("LoadTrainingState: Legacy replay (sidecar version %d) cannot be loaded and bRequireReplayOnLoad is enabled: %s"), Version, *FullPath);
			return false;
		}
		UE_LOG(LogDeepRL, Warning, TEXT("LoadTrainingState: Legacy replay (sidecar version %d) ignored; the agent restarts with an empty replay memory: %s"), Version, *FullPath);
		FString LayoutError;
		if (!ReplayBuffer->ConfigureLayout(QNetwork ? QNetwork->GetInputLayerSize() : 0, QNetwork ? QNetwork->GetOutputLayerSize() : 0, LayoutError))
		{
			UE_LOG(LogDeepRL, Error, TEXT("LoadTrainingState: Cannot reset the replay memory (%s)."), *LayoutError);
			return false;
		}
		ReplayBuffer->GetStore().SetPriorityAlpha(PriorityAlpha);
	}
	else if (!ReplayBuffer->LoadFromArchive(Archive) || Archive.Tell() != Archive.TotalSize())
	{
		UE_LOG(LogDeepRL, Error, TEXT("LoadTrainingState: Invalid training state file: %s"), *FullPath);
		return false;
	}

	Epsilon = LoadedEpsilon;
	TrainingStepsCounter = LoadedTrainingStepsCounter;
	StepsSinceLastTrain = LoadedStepsSinceLastTrain;
	EpisodeCounter = LoadedEpisodeCounter;
	CurrentPriorityBeta = LoadedPriorityBeta;
	UE_LOG(LogDeepRL, Log, TEXT("Training state restored from: %s (v%d)"), *FullPath, Version);
	return true;
}

bool UDeepQLearningAgent::UpdateTargetNetwork()
{
	if (!QNetwork || !TargetNetwork)
	{
        UE_LOG(LogDeepRL, Warning, TEXT("UpdateTargetNetwork: QNetwork or TargetNetwork is null."));
		return false;
	}

    bool bCopied = TargetNetwork->CopyWeightsFrom(QNetwork);
    if (bCopied)
    {
         UE_LOG(LogDeepRL, Verbose, TEXT("Target Network updated (hard update)."));
    }
    else
    {
         UE_LOG(LogDeepRL, Warning, TEXT("Failed to copy weights to Target Network."));
    }
    return bCopied;
}

void UDeepQLearningAgent::SoftUpdateTargetNetwork()
{
	if (!QNetwork || !TargetNetwork)
	{
        UE_LOG(LogDeepRL, Warning, TEXT("SoftUpdateTargetNetwork: QNetwork or TargetNetwork is null."));
		return;
	}
	
	bool bUpdated = TargetNetwork->SoftCopyWeightsFrom(QNetwork, Tau);
	if (!bUpdated)
	{
		UE_LOG(LogDeepRL, Warning, TEXT("SoftUpdateTargetNetwork: Failed to soft update target network."));
	}
}

void UDeepQLearningAgent::DecayEpsilon()
{
	if (QNetwork && QNetwork->IsNoisy())
	{
		Epsilon = 0.0f;
		return;
	}
	if (Epsilon > EpsilonEnd)
	{
		Epsilon *= EpsilonDecay;
		Epsilon = FMath::Max(Epsilon, EpsilonEnd); // Do not decay below EpsilonEnd.
	}
}

float UDeepQLearningAgent::GetEpsilon() const
{
    return Epsilon;
}

int32 UDeepQLearningAgent::GetReplayBufferSize() const
{
	return ReplayBuffer ? ReplayBuffer->GetCurrentSize() : 0;
}

void UDeepQLearningAgent::SetEpsilon(float NewValue)
{
	if (QNetwork && QNetwork->IsNoisy())
	{
		Epsilon = 0.0f;
		return;
	}
    Epsilon = FMath::Clamp(NewValue, 0.0f, 1.0f);
}

void UDeepQLearningAgent::SetEvaluationMode(bool bInEvaluationMode)
{
	if (bEvaluationMode == bInEvaluationMode)
	{
		return;
	}

	if (bInEvaluationMode)
	{
		EpsilonBeforeEvaluation = Epsilon;
		Epsilon = 0.0f;
	}
	else
	{
		Epsilon = EpsilonBeforeEvaluation;
	}

	bEvaluationMode = bInEvaluationMode;
	bTraining = !bInEvaluationMode;

	// Both networks follow. The target network is unused while frozen, but resuming training must
	// never find one network sampling noise and the other answering at its mean.
	const bool bNoiseEnabled = !bInEvaluationMode;
	if (QNetwork)
	{
		QNetwork->SetNoiseEnabled(bNoiseEnabled);
	}
	if (TargetNetwork)
	{
		TargetNetwork->SetNoiseEnabled(bNoiseEnabled);
	}

	UE_LOG(LogDeepRL, Log, TEXT("SetEvaluationMode: %s. Training=%s, Epsilon=%.4f, NoisyNet=%s."),
		bInEvaluationMode ? TEXT("evaluation") : TEXT("training"),
		bTraining ? TEXT("enabled") : TEXT("disabled"),
		Epsilon,
		(QNetwork && QNetwork->IsNoisy())
			? (bInEvaluationMode ? TEXT("frozen at mean weights") : TEXT("sampling"))
			: TEXT("not used"));
}

void UDeepQLearningAgent::UpdateEpsilon()
{
    DecayEpsilon();
}

void UDeepQLearningAgent::SetExperimentName(const FString& InExperimentName, bool bAppendTimestamp)
{
	FlushTrainingDiagnostics();
	bDiagnosticHeaderWritten = false;
	FString BaseName = InExperimentName.TrimStartAndEnd();
	BaseName.ReplaceInline(TEXT(" "), TEXT("_"));
	BaseName = FPaths::MakeValidFileName(BaseName, TEXT('_'));
	if (BaseName.IsEmpty())
	{
		BaseName = TEXT("DQL_Experiment");
	}

	if (bAppendTimestamp)
	{
		const FString TimestampSuffix = TEXT("_") + FDateTime::Now().ToString(TEXT("%Y.%m.%d-%H.%M.%S"));
		BaseName = BaseName.Left(FMath::Max(1, MaxRunNameLength - TimestampSuffix.Len()));
		ExperimentRunName = BaseName + TimestampSuffix;
	}
	else
	{
		ExperimentRunName = BaseName;
	}

	LogFilePath = FPaths::ProjectSavedDir() / TEXT("Logs") / (ExperimentRunName + TEXT(".csv"));
	EpisodeCounter = 0;
	bLogFileInitialized = false;
}

void UDeepQLearningAgent::FlushTrainingDiagnostics()
{
	if (DiagnosticBuffer.IsEmpty() || ExperimentRunName.IsEmpty()) { return; }
	const FString Directory = FPaths::ProjectSavedDir() / TEXT("Logs/TrainingDiagnostics");
	IFileManager::Get().MakeDirectory(*Directory, true);
	const FString Path = Directory / (ExperimentRunName + TEXT(".csv"));
	const FString Text = (bDiagnosticHeaderWritten ? FString() : FRLTrainingDiagnosticsScope::CsvHeader()) + DiagnosticBuffer;
	if (FFileHelper::SaveStringToFile(Text, *Path, FFileHelper::EEncodingOptions::ForceUTF8WithoutBOM,
		&IFileManager::Get(), bDiagnosticHeaderWritten ? FILEWRITE_Append : 0))
	{
		DiagnosticBuffer.Reset();
		bDiagnosticHeaderWritten = true;
	}
	else
	{
		UE_LOG(LogDeepRL, Warning, TEXT("Training diagnostics: could not write %s; learning remains unchanged."), *Path);
	}
}

void UDeepQLearningAgent::LogEpisodeResult(bool bWin, int32 Steps, float TotalReward, const FString& Comment)
{
	// Create a safe default path when no experiment name was configured.
	if (LogFilePath.IsEmpty())
	{
		SetExperimentName(TEXT("DQL_Results"), true);
	}
	
	// Initialize a new file or resume the data-row count of an existing file.
	if (!bLogFileInitialized)
	{
		// Ensure the destination directory exists.
		FString Directory = FPaths::GetPath(LogFilePath);
		IPlatformFile& PlatformFile = FPlatformFileManager::Get().GetPlatformFile();
		if (!PlatformFile.DirectoryExists(*Directory))
		{
			PlatformFile.CreateDirectoryTree(*Directory);
		}
		
		if (PlatformFile.FileExists(*LogFilePath))
		{
			FString ExistingContent;
			TArray<FString> ExistingLines;
			if (FFileHelper::LoadFileToString(ExistingContent, *LogFilePath))
			{
				ExistingContent.ParseIntoArrayLines(ExistingLines, true);
			}
			EpisodeCounter = FMath::Max(0, ExistingLines.Num() - 1);
			UE_LOG(LogDeepRL, Log, TEXT("DQL Log file resumed at episode %d: %s"), EpisodeCounter, *LogFilePath);
		}
		else
		{
			// Phase is appended last so existing column indices stay valid for older parsers.
			const FString Header = TEXT("Episode,Result,Steps,TotalReward,Epsilon,BufferSize,Comment,Phase\n");
			FFileHelper::SaveStringToFile(Header, *LogFilePath,
				FFileHelper::EEncodingOptions::ForceUTF8WithoutBOM, &IFileManager::Get(), FILEWRITE_None);
			EpisodeCounter = 0;
			UE_LOG(LogDeepRL, Log, TEXT("DQL Log file created: %s"), *LogFilePath);
		}

		bLogFileInitialized = true;
	}
	
	EpisodeCounter++;
	
	// Format and append one CSV row.
	FString Result = bWin ? TEXT("W") : TEXT("L");
	int32 CurrentBufferSize = ReplayBuffer ? ReplayBuffer->GetCurrentSize() : 0;
	
	const FString EscapedComment = EscapeCsvComment(Comment);
	// Epsilon alone cannot separate training from evaluation: NoisyNet runs hold epsilon at
	// zero for the whole run, so the phase has to be recorded explicitly.
	const TCHAR* Phase = bEvaluationMode ? TEXT("Eval") : TEXT("Train");
	FString Line = FString::Printf(TEXT("%d,%s,%d,%.2f,%.4f,%d,%s,%s\n"),
		EpisodeCounter, *Result, Steps, TotalReward, Epsilon, CurrentBufferSize, *EscapedComment, Phase);
	
	FFileHelper::SaveStringToFile(Line, *LogFilePath,
		FFileHelper::EEncodingOptions::ForceUTF8WithoutBOM, &IFileManager::Get(), FILEWRITE_Append);
}
