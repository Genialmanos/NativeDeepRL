// Copyright (c) 2026 Génialmanos. See LICENSE.txt.

#include "DDPGAgent.h"
#include "NativeDeepRL.h"
#include "IO/RLPathPolicy.h"

#include "HAL/FileManager.h"
#include "Misc/FileHelper.h"
#include "Misc/Paths.h"
#include "Serialization/BufferArchive.h"
#include "Serialization/MemoryReader.h"

namespace
{
	constexpr uint32 DDPGStateMagic = 0x44445047; // DDPG
	// v1 embedded one record per transition; v2 embeds a DRLX experience container.
	constexpr int32 DDPGStateVersion = 2;
	constexpr int32 DDPGLegacyStateVersion = 1;
	constexpr int32 DDPGStoreSeedOffset = 7;

	// Empty for a rejected prefix, which no file operation can open.
	FString GetDDPGStatePath(const FString& FilePath)
	{
		FString FullPath;
		FString PathError;
		RLPathPolicy::ResolvePrefixedFile(RLPathPolicy::ERoot::SavedModels, FilePath, TEXT(".ddpg"),
			FullPath, PathError);
		return FullPath;
	}

	FRLExperienceLayout DDPGMakeExperienceLayout(int32 Capacity, int32 StateDim, int32 ActionDim)
	{
		FRLExperienceLayout Layout;
		Layout.Capacity = Capacity;
		Layout.ObservationSize = StateDim;
		Layout.ActionSize = ActionDim;
		return Layout;
	}
}

UDDPGAgent::UDDPGAgent()
{
	Actor = nullptr;
	Critic = nullptr;
	TargetActor = nullptr;
	TargetCritic = nullptr;
}

bool UDDPGAgent::IsFiniteArray(const TArray<float>& Values)
{
	for (const float Value : Values)
	{
		if (!FMath::IsFinite(Value))
		{
			return false;
		}
	}
	return true;
}

void UDDPGAgent::InitializeAgent(
	const TArray<int32>& ActorLayerSizes,
	const TArray<int32>& CriticLayerSizes,
	const TArray<ENNActivationFunction>& ActorActivations,
	const TArray<ENNActivationFunction>& CriticActivations,
	const TArray<float>& InActionLow,
	const TArray<float>& InActionHigh,
	ENNOptimizer InOptimizer,
	float InActorLearningRate,
	float InCriticLearningRate,
	float InGamma,
	float InTau,
	int32 InBatchSize,
	int32 InReplayBufferSize,
	int32 InMinExperienceToTrain,
	float InNoiseStdDev)
{
	bIsInitialized = false;
	if (ActorLayerSizes.Num() < 2 || CriticLayerSizes.Num() < 2
		|| ActorActivations.Num() != ActorLayerSizes.Num() - 1
		|| CriticActivations.Num() != CriticLayerSizes.Num() - 1)
	{
		UE_LOG(LogDeepRL, Error, TEXT("DDPG InitializeAgent: Invalid network configuration."));
		return;
	}
	for (const int32 Size : ActorLayerSizes)
	{
		if (Size <= 0)
		{
			UE_LOG(LogDeepRL, Error, TEXT("DDPG InitializeAgent: Actor layer sizes must be positive."));
			return;
		}
	}
	for (const int32 Size : CriticLayerSizes)
	{
		if (Size <= 0)
		{
			UE_LOG(LogDeepRL, Error, TEXT("DDPG InitializeAgent: Critic layer sizes must be positive."));
			return;
		}
	}

	const int32 NewStateDim = ActorLayerSizes[0];
	const int32 NewActionDim = ActorLayerSizes.Last();
	if (InActionLow.Num() != NewActionDim || InActionHigh.Num() != NewActionDim
		|| CriticLayerSizes[0] != NewStateDim + NewActionDim || CriticLayerSizes.Last() != 1)
	{
		UE_LOG(LogDeepRL, Error, TEXT("DDPG InitializeAgent: State, action, bounds or critic dimensions are inconsistent."));
		return;
	}
	for (int32 ActionIndex = 0; ActionIndex < NewActionDim; ++ActionIndex)
	{
		if (!FMath::IsFinite(InActionLow[ActionIndex]) || !FMath::IsFinite(InActionHigh[ActionIndex])
			|| InActionLow[ActionIndex] >= InActionHigh[ActionIndex])
		{
			UE_LOG(LogDeepRL, Error, TEXT("DDPG InitializeAgent: Every action bound must be finite and Low < High."));
			return;
		}
	}
	const bool bHyperparametersValid =
		FMath::IsFinite(InActorLearningRate) && InActorLearningRate > 0.0f
		&& FMath::IsFinite(InCriticLearningRate) && InCriticLearningRate > 0.0f
		&& FMath::IsFinite(InGamma) && InGamma >= 0.0f && InGamma <= 1.0f
		&& FMath::IsFinite(InTau) && InTau > 0.0f && InTau < 1.0f
		&& InBatchSize > 0 && InReplayBufferSize >= InBatchSize
		&& InMinExperienceToTrain >= InBatchSize && InMinExperienceToTrain <= InReplayBufferSize
		&& FMath::IsFinite(InNoiseStdDev) && InNoiseStdDev >= 0.0f;
	if (!bHyperparametersValid)
	{
		UE_LOG(LogDeepRL, Error, TEXT("DDPG InitializeAgent: Invalid hyperparameters."));
		return;
	}

	TArray<ENNActivationFunction> EffectiveActorActivations = ActorActivations;
	if (EffectiveActorActivations.Last() != ENNActivationFunction::Tanh)
	{
		UE_LOG(LogDeepRL, Warning, TEXT("DDPG InitializeAgent: Actor output activation must be Tanh; overriding it."));
		EffectiveActorActivations.Last() = ENNActivationFunction::Tanh;
	}
	TArray<ENNActivationFunction> EffectiveCriticActivations = CriticActivations;
	if (EffectiveCriticActivations.Last() != ENNActivationFunction::Linear)
	{
		UE_LOG(LogDeepRL, Warning, TEXT("DDPG InitializeAgent: Critic output activation must be Linear; overriding it."));
		EffectiveCriticActivations.Last() = ENNActivationFunction::Linear;
	}

	StateDim = NewStateDim;
	ActionDim = NewActionDim;
	ActionLow = InActionLow;
	ActionHigh = InActionHigh;
	Optimizer = InOptimizer;
	ActorLearningRate = InActorLearningRate;
	CriticLearningRate = InCriticLearningRate;
	Gamma = InGamma;
	Tau = InTau;
	BatchSize = InBatchSize;
	ReplayBufferSize = InReplayBufferSize;
	MinExperienceToTrain = InMinExperienceToTrain;
	NoiseStdDev = InNoiseStdDev;
	bEvaluationMode = false;
	TrainingStepsCounter = 0;
	{
		FString StoreError;
		if (!ExperienceStore.Initialize(DDPGMakeExperienceLayout(InReplayBufferSize, NewStateDim, NewActionDim), StoreError))
		{
			UE_LOG(LogDeepRL, Error, TEXT("DDPG InitializeAgent: Cannot create the experience store (%s)."), *StoreError);
			return;
		}
		if (bUseSeededRandom)
		{
			ExperienceStore.SetSeed(RandomSeed + DDPGStoreSeedOffset);
		}
	}

	Actor = NewObject<UNeuralNetwork>(this);
	Critic = NewObject<UNeuralNetwork>(this);
	TargetActor = NewObject<UNeuralNetwork>(this);
	TargetCritic = NewObject<UNeuralNetwork>(this);
	// Install derived seeds before creation because CreateNeuralNetwork draws initial weights.
	if (bUseSeededRandom)
	{
		Actor->SetRandomSeed(RandomSeed + 1);
		Critic->SetRandomSeed(RandomSeed + 2);
		TargetActor->SetRandomSeed(RandomSeed + 3);
		TargetCritic->SetRandomSeed(RandomSeed + 4);
	}
	Actor->CreateNeuralNetwork(ActorLayerSizes.Num(), ActorLayerSizes, EffectiveActorActivations,
		Optimizer, ENNWeightInit::Xavier, ENNLossType::No_clipping, 1.0f);
	Critic->CreateNeuralNetwork(CriticLayerSizes.Num(), CriticLayerSizes, EffectiveCriticActivations,
		Optimizer, ENNWeightInit::Xavier, ENNLossType::No_clipping, 1.0f);
	TargetActor->CreateNeuralNetwork(ActorLayerSizes.Num(), ActorLayerSizes, EffectiveActorActivations,
		Optimizer, ENNWeightInit::Xavier, ENNLossType::No_clipping, 1.0f);
	TargetCritic->CreateNeuralNetwork(CriticLayerSizes.Num(), CriticLayerSizes, EffectiveCriticActivations,
		Optimizer, ENNWeightInit::Xavier, ENNLossType::No_clipping, 1.0f);

	if (!TargetActor->CopyWeightsFrom(Actor) || !TargetCritic->CopyWeightsFrom(Critic))
	{
		UE_LOG(LogDeepRL, Error, TEXT("DDPG InitializeAgent: Failed to synchronize target networks."));
		return;
	}
	bIsInitialized = true;
}

void UDDPGAgent::SetRandomSeed(int32 InSeed)
{
	RandomSeed = InSeed;
	bUseSeededRandom = true;
	RandomStream.Initialize(InSeed);

	// Seeding existing networks restores reproducible noise and sampling, not initial weights.
	if (Actor)        { Actor->SetRandomSeed(InSeed + 1); }
	if (Critic)       { Critic->SetRandomSeed(InSeed + 2); }
	if (TargetActor)  { TargetActor->SetRandomSeed(InSeed + 3); }
	if (TargetCritic) { TargetCritic->SetRandomSeed(InSeed + 4); }
	ExperienceStore.SetSeed(InSeed + DDPGStoreSeedOffset);

	UE_LOG(LogDeepRL, Log, TEXT("DDPG Agent: random seed set to %d."), InSeed);
}

float UDDPGAgent::RandUnit() const
{
	return bUseSeededRandom ? RandomStream.FRand() : FMath::FRand();
}

float UDDPGAgent::SampleStandardGaussian() const
{
	const float U1 = FMath::Max(RandUnit(), UE_SMALL_NUMBER);
	const float U2 = RandUnit();
	return FMath::Sqrt(-2.0f * FMath::Loge(U1)) * FMath::Cos(2.0f * PI * U2);
}

TArray<float> UDDPGAgent::ScaleActionToEnvironment(const TArray<float>& NormalizedAction) const
{
	TArray<float> ScaledAction;
	if (NormalizedAction.Num() != ActionDim || ActionLow.Num() != ActionDim || ActionHigh.Num() != ActionDim
		|| !IsFiniteArray(NormalizedAction))
	{
		return ScaledAction;
	}
	ScaledAction.SetNumUninitialized(ActionDim);
	for (int32 ActionIndex = 0; ActionIndex < ActionDim; ++ActionIndex)
	{
		const float Normalized = FMath::Clamp(NormalizedAction[ActionIndex], -1.0f, 1.0f);
		ScaledAction[ActionIndex] = ActionLow[ActionIndex]
			+ 0.5f * (Normalized + 1.0f) * (ActionHigh[ActionIndex] - ActionLow[ActionIndex]);
	}
	return ScaledAction;
}

TArray<float> UDDPGAgent::NormalizeActionForNetwork(const TArray<float>& Action) const
{
	TArray<float> NormalizedAction;
	if (Action.Num() != ActionDim || ActionLow.Num() != ActionDim || ActionHigh.Num() != ActionDim
		|| !IsFiniteArray(Action))
	{
		return NormalizedAction;
	}
	NormalizedAction.SetNumUninitialized(ActionDim);
	for (int32 ActionIndex = 0; ActionIndex < ActionDim; ++ActionIndex)
	{
		if (Action[ActionIndex] < ActionLow[ActionIndex] - UE_KINDA_SMALL_NUMBER
			|| Action[ActionIndex] > ActionHigh[ActionIndex] + UE_KINDA_SMALL_NUMBER)
		{
			return TArray<float>();
		}
		const float Range = ActionHigh[ActionIndex] - ActionLow[ActionIndex];
		NormalizedAction[ActionIndex] = FMath::Clamp(
			2.0f * (Action[ActionIndex] - ActionLow[ActionIndex]) / Range - 1.0f, -1.0f, 1.0f);
	}
	return NormalizedAction;
}

TArray<float> UDDPGAgent::SelectAction(const TArray<float>& State, bool bAddNoise)
{
	if (!bIsInitialized || !Actor || State.Num() != StateDim || !IsFiniteArray(State))
	{
		UE_LOG(LogDeepRL, Error, TEXT("DDPG SelectAction: Agent is not initialized or state is invalid."));
		return TArray<float>();
	}
	TArray<float> NormalizedAction = Actor->Predict(State);
	if (NormalizedAction.Num() != ActionDim || !IsFiniteArray(NormalizedAction))
	{
		UE_LOG(LogDeepRL, Error, TEXT("DDPG SelectAction: Actor produced an invalid action."));
		return TArray<float>();
	}
	if (bAddNoise && !bEvaluationMode && NoiseStdDev > 0.0f)
	{
		for (float& Value : NormalizedAction)
		{
			Value += NoiseStdDev * SampleStandardGaussian();
		}
	}
	for (float& Value : NormalizedAction)
	{
		Value = FMath::Clamp(Value, -1.0f, 1.0f);
	}
	return ScaleActionToEnvironment(NormalizedAction);
}

void UDDPGAgent::StoreTransition(const TArray<float>& State, const TArray<float>& Action, float Reward,
	const TArray<float>& NextState, bool bIsDone)
{
	if (!bIsInitialized || State.Num() != StateDim || NextState.Num() != StateDim
		|| !IsFiniteArray(State) || !IsFiniteArray(NextState) || !FMath::IsFinite(Reward))
	{
		UE_LOG(LogDeepRL, Error, TEXT("DDPG StoreTransition: State, next state or reward is invalid."));
		return;
	}
	const TArray<float> NormalizedAction = NormalizeActionForNetwork(Action);
	if (NormalizedAction.Num() != ActionDim)
	{
		UE_LOG(LogDeepRL, Error, TEXT("DDPG StoreTransition: Action is invalid or outside ActionLow/ActionHigh."));
		return;
	}

	FRLExperienceStepInput Step;
	Step.Observation = State;
	Step.Action = NormalizedAction; // Critic and targets always use normalized action space [-1, 1].
	Step.Reward = Reward;
	Step.bTerminated = bIsDone;
	Step.NextObservation = NextState;
	FString StoreError;
	if (!ExperienceStore.AppendStep(Step, StoreError))
	{
		UE_LOG(LogDeepRL, Error, TEXT("DDPG StoreTransition: The experience store refused the step (%s)."), *StoreError);
	}
}

TArray<float> UDDPGAgent::MakeCriticInput(const TArray<float>& State, const TArray<float>& NormalizedAction) const
{
	TArray<float> Input;
	Input.Reserve(State.Num() + NormalizedAction.Num());
	Input.Append(State);
	Input.Append(NormalizedAction);
	return Input;
}

float UDDPGAgent::ComputeCriticTarget(float Reward, bool bIsDone, float DiscountFactor, float NextQValue)
{
	// A terminal transition strictly masks target-critic bootstrap.
	return Reward + (bIsDone ? 0.0f : DiscountFactor * NextQValue);
}

bool UDDPGAgent::TrainAgent()
{
	if (!bIsInitialized || !Actor || !Critic || !TargetActor || !TargetCritic
		|| !ExperienceStore.IsInitialized()
		|| ExperienceStore.GetCount() < MinExperienceToTrain || ExperienceStore.GetCount() < BatchSize)
	{
		return false;
	}

	FRLExperienceBatch Batch;
	FString SampleError;
	if (!ExperienceStore.SampleUniform(BatchSize, 1, Gamma, Batch, SampleError))
	{
		return false;
	}

	TArray<TArray<float>> States;
	TArray<TArray<float>> CriticInputs;
	TArray<TArray<float>> CriticTargets;
	States.Reserve(BatchSize);
	CriticInputs.Reserve(BatchSize);
	CriticTargets.Reserve(BatchSize);
	for (int32 SampleIndex = 0; SampleIndex < BatchSize; ++SampleIndex)
	{
		// One copy per row into the network API, which still takes arrays of arrays.
		const TArray<float> RowState(Batch.Observations.GetData() + static_cast<int64>(SampleIndex) * StateDim, StateDim);
		const TArray<float> RowNextState(Batch.NextObservations.GetData() + static_cast<int64>(SampleIndex) * StateDim, StateDim);
		const TArray<float> RowAction(Batch.Actions.GetData() + static_cast<int64>(SampleIndex) * ActionDim, ActionDim);
		const TArray<float> NextAction = TargetActor->Predict(RowNextState);
		if (NextAction.Num() != ActionDim || !IsFiniteArray(NextAction))
		{
			return false;
		}
		const TArray<float> NextQ = TargetCritic->Predict(MakeCriticInput(RowNextState, NextAction));
		if (NextQ.Num() != 1 || !FMath::IsFinite(NextQ[0]))
		{
			return false;
		}
		const float TargetValue = ComputeCriticTarget(
			Batch.Rewards[SampleIndex], Batch.Terminated[SampleIndex] != 0, Gamma, NextQ[0]);
		if (!FMath::IsFinite(TargetValue))
		{
			return false;
		}
		States.Add(RowState);
		CriticInputs.Add(MakeCriticInput(RowState, RowAction));
		CriticTargets.Add(TArray<float>{ TargetValue });
	}

	const TArray<float> RegressionErrors = Critic->TrainRegressionBatch(
		CriticInputs, CriticTargets, TArray<float>(), CriticLearningRate);
	if (RegressionErrors.Num() != BatchSize)
	{
		return false;
	}

	TArray<TArray<float>> ActorOutputGradients;
	ActorOutputGradients.Reserve(BatchSize);
	for (const TArray<float>& State : States)
	{
		const TArray<float> PredictedAction = Actor->Predict(State);
		if (PredictedAction.Num() != ActionDim || !IsFiniteArray(PredictedAction))
		{
			return false;
		}
		const TArray<float> CriticInputGradient = Critic->ComputeInputGradient(
			MakeCriticInput(State, PredictedAction), TArray<float>{ 1.0f });
		if (CriticInputGradient.Num() != StateDim + ActionDim || !IsFiniteArray(CriticInputGradient))
		{
			return false;
		}
		TArray<float> ActionGradient;
		ActionGradient.Append(CriticInputGradient.GetData() + StateDim, ActionDim); // Tranche finale : dQ/da.
		ActorOutputGradients.Add(MoveTemp(ActionGradient));
	}
	Actor->TrainWithOutputGradientBatch(States, ActorOutputGradients, ActorLearningRate);

	if (!TargetCritic->SoftCopyWeightsFrom(Critic, Tau) || !TargetActor->SoftCopyWeightsFrom(Actor, Tau))
	{
		return false;
	}
	++TrainingStepsCounter;
	return true;
}

void UDDPGAgent::SetEvaluationMode(bool bInEvaluationMode)
{
	bEvaluationMode = bInEvaluationMode;
}

bool UDDPGAgent::SaveAgent(const FString& FilePath)
{
	if (!bIsInitialized || !Actor || !Critic || FilePath.IsEmpty())
	{
		UE_LOG(LogDeepRL, Error, TEXT("DDPG SaveAgent: Agent is not initialized or path is empty."));
		return false;
	}
	FString PathError;
	if (!RLPathPolicy::ValidateRelativePath(FilePath, PathError))
	{
		UE_LOG(LogDeepRL, Error, TEXT("DDPG SaveAgent: Rejected path '%s' (%s)."), *FilePath, *PathError);
		return false;
	}
	if (!Actor->SaveModel(FilePath + TEXT(".actor"))
		|| !Critic->SaveModel(FilePath + TEXT(".critic"))
		|| !SaveTrainingState(FilePath))
	{
		UE_LOG(LogDeepRL, Error, TEXT("DDPG SaveAgent: Failed to save the complete agent."));
		return false;
	}
	return true;
}

bool UDDPGAgent::SaveTrainingState(const FString& FilePath) const
{
	FBufferArchive Archive;
	uint32 Magic = DDPGStateMagic;
	int32 Version = DDPGStateVersion;
	int32 SavedStateDim = StateDim;
	int32 SavedActionDim = ActionDim;
	TArray<float> SavedActionLow = ActionLow;
	TArray<float> SavedActionHigh = ActionHigh;
	uint8 OptimizerByte = static_cast<uint8>(Optimizer);
	float SavedActorLearningRate = ActorLearningRate;
	float SavedCriticLearningRate = CriticLearningRate;
	float SavedGamma = Gamma;
	float SavedTau = Tau;
	int32 SavedBatchSize = BatchSize;
	int32 SavedReplayBufferSize = ReplayBufferSize;
	int32 SavedMinExperienceToTrain = MinExperienceToTrain;
	float SavedNoiseStdDev = NoiseStdDev;
	int32 SavedTrainingStepsCounter = TrainingStepsCounter;
	uint8 EvaluationByte = bEvaluationMode ? 1 : 0;
	Archive << Magic;
	Archive << Version;
	Archive << SavedStateDim;
	Archive << SavedActionDim;
	Archive << SavedActionLow;
	Archive << SavedActionHigh;
	Archive << OptimizerByte;
	Archive << SavedActorLearningRate;
	Archive << SavedCriticLearningRate;
	Archive << SavedGamma;
	Archive << SavedTau;
	Archive << SavedBatchSize;
	Archive << SavedReplayBufferSize;
	Archive << SavedMinExperienceToTrain;
	Archive << SavedNoiseStdDev;
	Archive << SavedTrainingStepsCounter;
	Archive << EvaluationByte;
	TArray<uint8> ReplayBlob;
	FString ReplayError;
	if (!ExperienceStore.SerializeToBytes(ReplayBlob, ReplayError))
	{
		UE_LOG(LogDeepRL, Error, TEXT("DDPG SaveAgent: The replay memory cannot be serialized (%s)."), *ReplayError);
		return false;
	}
	Archive << ReplayBlob;
	const bool bSaved = FFileHelper::SaveArrayToFile(Archive, *GetDDPGStatePath(FilePath));
	Archive.FlushCache();
	Archive.Empty();
	return bSaved;
}

bool UDDPGAgent::LoadAgent(const FString& FilePath)
{
	if (FilePath.IsEmpty())
	{
		return false;
	}
	FString PathError;
	if (!RLPathPolicy::ValidateRelativePath(FilePath, PathError))
	{
		UE_LOG(LogDeepRL, Error, TEXT("DDPG LoadAgent: Rejected path '%s' (%s)."), *FilePath, *PathError);
		return false;
	}
	UNeuralNetwork* LoadedActor = NewObject<UNeuralNetwork>(this);
	UNeuralNetwork* LoadedCritic = NewObject<UNeuralNetwork>(this);
	if (!LoadedActor->LoadModel(FilePath + TEXT(".actor"))
		|| !LoadedCritic->LoadModel(FilePath + TEXT(".critic"))
		|| !LoadTrainingState(FilePath))
	{
		UE_LOG(LogDeepRL, Error, TEXT("DDPG LoadAgent: Model or training state is invalid."));
		return false;
	}
	if (LoadedActor->GetInputLayerSize() != StateDim || LoadedActor->GetOutputLayerSize() != ActionDim
		|| LoadedCritic->GetInputLayerSize() != StateDim + ActionDim
		|| LoadedCritic->GetOutputLayerSize() != 1)
	{
		UE_LOG(LogDeepRL, Error, TEXT("DDPG LoadAgent: Network dimensions do not match the saved agent state."));
		return false;
	}

	UNeuralNetwork* LoadedTargetActor = NewObject<UNeuralNetwork>(this);
	UNeuralNetwork* LoadedTargetCritic = NewObject<UNeuralNetwork>(this);
	if (!LoadedTargetActor->LoadModel(FilePath + TEXT(".actor"))
		|| !LoadedTargetCritic->LoadModel(FilePath + TEXT(".critic")))
	{
		return false;
	}
	Actor = LoadedActor;
	Critic = LoadedCritic;
	TargetActor = LoadedTargetActor;
	TargetCritic = LoadedTargetCritic;
	bIsInitialized = true;
	return true;
}

bool UDDPGAgent::LoadTrainingState(const FString& FilePath)
{
	TArray<uint8> BinaryData;
	if (!FFileHelper::LoadFileToArray(BinaryData, *GetDDPGStatePath(FilePath)) || BinaryData.IsEmpty())
	{
		return false;
	}

	FMemoryReader Archive(BinaryData, true);
	uint32 Magic = 0;
	int32 Version = 0;
	int32 LoadedStateDim = 0;
	int32 LoadedActionDim = 0;
	TArray<float> LoadedActionLow;
	TArray<float> LoadedActionHigh;
	uint8 OptimizerByte = 0;
	float LoadedActorLearningRate = 0.0f;
	float LoadedCriticLearningRate = 0.0f;
	float LoadedGamma = 0.0f;
	float LoadedTau = 0.0f;
	int32 LoadedBatchSize = 0;
	int32 LoadedReplayBufferSize = 0;
	int32 LoadedMinExperienceToTrain = 0;
	float LoadedNoiseStdDev = 0.0f;
	int32 LoadedTrainingStepsCounter = 0;
	int32 LegacyReplayWriteIndex = 0;
	uint8 EvaluationByte = 0;
	int32 LegacyTransitionCount = 0;
	Archive << Magic;
	Archive << Version;
	if (Archive.IsError() || Magic != DDPGStateMagic
		|| (Version != DDPGStateVersion && Version != DDPGLegacyStateVersion))
	{
		return false;
	}
	Archive << LoadedStateDim;
	Archive << LoadedActionDim;
	Archive << LoadedActionLow;
	Archive << LoadedActionHigh;
	Archive << OptimizerByte;
	Archive << LoadedActorLearningRate;
	Archive << LoadedCriticLearningRate;
	Archive << LoadedGamma;
	Archive << LoadedTau;
	Archive << LoadedBatchSize;
	Archive << LoadedReplayBufferSize;
	Archive << LoadedMinExperienceToTrain;
	Archive << LoadedNoiseStdDev;
	Archive << LoadedTrainingStepsCounter;
	if (Version == DDPGLegacyStateVersion)
	{
		Archive << LegacyReplayWriteIndex;
	}
	Archive << EvaluationByte;
	if (Version == DDPGLegacyStateVersion)
	{
		Archive << LegacyTransitionCount;
	}

	bool bValid = !Archive.IsError()
		&& LoadedStateDim > 0 && LoadedActionDim > 0
		&& LoadedActionLow.Num() == LoadedActionDim && LoadedActionHigh.Num() == LoadedActionDim
		&& OptimizerByte <= static_cast<uint8>(ENNOptimizer::Rmsprop) && EvaluationByte <= 1
		&& FMath::IsFinite(LoadedActorLearningRate) && LoadedActorLearningRate > 0.0f
		&& FMath::IsFinite(LoadedCriticLearningRate) && LoadedCriticLearningRate > 0.0f
		&& FMath::IsFinite(LoadedGamma) && LoadedGamma >= 0.0f && LoadedGamma <= 1.0f
		&& FMath::IsFinite(LoadedTau) && LoadedTau > 0.0f && LoadedTau < 1.0f
		&& LoadedBatchSize > 0 && LoadedReplayBufferSize >= LoadedBatchSize
		&& LoadedReplayBufferSize <= RLExperienceLimits::MaxCapacity
		&& LoadedMinExperienceToTrain >= LoadedBatchSize
		&& LoadedMinExperienceToTrain <= LoadedReplayBufferSize
		&& FMath::IsFinite(LoadedNoiseStdDev) && LoadedNoiseStdDev >= 0.0f
		&& LoadedTrainingStepsCounter >= 0;
	if (Version == DDPGLegacyStateVersion)
	{
		// The legacy replay is not read, but its header must still describe a coherent sidecar.
		bValid = bValid && LegacyTransitionCount >= 0 && LegacyTransitionCount <= LoadedReplayBufferSize
			&& LegacyReplayWriteIndex >= 0 && LegacyReplayWriteIndex < LoadedReplayBufferSize
			&& (LegacyTransitionCount == LoadedReplayBufferSize || LegacyReplayWriteIndex == LegacyTransitionCount);
	}
	for (int32 ActionIndex = 0; bValid && ActionIndex < LoadedActionDim; ++ActionIndex)
	{
		bValid = FMath::IsFinite(LoadedActionLow[ActionIndex])
			&& FMath::IsFinite(LoadedActionHigh[ActionIndex])
			&& LoadedActionLow[ActionIndex] < LoadedActionHigh[ActionIndex];
	}
	if (!bValid)
	{
		return false;
	}

	// Replay memory: version 2 embeds a DRLX container, which is validated and swapped in atomically.
	// Nothing below this block can fail, so a refused container leaves the agent unchanged.
	const FRLExperienceLayout LoadedLayout = DDPGMakeExperienceLayout(LoadedReplayBufferSize, LoadedStateDim, LoadedActionDim);
	if (Version == DDPGStateVersion)
	{
		int32 BlobSize = 0;
		Archive << BlobSize;
		if (Archive.IsError() || BlobSize < 0 || static_cast<int64>(BlobSize) != Archive.TotalSize() - Archive.Tell())
		{
			return false;
		}
		TArray<uint8> ReplayBlob;
		ReplayBlob.SetNumUninitialized(BlobSize);
		Archive.Serialize(ReplayBlob.GetData(), BlobSize);
		FString ReplayError;
		if (Archive.IsError() || !ExperienceStore.DeserializeFromBytes(ReplayBlob, ReplayError, &LoadedLayout))
		{
			UE_LOG(LogDeepRL, Error, TEXT("DDPG LoadAgent: The replay container is invalid (%s)."), *ReplayError);
			return false;
		}
	}
	else
	{
		FString StoreError;
		if (!ExperienceStore.Initialize(LoadedLayout, StoreError))
		{
			return false;
		}
		UE_LOG(LogDeepRL, Warning,
			TEXT("DDPG LoadAgent: Legacy replay (sidecar version 1, %d transitions) ignored; the agent restarts with an empty replay memory."),
			LegacyTransitionCount);
	}

	StateDim = LoadedStateDim;
	ActionDim = LoadedActionDim;
	ActionLow = MoveTemp(LoadedActionLow);
	ActionHigh = MoveTemp(LoadedActionHigh);
	Optimizer = static_cast<ENNOptimizer>(OptimizerByte);
	ActorLearningRate = LoadedActorLearningRate;
	CriticLearningRate = LoadedCriticLearningRate;
	Gamma = LoadedGamma;
	Tau = LoadedTau;
	BatchSize = LoadedBatchSize;
	ReplayBufferSize = LoadedReplayBufferSize;
	MinExperienceToTrain = LoadedMinExperienceToTrain;
	NoiseStdDev = LoadedNoiseStdDev;
	TrainingStepsCounter = LoadedTrainingStepsCounter;
	bEvaluationMode = EvaluationByte != 0;
	return true;
}
