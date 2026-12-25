// Copyright (c) 2026 Génialmanos. See LICENSE.txt.

#include "TD3Agent.h"
#include "NativeDeepRL.h"
#include "IO/RLPathPolicy.h"

#include "Misc/FileHelper.h"
#include "Misc/Paths.h"
#include "Serialization/BufferArchive.h"
#include "Serialization/MemoryReader.h"

namespace
{
	constexpr uint32 TD3StateMagic = 0x54443353; // TD3S
	constexpr int32 TD3StateVersion = 1;

	// Empty for a rejected prefix, which no file operation can open.
	FString GetTD3StatePath(const FString& FilePath)
	{
		FString FullPath;
		FString PathError;
		RLPathPolicy::ResolvePrefixedFile(RLPathPolicy::ERoot::SavedModels, FilePath, TEXT(".td3"),
			FullPath, PathError);
		return FullPath;
	}
}

UTD3Agent::UTD3Agent()
{
	Critic2 = nullptr;
	TargetCritic2 = nullptr;
}

bool UTD3Agent::IsFiniteTD3Array(const TArray<float>& Values)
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

void UTD3Agent::InitializeAgent(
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
	InitializeTD3Agent(ActorLayerSizes, CriticLayerSizes, ActorActivations, CriticActivations,
		InActionLow, InActionHigh, InOptimizer, InActorLearningRate, InCriticLearningRate,
		InGamma, InTau, InBatchSize, InReplayBufferSize, InMinExperienceToTrain, InNoiseStdDev,
		TargetPolicyNoise, TargetNoiseClip, PolicyDelay);
}

void UTD3Agent::InitializeTD3Agent(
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
	float InNoiseStdDev,
	float InTargetPolicyNoise,
	float InTargetNoiseClip,
	int32 InPolicyDelay)
{
	bIsTD3Initialized = false;
	bIsInitialized = false;
	if (!FMath::IsFinite(InTargetPolicyNoise) || InTargetPolicyNoise < 0.0f
		|| !FMath::IsFinite(InTargetNoiseClip) || InTargetNoiseClip < 0.0f
		|| InPolicyDelay < 1)
	{
		UE_LOG(LogDeepRL, Error, TEXT("TD3 InitializeAgent: Invalid target-noise or policy-delay parameters."));
		return;
	}

	Super::InitializeAgent(ActorLayerSizes, CriticLayerSizes, ActorActivations, CriticActivations,
		InActionLow, InActionHigh, InOptimizer, InActorLearningRate, InCriticLearningRate,
		InGamma, InTau, InBatchSize, InReplayBufferSize, InMinExperienceToTrain, InNoiseStdDev);
	if (!bIsInitialized)
	{
		return;
	}

	TargetPolicyNoise = InTargetPolicyNoise;
	TargetNoiseClip = InTargetNoiseClip;
	PolicyDelay = InPolicyDelay;
	TArray<ENNActivationFunction> EffectiveCriticActivations = CriticActivations;
	EffectiveCriticActivations.Last() = ENNActivationFunction::Linear;

	Critic2 = NewObject<UNeuralNetwork>(this);
	TargetCritic2 = NewObject<UNeuralNetwork>(this);
	if (bUseSeededRandom)
	{
		Critic2->SetRandomSeed(RandomSeed + 5);
		TargetCritic2->SetRandomSeed(RandomSeed + 6);
	}
	Critic2->CreateNeuralNetwork(CriticLayerSizes.Num(), CriticLayerSizes, EffectiveCriticActivations,
		Optimizer, ENNWeightInit::Xavier, ENNLossType::No_clipping, 1.0f);
	TargetCritic2->CreateNeuralNetwork(CriticLayerSizes.Num(), CriticLayerSizes, EffectiveCriticActivations,
		Optimizer, ENNWeightInit::Xavier, ENNLossType::No_clipping, 1.0f);
	if (!TargetCritic2->CopyWeightsFrom(Critic2))
	{
		UE_LOG(LogDeepRL, Error, TEXT("TD3 InitializeAgent: Failed to synchronize the second target critic."));
		bIsInitialized = false;
		return;
	}
	bIsTD3Initialized = true;
}

void UTD3Agent::SetRandomSeed(int32 InSeed)
{
	Super::SetRandomSeed(InSeed); // Also seeds the experience store (seed + 7).

	if (Critic2)       { Critic2->SetRandomSeed(InSeed + 5); }
	if (TargetCritic2) { TargetCritic2->SetRandomSeed(InSeed + 6); }
}

float UTD3Agent::SampleTD3Gaussian() const
{
	const float U1 = FMath::Max(RandUnit(), UE_SMALL_NUMBER);
	const float U2 = RandUnit();
	return FMath::Sqrt(-2.0f * FMath::Loge(U1)) * FMath::Cos(2.0f * PI * U2);
}

TArray<float> UTD3Agent::ApplyTargetPolicySmoothing(const TArray<float>& TargetAction,
	const TArray<float>& Noise, float NoiseClip)
{
	TArray<float> SmoothedAction;
	if (TargetAction.Num() != Noise.Num() || TargetAction.IsEmpty()
		|| !FMath::IsFinite(NoiseClip) || NoiseClip < 0.0f
		|| !IsFiniteTD3Array(TargetAction) || !IsFiniteTD3Array(Noise))
	{
		return SmoothedAction;
	}
	SmoothedAction.SetNumUninitialized(TargetAction.Num());
	for (int32 ActionIndex = 0; ActionIndex < TargetAction.Num(); ++ActionIndex)
	{
		const float ClippedNoise = FMath::Clamp(Noise[ActionIndex], -NoiseClip, NoiseClip);
		SmoothedAction[ActionIndex] = FMath::Clamp(TargetAction[ActionIndex] + ClippedNoise, -1.0f, 1.0f);
	}
	return SmoothedAction;
}

float UTD3Agent::ComputeTwinCriticTarget(float Reward, bool bIsDone, float DiscountFactor,
	float NextQ1, float NextQ2)
{
	return Reward + (bIsDone ? 0.0f : DiscountFactor * FMath::Min(NextQ1, NextQ2));
}

TArray<float> UTD3Agent::MakeTD3CriticInput(const TArray<float>& State,
	const TArray<float>& NormalizedAction) const
{
	TArray<float> Input;
	Input.Reserve(State.Num() + NormalizedAction.Num());
	Input.Append(State);
	Input.Append(NormalizedAction);
	return Input;
}

bool UTD3Agent::TrainAgent()
{
	if (!bIsInitialized || !bIsTD3Initialized || !Actor || !Critic || !Critic2
		|| !TargetActor || !TargetCritic || !TargetCritic2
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
		const TArray<float> BaseTargetAction = TargetActor->Predict(RowNextState);
		if (BaseTargetAction.Num() != ActionDim || !IsFiniteTD3Array(BaseTargetAction))
		{
			return false;
		}
		TArray<float> TargetNoise;
		TargetNoise.SetNumUninitialized(ActionDim);
		for (float& NoiseValue : TargetNoise)
		{
			NoiseValue = TargetPolicyNoise * SampleTD3Gaussian();
		}
		const TArray<float> SmoothedTargetAction = ApplyTargetPolicySmoothing(
			BaseTargetAction, TargetNoise, TargetNoiseClip);
		if (SmoothedTargetAction.Num() != ActionDim)
		{
			return false;
		}
		const TArray<float> TargetInput = MakeTD3CriticInput(RowNextState, SmoothedTargetAction);
		const TArray<float> NextQ1 = TargetCritic->Predict(TargetInput);
		const TArray<float> NextQ2 = TargetCritic2->Predict(TargetInput);
		if (NextQ1.Num() != 1 || NextQ2.Num() != 1
			|| !FMath::IsFinite(NextQ1[0]) || !FMath::IsFinite(NextQ2[0]))
		{
			return false;
		}
		const float TargetValue = ComputeTwinCriticTarget(Batch.Rewards[SampleIndex],
			Batch.Terminated[SampleIndex] != 0, Gamma, NextQ1[0], NextQ2[0]);
		if (!FMath::IsFinite(TargetValue))
		{
			return false;
		}
		States.Add(RowState);
		CriticInputs.Add(MakeTD3CriticInput(RowState, RowAction));
		CriticTargets.Add(TArray<float>{ TargetValue });
	}

	const TArray<float> Critic1Errors = Critic->TrainRegressionBatch(
		CriticInputs, CriticTargets, TArray<float>(), CriticLearningRate);
	const TArray<float> Critic2Errors = Critic2->TrainRegressionBatch(
		CriticInputs, CriticTargets, TArray<float>(), CriticLearningRate);
	if (Critic1Errors.Num() != BatchSize || Critic2Errors.Num() != BatchSize)
	{
		return false;
	}

	++TrainingStepsCounter;
	if ((TrainingStepsCounter % PolicyDelay) != 0)
	{
		return true;
	}

	TArray<TArray<float>> ActorOutputGradients;
	ActorOutputGradients.Reserve(BatchSize);
	for (const TArray<float>& State : States)
	{
		const TArray<float> PredictedAction = Actor->Predict(State);
		if (PredictedAction.Num() != ActionDim || !IsFiniteTD3Array(PredictedAction))
		{
			return false;
		}
		const TArray<float> CriticInputGradient = Critic->ComputeInputGradient(
			MakeTD3CriticInput(State, PredictedAction), TArray<float>{ 1.0f });
		if (CriticInputGradient.Num() != StateDim + ActionDim || !IsFiniteTD3Array(CriticInputGradient))
		{
			return false;
		}
		TArray<float> ActionGradient;
		ActionGradient.Append(CriticInputGradient.GetData() + StateDim, ActionDim);
		ActorOutputGradients.Add(MoveTemp(ActionGradient));
	}
	Actor->TrainWithOutputGradientBatch(States, ActorOutputGradients, ActorLearningRate);

	// TD3 delays the actor and all three target networks together to limit per-update error.
	if (!TargetActor->SoftCopyWeightsFrom(Actor, Tau)
		|| !TargetCritic->SoftCopyWeightsFrom(Critic, Tau)
		|| !TargetCritic2->SoftCopyWeightsFrom(Critic2, Tau))
	{
		return false;
	}
	return true;
}

bool UTD3Agent::SaveAgent(const FString& FilePath)
{
	if (!bIsTD3Initialized || !Critic2)
	{
		return false;
	}
	if (!Super::SaveAgent(FilePath)
		|| !Critic2->SaveModel(FilePath + TEXT(".critic2"))
		|| !SaveTD3State(FilePath))
	{
		UE_LOG(LogDeepRL, Error, TEXT("TD3 SaveAgent: Failed to save the complete agent."));
		return false;
	}
	return true;
}

bool UTD3Agent::SaveTD3State(const FString& FilePath) const
{
	FBufferArchive Archive;
	uint32 Magic = TD3StateMagic;
	int32 Version = TD3StateVersion;
	float SavedTargetPolicyNoise = TargetPolicyNoise;
	float SavedTargetNoiseClip = TargetNoiseClip;
	int32 SavedPolicyDelay = PolicyDelay;
	Archive << Magic;
	Archive << Version;
	Archive << SavedTargetPolicyNoise;
	Archive << SavedTargetNoiseClip;
	Archive << SavedPolicyDelay;
	const bool bSaved = FFileHelper::SaveArrayToFile(Archive, *GetTD3StatePath(FilePath));
	Archive.FlushCache();
	Archive.Empty();
	return bSaved;
}

bool UTD3Agent::LoadAgent(const FString& FilePath)
{
	bIsTD3Initialized = false;
	bIsInitialized = false;
	if (!Super::LoadAgent(FilePath) || !LoadTD3State(FilePath))
	{
		bIsInitialized = false;
		UE_LOG(LogDeepRL, Error, TEXT("TD3 LoadAgent: Base agent or TD3 state is invalid."));
		return false;
	}

	UNeuralNetwork* LoadedCritic2 = NewObject<UNeuralNetwork>(this);
	UNeuralNetwork* LoadedTargetCritic2 = NewObject<UNeuralNetwork>(this);
	if (!LoadedCritic2->LoadModel(FilePath + TEXT(".critic2"))
		|| !LoadedTargetCritic2->LoadModel(FilePath + TEXT(".critic2"))
		|| LoadedCritic2->GetInputLayerSize() != StateDim + ActionDim
		|| LoadedCritic2->GetOutputLayerSize() != 1)
	{
		bIsInitialized = false;
		UE_LOG(LogDeepRL, Error, TEXT("TD3 LoadAgent: Second critic is invalid or dimensionally incompatible."));
		return false;
	}
	Critic2 = LoadedCritic2;
	TargetCritic2 = LoadedTargetCritic2;
	bIsTD3Initialized = true;
	return true;
}

bool UTD3Agent::LoadTD3State(const FString& FilePath)
{
	TArray<uint8> BinaryData;
	if (!FFileHelper::LoadFileToArray(BinaryData, *GetTD3StatePath(FilePath)) || BinaryData.IsEmpty())
	{
		return false;
	}
	FMemoryReader Archive(BinaryData, true);
	uint32 Magic = 0;
	int32 Version = 0;
	float LoadedTargetPolicyNoise = 0.0f;
	float LoadedTargetNoiseClip = 0.0f;
	int32 LoadedPolicyDelay = 0;
	Archive << Magic;
	Archive << Version;
	Archive << LoadedTargetPolicyNoise;
	Archive << LoadedTargetNoiseClip;
	Archive << LoadedPolicyDelay;
	const bool bValid = !Archive.IsError() && Archive.Tell() == Archive.TotalSize()
		&& Magic == TD3StateMagic && Version == TD3StateVersion
		&& FMath::IsFinite(LoadedTargetPolicyNoise) && LoadedTargetPolicyNoise >= 0.0f
		&& FMath::IsFinite(LoadedTargetNoiseClip) && LoadedTargetNoiseClip >= 0.0f
		&& LoadedPolicyDelay >= 1;
	if (!bValid)
	{
		return false;
	}
	TargetPolicyNoise = LoadedTargetPolicyNoise;
	TargetNoiseClip = LoadedTargetNoiseClip;
	PolicyDelay = LoadedPolicyDelay;
	return true;
}
