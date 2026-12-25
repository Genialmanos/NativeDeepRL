// Copyright (c) 2026 Génialmanos. See LICENSE.txt.

#include "SACAgent.h"
#include "NativeDeepRL.h"
#include "IO/RLPathPolicy.h"

#include "HAL/FileManager.h"
#include "Misc/FileHelper.h"
#include "Misc/Paths.h"
#include "Serialization/BufferArchive.h"
#include "Serialization/MemoryReader.h"

namespace
{
	constexpr uint32 SACStateMagic = 0x53414331; // SAC1
	// v1 embedded one record per transition; v2 embeds a DRLX experience container.
	constexpr int32 SACStateVersion = 2;
	constexpr int32 SACLegacyStateVersion = 1;
	constexpr int32 SACStoreSeedOffset = 6;
	constexpr int32 MaxNetworkDimension = 65536;
	constexpr int32 MaxActionDimension = 4096;
	constexpr int32 MaxReplayCapacity = 10000000;
	constexpr int32 MaxNetworkLayers = 128;
	constexpr int32 MaxSidecarBytes = 1024 * 1024 * 1024;
	constexpr float MinAllowedLogStd = -80.0f;
	constexpr float MaxAllowedLogStd = 20.0f;
	constexpr float MinLogAlpha = -20.0f;
	constexpr float MaxLogAlpha = 5.0f;
	constexpr float MaxGradientMagnitude = 1000000.0f;
	constexpr float MaxCriticTargetMagnitude = 1000000.0f;
	constexpr double LogTwoPi = 1.83787706640934548356;

	// Empty for a rejected prefix, which no file operation can open.
	FString GetSACStatePath(const FString& FilePath)
	{
		FString FullPath;
		FString PathError;
		RLPathPolicy::ResolvePrefixedFile(RLPathPolicy::ERoot::SavedModels, FilePath, TEXT(".sac"),
			FullPath, PathError);
		return FullPath;
	}

	bool IsValidLayerConfiguration(const TArray<int32>& LayerSizes,
		const TArray<ENNActivationFunction>& Activations)
	{
		if (LayerSizes.Num() < 2 || LayerSizes.Num() > MaxNetworkLayers
			|| Activations.Num() != LayerSizes.Num() - 1)
		{
			return false;
		}
		for (const int32 Size : LayerSizes)
		{
			if (Size <= 0 || Size > MaxNetworkDimension)
			{
				return false;
			}
		}
		return true;
	}

	// SAC-prefixed helpers avoid anonymous-namespace name collisions when unity builds merge .cpp files.
	void SACWriteFloatArray(FArchive& Archive, const TArray<float>& Values)
	{
		int32 Count = Values.Num();
		Archive << Count;
		for (float Value : Values)
		{
			Archive << Value;
		}
	}

	bool SACReadFloatArray(FArchive& Archive, int32 ExpectedCount, int32 MaxCount, TArray<float>& OutValues)
	{
		int32 Count = 0;
		Archive << Count;
		if (Archive.IsError() || Count < 0 || Count > MaxCount
			|| (ExpectedCount >= 0 && Count != ExpectedCount))
		{
			return false;
		}
		OutValues.SetNumUninitialized(Count);
		for (float& Value : OutValues)
		{
			Archive << Value;
			if (Archive.IsError() || !FMath::IsFinite(Value))
			{
				return false;
			}
		}
		return true;
	}

	FRLExperienceLayout SACMakeExperienceLayout(int32 Capacity, int32 StateDim, int32 ActionDim)
	{
		FRLExperienceLayout Layout;
		Layout.Capacity = Capacity;
		Layout.ObservationSize = StateDim;
		Layout.ActionSize = ActionDim;
		return Layout;
	}

	bool TryFiniteFloat(double Value, float& OutValue)
	{
		if (!FMath::IsFinite(Value))
		{
			return false;
		}
		const double MaxSafeFloat = static_cast<double>(TNumericLimits<float>::Max()) * 0.25;
		OutValue = static_cast<float>(FMath::Clamp(Value, -MaxSafeFloat, MaxSafeFloat));
		return FMath::IsFinite(OutValue);
	}
}

USACAgent::USACAgent()
{
	Actor = nullptr;
	Critic1 = nullptr;
	Critic2 = nullptr;
	TargetCritic1 = nullptr;
	TargetCritic2 = nullptr;
}

bool USACAgent::IsFiniteArray(const TArray<float>& Values)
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

void USACAgent::InitializeAgent(
	const TArray<int32>& ActorLayerSizes,
	const TArray<int32>& CriticLayerSizes,
	const TArray<ENNActivationFunction>& ActorActivations,
	const TArray<ENNActivationFunction>& CriticActivations,
	const TArray<float>& InActionLow,
	const TArray<float>& InActionHigh,
	ENNOptimizer InOptimizer,
	float InActorLearningRate,
	float InCriticLearningRate,
	float InAlphaLearningRate,
	float InGamma,
	float InTau,
	int32 InBatchSize,
	int32 InReplayBufferSize,
	int32 InMinExperienceToTrain,
	float InInitialAlpha,
	bool bInAutoTuneEntropy,
	bool bInUseDefaultTargetEntropy,
	float InTargetEntropy,
	float InLogStdMin,
	float InLogStdMax)
{
	bIsInitialized = false;
	if (!IsValidLayerConfiguration(ActorLayerSizes, ActorActivations)
		|| !IsValidLayerConfiguration(CriticLayerSizes, CriticActivations))
	{
		UE_LOG(LogDeepRL, Error, TEXT("SAC InitializeAgent: Invalid network configuration."));
		return;
	}

	const int32 NewActionDim = InActionLow.Num();
	const int32 NewStateDim = ActorLayerSizes[0];
	if (NewActionDim <= 0 || NewActionDim > MaxActionDimension
		|| InActionHigh.Num() != NewActionDim
		|| ActorLayerSizes.Last() != 2 * NewActionDim
		|| CriticLayerSizes[0] != NewStateDim + NewActionDim
		|| CriticLayerSizes.Last() != 1)
	{
		UE_LOG(LogDeepRL, Error, TEXT("SAC InitializeAgent: State, action, bounds or network dimensions are inconsistent."));
		return;
	}
	for (int32 ActionIndex = 0; ActionIndex < NewActionDim; ++ActionIndex)
	{
		if (!FMath::IsFinite(InActionLow[ActionIndex]) || !FMath::IsFinite(InActionHigh[ActionIndex])
			|| InActionLow[ActionIndex] >= InActionHigh[ActionIndex])
		{
			UE_LOG(LogDeepRL, Error, TEXT("SAC InitializeAgent: Every action bound must be finite and Low < High."));
			return;
		}
	}

	const float EffectiveTargetEntropy = bInUseDefaultTargetEntropy
		? -static_cast<float>(NewActionDim) : InTargetEntropy;
	const bool bHyperparametersValid =
		FMath::IsFinite(InActorLearningRate) && InActorLearningRate > 0.0f
		&& FMath::IsFinite(InCriticLearningRate) && InCriticLearningRate > 0.0f
		&& FMath::IsFinite(InAlphaLearningRate) && InAlphaLearningRate > 0.0f
		&& FMath::IsFinite(InGamma) && InGamma >= 0.0f && InGamma <= 1.0f
		&& FMath::IsFinite(InTau) && InTau > 0.0f && InTau < 1.0f
		&& InBatchSize > 0 && InReplayBufferSize >= InBatchSize
		&& InReplayBufferSize <= MaxReplayCapacity
		&& InMinExperienceToTrain >= InBatchSize && InMinExperienceToTrain <= InReplayBufferSize
		&& FMath::IsFinite(InInitialAlpha) && InInitialAlpha > 0.0f
		&& InInitialAlpha <= MaxGradientMagnitude
		&& FMath::IsFinite(EffectiveTargetEntropy)
		&& FMath::IsFinite(InLogStdMin) && FMath::IsFinite(InLogStdMax)
		&& InLogStdMin >= MinAllowedLogStd && InLogStdMax <= MaxAllowedLogStd
		&& InLogStdMin < InLogStdMax
		&& FMath::IsFinite(LogProbabilityEpsilon) && LogProbabilityEpsilon > 0.0f
		&& LogProbabilityEpsilon <= 1.0f;
	if (!bHyperparametersValid)
	{
		UE_LOG(LogDeepRL, Error, TEXT("SAC InitializeAgent: Invalid hyperparameters."));
		return;
	}

	TArray<ENNActivationFunction> EffectiveActorActivations = ActorActivations;
	if (EffectiveActorActivations.Last() != ENNActivationFunction::Linear)
	{
		UE_LOG(LogDeepRL, Warning, TEXT("SAC InitializeAgent: Actor output activation must be Linear; overriding it."));
		EffectiveActorActivations.Last() = ENNActivationFunction::Linear;
	}
	TArray<ENNActivationFunction> EffectiveCriticActivations = CriticActivations;
	if (EffectiveCriticActivations.Last() != ENNActivationFunction::Linear)
	{
		UE_LOG(LogDeepRL, Warning, TEXT("SAC InitializeAgent: Critic output activation must be Linear; overriding it."));
		EffectiveCriticActivations.Last() = ENNActivationFunction::Linear;
	}

	StateDim = NewStateDim;
	ActionDim = NewActionDim;
	ActionLow = InActionLow;
	ActionHigh = InActionHigh;
	Optimizer = InOptimizer;
	ActorLearningRate = InActorLearningRate;
	CriticLearningRate = InCriticLearningRate;
	AlphaLearningRate = InAlphaLearningRate;
	Gamma = InGamma;
	Tau = InTau;
	BatchSize = InBatchSize;
	ReplayBufferSize = InReplayBufferSize;
	MinExperienceToTrain = InMinExperienceToTrain;
	InitialAlpha = InInitialAlpha;
	bAutoTuneEntropy = bInAutoTuneEntropy;
	bUseDefaultTargetEntropy = bInUseDefaultTargetEntropy;
	TargetEntropy = EffectiveTargetEntropy;
	LogStdMin = InLogStdMin;
	LogStdMax = InLogStdMax;
	bEvaluationMode = false;
	LogAlpha = FMath::Clamp(FMath::Loge(InitialAlpha), MinLogAlpha, MaxLogAlpha);
	AlphaFirstMoment = 0.0f;
	AlphaSecondMoment = 0.0f;
	AlphaOptimizerStep = 0;
	TrainingStepsCounter = 0;
	{
		FString StoreError;
		if (!ExperienceStore.Initialize(SACMakeExperienceLayout(InReplayBufferSize, NewStateDim, NewActionDim), StoreError))
		{
			UE_LOG(LogDeepRL, Error, TEXT("SAC InitializeAgent: Cannot create the experience store (%s)."), *StoreError);
			return;
		}
		if (bUseSeededRandom)
		{
			ExperienceStore.SetSeed(RandomSeed + SACStoreSeedOffset);
		}
	}

	Actor = NewObject<UNeuralNetwork>(this);
	Critic1 = NewObject<UNeuralNetwork>(this);
	Critic2 = NewObject<UNeuralNetwork>(this);
	TargetCritic1 = NewObject<UNeuralNetwork>(this);
	TargetCritic2 = NewObject<UNeuralNetwork>(this);
	// Install derived seeds before creation because CreateNeuralNetwork draws initial weights.
	if (bUseSeededRandom)
	{
		Actor->SetRandomSeed(RandomSeed + 1);
		Critic1->SetRandomSeed(RandomSeed + 2);
		Critic2->SetRandomSeed(RandomSeed + 3);
		TargetCritic1->SetRandomSeed(RandomSeed + 4);
		TargetCritic2->SetRandomSeed(RandomSeed + 5);
	}
	Actor->CreateNeuralNetwork(ActorLayerSizes.Num(), ActorLayerSizes, EffectiveActorActivations,
		Optimizer, ENNWeightInit::Xavier, ENNLossType::No_clipping, 1.0f);
	Critic1->CreateNeuralNetwork(CriticLayerSizes.Num(), CriticLayerSizes, EffectiveCriticActivations,
		Optimizer, ENNWeightInit::Xavier, ENNLossType::No_clipping, 1.0f);
	Critic2->CreateNeuralNetwork(CriticLayerSizes.Num(), CriticLayerSizes, EffectiveCriticActivations,
		Optimizer, ENNWeightInit::Xavier, ENNLossType::No_clipping, 1.0f);
	TargetCritic1->CreateNeuralNetwork(CriticLayerSizes.Num(), CriticLayerSizes, EffectiveCriticActivations,
		Optimizer, ENNWeightInit::Xavier, ENNLossType::No_clipping, 1.0f);
	TargetCritic2->CreateNeuralNetwork(CriticLayerSizes.Num(), CriticLayerSizes, EffectiveCriticActivations,
		Optimizer, ENNWeightInit::Xavier, ENNLossType::No_clipping, 1.0f);

	if (!TargetCritic1->CopyWeightsFrom(Critic1) || !TargetCritic2->CopyWeightsFrom(Critic2))
	{
		UE_LOG(LogDeepRL, Error, TEXT("SAC InitializeAgent: Failed to synchronize target critics."));
		return;
	}
	bIsInitialized = true;
}

void USACAgent::SetRandomSeed(int32 InSeed)
{
	RandomSeed = InSeed;
	bUseSeededRandom = true;
	RandomStream.Initialize(InSeed);

	if (Actor)         { Actor->SetRandomSeed(InSeed + 1); }
	if (Critic1)       { Critic1->SetRandomSeed(InSeed + 2); }
	if (Critic2)       { Critic2->SetRandomSeed(InSeed + 3); }
	if (TargetCritic1) { TargetCritic1->SetRandomSeed(InSeed + 4); }
	if (TargetCritic2) { TargetCritic2->SetRandomSeed(InSeed + 5); }
	ExperienceStore.SetSeed(InSeed + SACStoreSeedOffset);

	UE_LOG(LogDeepRL, Log, TEXT("SAC Agent: random seed set to %d."), InSeed);
}

float USACAgent::RandUnit() const
{
	return bUseSeededRandom ? RandomStream.FRand() : FMath::FRand();
}

float USACAgent::SampleStandardGaussian() const
{
	const float U1 = FMath::Max(RandUnit(), 1.e-7f);
	const float U2 = RandUnit();
	return FMath::Sqrt(-2.0f * FMath::Loge(U1)) * FMath::Cos(2.0f * PI * U2);
}

bool USACAgent::ComputeSquashedLogProbability(const TArray<float>& Action,
	const TArray<float>& InLogStd, const TArray<float>& Epsilon,
	float InLogProbabilityEpsilon, float& OutLogProbability)
{
	OutLogProbability = 0.0f;
	if (Action.IsEmpty() || Action.Num() != InLogStd.Num() || Action.Num() != Epsilon.Num()
		|| !IsFiniteArray(Action) || !IsFiniteArray(InLogStd) || !IsFiniteArray(Epsilon)
		|| !FMath::IsFinite(InLogProbabilityEpsilon) || InLogProbabilityEpsilon <= 0.0f
		|| InLogProbabilityEpsilon > 1.0f)
	{
		return false;
	}

	double LogProbability = 0.0;
	for (int32 ActionIndex = 0; ActionIndex < Action.Num(); ++ActionIndex)
	{
		const double SquashedAction = static_cast<double>(Action[ActionIndex]);
		const double LogStdValue = static_cast<double>(InLogStd[ActionIndex]);
		const double EpsilonValue = static_cast<double>(Epsilon[ActionIndex]);
		if (FMath::Abs(SquashedAction) > 1.0 + UE_KINDA_SMALL_NUMBER
			|| LogStdValue < MinAllowedLogStd || LogStdValue > MaxAllowedLogStd)
		{
			return false;
		}
		const double GaussianTerm = -0.5 * (EpsilonValue * EpsilonValue + 2.0 * LogStdValue + LogTwoPi);
		const double JacobianArgument = FMath::Max(
			1.0 - SquashedAction * SquashedAction + static_cast<double>(InLogProbabilityEpsilon),
			static_cast<double>(InLogProbabilityEpsilon));
		LogProbability += GaussianTerm - FMath::Loge(JacobianArgument);
		if (!FMath::IsFinite(LogProbability))
		{
			return false;
		}
	}
	return TryFiniteFloat(LogProbability, OutLogProbability);
}

bool USACAgent::BuildSquashedGaussianSample(const TArray<float>& Mu,
	const TArray<float>& RawLogStd, const TArray<float>& Epsilon,
	float InLogStdMin, float InLogStdMax, float InLogProbabilityEpsilon,
	FSACPolicySample& OutSample)
{
	OutSample = FSACPolicySample();
	if (Mu.IsEmpty() || Mu.Num() != RawLogStd.Num() || Mu.Num() != Epsilon.Num()
		|| !IsFiniteArray(Mu) || !IsFiniteArray(RawLogStd) || !IsFiniteArray(Epsilon)
		|| !FMath::IsFinite(InLogStdMin) || !FMath::IsFinite(InLogStdMax)
		|| InLogStdMin < MinAllowedLogStd || InLogStdMax > MaxAllowedLogStd
		|| InLogStdMin >= InLogStdMax)
	{
		return false;
	}

	OutSample.Action.SetNumUninitialized(Mu.Num());
	OutSample.LogStd.SetNumUninitialized(Mu.Num());
	OutSample.StandardDeviation.SetNumUninitialized(Mu.Num());
	for (int32 ActionIndex = 0; ActionIndex < Mu.Num(); ++ActionIndex)
	{
		const float ClippedLogStd = FMath::Clamp(RawLogStd[ActionIndex], InLogStdMin, InLogStdMax);
		const double StandardDeviation = FMath::Exp(static_cast<double>(ClippedLogStd));
		const double Unsquashed = static_cast<double>(Mu[ActionIndex])
			+ StandardDeviation * static_cast<double>(Epsilon[ActionIndex]);
		if (!FMath::IsFinite(StandardDeviation) || !FMath::IsFinite(Unsquashed))
		{
			OutSample = FSACPolicySample();
			return false;
		}
		OutSample.LogStd[ActionIndex] = ClippedLogStd;
		OutSample.StandardDeviation[ActionIndex] = static_cast<float>(StandardDeviation);
		OutSample.Action[ActionIndex] = static_cast<float>(
			FMath::Tanh(FMath::Clamp(Unsquashed, -20.0, 20.0)));
	}
	if (!ComputeSquashedLogProbability(OutSample.Action, OutSample.LogStd, Epsilon,
		InLogProbabilityEpsilon, OutSample.LogProbability))
	{
		OutSample = FSACPolicySample();
		return false;
	}
	return true;
}

bool USACAgent::ComputeCriticTarget(float Reward, bool bIsDone, float DiscountFactor,
	float TargetQ1, float TargetQ2, float Alpha, float NextLogProbability, float& OutTarget)
{
	OutTarget = 0.0f;
	if (!FMath::IsFinite(Reward) || !FMath::IsFinite(DiscountFactor)
		|| DiscountFactor < 0.0f || DiscountFactor > 1.0f
		|| !FMath::IsFinite(TargetQ1) || !FMath::IsFinite(TargetQ2)
		|| !FMath::IsFinite(Alpha) || Alpha <= 0.0f
		|| !FMath::IsFinite(NextLogProbability))
	{
		return false;
	}
	const double Bootstrap = static_cast<double>(FMath::Min(TargetQ1, TargetQ2))
		- static_cast<double>(Alpha) * static_cast<double>(NextLogProbability);
	const double Target = static_cast<double>(Reward) + (bIsDone ? 0.0
		: static_cast<double>(DiscountFactor) * Bootstrap);
	return TryFiniteFloat(Target, OutTarget);
}

bool USACAgent::ComputeActorOutputGradient(const TArray<float>& Action,
	const TArray<float>& StandardDeviation, const TArray<float>& Epsilon,
	const TArray<float>& RawLogStd, const TArray<float>& ActionGradient,
	float Alpha, float InLogStdMin, float InLogStdMax, float InLogProbabilityEpsilon,
	TArray<float>& OutActorGradient)
{
	OutActorGradient.Empty();
	const int32 Dimension = Action.Num();
	if (Dimension <= 0 || StandardDeviation.Num() != Dimension || Epsilon.Num() != Dimension
		|| RawLogStd.Num() != Dimension || ActionGradient.Num() != Dimension
		|| !IsFiniteArray(Action) || !IsFiniteArray(StandardDeviation)
		|| !IsFiniteArray(Epsilon) || !IsFiniteArray(RawLogStd) || !IsFiniteArray(ActionGradient)
		|| !FMath::IsFinite(Alpha) || Alpha <= 0.0f
		|| !FMath::IsFinite(InLogStdMin) || !FMath::IsFinite(InLogStdMax)
		|| InLogStdMin < MinAllowedLogStd || InLogStdMax > MaxAllowedLogStd
		|| InLogStdMin >= InLogStdMax
		|| !FMath::IsFinite(InLogProbabilityEpsilon) || InLogProbabilityEpsilon <= 0.0f)
	{
		return false;
	}

	OutActorGradient.SetNumUninitialized(2 * Dimension);
	for (int32 ActionIndex = 0; ActionIndex < Dimension; ++ActionIndex)
	{
		const double SquashedAction = static_cast<double>(Action[ActionIndex]);
		const double Sigma = static_cast<double>(StandardDeviation[ActionIndex]);
		if (FMath::Abs(SquashedAction) > 1.0 + UE_KINDA_SMALL_NUMBER || Sigma <= 0.0)
		{
			OutActorGradient.Empty();
			return false;
		}
		const double OneMinusActionSquared = FMath::Max(0.0, 1.0 - SquashedAction * SquashedAction);
		const double Qu = static_cast<double>(ActionGradient[ActionIndex]) * OneMinusActionSquared;
		const double Correction = 2.0 * SquashedAction * OneMinusActionSquared
			/ (OneMinusActionSquared + static_cast<double>(InLogProbabilityEpsilon));
		const double SigmaEpsilon = Sigma * static_cast<double>(Epsilon[ActionIndex]);
		const double MuGradient = Qu - static_cast<double>(Alpha) * Correction;
		double LogStdGradient = Qu * SigmaEpsilon
			+ static_cast<double>(Alpha) * (1.0 - Correction * SigmaEpsilon);
		const bool bClampDerivativeActive = RawLogStd[ActionIndex] > InLogStdMin
			&& RawLogStd[ActionIndex] < InLogStdMax;
		if (!bClampDerivativeActive)
		{
			LogStdGradient = 0.0;
		}
		if (!FMath::IsFinite(MuGradient) || !FMath::IsFinite(LogStdGradient))
		{
			OutActorGradient.Empty();
			return false;
		}
		OutActorGradient[ActionIndex] = static_cast<float>(FMath::Clamp(
			MuGradient, -static_cast<double>(MaxGradientMagnitude), static_cast<double>(MaxGradientMagnitude)));
		OutActorGradient[Dimension + ActionIndex] = static_cast<float>(FMath::Clamp(
			LogStdGradient, -static_cast<double>(MaxGradientMagnitude), static_cast<double>(MaxGradientMagnitude)));
	}
	return IsFiniteArray(OutActorGradient);
}

bool USACAgent::ApplyTemperatureAdamStep(float MeanLogProbability, float InTargetEntropy,
	float LearningRate, float& InOutLogAlpha, float& InOutFirstMoment,
	float& InOutSecondMoment, int32& InOutOptimizerStep)
{
	if (!FMath::IsFinite(MeanLogProbability) || !FMath::IsFinite(InTargetEntropy)
		|| !FMath::IsFinite(LearningRate) || LearningRate <= 0.0f
		|| !FMath::IsFinite(InOutLogAlpha) || InOutLogAlpha < MinLogAlpha || InOutLogAlpha > MaxLogAlpha
		|| !FMath::IsFinite(InOutFirstMoment) || !FMath::IsFinite(InOutSecondMoment)
		|| InOutSecondMoment < 0.0f || InOutOptimizerStep < 0 || InOutOptimizerStep == MAX_int32)
	{
		return false;
	}

	constexpr double Beta1 = 0.9;
	constexpr double Beta2 = 0.999;
	constexpr double AdamEpsilon = 1.e-8;
	const double RawGradient = -(static_cast<double>(MeanLogProbability)
		+ static_cast<double>(InTargetEntropy));
	const double Gradient = FMath::Clamp(RawGradient,
		-static_cast<double>(MaxGradientMagnitude), static_cast<double>(MaxGradientMagnitude));
	const int32 NewStep = InOutOptimizerStep + 1;
	const double FirstMoment = Beta1 * static_cast<double>(InOutFirstMoment) + (1.0 - Beta1) * Gradient;
	const double SecondMoment = Beta2 * static_cast<double>(InOutSecondMoment)
		+ (1.0 - Beta2) * Gradient * Gradient;
	const double FirstMomentHat = FirstMoment / (1.0 - FMath::Pow(Beta1, static_cast<double>(NewStep)));
	const double SecondMomentHat = SecondMoment / (1.0 - FMath::Pow(Beta2, static_cast<double>(NewStep)));
	const double NewLogAlpha = FMath::Clamp(static_cast<double>(InOutLogAlpha)
		- static_cast<double>(LearningRate) * FirstMomentHat / (FMath::Sqrt(SecondMomentHat) + AdamEpsilon),
		static_cast<double>(MinLogAlpha), static_cast<double>(MaxLogAlpha));
	if (!FMath::IsFinite(FirstMoment) || !FMath::IsFinite(SecondMoment) || !FMath::IsFinite(NewLogAlpha))
	{
		return false;
	}
	InOutFirstMoment = static_cast<float>(FirstMoment);
	InOutSecondMoment = static_cast<float>(SecondMoment);
	InOutLogAlpha = static_cast<float>(NewLogAlpha);
	InOutOptimizerStep = NewStep;
	return true;
}

float USACAgent::GetAlpha() const
{
	if (!bAutoTuneEntropy)
	{
		return FMath::IsFinite(InitialAlpha) && InitialAlpha > 0.0f ? InitialAlpha : UE_SMALL_NUMBER;
	}
	const float SafeLogAlpha = FMath::Clamp(LogAlpha, MinLogAlpha, MaxLogAlpha);
	const float Alpha = FMath::Exp(SafeLogAlpha);
	return FMath::IsFinite(Alpha) && Alpha > 0.0f ? Alpha : UE_SMALL_NUMBER;
}

TArray<float> USACAgent::ScaleActionToEnvironment(const TArray<float>& NormalizedAction) const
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

TArray<float> USACAgent::NormalizeActionForNetwork(const TArray<float>& Action) const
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

bool USACAgent::SamplePolicy(const TArray<float>& State, FSACPolicySample& OutSample) const
{
	if (!Actor || State.Num() != StateDim || !IsFiniteArray(State))
	{
		return false;
	}
	const TArray<float> ActorOutput = Actor->Predict(State);
	if (ActorOutput.Num() != 2 * ActionDim || !IsFiniteArray(ActorOutput))
	{
		return false;
	}
	TArray<float> Mu;
	TArray<float> RawLogStd;
	TArray<float> Epsilon;
	Mu.Append(ActorOutput.GetData(), ActionDim);
	RawLogStd.Append(ActorOutput.GetData() + ActionDim, ActionDim);
	Epsilon.SetNumUninitialized(ActionDim);
	for (float& Value : Epsilon)
	{
		Value = SampleStandardGaussian();
	}
	return BuildSquashedGaussianSample(Mu, RawLogStd, Epsilon, LogStdMin, LogStdMax,
		LogProbabilityEpsilon, OutSample);
}

TArray<float> USACAgent::SelectAction(const TArray<float>& State, bool bDeterministic)
{
	if (!bIsInitialized || !Actor || State.Num() != StateDim || !IsFiniteArray(State))
	{
		UE_LOG(LogDeepRL, Error, TEXT("SAC SelectAction: Agent is not initialized or state is invalid."));
		return TArray<float>();
	}

	TArray<float> NormalizedAction;
	if (bDeterministic || bEvaluationMode)
	{
		const TArray<float> ActorOutput = Actor->Predict(State);
		if (ActorOutput.Num() != 2 * ActionDim || !IsFiniteArray(ActorOutput))
		{
			UE_LOG(LogDeepRL, Error, TEXT("SAC SelectAction: Actor produced invalid parameters."));
			return TArray<float>();
		}
		NormalizedAction.SetNumUninitialized(ActionDim);
		for (int32 ActionIndex = 0; ActionIndex < ActionDim; ++ActionIndex)
		{
			NormalizedAction[ActionIndex] = FMath::Tanh(FMath::Clamp(
				ActorOutput[ActionIndex], -20.0f, 20.0f));
		}
	}
	else
	{
		FSACPolicySample Sample;
		if (!SamplePolicy(State, Sample))
		{
			UE_LOG(LogDeepRL, Error, TEXT("SAC SelectAction: Stochastic policy sampling failed."));
			return TArray<float>();
		}
		NormalizedAction = MoveTemp(Sample.Action);
	}
	return ScaleActionToEnvironment(NormalizedAction);
}

void USACAgent::StoreTransition(const TArray<float>& State, const TArray<float>& Action,
	float Reward, const TArray<float>& NextState, bool bIsDone)
{
	if (!bIsInitialized || State.Num() != StateDim || NextState.Num() != StateDim
		|| !IsFiniteArray(State) || !IsFiniteArray(NextState) || !FMath::IsFinite(Reward))
	{
		UE_LOG(LogDeepRL, Error, TEXT("SAC StoreTransition: State, next state or reward is invalid."));
		return;
	}
	const TArray<float> NormalizedAction = NormalizeActionForNetwork(Action);
	if (NormalizedAction.Num() != ActionDim)
	{
		UE_LOG(LogDeepRL, Error, TEXT("SAC StoreTransition: Action is invalid or outside ActionLow/ActionHigh."));
		return;
	}

	FRLExperienceStepInput Step;
	Step.Observation = State;
	Step.Action = NormalizedAction; // All SAC networks and replay share normalized action space.
	Step.Reward = Reward;
	Step.bTerminated = bIsDone;
	Step.NextObservation = NextState;
	FString StoreError;
	if (!ExperienceStore.AppendStep(Step, StoreError))
	{
		UE_LOG(LogDeepRL, Error, TEXT("SAC StoreTransition: The experience store refused the step (%s)."), *StoreError);
	}
}

TArray<float> USACAgent::MakeCriticInput(const TArray<float>& State,
	const TArray<float>& NormalizedAction) const
{
	TArray<float> Input;
	Input.Reserve(State.Num() + NormalizedAction.Num());
	Input.Append(State);
	Input.Append(NormalizedAction);
	return Input;
}

bool USACAgent::UpdateTemperature(const TArray<float>& LogProbabilities)
{
	if (!bAutoTuneEntropy)
	{
		return true;
	}
	if (LogProbabilities.IsEmpty() || !IsFiniteArray(LogProbabilities))
	{
		return false;
	}
	double Sum = 0.0;
	for (const float LogProbability : LogProbabilities)
	{
		Sum += static_cast<double>(LogProbability);
	}
	float MeanLogProbability = 0.0f;
	if (!TryFiniteFloat(Sum / static_cast<double>(LogProbabilities.Num()), MeanLogProbability))
	{
		return false;
	}
	return ApplyTemperatureAdamStep(MeanLogProbability, TargetEntropy, AlphaLearningRate,
		LogAlpha, AlphaFirstMoment, AlphaSecondMoment, AlphaOptimizerStep);
}

bool USACAgent::TrainAgent()
{
	if (!bIsInitialized || !Actor || !Critic1 || !Critic2 || !TargetCritic1 || !TargetCritic2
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

	const float Alpha = GetAlpha();
	if (!FMath::IsFinite(Alpha) || Alpha <= 0.0f)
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
		FSACPolicySample NextSample;
		if (!SamplePolicy(RowNextState, NextSample))
		{
			return false;
		}
		const TArray<float> NextCriticInput = MakeCriticInput(RowNextState, NextSample.Action);
		const TArray<float> NextQ1 = TargetCritic1->Predict(NextCriticInput);
		const TArray<float> NextQ2 = TargetCritic2->Predict(NextCriticInput);
		if (NextQ1.Num() != 1 || NextQ2.Num() != 1
			|| !FMath::IsFinite(NextQ1[0]) || !FMath::IsFinite(NextQ2[0]))
		{
			return false;
		}
		float TargetValue = 0.0f;
		if (!ComputeCriticTarget(Batch.Rewards[SampleIndex], Batch.Terminated[SampleIndex] != 0, Gamma,
			NextQ1[0], NextQ2[0], Alpha, NextSample.LogProbability, TargetValue))
		{
			return false;
		}
		TargetValue = FMath::Clamp(TargetValue, -MaxCriticTargetMagnitude, MaxCriticTargetMagnitude);
		States.Add(RowState);
		CriticInputs.Add(MakeCriticInput(RowState, RowAction));
		CriticTargets.Add(TArray<float>{ TargetValue });
	}

	const TArray<float> Critic1Errors = Critic1->TrainRegressionBatch(
		CriticInputs, CriticTargets, TArray<float>(), CriticLearningRate);
	const TArray<float> Critic2Errors = Critic2->TrainRegressionBatch(
		CriticInputs, CriticTargets, TArray<float>(), CriticLearningRate);
	if (Critic1Errors.Num() != BatchSize || Critic2Errors.Num() != BatchSize
		|| !IsFiniteArray(Critic1Errors) || !IsFiniteArray(Critic2Errors))
	{
		return false;
	}

	TArray<TArray<float>> ActorOutputGradients;
	TArray<float> ActorLogProbabilities;
	ActorOutputGradients.Reserve(BatchSize);
	ActorLogProbabilities.Reserve(BatchSize);
	for (const TArray<float>& State : States)
	{
		const TArray<float> ActorOutput = Actor->Predict(State);
		if (ActorOutput.Num() != 2 * ActionDim || !IsFiniteArray(ActorOutput))
		{
			return false;
		}
		TArray<float> Mu;
		TArray<float> RawLogStd;
		TArray<float> Epsilon;
		Mu.Append(ActorOutput.GetData(), ActionDim);
		RawLogStd.Append(ActorOutput.GetData() + ActionDim, ActionDim);
		Epsilon.SetNumUninitialized(ActionDim);
		for (float& Value : Epsilon)
		{
			Value = SampleStandardGaussian();
		}
		FSACPolicySample PolicySample;
		if (!BuildSquashedGaussianSample(Mu, RawLogStd, Epsilon, LogStdMin, LogStdMax,
			LogProbabilityEpsilon, PolicySample))
		{
			return false;
		}

		const TArray<float> CriticInput = MakeCriticInput(State, PolicySample.Action);
		const TArray<float> Q1 = Critic1->Predict(CriticInput);
		const TArray<float> Q2 = Critic2->Predict(CriticInput);
		if (Q1.Num() != 1 || Q2.Num() != 1 || !FMath::IsFinite(Q1[0]) || !FMath::IsFinite(Q2[0]))
		{
			return false;
		}
		UNeuralNetwork* MinimumCritic = Q1[0] <= Q2[0] ? Critic1.Get() : Critic2.Get();
		const TArray<float> CriticInputGradient = MinimumCritic->ComputeInputGradient(
			CriticInput, TArray<float>{ 1.0f });
		if (CriticInputGradient.Num() != StateDim + ActionDim || !IsFiniteArray(CriticInputGradient))
		{
			return false;
		}
		TArray<float> ActionGradient;
		ActionGradient.Append(CriticInputGradient.GetData() + StateDim, ActionDim);
		TArray<float> ActorGradient;
		if (!ComputeActorOutputGradient(PolicySample.Action, PolicySample.StandardDeviation,
			Epsilon, RawLogStd, ActionGradient, Alpha, LogStdMin, LogStdMax,
			LogProbabilityEpsilon, ActorGradient))
		{
			return false;
		}
		ActorOutputGradients.Add(MoveTemp(ActorGradient));
		ActorLogProbabilities.Add(PolicySample.LogProbability);
	}

	// TrainWithOutputGradientBatch applies theta += LR * gradient, preserving the ascent sign of J_pi.
	Actor->TrainWithOutputGradientBatch(States, ActorOutputGradients, ActorLearningRate);
	if (!UpdateTemperature(ActorLogProbabilities))
	{
		return false;
	}
	if (!TargetCritic1->SoftCopyWeightsFrom(Critic1, Tau)
		|| !TargetCritic2->SoftCopyWeightsFrom(Critic2, Tau))
	{
		return false;
	}
	++TrainingStepsCounter;
	return true;
}

void USACAgent::SetEvaluationMode(bool bInEvaluationMode)
{
	bEvaluationMode = bInEvaluationMode;
}

bool USACAgent::SaveAgent(const FString& FilePath)
{
	if (!bIsInitialized || !Actor || !Critic1 || !Critic2 || FilePath.IsEmpty())
	{
		UE_LOG(LogDeepRL, Error, TEXT("SAC SaveAgent: Agent is not initialized or path is empty."));
		return false;
	}
	FString PathError;
	if (!RLPathPolicy::ValidateRelativePath(FilePath, PathError))
	{
		UE_LOG(LogDeepRL, Error, TEXT("SAC SaveAgent: Rejected path '%s' (%s)."), *FilePath, *PathError);
		return false;
	}
	if (!Actor->SaveModel(FilePath + TEXT(".sac.actor"))
		|| !Critic1->SaveModel(FilePath + TEXT(".sac.critic1"))
		|| !Critic2->SaveModel(FilePath + TEXT(".sac.critic2"))
		|| !SaveTrainingState(FilePath))
	{
		UE_LOG(LogDeepRL, Error, TEXT("SAC SaveAgent: Failed to save the complete agent."));
		return false;
	}
	return true;
}

bool USACAgent::SaveTrainingState(const FString& FilePath) const
{
	if (!ExperienceStore.IsInitialized() || ExperienceStore.GetCount() > ReplayBufferSize || ReplayBufferSize > MaxReplayCapacity)
	{
		return false;
	}
	FBufferArchive Archive;
	uint32 Magic = SACStateMagic;
	int32 Version = SACStateVersion;
	int32 SavedStateDim = StateDim;
	int32 SavedActionDim = ActionDim;
	uint8 OptimizerByte = static_cast<uint8>(Optimizer);
	float SavedActorLearningRate = ActorLearningRate;
	float SavedCriticLearningRate = CriticLearningRate;
	float SavedAlphaLearningRate = AlphaLearningRate;
	float SavedGamma = Gamma;
	float SavedTau = Tau;
	int32 SavedBatchSize = BatchSize;
	int32 SavedReplayBufferSize = ReplayBufferSize;
	int32 SavedMinExperienceToTrain = MinExperienceToTrain;
	float SavedInitialAlpha = InitialAlpha;
	uint8 AutoTuneByte = bAutoTuneEntropy ? 1 : 0;
	uint8 DefaultEntropyByte = bUseDefaultTargetEntropy ? 1 : 0;
	float SavedTargetEntropy = TargetEntropy;
	float SavedLogStdMin = LogStdMin;
	float SavedLogStdMax = LogStdMax;
	float SavedLogProbabilityEpsilon = LogProbabilityEpsilon;
	float SavedLogAlpha = LogAlpha;
	float SavedAlphaFirstMoment = AlphaFirstMoment;
	float SavedAlphaSecondMoment = AlphaSecondMoment;
	int32 SavedAlphaOptimizerStep = AlphaOptimizerStep;
	int32 SavedTrainingStepsCounter = TrainingStepsCounter;
	uint8 EvaluationByte = bEvaluationMode ? 1 : 0;

	Archive << Magic;
	Archive << Version;
	Archive << SavedStateDim;
	Archive << SavedActionDim;
	SACWriteFloatArray(Archive, ActionLow);
	SACWriteFloatArray(Archive, ActionHigh);
	Archive << OptimizerByte;
	Archive << SavedActorLearningRate;
	Archive << SavedCriticLearningRate;
	Archive << SavedAlphaLearningRate;
	Archive << SavedGamma;
	Archive << SavedTau;
	Archive << SavedBatchSize;
	Archive << SavedReplayBufferSize;
	Archive << SavedMinExperienceToTrain;
	Archive << SavedInitialAlpha;
	Archive << AutoTuneByte;
	Archive << DefaultEntropyByte;
	Archive << SavedTargetEntropy;
	Archive << SavedLogStdMin;
	Archive << SavedLogStdMax;
	Archive << SavedLogProbabilityEpsilon;
	Archive << SavedLogAlpha;
	Archive << SavedAlphaFirstMoment;
	Archive << SavedAlphaSecondMoment;
	Archive << SavedAlphaOptimizerStep;
	Archive << SavedTrainingStepsCounter;
	Archive << EvaluationByte;
	TArray<uint8> ReplayBlob;
	FString ReplayError;
	if (!ExperienceStore.SerializeToBytes(ReplayBlob, ReplayError))
	{
		UE_LOG(LogDeepRL, Error, TEXT("SAC SaveAgent: The replay memory cannot be serialized (%s)."), *ReplayError);
		return false;
	}
	Archive << ReplayBlob;
	const bool bSaved = Archive.Num() <= MaxSidecarBytes
		&& FFileHelper::SaveArrayToFile(Archive, *GetSACStatePath(FilePath));
	Archive.FlushCache();
	Archive.Empty();
	return bSaved;
}

bool USACAgent::LoadAgent(const FString& FilePath)
{
	bIsInitialized = false;
	FString PathError;
	if (!FilePath.IsEmpty() && !RLPathPolicy::ValidateRelativePath(FilePath, PathError))
	{
		UE_LOG(LogDeepRL, Error, TEXT("SAC LoadAgent: Rejected path '%s' (%s)."), *FilePath, *PathError);
		return false;
	}
	if (FilePath.IsEmpty() || !LoadTrainingState(FilePath))
	{
		UE_LOG(LogDeepRL, Error, TEXT("SAC LoadAgent: Training state is invalid."));
		return false;
	}

	UNeuralNetwork* LoadedActor = NewObject<UNeuralNetwork>(this);
	UNeuralNetwork* LoadedCritic1 = NewObject<UNeuralNetwork>(this);
	UNeuralNetwork* LoadedCritic2 = NewObject<UNeuralNetwork>(this);
	UNeuralNetwork* LoadedTargetCritic1 = NewObject<UNeuralNetwork>(this);
	UNeuralNetwork* LoadedTargetCritic2 = NewObject<UNeuralNetwork>(this);
	if (!LoadedActor->LoadModel(FilePath + TEXT(".sac.actor"))
		|| !LoadedCritic1->LoadModel(FilePath + TEXT(".sac.critic1"))
		|| !LoadedCritic2->LoadModel(FilePath + TEXT(".sac.critic2"))
		|| !LoadedTargetCritic1->LoadModel(FilePath + TEXT(".sac.critic1"))
		|| !LoadedTargetCritic2->LoadModel(FilePath + TEXT(".sac.critic2")))
	{
		UE_LOG(LogDeepRL, Error, TEXT("SAC LoadAgent: One or more network models are invalid."));
		return false;
	}
	const bool bDimensionsValid = LoadedActor->GetInputLayerSize() == StateDim
		&& LoadedActor->GetOutputLayerSize() == 2 * ActionDim
		&& LoadedCritic1->GetInputLayerSize() == StateDim + ActionDim
		&& LoadedCritic1->GetOutputLayerSize() == 1
		&& LoadedCritic2->GetInputLayerSize() == StateDim + ActionDim
		&& LoadedCritic2->GetOutputLayerSize() == 1
		&& LoadedTargetCritic1->GetInputLayerSize() == StateDim + ActionDim
		&& LoadedTargetCritic1->GetOutputLayerSize() == 1
		&& LoadedTargetCritic2->GetInputLayerSize() == StateDim + ActionDim
		&& LoadedTargetCritic2->GetOutputLayerSize() == 1;
	if (!bDimensionsValid)
	{
		UE_LOG(LogDeepRL, Error, TEXT("SAC LoadAgent: Network dimensions do not match the saved state."));
		return false;
	}
	Actor = LoadedActor;
	Critic1 = LoadedCritic1;
	Critic2 = LoadedCritic2;
	TargetCritic1 = LoadedTargetCritic1;
	TargetCritic2 = LoadedTargetCritic2;
	bIsInitialized = true;
	return true;
}

bool USACAgent::LoadTrainingState(const FString& FilePath)
{
	TArray<uint8> BinaryData;
	if (!FFileHelper::LoadFileToArray(BinaryData, *GetSACStatePath(FilePath))
		|| BinaryData.IsEmpty() || BinaryData.Num() > MaxSidecarBytes)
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
	float LoadedAlphaLearningRate = 0.0f;
	float LoadedGamma = 0.0f;
	float LoadedTau = 0.0f;
	int32 LoadedBatchSize = 0;
	int32 LoadedReplayBufferSize = 0;
	int32 LoadedMinExperienceToTrain = 0;
	float LoadedInitialAlpha = 0.0f;
	uint8 AutoTuneByte = 0;
	uint8 DefaultEntropyByte = 0;
	float LoadedTargetEntropy = 0.0f;
	float LoadedLogStdMin = 0.0f;
	float LoadedLogStdMax = 0.0f;
	float LoadedLogProbabilityEpsilon = 0.0f;
	float LoadedLogAlpha = 0.0f;
	float LoadedAlphaFirstMoment = 0.0f;
	float LoadedAlphaSecondMoment = 0.0f;
	int32 LoadedAlphaOptimizerStep = 0;
	int32 LoadedTrainingStepsCounter = 0;
	int32 LegacyReplayWriteIndex = 0;
	uint8 EvaluationByte = 0;
	int32 LegacyTransitionCount = 0;

	Archive << Magic;
	Archive << Version;
	Archive << LoadedStateDim;
	Archive << LoadedActionDim;
	bool bValid = !Archive.IsError() && Magic == SACStateMagic
		&& (Version == SACStateVersion || Version == SACLegacyStateVersion)
		&& LoadedStateDim > 0 && LoadedStateDim <= MaxNetworkDimension
		&& LoadedActionDim > 0 && LoadedActionDim <= MaxActionDimension
		&& SACReadFloatArray(Archive, LoadedActionDim, MaxActionDimension, LoadedActionLow)
		&& SACReadFloatArray(Archive, LoadedActionDim, MaxActionDimension, LoadedActionHigh);
	if (!bValid)
	{
		return false;
	}
	Archive << OptimizerByte;
	Archive << LoadedActorLearningRate;
	Archive << LoadedCriticLearningRate;
	Archive << LoadedAlphaLearningRate;
	Archive << LoadedGamma;
	Archive << LoadedTau;
	Archive << LoadedBatchSize;
	Archive << LoadedReplayBufferSize;
	Archive << LoadedMinExperienceToTrain;
	Archive << LoadedInitialAlpha;
	Archive << AutoTuneByte;
	Archive << DefaultEntropyByte;
	Archive << LoadedTargetEntropy;
	Archive << LoadedLogStdMin;
	Archive << LoadedLogStdMax;
	Archive << LoadedLogProbabilityEpsilon;
	Archive << LoadedLogAlpha;
	Archive << LoadedAlphaFirstMoment;
	Archive << LoadedAlphaSecondMoment;
	Archive << LoadedAlphaOptimizerStep;
	Archive << LoadedTrainingStepsCounter;
	if (Version == SACLegacyStateVersion)
	{
		Archive << LegacyReplayWriteIndex;
	}
	Archive << EvaluationByte;
	if (Version == SACLegacyStateVersion)
	{
		Archive << LegacyTransitionCount;
	}

	bValid = !Archive.IsError()
		&& OptimizerByte <= static_cast<uint8>(ENNOptimizer::Rmsprop)
		&& AutoTuneByte <= 1 && DefaultEntropyByte <= 1 && EvaluationByte <= 1
		&& FMath::IsFinite(LoadedActorLearningRate) && LoadedActorLearningRate > 0.0f
		&& FMath::IsFinite(LoadedCriticLearningRate) && LoadedCriticLearningRate > 0.0f
		&& FMath::IsFinite(LoadedAlphaLearningRate) && LoadedAlphaLearningRate > 0.0f
		&& FMath::IsFinite(LoadedGamma) && LoadedGamma >= 0.0f && LoadedGamma <= 1.0f
		&& FMath::IsFinite(LoadedTau) && LoadedTau > 0.0f && LoadedTau < 1.0f
		&& LoadedBatchSize > 0 && LoadedReplayBufferSize >= LoadedBatchSize
		&& LoadedReplayBufferSize <= MaxReplayCapacity
		&& LoadedMinExperienceToTrain >= LoadedBatchSize
		&& LoadedMinExperienceToTrain <= LoadedReplayBufferSize
		&& FMath::IsFinite(LoadedInitialAlpha) && LoadedInitialAlpha > 0.0f
		&& LoadedInitialAlpha <= MaxGradientMagnitude
		&& FMath::IsFinite(LoadedTargetEntropy)
		&& FMath::IsFinite(LoadedLogStdMin) && FMath::IsFinite(LoadedLogStdMax)
		&& LoadedLogStdMin >= MinAllowedLogStd && LoadedLogStdMax <= MaxAllowedLogStd
		&& LoadedLogStdMin < LoadedLogStdMax
		&& FMath::IsFinite(LoadedLogProbabilityEpsilon)
		&& LoadedLogProbabilityEpsilon > 0.0f && LoadedLogProbabilityEpsilon <= 1.0f
		&& FMath::IsFinite(LoadedLogAlpha)
		&& LoadedLogAlpha >= MinLogAlpha && LoadedLogAlpha <= MaxLogAlpha
		&& FMath::IsFinite(LoadedAlphaFirstMoment)
		&& FMath::IsFinite(LoadedAlphaSecondMoment) && LoadedAlphaSecondMoment >= 0.0f
		&& LoadedAlphaOptimizerStep >= 0 && LoadedTrainingStepsCounter >= 0;
	if (Version == SACLegacyStateVersion)
	{
		// The legacy replay is not read, but its header must still describe a coherent sidecar.
		bValid = bValid && LegacyTransitionCount >= 0 && LegacyTransitionCount <= LoadedReplayBufferSize
			&& LegacyReplayWriteIndex >= 0 && LegacyReplayWriteIndex < LoadedReplayBufferSize
			&& (LegacyTransitionCount == LoadedReplayBufferSize || LegacyReplayWriteIndex == LegacyTransitionCount);
	}
	for (int32 ActionIndex = 0; bValid && ActionIndex < LoadedActionDim; ++ActionIndex)
	{
		bValid = LoadedActionLow[ActionIndex] < LoadedActionHigh[ActionIndex];
	}
	if (!bValid)
	{
		return false;
	}

	// Replay memory: version 2 embeds a DRLX container, which is validated and swapped in atomically.
	// Nothing below this block can fail, so a refused container leaves the agent unchanged.
	const FRLExperienceLayout LoadedLayout = SACMakeExperienceLayout(LoadedReplayBufferSize, LoadedStateDim, LoadedActionDim);
	if (Version == SACStateVersion)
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
			UE_LOG(LogDeepRL, Error, TEXT("SAC LoadAgent: The replay container is invalid (%s)."), *ReplayError);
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
			TEXT("SAC LoadAgent: Legacy replay (sidecar version 1, %d transitions) ignored; the agent restarts with an empty replay memory."),
			LegacyTransitionCount);
	}

	StateDim = LoadedStateDim;
	ActionDim = LoadedActionDim;
	ActionLow = MoveTemp(LoadedActionLow);
	ActionHigh = MoveTemp(LoadedActionHigh);
	Optimizer = static_cast<ENNOptimizer>(OptimizerByte);
	ActorLearningRate = LoadedActorLearningRate;
	CriticLearningRate = LoadedCriticLearningRate;
	AlphaLearningRate = LoadedAlphaLearningRate;
	Gamma = LoadedGamma;
	Tau = LoadedTau;
	BatchSize = LoadedBatchSize;
	ReplayBufferSize = LoadedReplayBufferSize;
	MinExperienceToTrain = LoadedMinExperienceToTrain;
	InitialAlpha = LoadedInitialAlpha;
	bAutoTuneEntropy = AutoTuneByte != 0;
	bUseDefaultTargetEntropy = DefaultEntropyByte != 0;
	TargetEntropy = LoadedTargetEntropy;
	LogStdMin = LoadedLogStdMin;
	LogStdMax = LoadedLogStdMax;
	LogProbabilityEpsilon = LoadedLogProbabilityEpsilon;
	LogAlpha = LoadedLogAlpha;
	AlphaFirstMoment = LoadedAlphaFirstMoment;
	AlphaSecondMoment = LoadedAlphaSecondMoment;
	AlphaOptimizerStep = LoadedAlphaOptimizerStep;
	TrainingStepsCounter = LoadedTrainingStepsCounter;
	bEvaluationMode = EvaluationByte != 0;
	return true;
}
