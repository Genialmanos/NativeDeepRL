// Copyright (c) 2026 Génialmanos. See LICENSE.txt.

#include "Config/RLConfigValidation.h"

#include "Experience/RLExperienceTypes.h"

namespace RLConfigValidationPrivate
{
	/** Replay capacity accepted by the SAC agent, below the experience store's own maximum. */
	constexpr int32 RLConfigMaxSacReplayCapacity = 10000000;
	constexpr int32 RLConfigMaxPpoRolloutSize = 262144;
	constexpr int32 RLConfigMaxPpoUpdateEpochs = 100;
	constexpr float RLConfigMinLogStd = -80.0f;
	constexpr float RLConfigMaxLogStd = 20.0f;
	constexpr float RLConfigMaxAlpha = 1000000.0f;
	constexpr int32 RLConfigMaxEvaluationStarts = 4096;
	constexpr int32 RLConfigMaxClassPathLength = 512;

	FString RLConfigField(const FString& Path, const TCHAR* Name)
	{
		return Path.IsEmpty() ? FString(Name) : Path + TEXT(".") + Name;
	}

	/** Open or closed interval check; the message spells the interval with ISO brackets. */
	void RLConfigCheckFloat(float Value, float Low, bool bLowInclusive, float High, bool bHighInclusive,
		const FString& Field, TArray<FString>& OutErrors)
	{
		const bool bInRange = FMath::IsFinite(Value)
			&& (bLowInclusive ? Value >= Low : Value > Low)
			&& (bHighInclusive ? Value <= High : Value < High);
		if (!bInRange)
		{
			OutErrors.Add(FString::Printf(TEXT("%s must be in %s%g, %g%s (got %g)"), *Field,
				bLowInclusive ? TEXT("[") : TEXT("]"), Low, High, bHighInclusive ? TEXT("]") : TEXT("["), Value));
		}
	}

	void RLConfigCheckFloatAtLeast(float Value, float Low, bool bLowInclusive, const FString& Field, TArray<FString>& OutErrors)
	{
		const bool bInRange = FMath::IsFinite(Value) && (bLowInclusive ? Value >= Low : Value > Low);
		if (!bInRange)
		{
			OutErrors.Add(FString::Printf(TEXT("%s must be finite and %s %g (got %g)"), *Field,
				bLowInclusive ? TEXT(">=") : TEXT(">"), Low, Value));
		}
	}

	void RLConfigCheckInt(int32 Value, int32 Low, int32 High, const FString& Field, TArray<FString>& OutErrors)
	{
		if (Value < Low || Value > High)
		{
			OutErrors.Add(FString::Printf(TEXT("%s must be in [%d, %d] (got %d)"), *Field, Low, High, Value));
		}
	}

	/** Batch, capacity and warmup rules shared by every replay learner. */
	void RLConfigCheckReplay(int32 BatchSize, int32 ReplayBufferSize, int32 WarmupSteps, int32 MaxCapacity,
		const FString& Path, const TCHAR* WarmupName, TArray<FString>& OutErrors)
	{
		RLConfigCheckInt(BatchSize, 1, MaxCapacity, RLConfigField(Path, TEXT("BatchSize")), OutErrors);
		RLConfigCheckInt(ReplayBufferSize, 1, MaxCapacity, RLConfigField(Path, TEXT("ReplayBufferSize")), OutErrors);
		if (BatchSize > 0 && ReplayBufferSize > 0 && ReplayBufferSize < BatchSize)
		{
			OutErrors.Add(FString::Printf(TEXT("%s (%d) must be at least %s (%d)"),
				*RLConfigField(Path, TEXT("ReplayBufferSize")), ReplayBufferSize, *RLConfigField(Path, TEXT("BatchSize")), BatchSize));
		}
		if (WarmupSteps < BatchSize || WarmupSteps > ReplayBufferSize)
		{
			OutErrors.Add(FString::Printf(TEXT("%s (%d) must be between %s (%d) and %s (%d)"),
				*RLConfigField(Path, WarmupName), WarmupSteps, *RLConfigField(Path, TEXT("BatchSize")), BatchSize,
				*RLConfigField(Path, TEXT("ReplayBufferSize")), ReplayBufferSize));
		}
	}

	void RLConfigCheckLogStd(float LogStdMin, float LogStdMax, const FString& Path, TArray<FString>& OutErrors)
	{
		RLConfigCheckFloat(LogStdMin, RLConfigMinLogStd, true, RLConfigMaxLogStd, true, RLConfigField(Path, TEXT("LogStdMin")), OutErrors);
		RLConfigCheckFloat(LogStdMax, RLConfigMinLogStd, true, RLConfigMaxLogStd, true, RLConfigField(Path, TEXT("LogStdMax")), OutErrors);
		if (FMath::IsFinite(LogStdMin) && FMath::IsFinite(LogStdMax) && LogStdMin >= LogStdMax)
		{
			OutErrors.Add(FString::Printf(TEXT("%s (%g) must be below %s (%g)"),
				*RLConfigField(Path, TEXT("LogStdMin")), LogStdMin, *RLConfigField(Path, TEXT("LogStdMax")), LogStdMax));
		}
	}

	/** The DDPG rules, shared with TD3. */
	void RLConfigCheckDdpgFields(const FRLDDPGConfig& Config, const FString& Path, TArray<FString>& OutErrors)
	{
		RLConfigValidation::ValidateNetworkSpec(Config.Network, RLConfigField(Path, TEXT("Network")), OutErrors);
		RLConfigCheckFloat(Config.ActorLearningRate, 0.0f, false, 1.0f, true, RLConfigField(Path, TEXT("ActorLearningRate")), OutErrors);
		RLConfigCheckFloat(Config.CriticLearningRate, 0.0f, false, 1.0f, true, RLConfigField(Path, TEXT("CriticLearningRate")), OutErrors);
		RLConfigCheckFloat(Config.Gamma, 0.0f, true, 1.0f, true, RLConfigField(Path, TEXT("Gamma")), OutErrors);
		RLConfigCheckFloat(Config.Tau, 0.0f, false, 1.0f, false, RLConfigField(Path, TEXT("Tau")), OutErrors);
		RLConfigCheckReplay(Config.BatchSize, Config.ReplayBufferSize, Config.WarmupSteps, RLExperienceLimits::MaxCapacity,
			Path, TEXT("WarmupSteps"), OutErrors);
		RLConfigCheckFloatAtLeast(Config.ExplorationNoise, 0.0f, true, RLConfigField(Path, TEXT("ExplorationNoise")), OutErrors);
	}
}

bool RLConfigValidation::ValidateNetworkSpec(const FRLNetworkSpec& Spec, const FString& Path, TArray<FString>& OutErrors)
{
	using namespace RLConfigValidationPrivate;
	const int32 ErrorsBefore = OutErrors.Num();
	const FString Field = RLConfigField(Path, TEXT("HiddenLayerSizes"));
	if (Spec.HiddenLayerSizes.IsEmpty() || Spec.HiddenLayerSizes.Num() > MaxHiddenLayers)
	{
		OutErrors.Add(FString::Printf(TEXT("%s must hold 1 to %d layers (got %d)"), *Field, MaxHiddenLayers, Spec.HiddenLayerSizes.Num()));
	}
	for (int32 LayerIndex = 0; LayerIndex < Spec.HiddenLayerSizes.Num(); ++LayerIndex)
	{
		const int32 Size = Spec.HiddenLayerSizes[LayerIndex];
		if (Size < 1 || Size > MaxHiddenLayerSize)
		{
			OutErrors.Add(FString::Printf(TEXT("%s[%d] must be in [1, %d] (got %d)"), *Field, LayerIndex, MaxHiddenLayerSize, Size));
		}
	}
	return OutErrors.Num() == ErrorsBefore;
}

bool RLConfigValidation::ValidateCommon(const FRLCommonConfig& Config, const FString& Path, TArray<FString>& OutErrors)
{
	using namespace RLConfigValidationPrivate;
	const int32 ErrorsBefore = OutErrors.Num();
	if (static_cast<uint8>(Config.Algorithm) > static_cast<uint8>(ERLAlgorithm::PPO))
	{
		OutErrors.Add(FString::Printf(TEXT("%s is not a known algorithm (got %d)"), *RLConfigField(Path, TEXT("Algorithm")),
			static_cast<int32>(Config.Algorithm)));
	}
	RLConfigCheckInt(Config.UpdatesPerStep, 1, 1000, RLConfigField(Path, TEXT("UpdatesPerStep")), OutErrors);
	return OutErrors.Num() == ErrorsBefore;
}

bool RLConfigValidation::ValidateStop(const FRLStopConditions& Config, const FString& Path, TArray<FString>& OutErrors)
{
	using namespace RLConfigValidationPrivate;
	const int32 ErrorsBefore = OutErrors.Num();
	RLConfigCheckInt(Config.MaxEpisodes, 0, MAX_int32, RLConfigField(Path, TEXT("MaxEpisodes")), OutErrors);
	RLConfigCheckInt(Config.MaxTotalSteps, 0, MAX_int32, RLConfigField(Path, TEXT("MaxTotalSteps")), OutErrors);
	RLConfigCheckFloatAtLeast(Config.MaxWallClockSeconds, 0.0f, true, RLConfigField(Path, TEXT("MaxWallClockSeconds")), OutErrors);
	if (Config.MaxWin != 0)
	{
		OutErrors.Add(FString::Printf(TEXT("%s must be 0: native runs report no win (got %d)"), *RLConfigField(Path, TEXT("MaxWin")), Config.MaxWin));
	}
	if (Config.MaxLose != 0)
	{
		OutErrors.Add(FString::Printf(TEXT("%s must be 0: native runs report no loss (got %d)"), *RLConfigField(Path, TEXT("MaxLose")), Config.MaxLose));
	}
	if (Config.MaxEpisodes <= 0 && Config.MaxTotalSteps <= 0 && !(Config.MaxWallClockSeconds > 0.0f))
	{
		OutErrors.Add(FString::Printf(TEXT("%s needs at least one of MaxEpisodes, MaxTotalSteps or MaxWallClockSeconds above 0"),
			Path.IsEmpty() ? TEXT("Stop") : *Path));
	}
	return OutErrors.Num() == ErrorsBefore;
}

bool RLConfigValidation::ValidateEvaluation(const FRLEvaluationConfig& Config, const FString& Path, TArray<FString>& OutErrors)
{
	using namespace RLConfigValidationPrivate;
	const int32 ErrorsBefore = OutErrors.Num();

	const FString CheckpointField = RLConfigField(Path, TEXT("CheckpointSteps"));
	for (int32 Index = 0; Index < Config.CheckpointSteps.Num(); ++Index)
	{
		if (Config.CheckpointSteps[Index] < 0)
		{
			OutErrors.Add(FString::Printf(TEXT("%s[%d] must not be negative (got %d)"), *CheckpointField, Index, Config.CheckpointSteps[Index]));
		}
		if (Index > 0 && Config.CheckpointSteps[Index] <= Config.CheckpointSteps[Index - 1])
		{
			OutErrors.Add(FString::Printf(TEXT("%s must increase strictly (entry %d is %d after %d)"), *CheckpointField, Index,
				Config.CheckpointSteps[Index], Config.CheckpointSteps[Index - 1]));
		}
	}

	const FString StartField = RLConfigField(Path, TEXT("StartStates"));
	if (Config.StartStates.Num() > RLConfigMaxEvaluationStarts)
	{
		OutErrors.Add(FString::Printf(TEXT("%s holds %d starts; the maximum is %d"), *StartField, Config.StartStates.Num(), RLConfigMaxEvaluationStarts));
	}
	for (int32 Index = 0; Index < Config.StartStates.Num(); ++Index)
	{
		const TArray<float>& State = Config.StartStates[Index].State;
		if (State.IsEmpty())
		{
			OutErrors.Add(FString::Printf(TEXT("%s[%d] is empty"), *StartField, Index));
		}
		else if (State.Num() != Config.StartStates[0].State.Num())
		{
			OutErrors.Add(FString::Printf(TEXT("%s[%d] has %d values but the first start has %d"), *StartField, Index,
				State.Num(), Config.StartStates[0].State.Num()));
		}
		for (const float Value : State)
		{
			if (!FMath::IsFinite(Value))
			{
				OutErrors.Add(FString::Printf(TEXT("%s[%d] holds a non-finite value"), *StartField, Index));
				break;
			}
		}
	}
	if (!Config.StartStates.IsEmpty() && !Config.Protocol.IsNone())
	{
		OutErrors.Add(FString::Printf(TEXT("%s and %s are exclusive; give one"), *StartField, *RLConfigField(Path, TEXT("Protocol"))));
	}

	RLConfigCheckInt(Config.EpisodeCount, 0, RLConfigMaxEvaluationStarts, RLConfigField(Path, TEXT("EpisodeCount")), OutErrors);
	RLConfigCheckInt(Config.MaxStepsPerEpisode, 0, MAX_int32, RLConfigField(Path, TEXT("MaxStepsPerEpisode")), OutErrors);

	const bool bEvaluates = !Config.CheckpointSteps.IsEmpty() || Config.bEvaluateAtEnd;
	if (bEvaluates && Config.StartStates.IsEmpty() && Config.Protocol.IsNone() && Config.EpisodeCount <= 0)
	{
		OutErrors.Add(FString::Printf(TEXT("%s asks for evaluation blocks but gives no start: set StartStates, Protocol or EpisodeCount"),
			Path.IsEmpty() ? TEXT("Evaluation") : *Path));
	}
	return OutErrors.Num() == ErrorsBefore;
}

bool RLConfigValidation::ValidateEnvironment(const FRLEnvironmentConfig& Config, const FString& Path, TArray<FString>& OutErrors)
{
	using namespace RLConfigValidationPrivate;
	const int32 ErrorsBefore = OutErrors.Num();
	const FString ClassField = RLConfigField(Path, TEXT("ClassPath"));
	if (Config.ClassPath.IsEmpty())
	{
		OutErrors.Add(FString::Printf(TEXT("%s is empty"), *ClassField));
	}
	else
	{
		bool bHasBlank = false;
		for (const TCHAR Character : Config.ClassPath)
		{
			bHasBlank |= FChar::IsWhitespace(Character);
		}
		int32 DotIndex = INDEX_NONE;
		if (!Config.ClassPath.StartsWith(TEXT("/")) || Config.ClassPath.Len() > RLConfigMaxClassPathLength || bHasBlank
			|| !Config.ClassPath.FindLastChar(TEXT('.'), DotIndex) || DotIndex == Config.ClassPath.Len() - 1)
		{
			OutErrors.Add(FString::Printf(
				TEXT("%s must be a class path such as /Script/Module.Class or /Plugin/Folder/BP_Name.BP_Name_C (got \"%s\")"),
				*ClassField, *Config.ClassPath.Left(120)));
		}
	}
	for (const TPair<FName, float>& Parameter : Config.Parameters)
	{
		if (Parameter.Key.IsNone())
		{
			OutErrors.Add(FString::Printf(TEXT("%s holds an unnamed entry"), *RLConfigField(Path, TEXT("Parameters"))));
		}
		if (!FMath::IsFinite(Parameter.Value))
		{
			OutErrors.Add(FString::Printf(TEXT("%s.%s is not finite"), *RLConfigField(Path, TEXT("Parameters")), *Parameter.Key.ToString()));
		}
	}
	return OutErrors.Num() == ErrorsBefore;
}

bool RLConfigValidation::ValidateDQN(const FRLDQNConfig& Config, const FString& Path, TArray<FString>& OutErrors)
{
	using namespace RLConfigValidationPrivate;
	const int32 ErrorsBefore = OutErrors.Num();
	ValidateNetworkSpec(Config.Network, RLConfigField(Path, TEXT("Network")), OutErrors);
	RLConfigCheckFloatAtLeast(Config.GradientClipping, 0.0f, false, RLConfigField(Path, TEXT("GradientClipping")), OutErrors);
	RLConfigCheckFloat(Config.LearningRate, 0.0f, false, 1.0f, true, RLConfigField(Path, TEXT("LearningRate")), OutErrors);
	RLConfigCheckFloat(Config.Gamma, 0.0f, false, 1.0f, false, RLConfigField(Path, TEXT("Gamma")), OutErrors);
	RLConfigCheckFloat(Config.EpsilonStart, 0.0f, true, 1.0f, true, RLConfigField(Path, TEXT("EpsilonStart")), OutErrors);
	RLConfigCheckFloat(Config.EpsilonEnd, 0.0f, true, 1.0f, true, RLConfigField(Path, TEXT("EpsilonEnd")), OutErrors);
	if (FMath::IsFinite(Config.EpsilonStart) && FMath::IsFinite(Config.EpsilonEnd) && Config.EpsilonStart < Config.EpsilonEnd)
	{
		OutErrors.Add(FString::Printf(TEXT("%s (%g) must not be below %s (%g)"),
			*RLConfigField(Path, TEXT("EpsilonStart")), Config.EpsilonStart, *RLConfigField(Path, TEXT("EpsilonEnd")), Config.EpsilonEnd));
	}
	RLConfigCheckFloat(Config.EpsilonDecay, 0.0f, false, 1.0f, true, RLConfigField(Path, TEXT("EpsilonDecay")), OutErrors);
	RLConfigCheckReplay(Config.BatchSize, Config.ReplayBufferSize, Config.MinExperienceToTrain, RLExperienceLimits::MaxCapacity,
		Path, TEXT("MinExperienceToTrain"), OutErrors);
	RLConfigCheckInt(Config.TargetUpdateFrequency, 1, MAX_int32, RLConfigField(Path, TEXT("TargetUpdateFrequency")), OutErrors);
	RLConfigCheckFloat(Config.Tau, 0.0f, true, 1.0f, false, RLConfigField(Path, TEXT("Tau")), OutErrors);
	if (Config.bUseRewardClipping
		&& !(FMath::IsFinite(Config.RewardClipMin) && FMath::IsFinite(Config.RewardClipMax) && Config.RewardClipMin < Config.RewardClipMax))
	{
		OutErrors.Add(FString::Printf(TEXT("%s (%g) must be finite and below %s (%g)"),
			*RLConfigField(Path, TEXT("RewardClipMin")), Config.RewardClipMin, *RLConfigField(Path, TEXT("RewardClipMax")), Config.RewardClipMax));
	}
	RLConfigCheckInt(Config.TrainEveryNSteps, 1, 100, RLConfigField(Path, TEXT("TrainEveryNSteps")), OutErrors);
	RLConfigCheckInt(Config.NStepReturns, 1, 16, RLConfigField(Path, TEXT("NStepReturns")), OutErrors);
	RLConfigCheckFloat(Config.PriorityAlpha, 0.0f, true, 1.0f, true, RLConfigField(Path, TEXT("PriorityAlpha")), OutErrors);
	RLConfigCheckFloat(Config.PriorityBetaStart, 0.0f, true, 1.0f, true, RLConfigField(Path, TEXT("PriorityBetaStart")), OutErrors);
	RLConfigCheckFloatAtLeast(Config.PriorityBetaIncrement, 0.0f, true, RLConfigField(Path, TEXT("PriorityBetaIncrement")), OutErrors);
	RLConfigCheckFloatAtLeast(Config.NoisySigma0, 0.0f, true, RLConfigField(Path, TEXT("NoisySigma0")), OutErrors);
	RLConfigCheckInt(Config.DistributionalAtoms, 2, 501, RLConfigField(Path, TEXT("DistributionalAtoms")), OutErrors);
	if (!(FMath::IsFinite(Config.DistributionalVMin) && FMath::IsFinite(Config.DistributionalVMax)
		&& Config.DistributionalVMin < Config.DistributionalVMax))
	{
		OutErrors.Add(FString::Printf(TEXT("%s (%g) must be finite and below %s (%g)"),
			*RLConfigField(Path, TEXT("DistributionalVMin")), Config.DistributionalVMin,
			*RLConfigField(Path, TEXT("DistributionalVMax")), Config.DistributionalVMax));
	}
	return OutErrors.Num() == ErrorsBefore;
}

bool RLConfigValidation::ValidateDDPG(const FRLDDPGConfig& Config, const FString& Path, TArray<FString>& OutErrors)
{
	const int32 ErrorsBefore = OutErrors.Num();
	RLConfigValidationPrivate::RLConfigCheckDdpgFields(Config, Path, OutErrors);
	return OutErrors.Num() == ErrorsBefore;
}

bool RLConfigValidation::ValidateTD3(const FRLTD3Config& Config, const FString& Path, TArray<FString>& OutErrors)
{
	using namespace RLConfigValidationPrivate;
	const int32 ErrorsBefore = OutErrors.Num();
	RLConfigCheckDdpgFields(Config, Path, OutErrors);
	RLConfigCheckFloatAtLeast(Config.TargetPolicyNoise, 0.0f, true, RLConfigField(Path, TEXT("TargetPolicyNoise")), OutErrors);
	RLConfigCheckFloatAtLeast(Config.TargetNoiseClip, 0.0f, true, RLConfigField(Path, TEXT("TargetNoiseClip")), OutErrors);
	RLConfigCheckInt(Config.PolicyDelay, 1, MAX_int32, RLConfigField(Path, TEXT("PolicyDelay")), OutErrors);
	return OutErrors.Num() == ErrorsBefore;
}

bool RLConfigValidation::ValidateSAC(const FRLSACConfig& Config, const FString& Path, TArray<FString>& OutErrors)
{
	using namespace RLConfigValidationPrivate;
	const int32 ErrorsBefore = OutErrors.Num();
	ValidateNetworkSpec(Config.Network, RLConfigField(Path, TEXT("Network")), OutErrors);
	RLConfigCheckFloat(Config.ActorLearningRate, 0.0f, false, 1.0f, true, RLConfigField(Path, TEXT("ActorLearningRate")), OutErrors);
	RLConfigCheckFloat(Config.CriticLearningRate, 0.0f, false, 1.0f, true, RLConfigField(Path, TEXT("CriticLearningRate")), OutErrors);
	RLConfigCheckFloat(Config.AlphaLearningRate, 0.0f, false, 1.0f, true, RLConfigField(Path, TEXT("AlphaLearningRate")), OutErrors);
	RLConfigCheckFloat(Config.Gamma, 0.0f, true, 1.0f, true, RLConfigField(Path, TEXT("Gamma")), OutErrors);
	RLConfigCheckFloat(Config.Tau, 0.0f, false, 1.0f, false, RLConfigField(Path, TEXT("Tau")), OutErrors);
	RLConfigCheckReplay(Config.BatchSize, Config.ReplayBufferSize, Config.WarmupSteps, RLConfigMaxSacReplayCapacity,
		Path, TEXT("WarmupSteps"), OutErrors);
	RLConfigCheckFloat(Config.InitialAlpha, 0.0f, false, RLConfigMaxAlpha, true, RLConfigField(Path, TEXT("InitialAlpha")), OutErrors);
	if (!Config.bUseDefaultTargetEntropy && !FMath::IsFinite(Config.TargetEntropy))
	{
		OutErrors.Add(FString::Printf(TEXT("%s must be finite"), *RLConfigField(Path, TEXT("TargetEntropy"))));
	}
	RLConfigCheckLogStd(Config.LogStdMin, Config.LogStdMax, Path, OutErrors);
	return OutErrors.Num() == ErrorsBefore;
}

bool RLConfigValidation::ValidatePPO(const FRLPPOConfig& Config, const FString& Path, TArray<FString>& OutErrors)
{
	using namespace RLConfigValidationPrivate;
	const int32 ErrorsBefore = OutErrors.Num();
	ValidateNetworkSpec(Config.Network, RLConfigField(Path, TEXT("Network")), OutErrors);
	RLConfigCheckFloat(Config.ActorLearningRate, 0.0f, false, 1.0f, true, RLConfigField(Path, TEXT("ActorLearningRate")), OutErrors);
	RLConfigCheckFloat(Config.ValueLearningRate, 0.0f, false, 1.0f, true, RLConfigField(Path, TEXT("ValueLearningRate")), OutErrors);
	RLConfigCheckFloat(Config.Gamma, 0.0f, true, 1.0f, true, RLConfigField(Path, TEXT("Gamma")), OutErrors);
	RLConfigCheckFloat(Config.GaeLambda, 0.0f, true, 1.0f, true, RLConfigField(Path, TEXT("GaeLambda")), OutErrors);
	RLConfigCheckFloat(Config.ClipEpsilon, 0.0f, false, 1.0f, true, RLConfigField(Path, TEXT("ClipEpsilon")), OutErrors);
	RLConfigCheckFloat(Config.EntropyCoefficient, 0.0f, true, 1.0f, true, RLConfigField(Path, TEXT("EntropyCoefficient")), OutErrors);
	RLConfigCheckFloat(Config.ValueLossCoefficient, 0.0f, true, 1.0f, true, RLConfigField(Path, TEXT("ValueLossCoefficient")), OutErrors);
	RLConfigCheckInt(Config.RolloutSize, 1, RLConfigMaxPpoRolloutSize, RLConfigField(Path, TEXT("RolloutSize")), OutErrors);
	RLConfigCheckInt(Config.MinibatchSize, 1, RLConfigMaxPpoRolloutSize, RLConfigField(Path, TEXT("MinibatchSize")), OutErrors);
	if (Config.MinibatchSize > Config.RolloutSize)
	{
		OutErrors.Add(FString::Printf(TEXT("%s (%d) must not exceed %s (%d)"),
			*RLConfigField(Path, TEXT("MinibatchSize")), Config.MinibatchSize, *RLConfigField(Path, TEXT("RolloutSize")), Config.RolloutSize));
	}
	RLConfigCheckInt(Config.UpdateEpochs, 1, RLConfigMaxPpoUpdateEpochs, RLConfigField(Path, TEXT("UpdateEpochs")), OutErrors);
	RLConfigCheckLogStd(Config.LogStdMin, Config.LogStdMax, Path, OutErrors);
	return OutErrors.Num() == ErrorsBefore;
}

bool RLConfigValidation::ValidateExperiment(const FRLExperimentConfig& Config, TArray<FString>& OutErrors)
{
	const int32 ErrorsBefore = OutErrors.Num();
	ValidateCommon(Config.Common, TEXT("Common"), OutErrors);
	ValidateStop(Config.Stop, TEXT("Stop"), OutErrors);
	ValidateEvaluation(Config.Evaluation, TEXT("Evaluation"), OutErrors);
	ValidateEnvironment(Config.Environment, TEXT("Environment"), OutErrors);
	switch (Config.Common.Algorithm)
	{
	case ERLAlgorithm::DQN: ValidateDQN(Config.Dqn, TEXT("Dqn"), OutErrors); break;
	case ERLAlgorithm::DDPG: ValidateDDPG(Config.Ddpg, TEXT("Ddpg"), OutErrors); break;
	case ERLAlgorithm::TD3: ValidateTD3(Config.Td3, TEXT("Td3"), OutErrors); break;
	case ERLAlgorithm::SAC: ValidateSAC(Config.Sac, TEXT("Sac"), OutErrors); break;
	case ERLAlgorithm::PPO: ValidatePPO(Config.Ppo, TEXT("Ppo"), OutErrors); break;
	default: break; // Reported by ValidateCommon.
	}

	// A checkpoint beyond the step budget would never run.
	if (Config.Stop.MaxTotalSteps > 0)
	{
		for (int32 Index = 0; Index < Config.Evaluation.CheckpointSteps.Num(); ++Index)
		{
			if (Config.Evaluation.CheckpointSteps[Index] > Config.Stop.MaxTotalSteps)
			{
				OutErrors.Add(FString::Printf(TEXT("Evaluation.CheckpointSteps[%d] (%d) is beyond Stop.MaxTotalSteps (%d)"), Index,
					Config.Evaluation.CheckpointSteps[Index], Config.Stop.MaxTotalSteps));
			}
		}
	}
	return OutErrors.Num() == ErrorsBefore;
}

FString RLConfigValidation::JoinErrors(const TArray<FString>& Errors)
{
	return FString::Join(Errors, TEXT("; "));
}
