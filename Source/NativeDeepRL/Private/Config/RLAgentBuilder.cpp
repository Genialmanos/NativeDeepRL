// Copyright (c) 2026 Génialmanos. See LICENSE.txt.

#include "Config/RLAgentBuilder.h"

#include "Config/RLConfigValidation.h"
#include "DDPGAgent.h"
#include "DeepQLearningAgent.h"
#include "PPOAgent.h"
#include "Policies/RLAgentPolicyAdapters.h"
#include "SACAgent.h"
#include "TD3Agent.h"
#include "UObject/Package.h"
#include "UObject/UnrealType.h"

namespace RLAgentBuilderPrivate
{
	FRLNetworkLayout RLBuilderMakeLayout(int32 InputSize, const FRLNetworkSpec& Spec, int32 OutputSize, ENNActivationFunction OutputActivation)
	{
		FRLNetworkLayout Layout;
		Layout.LayerSizes.Reserve(Spec.HiddenLayerSizes.Num() + 2);
		Layout.LayerSizes.Add(InputSize);
		Layout.LayerSizes.Append(Spec.HiddenLayerSizes);
		Layout.LayerSizes.Add(OutputSize);
		Layout.Activations.Init(Spec.HiddenActivation, Spec.HiddenLayerSizes.Num());
		Layout.Activations.Add(OutputActivation);
		return Layout;
	}

	const TCHAR* RLBuilderAlgorithmName(ERLAlgorithm Algorithm)
	{
		switch (Algorithm)
		{
		case ERLAlgorithm::DQN: return TEXT("DQN");
		case ERLAlgorithm::DDPG: return TEXT("DDPG");
		case ERLAlgorithm::TD3: return TEXT("TD3");
		case ERLAlgorithm::SAC: return TEXT("SAC");
		case ERLAlgorithm::PPO: return TEXT("PPO");
		default: return TEXT("unknown");
		}
	}

	const TCHAR* const RLBuilderInitializationFailed = TEXT("the agent refused its initialization; see the log");
}

const FRLNetworkSpec& RLAgentBuilder::GetSelectedNetworkSpec(const FRLExperimentConfig& Config)
{
	switch (Config.Common.Algorithm)
	{
	case ERLAlgorithm::DQN: return Config.Dqn.Network;
	case ERLAlgorithm::DDPG: return Config.Ddpg.Network;
	case ERLAlgorithm::TD3: return Config.Td3.Network;
	case ERLAlgorithm::PPO: return Config.Ppo.Network;
	case ERLAlgorithm::SAC:
	default: return Config.Sac.Network;
	}
}

bool RLAgentBuilder::DeriveNetworkLayouts(const FRLExperimentConfig& Config, int32 ObservationSize,
	const FRLActionSpec& ActionSpec, FRLAgentNetworkLayouts& OutLayouts, FString& OutError)
{
	using namespace RLAgentBuilderPrivate;
	if (ObservationSize <= 0)
	{
		OutError = TEXT("the observation size must be positive");
		return false;
	}
	const ERLAlgorithm Algorithm = Config.Common.Algorithm;
	const bool bDiscreteAlgorithm = Algorithm == ERLAlgorithm::DQN;
	const ERLActionKind RequiredKind = bDiscreteAlgorithm ? ERLActionKind::Discrete : ERLActionKind::ContinuousBox;
	if (ActionSpec.Kind != RequiredKind)
	{
		OutError = FString::Printf(TEXT("%s needs %s actions, but the environment declares another kind"),
			RLBuilderAlgorithmName(Algorithm), bDiscreteAlgorithm ? TEXT("discrete") : TEXT("continuous"));
		return false;
	}
	const int32 ActionDim = ActionSpec.GetActionDimension();
	const FRLNetworkSpec& Network = GetSelectedNetworkSpec(Config);

	FRLAgentNetworkLayouts Layouts;
	switch (Algorithm)
	{
	case ERLAlgorithm::DQN:
		if (ActionSpec.NumActions < 2)
		{
			OutError = TEXT("DQN needs at least two discrete actions");
			return false;
		}
		Layouts.Primary = RLBuilderMakeLayout(ObservationSize, Network, ActionSpec.NumActions, ENNActivationFunction::Linear);
		break;
	case ERLAlgorithm::DDPG:
	case ERLAlgorithm::TD3:
		Layouts.Primary = RLBuilderMakeLayout(ObservationSize, Network, ActionDim, ENNActivationFunction::Tanh);
		Layouts.Secondary = RLBuilderMakeLayout(ObservationSize + ActionDim, Network, 1, ENNActivationFunction::Linear);
		break;
	case ERLAlgorithm::SAC:
		Layouts.Primary = RLBuilderMakeLayout(ObservationSize, Network, 2 * ActionDim, ENNActivationFunction::Linear);
		Layouts.Secondary = RLBuilderMakeLayout(ObservationSize + ActionDim, Network, 1, ENNActivationFunction::Linear);
		break;
	case ERLAlgorithm::PPO:
		Layouts.Primary = RLBuilderMakeLayout(ObservationSize, Network, 2 * ActionDim, ENNActivationFunction::Linear);
		Layouts.Secondary = RLBuilderMakeLayout(ObservationSize, Network, 1, ENNActivationFunction::Linear);
		break;
	default:
		OutError = TEXT("unknown algorithm");
		return false;
	}
	OutLayouts = MoveTemp(Layouts);
	return true;
}

bool RLAgentBuilder::Build(const FRLExperimentConfig& Config, const FRLObservationSpec& ObservationSpec,
	const FRLActionSpec& ActionSpec, int32 Seed, UObject* Outer, FRLBuiltAgent& OutAgent, FString& OutError)
{
	using namespace RLAgentBuilderPrivate;

	TArray<FString> ConfigErrors;
	if (!RLConfigValidation::ValidateExperiment(Config, ConfigErrors))
	{
		OutError = RLConfigValidation::JoinErrors(ConfigErrors);
		return false;
	}
	FString SpecError;
	if (!ObservationSpec.Validate(SpecError))
	{
		OutError = TEXT("observation spec is invalid: ") + SpecError;
		return false;
	}
	if (!ActionSpec.Validate(SpecError))
	{
		OutError = TEXT("action spec is invalid: ") + SpecError;
		return false;
	}
	const int32 ObservationSize = static_cast<int32>(ObservationSpec.TotalElements());
	FRLAgentNetworkLayouts Layouts;
	if (!DeriveNetworkLayouts(Config, ObservationSize, ActionSpec, Layouts, OutError))
	{
		return false;
	}

	UObject* AgentOuter = Outer ? Outer : static_cast<UObject*>(GetTransientPackage());
	FRLBuiltAgent Built;
	Built.Algorithm = Config.Common.Algorithm;

	switch (Config.Common.Algorithm)
	{
	case ERLAlgorithm::DQN:
	{
		const FRLDQNConfig& Dqn = Config.Dqn;
		UDeepQLearningAgent* Agent = NewObject<UDeepQLearningAgent>(AgentOuter);
		Agent->ConfigureRainbow(Dqn.bUseDoubleDQN, Dqn.bUseDuelingArchitecture, Dqn.bUseNoisyNetworks, Dqn.bUseDistributionalRL,
			Dqn.NStepReturns, Dqn.bUsePrioritizedReplay, Dqn.PriorityAlpha, Dqn.PriorityBetaStart, Dqn.PriorityBetaIncrement,
			Dqn.NoisySigma0, Dqn.DistributionalAtoms, Dqn.DistributionalVMin, Dqn.DistributionalVMax);
		Agent->SetRandomSeed(Seed);
		Agent->InitializeAgent(Layouts.Primary.LayerSizes, Layouts.Primary.Activations, Dqn.Network.Optimizer, Dqn.LearningRate,
			Dqn.Gamma, Dqn.EpsilonStart, Dqn.EpsilonEnd, Dqn.EpsilonDecay, Dqn.BatchSize, Dqn.ReplayBufferSize,
			Dqn.TargetUpdateFrequency, Dqn.MinExperienceToTrain, Dqn.WeightInit, Dqn.LossType, Dqn.GradientClipping, Dqn.Tau,
			Dqn.bUseRewardClipping, Dqn.RewardClipMin, Dqn.RewardClipMax);
		// TrainEveryNSteps is a Blueprint-writable property without a native setter; it is set the way a
		// Blueprint sets it.
		if (Dqn.TrainEveryNSteps != 1)
		{
			const FIntProperty* IntervalProperty = FindFProperty<FIntProperty>(UDeepQLearningAgent::StaticClass(), TEXT("TrainEveryNSteps"));
			if (!IntervalProperty)
			{
				OutError = TEXT("the DQN agent no longer exposes TrainEveryNSteps");
				return false;
			}
			IntervalProperty->SetPropertyValue_InContainer(Agent, Dqn.TrainEveryNSteps);
		}

		// The agent has no public initialization flag: a frozen selection on a zero observation answers
		// with one Q-value per action only when the network exists, and draws no random number.
		TArray<float> Probe;
		Probe.SetNumZeroed(ObservationSize);
		TArray<float> QValues;
		Agent->SetEvaluationMode(true);
		Agent->SelectAction(Probe, QValues);
		Agent->SetEvaluationMode(false);
		if (QValues.Num() != ActionSpec.NumActions)
		{
			OutError = RLBuilderInitializationFailed;
			return false;
		}
		Built.Agent = Agent;
		Built.Policy = MakeShared<FRLDqnPolicyAdapter>(Agent, ObservationSpec, ActionSpec.NumActions);
		Built.GetStoredSteps = [WeakAgent = TWeakObjectPtr<UDeepQLearningAgent>(Agent)]()
		{
			return WeakAgent.IsValid() ? WeakAgent->GetReplayBufferSize() : 0;
		};
		break;
	}
	case ERLAlgorithm::DDPG:
	case ERLAlgorithm::TD3:
	{
		const bool bTd3 = Config.Common.Algorithm == ERLAlgorithm::TD3;
		const FRLDDPGConfig& Ddpg = bTd3 ? static_cast<const FRLDDPGConfig&>(Config.Td3) : Config.Ddpg;
		UDDPGAgent* Agent = bTd3 ? static_cast<UDDPGAgent*>(NewObject<UTD3Agent>(AgentOuter)) : NewObject<UDDPGAgent>(AgentOuter);
		Agent->SetRandomSeed(Seed);
		if (bTd3)
		{
			CastChecked<UTD3Agent>(Agent)->InitializeTD3Agent(Layouts.Primary.LayerSizes, Layouts.Secondary.LayerSizes,
				Layouts.Primary.Activations, Layouts.Secondary.Activations, ActionSpec.Low, ActionSpec.High, Ddpg.Network.Optimizer,
				Ddpg.ActorLearningRate, Ddpg.CriticLearningRate, Ddpg.Gamma, Ddpg.Tau, Ddpg.BatchSize, Ddpg.ReplayBufferSize,
				Ddpg.WarmupSteps, Ddpg.ExplorationNoise, Config.Td3.TargetPolicyNoise, Config.Td3.TargetNoiseClip, Config.Td3.PolicyDelay);
		}
		else
		{
			Agent->InitializeAgent(Layouts.Primary.LayerSizes, Layouts.Secondary.LayerSizes, Layouts.Primary.Activations,
				Layouts.Secondary.Activations, ActionSpec.Low, ActionSpec.High, Ddpg.Network.Optimizer, Ddpg.ActorLearningRate,
				Ddpg.CriticLearningRate, Ddpg.Gamma, Ddpg.Tau, Ddpg.BatchSize, Ddpg.ReplayBufferSize, Ddpg.WarmupSteps,
				Ddpg.ExplorationNoise);
		}
		// The dimensions are only set by a successful initialization.
		if (Agent->StateDim != ObservationSize || Agent->ActionDim != ActionSpec.GetActionDimension()
			|| !Agent->GetExperienceStore().IsInitialized())
		{
			OutError = RLBuilderInitializationFailed;
			return false;
		}
		Built.Agent = Agent;
		Built.Policy = MakeShared<FRLContinuousPolicyAdapter>(Agent);
		Built.WarmupSteps = Ddpg.WarmupSteps;
		Built.bUniformWarmupActions = Ddpg.bUniformWarmupActions;
		Built.GetStoredSteps = [WeakAgent = TWeakObjectPtr<UDDPGAgent>(Agent)]()
		{
			return WeakAgent.IsValid() ? WeakAgent->GetReplayBufferSize() : 0;
		};
		break;
	}
	case ERLAlgorithm::SAC:
	{
		const FRLSACConfig& Sac = Config.Sac;
		USACAgent* Agent = NewObject<USACAgent>(AgentOuter);
		Agent->SetRandomSeed(Seed);
		Agent->InitializeAgent(Layouts.Primary.LayerSizes, Layouts.Secondary.LayerSizes, Layouts.Primary.Activations,
			Layouts.Secondary.Activations, ActionSpec.Low, ActionSpec.High, Sac.Network.Optimizer, Sac.ActorLearningRate,
			Sac.CriticLearningRate, Sac.AlphaLearningRate, Sac.Gamma, Sac.Tau, Sac.BatchSize, Sac.ReplayBufferSize, Sac.WarmupSteps,
			Sac.InitialAlpha, Sac.bAutoTuneEntropy, Sac.bUseDefaultTargetEntropy, Sac.TargetEntropy, Sac.LogStdMin, Sac.LogStdMax);
		if (!Agent->IsInitialized())
		{
			OutError = RLBuilderInitializationFailed;
			return false;
		}
		Built.Agent = Agent;
		Built.Policy = MakeShared<FRLContinuousPolicyAdapter>(Agent);
		Built.WarmupSteps = Sac.WarmupSteps;
		Built.bUniformWarmupActions = Sac.bUniformWarmupActions;
		Built.GetStoredSteps = [WeakAgent = TWeakObjectPtr<USACAgent>(Agent)]()
		{
			return WeakAgent.IsValid() ? WeakAgent->GetReplayBufferSize() : 0;
		};
		break;
	}
	case ERLAlgorithm::PPO:
	{
		const FRLPPOConfig& Ppo = Config.Ppo;
		UPPOAgent* Agent = NewObject<UPPOAgent>(AgentOuter);
		Agent->SetRandomSeed(Seed);
		Agent->InitializeAgent(Layouts.Primary.LayerSizes, Layouts.Secondary.LayerSizes, Layouts.Primary.Activations,
			Layouts.Secondary.Activations, ActionSpec.Low, ActionSpec.High, Ppo.Network.Optimizer, Ppo.ActorLearningRate,
			Ppo.ValueLearningRate, Ppo.Gamma, Ppo.GaeLambda, Ppo.ClipEpsilon, Ppo.EntropyCoefficient, Ppo.ValueLossCoefficient,
			Ppo.RolloutSize, Ppo.MinibatchSize, Ppo.UpdateEpochs, Ppo.LogStdMin, Ppo.LogStdMax);
		if (!Agent->IsInitialized())
		{
			OutError = RLBuilderInitializationFailed;
			return false;
		}
		Built.Agent = Agent;
		Built.Policy = MakeShared<FRLPpoPolicyAdapter>(Agent);
		break;
	}
	default:
		OutError = TEXT("unknown algorithm");
		return false;
	}

	OutAgent = MoveTemp(Built);
	return true;
}
