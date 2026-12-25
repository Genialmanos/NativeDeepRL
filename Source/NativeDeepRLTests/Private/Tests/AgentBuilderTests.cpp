// Copyright (c) 2026 Génialmanos. See LICENSE.txt.

// Tests of the agent builder: network shapes derived from the native configuration, refusals, and
// seeding before initialization.

#include "Misc/AutomationTest.h"

#if WITH_DEV_AUTOMATION_TESTS

#include "Config/RLAgentBuilder.h"
#include "DDPGAgent.h"
#include "DeepQLearningAgent.h"
#include "PPOAgent.h"
#include "RLExperimentTestHelpers.h"
#include "SACAgent.h"
#include "TD3Agent.h"

namespace RLAgentBuilderTestHelpers
{
	using ENNA = ENNActivationFunction;

	FRLExperimentConfig MakeConfig(ERLAlgorithm Algorithm)
	{
		FRLExperimentConfig Config;
		Config.Common.Algorithm = Algorithm;
		Config.Environment.ClassPath = RLExperimentTestHelpers::CartPoleClassPath();
		return Config;
	}

	FRLActionSpec OneAction()
	{
		return FRLActionSpec::MakeContinuousBox({ -1.0f }, { 1.0f });
	}

	FRLActionSpec TwoActions()
	{
		return FRLActionSpec::MakeContinuousBox({ -1.0f, 0.0f }, { 1.0f, 4.0f });
	}

	/** The decision of a freshly built policy in evaluation mode for a fixed observation. */
	TArray<float> FirstDecision(const FRLExperimentConfig& Config, int32 Seed)
	{
		FRLBuiltAgent Built;
		FString Error;
		if (!RLAgentBuilder::Build(Config, FRLObservationSpec::MakeVector(5), OneAction(), Seed, nullptr, Built, Error))
		{
			return {};
		}
		Built.Policy->SetEvaluationMode(true);
		FRLDecisionRequest Request;
		Request.Observation = { 0.3f, -0.2f, 0.5f, 0.8f, 0.1f };
		FRLDecisionResult Result;
		Built.Policy->Decide(Request, Result);
		return Result.ContinuousAction;
	}
}

IMPLEMENT_SIMPLE_AUTOMATION_TEST(FRLAgentBuilderShapesTest,
	"DeepRL.AgentBuilder.ShapesMatchDocumentedDerivations",
	EAutomationTestFlags::EditorContext | EAutomationTestFlags::EngineFilter)
bool FRLAgentBuilderShapesTest::RunTest(const FString& Parameters)
{
	using namespace RLAgentBuilderTestHelpers;
	FRLAgentNetworkLayouts Layouts;
	FString Error;

	// Docs/DeepRL/ContinuousRLRunner.md: DDPG on five observations and one action is [5, 64, 64, 1]
	// and [6, 64, 64, 1], Leaky ReLU hidden, Tanh actor output, Linear critic output.
	TestTrue(TEXT("DDPG derives"), RLAgentBuilder::DeriveNetworkLayouts(MakeConfig(ERLAlgorithm::DDPG), 5, OneAction(), Layouts, Error));
	TestEqual(TEXT("DDPG actor layers"), Layouts.Primary.LayerSizes, TArray<int32>({ 5, 64, 64, 1 }));
	TestEqual(TEXT("DDPG critic layers"), Layouts.Secondary.LayerSizes, TArray<int32>({ 6, 64, 64, 1 }));
	TestEqual(TEXT("DDPG actor activations"), Layouts.Primary.Activations, TArray<ENNA>({ ENNA::Leaky_relu, ENNA::Leaky_relu, ENNA::Tanh }));
	TestEqual(TEXT("DDPG critic activations"), Layouts.Secondary.Activations, TArray<ENNA>({ ENNA::Leaky_relu, ENNA::Leaky_relu, ENNA::Linear }));

	TestTrue(TEXT("TD3 derives"), RLAgentBuilder::DeriveNetworkLayouts(MakeConfig(ERLAlgorithm::TD3), 3, TwoActions(), Layouts, Error));
	TestEqual(TEXT("TD3 actor layers"), Layouts.Primary.LayerSizes, TArray<int32>({ 3, 64, 64, 2 }));
	TestEqual(TEXT("TD3 critic layers"), Layouts.Secondary.LayerSizes, TArray<int32>({ 5, 64, 64, 1 }));
	TestEqual(TEXT("TD3 actor output is Tanh"), Layouts.Primary.Activations.Last(), ENNA::Tanh);

	TestTrue(TEXT("SAC derives"), RLAgentBuilder::DeriveNetworkLayouts(MakeConfig(ERLAlgorithm::SAC), 5, TwoActions(), Layouts, Error));
	TestEqual(TEXT("SAC actor outputs a mean and a log-std per action"), Layouts.Primary.LayerSizes, TArray<int32>({ 5, 64, 64, 4 }));
	TestEqual(TEXT("SAC critic layers"), Layouts.Secondary.LayerSizes, TArray<int32>({ 7, 64, 64, 1 }));
	TestEqual(TEXT("SAC actor output is Linear"), Layouts.Primary.Activations.Last(), ENNA::Linear);

	TestTrue(TEXT("PPO derives"), RLAgentBuilder::DeriveNetworkLayouts(MakeConfig(ERLAlgorithm::PPO), 5, OneAction(), Layouts, Error));
	TestEqual(TEXT("PPO actor layers"), Layouts.Primary.LayerSizes, TArray<int32>({ 5, 64, 64, 2 }));
	TestEqual(TEXT("PPO value layers"), Layouts.Secondary.LayerSizes, TArray<int32>({ 5, 64, 64, 1 }));
	TestEqual(TEXT("PPO value output is Linear"), Layouts.Secondary.Activations.Last(), ENNA::Linear);

	TestTrue(TEXT("DQN derives"), RLAgentBuilder::DeriveNetworkLayouts(MakeConfig(ERLAlgorithm::DQN), 723, FRLActionSpec::MakeDiscrete(5), Layouts, Error));
	TestEqual(TEXT("DQN layers"), Layouts.Primary.LayerSizes, TArray<int32>({ 723, 64, 64, 5 }));
	TestEqual(TEXT("DQN output is Linear"), Layouts.Primary.Activations.Last(), ENNA::Linear);
	TestTrue(TEXT("DQN has one network"), Layouts.Secondary.LayerSizes.IsEmpty());

	// The configured hidden layers and activation are used as given.
	FRLExperimentConfig Custom = MakeConfig(ERLAlgorithm::SAC);
	Custom.Sac.Network.HiddenLayerSizes = { 128, 32, 8 };
	Custom.Sac.Network.HiddenActivation = ENNA::Tanh;
	TestTrue(TEXT("A custom network derives"), RLAgentBuilder::DeriveNetworkLayouts(Custom, 5, OneAction(), Layouts, Error));
	TestEqual(TEXT("Custom actor layers"), Layouts.Primary.LayerSizes, TArray<int32>({ 5, 128, 32, 8, 2 }));
	TestEqual(TEXT("Custom critic layers"), Layouts.Secondary.LayerSizes, TArray<int32>({ 6, 128, 32, 8, 1 }));
	TestEqual(TEXT("Custom activations"), Layouts.Primary.Activations, TArray<ENNA>({ ENNA::Tanh, ENNA::Tanh, ENNA::Tanh, ENNA::Linear }));

	// Built agents have those shapes and the configured hyperparameters.
	FRLBuiltAgent Built;
	const FRLObservationSpec Observation = FRLObservationSpec::MakeVector(5);
	TestTrue(TEXT("DDPG builds"), RLAgentBuilder::Build(MakeConfig(ERLAlgorithm::DDPG), Observation, OneAction(), 11, nullptr, Built, Error));
	if (const UDDPGAgent* Ddpg = Cast<UDDPGAgent>(Built.Agent))
	{
		TestFalse(TEXT("A DDPG config builds a DDPG agent, not TD3"), Ddpg->IsA<UTD3Agent>());
		TestEqual(TEXT("DDPG actor input"), Ddpg->GetActorNetwork()->GetInputLayerSize(), 5);
		TestEqual(TEXT("DDPG actor output"), Ddpg->GetActorNetwork()->GetOutputLayerSize(), 1);
		TestEqual(TEXT("DDPG critic input"), Ddpg->GetCriticNetwork()->GetInputLayerSize(), 6);
		TestEqual(TEXT("DDPG replay capacity"), Ddpg->ReplayBufferSize, 100000);
		TestEqual(TEXT("DDPG warmup"), Ddpg->MinExperienceToTrain, 1000);
		TestEqual(TEXT("DDPG seed"), Ddpg->GetRandomSeed(), 11);
		TestTrue(TEXT("DDPG is seeded"), Ddpg->IsRandomSeeded());
	}
	else
	{
		AddError(TEXT("The DDPG agent is missing"));
	}
	TestEqual(TEXT("DDPG warmup is handed to the runner"), Built.WarmupSteps, 1000);
	TestTrue(TEXT("DDPG warmup is uniform"), Built.bUniformWarmupActions);
	TestTrue(TEXT("DDPG reports its stored steps"), Built.GetStoredSteps && Built.GetStoredSteps() == 0);

	FRLExperimentConfig Td3Config = MakeConfig(ERLAlgorithm::TD3);
	Td3Config.Td3.PolicyDelay = 3;
	Td3Config.Td3.TargetNoiseClip = 0.25f;
	TestTrue(TEXT("TD3 builds"), RLAgentBuilder::Build(Td3Config, Observation, OneAction(), 12, nullptr, Built, Error));
	if (const UTD3Agent* Td3 = Cast<UTD3Agent>(Built.Agent))
	{
		TestEqual(TEXT("TD3 policy delay"), Td3->PolicyDelay, 3);
		TestEqual(TEXT("TD3 noise clip"), Td3->TargetNoiseClip, 0.25f);
		TestNotNull(TEXT("TD3 has a second critic"), Td3->GetCritic2Network());
	}
	else
	{
		AddError(TEXT("The TD3 agent is missing"));
	}

	TestTrue(TEXT("SAC builds"), RLAgentBuilder::Build(MakeConfig(ERLAlgorithm::SAC), Observation, TwoActions(), 13, nullptr, Built, Error));
	if (const USACAgent* Sac = Cast<USACAgent>(Built.Agent))
	{
		TestEqual(TEXT("SAC actor output"), Sac->GetActorNetwork()->GetOutputLayerSize(), 4);
		TestEqual(TEXT("SAC critic input"), Sac->GetCritic1Network()->GetInputLayerSize(), 7);
		TestEqual(TEXT("SAC batch"), Sac->BatchSize, 64);
		TestEqual(TEXT("SAC log-std minimum"), Sac->LogStdMin, -5.0f);
		TestEqual(TEXT("SAC log-std maximum"), Sac->LogStdMax, 1.0f);
		TestEqual(TEXT("SAC default target entropy is minus the action dimension"), Sac->GetEffectiveTargetEntropy(), -2.0f);
	}
	else
	{
		AddError(TEXT("The SAC agent is missing"));
	}

	TestTrue(TEXT("PPO builds"), RLAgentBuilder::Build(MakeConfig(ERLAlgorithm::PPO), Observation, OneAction(), 14, nullptr, Built, Error));
	if (const UPPOAgent* Ppo = Cast<UPPOAgent>(Built.Agent))
	{
		TestEqual(TEXT("PPO actor output"), Ppo->Get_actor_network()->GetOutputLayerSize(), 2);
		TestEqual(TEXT("PPO value output"), Ppo->Get_value_network()->GetOutputLayerSize(), 1);
		TestEqual(TEXT("PPO rollout"), Ppo->Rollout_capacity, 512);
		TestEqual(TEXT("PPO log-std minimum"), Ppo->Log_std_min, -5.0f);
	}
	else
	{
		AddError(TEXT("The PPO agent is missing"));
	}
	TestEqual(TEXT("PPO has no replay warmup"), Built.WarmupSteps, 0);
	TestFalse(TEXT("PPO never takes warmup draws"), Built.bUniformWarmupActions);

	FRLExperimentConfig DqnConfig = MakeConfig(ERLAlgorithm::DQN);
	DqnConfig.Dqn.TrainEveryNSteps = 4;
	DqnConfig.Dqn.bUseDoubleDQN = true;
	TestTrue(TEXT("DQN builds"), RLAgentBuilder::Build(DqnConfig, FRLObservationSpec::MakeVector(8), FRLActionSpec::MakeDiscrete(2), 15, nullptr, Built, Error));
	if (const UDeepQLearningAgent* Dqn = Cast<UDeepQLearningAgent>(Built.Agent))
	{
		TestEqual(TEXT("DQN seed"), Dqn->GetRandomSeed(), 15);
		TestFalse(TEXT("DQN is left in training mode"), Dqn->IsEvaluationMode());
		TestEqual(TEXT("DQN epsilon starts at its configured value"), Dqn->GetEpsilon(), 1.0f);
		const FIntProperty* Interval = FindFProperty<FIntProperty>(UDeepQLearningAgent::StaticClass(), TEXT("TrainEveryNSteps"));
		TestTrue(TEXT("DQN training interval is applied"), Interval && Interval->GetPropertyValue_InContainer(Dqn) == 4);
	}
	else
	{
		AddError(TEXT("The DQN agent is missing"));
	}
	TestEqual(TEXT("DQN policy declares two actions"), Built.Policy->GetActionSpec().NumActions, 2);
	return true;
}

IMPLEMENT_SIMPLE_AUTOMATION_TEST(FRLAgentBuilderRefusalTest,
	"DeepRL.AgentBuilder.InvalidConfigCreatesNothing",
	EAutomationTestFlags::EditorContext | EAutomationTestFlags::EngineFilter)
bool FRLAgentBuilderRefusalTest::RunTest(const FString& Parameters)
{
	using namespace RLAgentBuilderTestHelpers;
	const FRLObservationSpec Observation = FRLObservationSpec::MakeVector(5);
	FRLBuiltAgent Built;
	FString Error;

	FRLExperimentConfig Invalid = MakeConfig(ERLAlgorithm::SAC);
	Invalid.Sac.BatchSize = 0;
	TestFalse(TEXT("An invalid configuration is refused"), RLAgentBuilder::Build(Invalid, Observation, OneAction(), 1, nullptr, Built, Error));
	TestTrue(TEXT("The message names the field"), Error.Contains(TEXT("Sac.BatchSize")));
	TestTrue(TEXT("Nothing is created"), Built.Agent == nullptr && !Built.Policy.IsValid());

	TestFalse(TEXT("A continuous algorithm refuses discrete actions"),
		RLAgentBuilder::Build(MakeConfig(ERLAlgorithm::SAC), Observation, FRLActionSpec::MakeDiscrete(3), 1, nullptr, Built, Error));
	TestTrue(TEXT("The message names the algorithm and the kind"), Error.Contains(TEXT("SAC")) && Error.Contains(TEXT("continuous")));
	TestFalse(TEXT("DQN refuses continuous actions"),
		RLAgentBuilder::Build(MakeConfig(ERLAlgorithm::DQN), Observation, OneAction(), 1, nullptr, Built, Error));
	TestTrue(TEXT("The message names DQN"), Error.Contains(TEXT("DQN")) && Error.Contains(TEXT("discrete")));
	TestFalse(TEXT("DQN refuses a single action"),
		RLAgentBuilder::Build(MakeConfig(ERLAlgorithm::DQN), Observation, FRLActionSpec::MakeDiscrete(1), 1, nullptr, Built, Error));

	TestFalse(TEXT("An empty observation spec is refused"),
		RLAgentBuilder::Build(MakeConfig(ERLAlgorithm::SAC), FRLObservationSpec(), OneAction(), 1, nullptr, Built, Error));
	TestFalse(TEXT("Inverted action bounds are refused"), RLAgentBuilder::Build(MakeConfig(ERLAlgorithm::SAC), Observation,
		FRLActionSpec::MakeContinuousBox({ 1.0f }, { -1.0f }), 1, nullptr, Built, Error));
	TestTrue(TEXT("Still nothing is created"), Built.Agent == nullptr && !Built.Policy.IsValid());

	FRLAgentNetworkLayouts Layouts;
	TestFalse(TEXT("A non-positive observation size has no layout"),
		RLAgentBuilder::DeriveNetworkLayouts(MakeConfig(ERLAlgorithm::SAC), 0, OneAction(), Layouts, Error));

	// A refusal does not disturb an agent built earlier and held by the caller.
	TestTrue(TEXT("A valid build succeeds"), RLAgentBuilder::Build(MakeConfig(ERLAlgorithm::SAC), Observation, OneAction(), 1, nullptr, Built, Error));
	UObject* const Kept = Built.Agent;
	TestFalse(TEXT("A later refusal"), RLAgentBuilder::Build(Invalid, Observation, OneAction(), 1, nullptr, Built, Error));
	TestTrue(TEXT("keeps the previous result"), Built.Agent == Kept && Built.Policy.IsValid());
	return true;
}

IMPLEMENT_SIMPLE_AUTOMATION_TEST(FRLAgentBuilderSeedTest,
	"DeepRL.AgentBuilder.SeedIsInstalledBeforeInitialization",
	EAutomationTestFlags::EditorContext | EAutomationTestFlags::EngineFilter)
bool FRLAgentBuilderSeedTest::RunTest(const FString& Parameters)
{
	using namespace RLAgentBuilderTestHelpers;
	// The initial weights come from the seed only if it is installed before initialization: the
	// same seed must give the same untrained policy, another seed another one.
	for (const ERLAlgorithm Algorithm : { ERLAlgorithm::DDPG, ERLAlgorithm::TD3, ERLAlgorithm::SAC, ERLAlgorithm::PPO })
	{
		const FRLExperimentConfig Config = MakeConfig(Algorithm);
		const TArray<float> First = FirstDecision(Config, 4444);
		const TArray<float> Again = FirstDecision(Config, 4444);
		const TArray<float> Other = FirstDecision(Config, 5555);
		TestEqual(TEXT("One action value is produced"), First.Num(), 1);
		TestEqual(TEXT("The same seed gives the same initial policy"), Again, First);
		TestNotEqual(TEXT("Another seed gives another initial policy"), Other, First);
	}
	return true;
}

#endif // WITH_DEV_AUTOMATION_TESTS
