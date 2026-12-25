// Copyright (c) 2026 Génialmanos. See LICENSE.txt.

// Tests of the native experiment configuration: defaults, validation and the JSON envelope
// (extension contract 7, campaign subset).

#include "Misc/AutomationTest.h"

#if WITH_DEV_AUTOMATION_TESTS

#include "Config/RLConfigTypes.h"
#include "Config/RLConfigValidation.h"
#include "Config/RLPresetEnvelope.h"
#include "HAL/FileManager.h"
#include "IO/RLPathPolicy.h"
#include "Misc/Guid.h"

#include <limits>

namespace RLNativeConfigTestHelpers
{
	const TCHAR* const TestClassPath = TEXT("/Script/NativeDeepRL.RLTestEnvironment");

	/** A default configuration with the one field that has no usable default filled in. */
	FRLExperimentConfig MakeValidConfig(ERLAlgorithm Algorithm = ERLAlgorithm::SAC)
	{
		FRLExperimentConfig Config;
		Config.Common.Algorithm = Algorithm;
		Config.Environment.ClassPath = TestClassPath;
		return Config;
	}

	/** True when validation fails and one message starts with ExpectedField. */
	bool FailsOn(const FRLExperimentConfig& Config, const FString& ExpectedField)
	{
		TArray<FString> Errors;
		if (RLConfigValidation::ValidateExperiment(Config, Errors))
		{
			return false;
		}
		for (const FString& Error : Errors)
		{
			if (Error.StartsWith(ExpectedField))
			{
				return true;
			}
		}
		return false;
	}

	FString ToJsonOrEmpty(const FRLPresetEnvelope& Envelope)
	{
		FString Json;
		RLPresetEnvelope::ToJson(Envelope, Json);
		return Json;
	}

	/** An envelope whose every part differs from the defaults. */
	FRLPresetEnvelope MakeNonDefaultEnvelope()
	{
		FRLPresetEnvelope Envelope;
		Envelope.Name = TEXT("round trip");
		FRLExperimentConfig& Config = Envelope.Config;
		Config.Common.Algorithm = ERLAlgorithm::TD3;
		Config.Common.UpdatesPerStep = 2;
		Config.Stop.MaxTotalSteps = 1234;
		Config.Stop.MaxEpisodes = 7;
		Config.Stop.MaxWallClockSeconds = 12.5f;
		Config.Evaluation.CheckpointSteps = { 0, 100, 1234 };
		Config.Evaluation.bEvaluateAtEnd = false;
		Config.Evaluation.StartStates.AddDefaulted(2);
		Config.Evaluation.StartStates[0].State = { 0.0f, 0.0f, 3.0f, 0.0f };
		Config.Evaluation.StartStates[1].State = { 0.25f, -0.5f, 3.25f, 0.125f };
		Config.Evaluation.EpisodeCount = 3;
		Config.Evaluation.EvaluationSeed = 99;
		Config.Evaluation.MaxStepsPerEpisode = 250;
		Config.Evaluation.TaskMetrics = TEXT("CartPole");
		Config.Evaluation.bVerifyIsolation = false;
		Config.Evaluation.bSaveTraces = true;
		Config.Environment.ClassPath = TestClassPath;
		Config.Environment.Parameters.Add(TEXT("RewardProfile"), 1.0f);
		Config.Environment.Parameters.Add(TEXT("TrackLengthMeters"), 6.5f);
		Config.Dqn.Network.HiddenLayerSizes = { 32 };
		Config.Dqn.bUseDoubleDQN = true;
		Config.Dqn.NStepReturns = 3;
		Config.Dqn.WeightInit = ENNWeightInit::Xavier;
		Config.Ddpg.ExplorationNoise = 0.25f;
		Config.Td3.Network.HiddenLayerSizes = { 128, 96, 64 };
		Config.Td3.Network.HiddenActivation = ENNActivationFunction::Tanh;
		Config.Td3.Network.Optimizer = ENNOptimizer::Rmsprop;
		Config.Td3.BatchSize = 32;
		Config.Td3.WarmupSteps = 500;
		Config.Td3.bUniformWarmupActions = false;
		Config.Td3.PolicyDelay = 3;
		Config.Td3.TargetNoiseClip = 0.25f;
		Config.Sac.bAutoTuneEntropy = false;
		Config.Sac.LogStdMin = -10.0f;
		Config.Ppo.RolloutSize = 256;
		Config.Ppo.UpdateEpochs = 4;
		return Envelope;
	}
}

IMPLEMENT_SIMPLE_AUTOMATION_TEST(FRLNativeConfigDefaultsTest,
	"DeepRL.NativeConfig.DefaultsMatchDocumentedValues",
	EAutomationTestFlags::EditorContext | EAutomationTestFlags::EngineFilter)
bool FRLNativeConfigDefaultsTest::RunTest(const FString& Parameters)
{
	using namespace RLNativeConfigTestHelpers;
	// Values of the recorded studies: Docs/UserGuide/Algorithms.md ("Starting settings versus measured
	// settings") and Docs/DeepRL/CartPoleSwingUp.md ("Frozen experiment protocol").
	const FRLExperimentConfig Config;
	const TArray<int32> TwoLayersOf64 = { 64, 64 };

	for (const FRLNetworkSpec* Network : { &Config.Dqn.Network, &Config.Ddpg.Network, &Config.Td3.Network, &Config.Sac.Network, &Config.Ppo.Network })
	{
		TestEqual(TEXT("Hidden layers are two of 64 units"), Network->HiddenLayerSizes, TwoLayersOf64);
		TestEqual(TEXT("Hidden activation is Leaky ReLU"), Network->HiddenActivation, ENNActivationFunction::Leaky_relu);
		TestEqual(TEXT("Optimizer is Adam"), Network->Optimizer, ENNOptimizer::Adam);
	}

	for (const FRLDDPGConfig* Ddpg : { &Config.Ddpg, static_cast<const FRLDDPGConfig*>(&Config.Td3) })
	{
		TestEqual(TEXT("DDPG/TD3 actor rate"), Ddpg->ActorLearningRate, 0.0001f);
		TestEqual(TEXT("DDPG/TD3 critic rate"), Ddpg->CriticLearningRate, 0.001f);
		TestEqual(TEXT("DDPG/TD3 gamma"), Ddpg->Gamma, 0.99f);
		TestEqual(TEXT("DDPG/TD3 tau"), Ddpg->Tau, 0.005f);
		TestEqual(TEXT("DDPG/TD3 batch"), Ddpg->BatchSize, 64);
		TestEqual(TEXT("DDPG/TD3 replay capacity"), Ddpg->ReplayBufferSize, 100000);
		TestEqual(TEXT("DDPG/TD3 warmup"), Ddpg->WarmupSteps, 1000);
		TestTrue(TEXT("DDPG/TD3 warmup actions are uniform"), Ddpg->bUniformWarmupActions);
		TestEqual(TEXT("DDPG/TD3 behavior noise"), Ddpg->ExplorationNoise, 0.1f);
	}
	TestEqual(TEXT("TD3 target noise"), Config.Td3.TargetPolicyNoise, 0.2f);
	TestEqual(TEXT("TD3 noise clip"), Config.Td3.TargetNoiseClip, 0.5f);
	TestEqual(TEXT("TD3 policy delay"), Config.Td3.PolicyDelay, 2);

	TestEqual(TEXT("SAC actor rate"), Config.Sac.ActorLearningRate, 0.0003f);
	TestEqual(TEXT("SAC critic rate"), Config.Sac.CriticLearningRate, 0.0003f);
	TestEqual(TEXT("SAC alpha rate"), Config.Sac.AlphaLearningRate, 0.0003f);
	TestEqual(TEXT("SAC gamma"), Config.Sac.Gamma, 0.99f);
	TestEqual(TEXT("SAC tau"), Config.Sac.Tau, 0.005f);
	TestEqual(TEXT("SAC batch"), Config.Sac.BatchSize, 64);
	TestEqual(TEXT("SAC replay capacity"), Config.Sac.ReplayBufferSize, 100000);
	TestEqual(TEXT("SAC warmup"), Config.Sac.WarmupSteps, 1000);
	TestTrue(TEXT("SAC warmup actions are uniform"), Config.Sac.bUniformWarmupActions);
	TestEqual(TEXT("SAC initial alpha"), Config.Sac.InitialAlpha, 0.2f);
	TestTrue(TEXT("SAC tunes entropy"), Config.Sac.bAutoTuneEntropy);
	TestTrue(TEXT("SAC uses the default target entropy"), Config.Sac.bUseDefaultTargetEntropy);
	TestEqual(TEXT("SAC log-std minimum"), Config.Sac.LogStdMin, -5.0f);
	TestEqual(TEXT("SAC log-std maximum"), Config.Sac.LogStdMax, 1.0f);

	TestEqual(TEXT("PPO actor rate"), Config.Ppo.ActorLearningRate, 0.0003f);
	TestEqual(TEXT("PPO value rate"), Config.Ppo.ValueLearningRate, 0.0003f);
	TestEqual(TEXT("PPO gamma"), Config.Ppo.Gamma, 0.99f);
	TestEqual(TEXT("PPO GAE lambda"), Config.Ppo.GaeLambda, 0.95f);
	TestEqual(TEXT("PPO clip"), Config.Ppo.ClipEpsilon, 0.2f);
	TestEqual(TEXT("PPO entropy coefficient"), Config.Ppo.EntropyCoefficient, 0.0f);
	TestEqual(TEXT("PPO value coefficient"), Config.Ppo.ValueLossCoefficient, 0.5f);
	TestEqual(TEXT("PPO rollout"), Config.Ppo.RolloutSize, 512);
	TestEqual(TEXT("PPO minibatch"), Config.Ppo.MinibatchSize, 64);
	TestEqual(TEXT("PPO epochs"), Config.Ppo.UpdateEpochs, 10);
	TestEqual(TEXT("PPO log-std minimum"), Config.Ppo.LogStdMin, -5.0f);
	TestEqual(TEXT("PPO log-std maximum"), Config.Ppo.LogStdMax, 1.0f);

	TestEqual(TEXT("DQN rate"), Config.Dqn.LearningRate, 0.001f);
	TestEqual(TEXT("DQN gamma"), Config.Dqn.Gamma, 0.99f);
	TestEqual(TEXT("DQN tau"), Config.Dqn.Tau, 0.005f);
	TestEqual(TEXT("DQN batch"), Config.Dqn.BatchSize, 64);
	TestEqual(TEXT("DQN replay capacity"), Config.Dqn.ReplayBufferSize, 100000);
	TestEqual(TEXT("DQN warmup"), Config.Dqn.MinExperienceToTrain, 1000);
	TestEqual(TEXT("DQN epsilon start"), Config.Dqn.EpsilonStart, 1.0f);
	TestEqual(TEXT("DQN epsilon end"), Config.Dqn.EpsilonEnd, 0.05f);
	TestEqual(TEXT("DQN epsilon multiplier"), Config.Dqn.EpsilonDecay, 0.9999f);
	TestEqual(TEXT("DQN weight initialization"), Config.Dqn.WeightInit, ENNWeightInit::He);
	TestEqual(TEXT("DQN is one-step"), Config.Dqn.NStepReturns, 1);
	TestFalse(TEXT("DQN has no Rainbow option by default"), Config.Dqn.bUseDoubleDQN || Config.Dqn.bUseDuelingArchitecture
		|| Config.Dqn.bUseNoisyNetworks || Config.Dqn.bUseDistributionalRL || Config.Dqn.bUsePrioritizedReplay);

	TestEqual(TEXT("The default budget is the study's 50000 steps"), Config.Stop.MaxTotalSteps, 50000);
	TestEqual(TEXT("One update request per step"), Config.Common.UpdatesPerStep, 1);

	// The defaults are valid for every algorithm once the environment is named, and only then.
	TArray<FString> Errors;
	TestFalse(TEXT("A config without an environment class is refused"), RLConfigValidation::ValidateExperiment(Config, Errors));
	TestEqual(TEXT("The missing class is the only problem of the defaults"), Errors.Num(), 1);
	if (Errors.Num() == 1)
	{
		TestTrue(TEXT("The message names the field"), Errors[0].StartsWith(TEXT("Environment.ClassPath")));
	}
	for (const ERLAlgorithm Algorithm : { ERLAlgorithm::DQN, ERLAlgorithm::DDPG, ERLAlgorithm::TD3, ERLAlgorithm::SAC, ERLAlgorithm::PPO })
	{
		Errors.Reset();
		TestTrue(TEXT("The defaults validate for each algorithm"), RLConfigValidation::ValidateExperiment(MakeValidConfig(Algorithm), Errors));
		TestEqual(TEXT("No message for valid defaults"), Errors.Num(), 0);
	}
	return true;
}

IMPLEMENT_SIMPLE_AUTOMATION_TEST(FRLNativeConfigValidationTest,
	"DeepRL.NativeConfig.ValidationRejectsInvalidValues",
	EAutomationTestFlags::EditorContext | EAutomationTestFlags::EngineFilter)
bool FRLNativeConfigValidationTest::RunTest(const FString& Parameters)
{
	using namespace RLNativeConfigTestHelpers;

	// Each case changes one field of a valid config and names the field the message must start with.
	struct FCase
	{
		const TCHAR* Field;
		ERLAlgorithm Algorithm;
		TFunction<void(FRLExperimentConfig&)> Break;
	};
	const float NaN = std::numeric_limits<float>::quiet_NaN();
	const TArray<FCase> Cases = {
		{ TEXT("Common.UpdatesPerStep"), ERLAlgorithm::SAC, [](FRLExperimentConfig& C) { C.Common.UpdatesPerStep = 0; } },
		{ TEXT("Common.Algorithm"), ERLAlgorithm::SAC, [](FRLExperimentConfig& C) { C.Common.Algorithm = static_cast<ERLAlgorithm>(42); } },
		{ TEXT("Stop"), ERLAlgorithm::SAC, [](FRLExperimentConfig& C) { C.Stop.MaxTotalSteps = 0; } },
		{ TEXT("Stop.MaxTotalSteps"), ERLAlgorithm::SAC, [](FRLExperimentConfig& C) { C.Stop.MaxTotalSteps = -5; } },
		{ TEXT("Stop.MaxWin"), ERLAlgorithm::SAC, [](FRLExperimentConfig& C) { C.Stop.MaxWin = 3; } },
		{ TEXT("Stop.MaxLose"), ERLAlgorithm::SAC, [](FRLExperimentConfig& C) { C.Stop.MaxLose = 3; } },
		{ TEXT("Stop.MaxWallClockSeconds"), ERLAlgorithm::SAC, [NaN](FRLExperimentConfig& C) { C.Stop.MaxWallClockSeconds = NaN; } },
		{ TEXT("Evaluation.CheckpointSteps"), ERLAlgorithm::SAC, [](FRLExperimentConfig& C) { C.Evaluation.CheckpointSteps = { 100, 100 }; } },
		{ TEXT("Evaluation.CheckpointSteps[0]"), ERLAlgorithm::SAC, [](FRLExperimentConfig& C) { C.Evaluation.CheckpointSteps = { -1 }; } },
		{ TEXT("Evaluation.CheckpointSteps[1]"), ERLAlgorithm::SAC, [](FRLExperimentConfig& C) { C.Evaluation.CheckpointSteps = { 10, 60000 }; } },
		{ TEXT("Evaluation.StartStates[1]"), ERLAlgorithm::SAC, [](FRLExperimentConfig& C)
			{
				C.Evaluation.StartStates.AddDefaulted(2);
				C.Evaluation.StartStates[0].State = { 0.0f, 0.0f };
				C.Evaluation.StartStates[1].State = { 0.0f };
			} },
		{ TEXT("Evaluation.StartStates[0]"), ERLAlgorithm::SAC, [NaN](FRLExperimentConfig& C)
			{
				C.Evaluation.StartStates.AddDefaulted(1);
				C.Evaluation.StartStates[0].State = { NaN };
			} },
		{ TEXT("Evaluation.StartStates and"), ERLAlgorithm::SAC, [](FRLExperimentConfig& C)
			{
				C.Evaluation.StartStates.AddDefaulted(1);
				C.Evaluation.StartStates[0].State = { 0.0f };
				C.Evaluation.Protocol = TEXT("CartPoleSwingUp12");
			} },
		{ TEXT("Evaluation asks"), ERLAlgorithm::SAC, [](FRLExperimentConfig& C) { C.Evaluation.EpisodeCount = 0; } },
		{ TEXT("Environment.ClassPath"), ERLAlgorithm::SAC, [](FRLExperimentConfig& C) { C.Environment.ClassPath = TEXT("BP_Environment"); } },
		{ TEXT("Environment.ClassPath"), ERLAlgorithm::SAC, [](FRLExperimentConfig& C) { C.Environment.ClassPath = TEXT("/Game/Folder/NoClass."); } },
		{ TEXT("Environment.Parameters.Gain"), ERLAlgorithm::SAC, [NaN](FRLExperimentConfig& C) { C.Environment.Parameters.Add(TEXT("Gain"), NaN); } },
		{ TEXT("Sac.Network.HiddenLayerSizes"), ERLAlgorithm::SAC, [](FRLExperimentConfig& C) { C.Sac.Network.HiddenLayerSizes.Reset(); } },
		{ TEXT("Sac.Network.HiddenLayerSizes[1]"), ERLAlgorithm::SAC, [](FRLExperimentConfig& C) { C.Sac.Network.HiddenLayerSizes = { 64, 0 }; } },
		{ TEXT("Sac.Tau"), ERLAlgorithm::SAC, [](FRLExperimentConfig& C) { C.Sac.Tau = 1.0f; } },
		{ TEXT("Sac.Gamma"), ERLAlgorithm::SAC, [](FRLExperimentConfig& C) { C.Sac.Gamma = 1.5f; } },
		{ TEXT("Sac.ActorLearningRate"), ERLAlgorithm::SAC, [](FRLExperimentConfig& C) { C.Sac.ActorLearningRate = 0.0f; } },
		{ TEXT("Sac.WarmupSteps"), ERLAlgorithm::SAC, [](FRLExperimentConfig& C) { C.Sac.WarmupSteps = 10; } },
		{ TEXT("Sac.ReplayBufferSize"), ERLAlgorithm::SAC, [](FRLExperimentConfig& C) { C.Sac.ReplayBufferSize = 32; } },
		{ TEXT("Sac.InitialAlpha"), ERLAlgorithm::SAC, [](FRLExperimentConfig& C) { C.Sac.InitialAlpha = 0.0f; } },
		{ TEXT("Sac.LogStdMin"), ERLAlgorithm::SAC, [](FRLExperimentConfig& C) { C.Sac.LogStdMin = 2.0f; } },
		{ TEXT("Sac.TargetEntropy"), ERLAlgorithm::SAC, [NaN](FRLExperimentConfig& C) { C.Sac.bUseDefaultTargetEntropy = false; C.Sac.TargetEntropy = NaN; } },
		{ TEXT("Ddpg.ExplorationNoise"), ERLAlgorithm::DDPG, [](FRLExperimentConfig& C) { C.Ddpg.ExplorationNoise = -0.1f; } },
		{ TEXT("Ddpg.CriticLearningRate"), ERLAlgorithm::DDPG, [NaN](FRLExperimentConfig& C) { C.Ddpg.CriticLearningRate = NaN; } },
		{ TEXT("Td3.PolicyDelay"), ERLAlgorithm::TD3, [](FRLExperimentConfig& C) { C.Td3.PolicyDelay = 0; } },
		{ TEXT("Td3.TargetPolicyNoise"), ERLAlgorithm::TD3, [](FRLExperimentConfig& C) { C.Td3.TargetPolicyNoise = -1.0f; } },
		{ TEXT("Td3.BatchSize"), ERLAlgorithm::TD3, [](FRLExperimentConfig& C) { C.Td3.BatchSize = 0; } },
		{ TEXT("Ppo.MinibatchSize"), ERLAlgorithm::PPO, [](FRLExperimentConfig& C) { C.Ppo.MinibatchSize = 1024; } },
		{ TEXT("Ppo.RolloutSize"), ERLAlgorithm::PPO, [](FRLExperimentConfig& C) { C.Ppo.RolloutSize = 300000; } },
		{ TEXT("Ppo.ClipEpsilon"), ERLAlgorithm::PPO, [](FRLExperimentConfig& C) { C.Ppo.ClipEpsilon = 0.0f; } },
		{ TEXT("Ppo.UpdateEpochs"), ERLAlgorithm::PPO, [](FRLExperimentConfig& C) { C.Ppo.UpdateEpochs = 101; } },
		{ TEXT("Ppo.GaeLambda"), ERLAlgorithm::PPO, [](FRLExperimentConfig& C) { C.Ppo.GaeLambda = 1.1f; } },
		{ TEXT("Dqn.Gamma"), ERLAlgorithm::DQN, [](FRLExperimentConfig& C) { C.Dqn.Gamma = 1.0f; } },
		{ TEXT("Dqn.EpsilonStart"), ERLAlgorithm::DQN, [](FRLExperimentConfig& C) { C.Dqn.EpsilonStart = 0.01f; } },
		{ TEXT("Dqn.NStepReturns"), ERLAlgorithm::DQN, [](FRLExperimentConfig& C) { C.Dqn.NStepReturns = 17; } },
		{ TEXT("Dqn.DistributionalAtoms"), ERLAlgorithm::DQN, [](FRLExperimentConfig& C) { C.Dqn.DistributionalAtoms = 1; } },
		{ TEXT("Dqn.DistributionalVMin"), ERLAlgorithm::DQN, [](FRLExperimentConfig& C) { C.Dqn.DistributionalVMin = 20.0f; } },
		{ TEXT("Dqn.MinExperienceToTrain"), ERLAlgorithm::DQN, [](FRLExperimentConfig& C) { C.Dqn.MinExperienceToTrain = 200000; } },
		{ TEXT("Dqn.RewardClipMin"), ERLAlgorithm::DQN, [](FRLExperimentConfig& C) { C.Dqn.bUseRewardClipping = true; C.Dqn.RewardClipMin = 2.0f; } },
		{ TEXT("Dqn.TrainEveryNSteps"), ERLAlgorithm::DQN, [](FRLExperimentConfig& C) { C.Dqn.TrainEveryNSteps = 0; } },
	};

	for (const FCase& Case : Cases)
	{
		FRLExperimentConfig Config = MakeValidConfig(Case.Algorithm);
		Case.Break(Config);
		TestTrue(FString::Printf(TEXT("An invalid value is reported on %s"), Case.Field), FailsOn(Config, Case.Field));
	}

	// Only the selected algorithm is validated: a broken SAC block does not block a PPO run.
	FRLExperimentConfig OtherAlgorithm = MakeValidConfig(ERLAlgorithm::PPO);
	OtherAlgorithm.Sac.Tau = 5.0f;
	TArray<FString> Errors;
	TestTrue(TEXT("Settings of an unselected algorithm are not validated"), RLConfigValidation::ValidateExperiment(OtherAlgorithm, Errors));

	// Every problem is reported, not only the first.
	FRLExperimentConfig Several = MakeValidConfig(ERLAlgorithm::SAC);
	Several.Sac.Tau = 0.0f;
	Several.Sac.Gamma = -1.0f;
	Several.Stop.MaxWin = 1;
	Errors.Reset();
	TestFalse(TEXT("Several problems fail"), RLConfigValidation::ValidateExperiment(Several, Errors));
	TestEqual(TEXT("Each problem has its own message"), Errors.Num(), 3);

	// Limits themselves are accepted.
	FRLExperimentConfig Limits = MakeValidConfig(ERLAlgorithm::DQN);
	Limits.Dqn.Tau = 0.0f;
	Limits.Dqn.NStepReturns = 16;
	Limits.Dqn.EpsilonStart = Limits.Dqn.EpsilonEnd;
	Limits.Evaluation.CheckpointSteps = { 0, Limits.Stop.MaxTotalSteps };
	Errors.Reset();
	TestTrue(TEXT("Inclusive limits are accepted"), RLConfigValidation::ValidateExperiment(Limits, Errors));
	return true;
}

IMPLEMENT_SIMPLE_AUTOMATION_TEST(FRLNativeConfigFailedLoadTest,
	"DeepRL.NativeConfig.ValidationLeavesTargetUntouched",
	EAutomationTestFlags::EditorContext | EAutomationTestFlags::EngineFilter)
bool FRLNativeConfigFailedLoadTest::RunTest(const FString& Parameters)
{
	using namespace RLNativeConfigTestHelpers;

	// Validation takes the config by const reference; the failure path that could change something
	// is a refused load, which must leave the caller's envelope as it was.
	FRLPresetEnvelope Target = MakeNonDefaultEnvelope();
	const FString Before = ToJsonOrEmpty(Target);
	TestFalse(TEXT("The reference envelope serializes"), Before.IsEmpty());

	FRLPresetEnvelope Invalid = MakeNonDefaultEnvelope();
	Invalid.Name = TEXT("invalid");
	Invalid.Config.Td3.Tau = 1.5f;
	Invalid.Config.Td3.PolicyDelay = 0;
	const FString InvalidJson = ToJsonOrEmpty(Invalid);

	FString Error;
	TestFalse(TEXT("An invalid configuration is refused"), RLPresetEnvelope::FromJson(InvalidJson, Target, Error));
	TestTrue(TEXT("The message names the first field"), Error.Contains(TEXT("Td3.Tau")));
	TestTrue(TEXT("The message names the second field"), Error.Contains(TEXT("Td3.PolicyDelay")));
	TestEqual(TEXT("A refused configuration leaves the target unchanged"), ToJsonOrEmpty(Target), Before);

	Error.Reset();
	TestFalse(TEXT("Malformed text is refused"), RLPresetEnvelope::FromJson(TEXT("{ \"schemaVersion\": 1, \"config\": {"), Target, Error));
	TestTrue(TEXT("Malformed text has a message"), Error.Contains(TEXT("not valid JSON")));
	TestEqual(TEXT("Malformed text leaves the target unchanged"), ToJsonOrEmpty(Target), Before);

	Error.Reset();
	TestFalse(TEXT("A JSON array is refused"), RLPresetEnvelope::FromJson(TEXT("[1, 2]"), Target, Error));
	TestFalse(TEXT("A null object is refused"), RLPresetEnvelope::FromJsonObject(nullptr, Target, Error));
	TestEqual(TEXT("A refused shape leaves the target unchanged"), ToJsonOrEmpty(Target), Before);

	// Saving an invalid configuration writes nothing.
	const FString RelativePath = TEXT("Tests/NativeConfig/invalid_") + FGuid::NewGuid().ToString(EGuidFormats::Digits) + TEXT(".json");
	FString AbsolutePath;
	TestTrue(TEXT("The test path resolves"), RLPathPolicy::ResolveUnderRoot(RLPathPolicy::ERoot::Saved, RelativePath, AbsolutePath, Error));
	TestFalse(TEXT("An invalid configuration is not saved"), RLPresetEnvelope::SaveToFile(Invalid, RelativePath, Error));
	TestFalse(TEXT("No file was written"), IFileManager::Get().FileExists(*AbsolutePath));
	return true;
}

IMPLEMENT_SIMPLE_AUTOMATION_TEST(FRLNativeConfigRoundTripTest,
	"DeepRL.NativeConfig.JsonRoundTrip",
	EAutomationTestFlags::EditorContext | EAutomationTestFlags::EngineFilter)
bool FRLNativeConfigRoundTripTest::RunTest(const FString& Parameters)
{
	using namespace RLNativeConfigTestHelpers;
	const FRLPresetEnvelope Original = MakeNonDefaultEnvelope();
	const FString Json = ToJsonOrEmpty(Original);
	TestFalse(TEXT("The envelope serializes"), Json.IsEmpty());
	TestTrue(TEXT("Algorithms are written by name"), Json.Contains(TEXT("\"TD3\"")));

	FRLPresetEnvelope Loaded;
	FString Error;
	TestTrue(TEXT("The text loads"), RLPresetEnvelope::FromJson(Json, Loaded, Error));
	TestEqual(TEXT("No error on a valid text"), Error, FString());
	TestEqual(TEXT("A second serialization is identical"), ToJsonOrEmpty(Loaded), Json);

	const FRLExperimentConfig& Config = Loaded.Config;
	TestEqual(TEXT("Name"), Loaded.Name, FString(TEXT("round trip")));
	TestEqual(TEXT("Algorithm"), Config.Common.Algorithm, ERLAlgorithm::TD3);
	TestEqual(TEXT("Checkpoints"), Config.Evaluation.CheckpointSteps, TArray<int32>({ 0, 100, 1234 }));
	TestEqual(TEXT("Start count"), Config.Evaluation.StartStates.Num(), 2);
	if (Config.Evaluation.StartStates.Num() == 2)
	{
		TestEqual(TEXT("Start values"), Config.Evaluation.StartStates[1].State, TArray<float>({ 0.25f, -0.5f, 3.25f, 0.125f }));
	}
	TestEqual(TEXT("Task metrics"), Config.Evaluation.TaskMetrics, FName(TEXT("CartPole")));
	TestEqual(TEXT("Environment class"), Config.Environment.ClassPath, FString(TestClassPath));
	TestEqual(TEXT("Parameter count"), Config.Environment.Parameters.Num(), 2);
	TestEqual(TEXT("Parameter value"), Config.Environment.Parameters.FindRef(TEXT("TrackLengthMeters")), 6.5f);
	TestEqual(TEXT("Hidden layers"), Config.Td3.Network.HiddenLayerSizes, TArray<int32>({ 128, 96, 64 }));
	TestEqual(TEXT("Activation"), Config.Td3.Network.HiddenActivation, ENNActivationFunction::Tanh);
	TestEqual(TEXT("Optimizer"), Config.Td3.Network.Optimizer, ENNOptimizer::Rmsprop);
	TestEqual(TEXT("Inherited DDPG field of TD3"), Config.Td3.WarmupSteps, 500);
	TestEqual(TEXT("Own field of TD3"), Config.Td3.PolicyDelay, 3);
	TestFalse(TEXT("Boolean"), Config.Td3.bUniformWarmupActions);
	TestEqual(TEXT("Unselected algorithm blocks are kept"), Config.Ppo.RolloutSize, 256);
	TestEqual(TEXT("Exact float value"), Config.Stop.MaxWallClockSeconds, 12.5f);
	TestEqual(TEXT("Non-representable float value"), Config.Ddpg.ExplorationNoise, 0.25f);
	TestEqual(TEXT("Default float survives"), Config.Sac.ActorLearningRate, 0.0003f);

	// Same through a file under Saved, written through the path policy.
	const FString RelativePath = TEXT("Tests/NativeConfig/roundtrip_") + FGuid::NewGuid().ToString(EGuidFormats::Digits) + TEXT(".json");
	FString AbsolutePath;
	TestTrue(TEXT("The test path resolves"), RLPathPolicy::ResolveUnderRoot(RLPathPolicy::ERoot::Saved, RelativePath, AbsolutePath, Error));
	TestTrue(TEXT("The envelope saves"), RLPresetEnvelope::SaveToFile(Original, RelativePath, Error));
	TestTrue(TEXT("The file exists"), IFileManager::Get().FileExists(*AbsolutePath));
	TArray<FString> Leftovers;
	IFileManager::Get().FindFiles(Leftovers, *(AbsolutePath + TEXT(".*.tmp")), true, false);
	TestEqual(TEXT("No temporary file remains"), Leftovers.Num(), 0);
	FRLPresetEnvelope FromFile;
	TestTrue(TEXT("The file loads"), RLPresetEnvelope::LoadFromFile(RelativePath, FromFile, Error));
	TestEqual(TEXT("The file holds the same envelope"), ToJsonOrEmpty(FromFile), Json);
	IFileManager::Get().Delete(*AbsolutePath, false, true, true);

	TestFalse(TEXT("A path leaving Saved is refused on save"), RLPresetEnvelope::SaveToFile(Original, TEXT("../escape.json"), Error));
	TestFalse(TEXT("A path leaving Saved is refused on load"), RLPresetEnvelope::LoadFromFile(TEXT("../escape.json"), FromFile, Error));
	TestFalse(TEXT("A missing file is refused"), RLPresetEnvelope::LoadFromFile(TEXT("Tests/NativeConfig/does_not_exist.json"), FromFile, Error));
	return true;
}

IMPLEMENT_SIMPLE_AUTOMATION_TEST(FRLNativeConfigUnknownFieldTest,
	"DeepRL.NativeConfig.UnknownFieldIsRejected",
	EAutomationTestFlags::EditorContext | EAutomationTestFlags::EngineFilter)
bool FRLNativeConfigUnknownFieldTest::RunTest(const FString& Parameters)
{
	using namespace RLNativeConfigTestHelpers;
	const FString Environment = FString::Printf(TEXT("\"environment\": { \"classPath\": \"%s\" }"), TestClassPath);
	FRLPresetEnvelope Loaded;
	FString Error;

	// A misspelt hyperparameter must not silently become the default.
	const FString Misspelt = FString::Printf(
		TEXT("{ \"schemaVersion\": 1, \"config\": { %s, \"sac\": { \"tauu\": 0.01 } } }"), *Environment);
	TestFalse(TEXT("A misspelt nested field is refused"), RLPresetEnvelope::FromJson(Misspelt, Loaded, Error));
	TestTrue(TEXT("The message gives the path of the field"), Error.Contains(TEXT("config.sac.tauu")));

	Error.Reset();
	const FString TopLevel = FString::Printf(TEXT("{ \"schemaVersion\": 1, \"rows\": [], \"config\": { %s } }"), *Environment);
	TestFalse(TEXT("An unknown top-level field is refused"), RLPresetEnvelope::FromJson(TopLevel, Loaded, Error));
	TestTrue(TEXT("The message names the top-level field"), Error.Contains(TEXT("rows")));

	Error.Reset();
	const FString InArray = FString::Printf(
		TEXT("{ \"schemaVersion\": 1, \"config\": { %s, \"evaluation\": { \"startStates\": [ { \"state\": [0] }, { \"stat\": [1] } ] } } }"),
		*Environment);
	TestFalse(TEXT("An unknown field inside an array element is refused"), RLPresetEnvelope::FromJson(InArray, Loaded, Error));
	TestTrue(TEXT("The message gives the element index"), Error.Contains(TEXT("config.evaluation.startStates[1].stat")));

	Error.Reset();
	const FString Two = FString::Printf(
		TEXT("{ \"schemaVersion\": 1, \"config\": { %s, \"ppo\": { \"rollout\": 64, \"epochs\": 2 } } }"), *Environment);
	TestFalse(TEXT("Two unknown fields are refused"), RLPresetEnvelope::FromJson(Two, Loaded, Error));
	TestTrue(TEXT("Both are listed"), Error.Contains(TEXT("config.ppo.rollout")) && Error.Contains(TEXT("config.ppo.epochs")));

	// Known names are matched without regard to case, and map keys are free.
	Error.Reset();
	const FString MixedCase = FString::Printf(
		TEXT("{ \"SchemaVersion\": 1, \"Config\": { \"Environment\": { \"ClassPath\": \"%s\", \"Parameters\": { \"AnyName\": 2.5 } }, \"SAC\": { \"Tau\": 0.01 } } }"),
		TestClassPath);
	TestTrue(TEXT("Field names are case-insensitive"), RLPresetEnvelope::FromJson(MixedCase, Loaded, Error));
	TestEqual(TEXT("No error for known names"), Error, FString());
	TestEqual(TEXT("The value was read"), Loaded.Config.Sac.Tau, 0.01f);
	TestEqual(TEXT("A free map key is accepted"), Loaded.Config.Environment.Parameters.FindRef(TEXT("AnyName")), 2.5f);
	return true;
}

IMPLEMENT_SIMPLE_AUTOMATION_TEST(FRLNativeConfigSchemaVersionTest,
	"DeepRL.NativeConfig.NewerSchemaIsRejected",
	EAutomationTestFlags::EditorContext | EAutomationTestFlags::EngineFilter)
bool FRLNativeConfigSchemaVersionTest::RunTest(const FString& Parameters)
{
	using namespace RLNativeConfigTestHelpers;
	const FString Body = FString::Printf(TEXT("\"config\": { \"environment\": { \"classPath\": \"%s\" } } }"), TestClassPath);
	FRLPresetEnvelope Loaded;
	Loaded.Name = TEXT("untouched");
	FString Error;

	TestTrue(TEXT("The current version loads"), RLPresetEnvelope::FromJson(
		FString::Printf(TEXT("{ \"schemaVersion\": %d, %s"), RLPresetEnvelope::CurrentSchemaVersion, *Body), Loaded, Error));
	Loaded.Name = TEXT("untouched");

	TestFalse(TEXT("A newer version is refused"), RLPresetEnvelope::FromJson(
		FString::Printf(TEXT("{ \"schemaVersion\": %d, %s"), RLPresetEnvelope::CurrentSchemaVersion + 1, *Body), Loaded, Error));
	TestTrue(TEXT("The message says the file is newer"), Error.Contains(TEXT("newer version")));

	Error.Reset();
	TestFalse(TEXT("A missing version is refused"), RLPresetEnvelope::FromJson(TEXT("{ ") + Body, Loaded, Error));
	TestTrue(TEXT("The message says the version is missing"), Error.Contains(TEXT("schemaVersion is missing")));

	for (const TCHAR* BadVersion : { TEXT("0"), TEXT("-1"), TEXT("1.5"), TEXT("\"1\""), TEXT("null") })
	{
		Error.Reset();
		TestFalse(FString::Printf(TEXT("Version %s is refused"), BadVersion), RLPresetEnvelope::FromJson(
			FString::Printf(TEXT("{ \"schemaVersion\": %s, %s"), BadVersion, *Body), Loaded, Error));
		TestTrue(TEXT("The message asks for a positive integer"), Error.Contains(TEXT("positive integer")));
	}
	TestEqual(TEXT("Refused versions leave the target unchanged"), Loaded.Name, FString(TEXT("untouched")));
	return true;
}

IMPLEMENT_SIMPLE_AUTOMATION_TEST(FRLNativeConfigMissingFieldsTest,
	"DeepRL.NativeConfig.MissingFieldsTakeDefaults",
	EAutomationTestFlags::EditorContext | EAutomationTestFlags::EngineFilter)
bool FRLNativeConfigMissingFieldsTest::RunTest(const FString& Parameters)
{
	using namespace RLNativeConfigTestHelpers;
	// The smallest useful file: an environment, an algorithm and one changed setting.
	const FString Json = FString::Printf(
		TEXT("{ \"schemaVersion\": 1, \"config\": { \"environment\": { \"classPath\": \"%s\" }, ")
		TEXT("\"common\": { \"algorithm\": \"PPO\" }, \"ppo\": { \"rolloutSize\": 256, \"network\": { \"hiddenLayerSizes\": [ 128 ] } } } }"),
		TestClassPath);

	// The target starts with other values: they must be replaced by defaults, not kept.
	FRLPresetEnvelope Loaded = MakeNonDefaultEnvelope();
	FString Error;
	TestTrue(TEXT("A partial file loads"), RLPresetEnvelope::FromJson(Json, Loaded, Error));
	TestEqual(TEXT("No error"), Error, FString());

	const FRLExperimentConfig Defaults;
	TestEqual(TEXT("The given algorithm is read"), Loaded.Config.Common.Algorithm, ERLAlgorithm::PPO);
	TestEqual(TEXT("The given setting is read"), Loaded.Config.Ppo.RolloutSize, 256);
	TestEqual(TEXT("A given array replaces the default array"), Loaded.Config.Ppo.Network.HiddenLayerSizes, TArray<int32>({ 128 }));
	TestEqual(TEXT("A missing sibling keeps its default"), Loaded.Config.Ppo.UpdateEpochs, Defaults.Ppo.UpdateEpochs);
	TestEqual(TEXT("A missing nested value keeps its default"), Loaded.Config.Ppo.Network.HiddenActivation, Defaults.Ppo.Network.HiddenActivation);
	TestEqual(TEXT("A missing block keeps its defaults"), Loaded.Config.Stop.MaxTotalSteps, Defaults.Stop.MaxTotalSteps);
	TestEqual(TEXT("A missing array keeps its default"), Loaded.Config.Sac.Network.HiddenLayerSizes, Defaults.Sac.Network.HiddenLayerSizes);
	TestEqual(TEXT("Values of the previous target do not leak"), Loaded.Config.Td3.PolicyDelay, Defaults.Td3.PolicyDelay);
	TestEqual(TEXT("A missing name is empty"), Loaded.Name, FString());
	TestEqual(TEXT("No evaluation start leaks"), Loaded.Config.Evaluation.StartStates.Num(), 0);
	return true;
}

#endif // WITH_DEV_AUTOMATION_TESTS
