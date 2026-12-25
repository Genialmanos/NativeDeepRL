// Copyright (c) 2026 Génialmanos. See LICENSE.txt.

// Tests of the environment contract, of the native reference environments and of how the runner
// treats an environment that misbehaves.

#include "Misc/AutomationTest.h"

#if WITH_DEV_AUTOMATION_TESTS

#include "CartPoleSwingUpDynamics.h"
#include "DDPGAgent.h"
#include "Experiment/RLEnvironment.h"
#include "Experiment/RLExperimentRunner.h"
#include "Experiment/RLReferenceEnvironments.h"
#include "RLExperimentTestHelpers.h"
#include "RLTestEnvironments.h"

#include <limits>

namespace RLEnvironmentTestHelpers
{
	FRLEnvironmentAction Continuous(float Value)
	{
		FRLEnvironmentAction Action;
		Action.ContinuousAction = { Value };
		return Action;
	}

	FRLEnvironmentAction Discrete(int32 Index)
	{
		FRLEnvironmentAction Action;
		Action.DiscreteAction = Index;
		return Action;
	}

	FRLEnvironmentResetRequest Seeded(int32 Seed, int32 EpisodeIndex)
	{
		FRLEnvironmentResetRequest Request;
		Request.Seed = Seed;
		Request.EpisodeIndex = EpisodeIndex;
		return Request;
	}

	FRLEnvironmentResetRequest Explicit(const TArray<float>& State)
	{
		FRLEnvironmentResetRequest Request;
		Request.bUseExplicitState = true;
		Request.ExplicitState = State;
		return Request;
	}

	/** DDPG on the scripted double: warmup 8, so learning starts inside a short run. */
	FRLExperimentConfig MakeScriptedConfig(int32 Budget)
	{
		FRLExperimentConfig Config = RLExperimentTestHelpers::MakeSmallConfig(ERLAlgorithm::DDPG, Budget);
		Config.Environment.ClassPath = TEXT("/Script/NativeDeepRLTests.RLScriptedTestEnvironment");
		Config.Ddpg.BatchSize = 4;
		Config.Ddpg.WarmupSteps = 8;
		Config.Ddpg.ReplayBufferSize = 256;
		return Config;
	}

	URLScriptedTestEnvironment* MakeScripted(ERLTestEnvironmentFault Fault = ERLTestEnvironmentFault::None, int32 FaultAtStep = 0)
	{
		URLScriptedTestEnvironment* Environment = NewObject<URLScriptedTestEnvironment>(GetTransientPackage());
		Environment->Fault = Fault;
		Environment->FaultAtStep = FaultAtStep;
		return Environment;
	}
}

IMPLEMENT_SIMPLE_AUTOMATION_TEST(FRLEnvironmentSpecValidationTest,
	"DeepRL.Environment.SpecValidation",
	EAutomationTestFlags::EditorContext | EAutomationTestFlags::EngineFilter)
bool FRLEnvironmentSpecValidationTest::RunTest(const FString& Parameters)
{
	using namespace RLEnvironmentTestHelpers;
	FString Error;
	const float NaN = std::numeric_limits<float>::quiet_NaN();

	const FRLEnvironmentSpec Box = URLEnvironmentLibrary::MakeContinuousEnvironmentSpec(5, { -1.0, -2.0 }, { 1.0, 2.0 }, 0.02, 4, 1000);
	TestTrue(TEXT("A continuous spec is valid"), Box.Validate(Error));
	TestEqual(TEXT("Observation size"), Box.GetObservationSize(), 5);
	TestEqual(TEXT("Action dimension"), Box.Action.GetActionDimension(), 2);
	TestEqual(TEXT("Step seconds"), Box.StepSeconds, 0.02f);
	TestEqual(TEXT("Explicit state size"), Box.ExplicitStateSize, 4);

	const FRLEnvironmentSpec Choices = URLEnvironmentLibrary::MakeDiscreteEnvironmentSpec(8, 3);
	TestTrue(TEXT("A discrete spec is valid"), Choices.Validate(Error));
	TestEqual(TEXT("Discrete action count"), Choices.Action.NumActions, 3);

	TestFalse(TEXT("No observation is refused"), URLEnvironmentLibrary::MakeDiscreteEnvironmentSpec(0, 3).Validate(Error));
	TestEqual(TEXT("An invalid spec has no size"), URLEnvironmentLibrary::MakeDiscreteEnvironmentSpec(0, 3).GetObservationSize(), static_cast<int32>(INDEX_NONE));
	TestFalse(TEXT("Inverted bounds are refused"), URLEnvironmentLibrary::MakeContinuousEnvironmentSpec(2, { 1.0 }, { -1.0 }).Validate(Error));
	FRLEnvironmentSpec Invalid = Choices;
	Invalid.Action.Kind = ERLActionKind::ChoiceSet;
	TestFalse(TEXT("A choice set is not an environment action kind"), Invalid.Validate(Error));
	Invalid = Box;
	Invalid.StepSeconds = -1.0f;
	TestFalse(TEXT("A negative step duration is refused"), Invalid.Validate(Error));
	Invalid = Box;
	Invalid.ExplicitStateSize = -1;
	TestFalse(TEXT("A negative state size is refused"), Invalid.Validate(Error));

	TestTrue(TEXT("A matching observation is accepted"), RLEnvironmentValidation::ValidateObservation(Box, { 0.0f, 1.0f, 2.0f, 3.0f, 4.0f }, Error));
	TestFalse(TEXT("A short observation is refused"), RLEnvironmentValidation::ValidateObservation(Box, { 0.0f }, Error));
	TestFalse(TEXT("A non-finite observation is refused"), RLEnvironmentValidation::ValidateObservation(Box, { 0.0f, 1.0f, NaN, 3.0f, 4.0f }, Error));
	TestTrue(TEXT("The message gives the index"), Error.Contains(TEXT("value 2")));

	FRLEnvironmentStepResult Result = URLEnvironmentLibrary::MakeEnvironmentStepResult({ 0.0, 1.0, 2.0, 3.0, 4.0 }, 0.5, true, false);
	TestTrue(TEXT("A valid step result is accepted"), RLEnvironmentValidation::ValidateStepResult(Box, Result, Error));
	TestTrue(TEXT("The helper keeps the flags"), Result.bTerminated && !Result.bTruncated && Result.Reward == 0.5f);
	Result.Reward = NaN;
	TestFalse(TEXT("A non-finite reward is refused"), RLEnvironmentValidation::ValidateStepResult(Box, Result, Error));

	FRLEnvironmentAction Action;
	Action.ContinuousAction = { 0.5f, -2.0f };
	TestTrue(TEXT("An action on the bound is accepted"), RLEnvironmentValidation::ValidateAction(Box, Action, Error));
	Action.ContinuousAction = { 0.5f, -2.5f };
	TestFalse(TEXT("An action outside the box is refused"), RLEnvironmentValidation::ValidateAction(Box, Action, Error));
	Action.ContinuousAction = { 0.5f };
	TestFalse(TEXT("A short action is refused"), RLEnvironmentValidation::ValidateAction(Box, Action, Error));
	Action.ContinuousAction = { NaN, 0.0f };
	TestFalse(TEXT("A non-finite action is refused"), RLEnvironmentValidation::ValidateAction(Box, Action, Error));
	TestTrue(TEXT("A discrete index in range is accepted"), RLEnvironmentValidation::ValidateAction(Choices, Discrete(2), Error));
	TestFalse(TEXT("A discrete index out of range is refused"), RLEnvironmentValidation::ValidateAction(Choices, Discrete(3), Error));
	TestFalse(TEXT("A missing discrete index is refused"), RLEnvironmentValidation::ValidateAction(Choices, FRLEnvironmentAction(), Error));

	TestFalse(TEXT("A null object is not an environment"), RLEnvironmentValidation::ImplementsEnvironment(nullptr, Error));
	TestFalse(TEXT("An unrelated object is not an environment"), RLEnvironmentValidation::ImplementsEnvironment(GetTransientPackage(), Error));
	TestTrue(TEXT("The message names the interface"), Error.Contains(TEXT("RL Environment")));
	TestTrue(TEXT("A reference environment is one"), RLEnvironmentValidation::ImplementsEnvironment(
		NewObject<URLChainReferenceEnvironment>(GetTransientPackage()), Error));

	TMap<FName, float> Settings;
	Settings.Add(TEXT("Gain"), 2.5f);
	Settings.Add(TEXT("Zeta"), 1.0f);
	Settings.Add(TEXT("Alpha"), 1.0f);
	bool bFound = false;
	TestEqual(TEXT("A present parameter is read"), URLEnvironmentLibrary::ReadEnvironmentParameter(Settings, TEXT("Gain"), 9.0, bFound), 2.5);
	TestTrue(TEXT("It is reported found"), bFound);
	TestEqual(TEXT("An absent parameter gives the default"), URLEnvironmentLibrary::ReadEnvironmentParameter(Settings, TEXT("Other"), 9.0, bFound), 9.0);
	TestFalse(TEXT("It is reported absent"), bFound);
	TestEqual(TEXT("Unknown names are listed in order"), URLEnvironmentLibrary::FindUnknownEnvironmentParameters(Settings, { FName(TEXT("Gain")) }),
		TArray<FName>({ FName(TEXT("Alpha")), FName(TEXT("Zeta")) }));
	TestEqual(TEXT("Explicit state converts to doubles"), URLEnvironmentLibrary::GetExplicitState(Explicit({ 1.5f, -2.0f })), TArray<double>({ 1.5, -2.0 }));
	TestEqual(TEXT("Continuous action converts to doubles"), URLEnvironmentLibrary::GetContinuousAction(Continuous(0.25f)), TArray<double>({ 0.25 }));
	TestEqual(TEXT("Observation converts to floats"), URLEnvironmentLibrary::MakeEnvironmentObservation({ 0.5, 2.0 }), TArray<float>({ 0.5f, 2.0f }));
	return true;
}

IMPLEMENT_SIMPLE_AUTOMATION_TEST(FRLReferenceCartPoleTest,
	"DeepRL.Environment.ReferenceCartPole",
	EAutomationTestFlags::EditorContext | EAutomationTestFlags::EngineFilter)
bool FRLReferenceCartPoleTest::RunTest(const FString& Parameters)
{
	using namespace RLEnvironmentTestHelpers;
	URLCartPoleSwingUpReferenceEnvironment* Environment = NewObject<URLCartPoleSwingUpReferenceEnvironment>(GetTransientPackage());
	FString Error;
	TArray<float> Observation;
	FRLEnvironmentStepResult Result;

	FRLEnvironmentSpec Spec;
	TestTrue(TEXT("The spec is given"), IRLEnvironment::Execute_GetRLEnvironmentSpec(Environment, Spec));
	TestTrue(TEXT("The spec is valid"), Spec.Validate(Error));
	TestEqual(TEXT("Five observation values"), Spec.GetObservationSize(), 5);
	TestEqual(TEXT("One action"), Spec.Action.GetActionDimension(), 1);
	TestEqual(TEXT("Action bounds"), Spec.Action.Low[0] == -1.0f && Spec.Action.High[0] == 1.0f, true);
	TestEqual(TEXT("20 ms per step"), Spec.StepSeconds, 0.02f);
	TestEqual(TEXT("Explicit state of four values"), Spec.ExplicitStateSize, 4);
	TestEqual(TEXT("1000-step limit"), Spec.MaxEpisodeSteps, 1000);
	TestTrue(TEXT("External control is granted"), IRLEnvironment::Execute_SetRLExternalControl(Environment, true));

	TestFalse(TEXT("A step before any reset is refused"), IRLEnvironment::Execute_StepRLEnvironment(Environment, Continuous(0.0f), Result));

	// Seeded starts: reproducible, different per episode, close to hanging at rest.
	TArray<float> First, Again, Other;
	TestTrue(TEXT("A seeded reset succeeds"), IRLEnvironment::Execute_ResetRLEnvironment(Environment, Seeded(4444, 3), First));
	const FCartPoleState Start = Environment->GetState();
	TestTrue(TEXT("The same seed and episode reset again"), IRLEnvironment::Execute_ResetRLEnvironment(Environment, Seeded(4444, 3), Again));
	TestTrue(TEXT("Another episode resets"), IRLEnvironment::Execute_ResetRLEnvironment(Environment, Seeded(4444, 4), Other));
	TestEqual(TEXT("Same seed and episode, same start"), Again, First);
	TestNotEqual(TEXT("Another episode, another start"), Other, First);
	TestTrue(TEXT("The start is within 0.05 of hanging at rest"), FMath::Abs(Start.Position) <= 0.05 && FMath::Abs(Start.Velocity) <= 0.05
		&& FMath::Abs(Start.Angle - UE_DOUBLE_PI) <= 0.05 && FMath::Abs(Start.AngularVelocity) <= 0.05);
	TestTrue(TEXT("The four draws differ"), Start.Position != Start.Velocity && Start.Velocity != Start.AngularVelocity);

	// Explicit start and observation layout.
	TestTrue(TEXT("An explicit start is accepted"), IRLEnvironment::Execute_ResetRLEnvironment(Environment, Explicit({ 1.2f, 1.5f, 0.0f, 3.0f }), Observation));
	TestEqual(TEXT("Observation is [x / 2.4, v / 3, sin, cos, omega / 6]"), Observation, TArray<float>({ 0.5f, 0.5f, 0.0f, 1.0f, 0.5f }));
	TestFalse(TEXT("A start of the wrong size is refused"), IRLEnvironment::Execute_ResetRLEnvironment(Environment, Explicit({ 0.0f, 0.0f }), Observation));
	TestFalse(TEXT("A start beyond the rail is refused"), IRLEnvironment::Execute_ResetRLEnvironment(Environment, Explicit({ 2.5f, 0.0f, 0.0f, 0.0f }), Observation));

	// One step is the dynamics helper's step.
	TestTrue(TEXT("Reset to a tilted state"), IRLEnvironment::Execute_ResetRLEnvironment(Environment,
		Explicit({ 0.1f, -0.2f, 2.5f, 0.4f }), Observation));
	const FCartPoleState Before = Environment->GetState();
	TestTrue(TEXT("A step succeeds"), IRLEnvironment::Execute_StepRLEnvironment(Environment, Continuous(0.5f), Result));
	const FCartPoleStepResult Expected = UCartPoleSwingUpDynamics::StepCartPoleSwingUpConfigured(Before, 0.5f, 0, FCartPoleParameters());
	TestEqual(TEXT("Position follows the helper"), Environment->GetState().Position, Expected.State.Position);
	TestEqual(TEXT("Angle follows the helper"), Environment->GetState().Angle, Expected.State.Angle);
	TestEqual(TEXT("The observation is the new state"), Result.NextObservation,
		URLCartPoleSwingUpReferenceEnvironment::MakeObservation(Expected.State, FCartPoleParameters()));
	TestFalse(TEXT("An ordinary step neither terminates nor truncates"), Result.bTerminated || Result.bTruncated);
	TestEqual(TEXT("The reward is the profile's reward of the new state"), Result.Reward,
		static_cast<float>(URLCartPoleSwingUpReferenceEnvironment::ComputeReward(0, Expected.State, 0.5)));

	// Reward formulas, recomputed here from Docs/DeepRL/CartPoleSwingUp.md.
	FCartPoleState Sample;
	Sample.Position = 0.5;
	Sample.Velocity = 0.3;
	Sample.Angle = 1.0;
	Sample.AngularVelocity = 2.0;
	const double Ln10 = FMath::Loge(10.0);
	const double Height = (1.0 + FMath::Cos(1.0)) / 2.0;
	const double Centered = (1.0 + FMath::Exp(-Ln10 * FMath::Square(0.5 / 2.0))) / 2.0;
	const double Damped = (1.0 + FMath::Exp(-Ln10 * FMath::Square(2.0 / 5.0))) / 2.0;
	const double Capture = FMath::Exp(-(FMath::Square(1.0 / (UE_DOUBLE_PI / 9.0)) + FMath::Square(0.5 / 0.6) + 0.1 * 0.09 + 0.1 * 1.0));
	TestTrue(TEXT("Profile 0 is H * G * damping * action cost"), FMath::IsNearlyEqual(
		URLCartPoleSwingUpReferenceEnvironment::ComputeReward(0, Sample, 0.5), Height * Centered * Damped * (1.0 - 0.2 * 0.25), 1.e-12));
	TestTrue(TEXT("Profile 1 is H * G * (0.6 + 0.4 C) * action cost"), FMath::IsNearlyEqual(
		URLCartPoleSwingUpReferenceEnvironment::ComputeReward(1, Sample, 0.5), Height * Centered * (0.6 + 0.4 * Capture) * (1.0 - 0.01 * 0.25), 1.e-12));
	const FCartPoleState Upright;
	TestTrue(TEXT("Centred upright rest with no effort is worth 1 (profile 0)"), FMath::IsNearlyEqual(
		URLCartPoleSwingUpReferenceEnvironment::ComputeReward(0, Upright, 0.0), 1.0, 1.e-12));
	TestTrue(TEXT("Centred upright rest with no effort is worth 1 (profile 1)"), FMath::IsNearlyEqual(
		URLCartPoleSwingUpReferenceEnvironment::ComputeReward(1, Upright, 0.0), 1.0, 1.e-12));
	FCartPoleState Hanging;
	Hanging.Angle = UE_DOUBLE_PI;
	TestTrue(TEXT("Hanging is worth 0"), FMath::Abs(URLCartPoleSwingUpReferenceEnvironment::ComputeReward(0, Hanging, 0.0)) < 1.e-12);

	// Rail failure: terminal, reward -1, and the episode is over.
	TestTrue(TEXT("Reset next to the rail end"), IRLEnvironment::Execute_ResetRLEnvironment(Environment, Explicit({ 2.39f, 3.0f, 3.0f, 0.0f }), Observation));
	TestTrue(TEXT("The failing step is still a valid transition"), IRLEnvironment::Execute_StepRLEnvironment(Environment, Continuous(1.0f), Result));
	TestTrue(TEXT("Leaving the rail terminates"), Result.bTerminated && !Result.bTruncated);
	TestEqual(TEXT("Rail failure is worth -1"), Result.Reward, -1.0f);
	TestFalse(TEXT("No step after the end"), IRLEnvironment::Execute_StepRLEnvironment(Environment, Continuous(0.0f), Result));

	// Time limit: 1000 steps truncate.
	TestTrue(TEXT("Reset hanging at rest"), IRLEnvironment::Execute_ResetRLEnvironment(Environment,
		Explicit({ 0.0f, 0.0f, UE_PI, 0.0f }), Observation));
	int32 Steps = 0;
	bool bAllValid = true;
	while (Steps < 2000)
	{
		bAllValid &= IRLEnvironment::Execute_StepRLEnvironment(Environment, Continuous(0.0f), Result);
		++Steps;
		if (!bAllValid || Result.bTerminated || Result.bTruncated)
		{
			break;
		}
	}
	TestTrue(TEXT("Every step was valid"), bAllValid);
	TestEqual(TEXT("The limit is exactly 1000 steps"), Steps, 1000);
	TestTrue(TEXT("The limit truncates without terminating"), Result.bTruncated && !Result.bTerminated);

	// Parameters: applied together or not at all.
	TMap<FName, float> Settings;
	Settings.Add(TEXT("TrackLengthMeters"), 6.0f);
	Settings.Add(TEXT("RewardProfile"), 1.0f);
	TestTrue(TEXT("Valid parameters are applied"), IRLEnvironment::Execute_ApplyRLEnvironmentParameters(Environment, Settings, Error));
	TestEqual(TEXT("Reward profile"), Environment->GetRewardProfile(), 1);
	TestTrue(TEXT("Reset on the longer track"), IRLEnvironment::Execute_ResetRLEnvironment(Environment, Explicit({ 1.5f, 0.0f, 0.0f, 0.0f }), Observation));
	TestEqual(TEXT("Position is scaled by the configured half track"), Observation[0], 0.5f);
	TestTrue(TEXT("A start beyond 2.4 m is now inside the rail"), IRLEnvironment::Execute_ResetRLEnvironment(Environment, Explicit({ 2.8f, 0.0f, 0.0f, 0.0f }), Observation));

	Settings.Reset();
	Settings.Add(TEXT("PoleLengthMeters"), 5.0f);
	Settings.Add(TEXT("RewardProfile"), 0.0f);
	TestFalse(TEXT("An out-of-range pole is refused"), IRLEnvironment::Execute_ApplyRLEnvironmentParameters(Environment, Settings, Error));
	TestEqual(TEXT("A refused set changes nothing"), Environment->GetRewardProfile(), 1);
	TestEqual(TEXT("The track is kept"), Environment->GetParameters().TrackLengthMeters, 6.0);
	Settings.Reset();
	Settings.Add(TEXT("Gravity"), 1.0f);
	TestFalse(TEXT("An unknown parameter is refused"), IRLEnvironment::Execute_ApplyRLEnvironmentParameters(Environment, Settings, Error));
	TestTrue(TEXT("The message names it"), Error.Contains(TEXT("Gravity")));
	Settings.Reset();
	Settings.Add(TEXT("RewardProfile"), 2.0f);
	TestFalse(TEXT("An unknown reward profile is refused"), IRLEnvironment::Execute_ApplyRLEnvironmentParameters(Environment, Settings, Error));
	TestTrue(TEXT("An empty set is accepted"), IRLEnvironment::Execute_ApplyRLEnvironmentParameters(Environment, TMap<FName, float>(), Error));
	return true;
}

IMPLEMENT_SIMPLE_AUTOMATION_TEST(FRLReferenceChainTest,
	"DeepRL.Environment.ReferenceChain",
	EAutomationTestFlags::EditorContext | EAutomationTestFlags::EngineFilter)
bool FRLReferenceChainTest::RunTest(const FString& Parameters)
{
	using namespace RLEnvironmentTestHelpers;
	URLChainReferenceEnvironment* Environment = NewObject<URLChainReferenceEnvironment>(GetTransientPackage());
	FString Error;
	TArray<float> Observation;
	FRLEnvironmentStepResult Result;

	FRLEnvironmentSpec Spec;
	TestTrue(TEXT("The spec is given"), IRLEnvironment::Execute_GetRLEnvironmentSpec(Environment, Spec));
	TestTrue(TEXT("The spec is valid"), Spec.Validate(Error));
	TestEqual(TEXT("One observation value per cell"), Spec.GetObservationSize(), 8);
	TestTrue(TEXT("Two discrete actions"), Spec.Action.Kind == ERLActionKind::Discrete && Spec.Action.NumActions == 2);
	TestFalse(TEXT("A step before any reset is refused"), IRLEnvironment::Execute_StepRLEnvironment(Environment, Discrete(1), Result));

	TestTrue(TEXT("An explicit start is accepted"), IRLEnvironment::Execute_ResetRLEnvironment(Environment, Explicit({ 5.0f }), Observation));
	TestEqual(TEXT("The observation is one-hot"), Observation, TArray<float>({ 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f }));
	TestTrue(TEXT("Step right"), IRLEnvironment::Execute_StepRLEnvironment(Environment, Discrete(1), Result));
	TestTrue(TEXT("An ordinary step costs 0.01"), Result.Reward == -0.01f && !Result.bTerminated && !Result.bTruncated);
	TestTrue(TEXT("Step right again"), IRLEnvironment::Execute_StepRLEnvironment(Environment, Discrete(1), Result));
	TestTrue(TEXT("The last cell terminates with reward 1"), Result.Reward == 1.0f && Result.bTerminated && !Result.bTruncated);
	TestEqual(TEXT("The goal cell is observed"), Result.NextObservation[7], 1.0f);
	TestFalse(TEXT("No step after the end"), IRLEnvironment::Execute_StepRLEnvironment(Environment, Discrete(1), Result));

	TestTrue(TEXT("Start in cell 0"), IRLEnvironment::Execute_ResetRLEnvironment(Environment, Explicit({ 0.0f }), Observation));
	TestTrue(TEXT("Step left at the wall"), IRLEnvironment::Execute_StepRLEnvironment(Environment, Discrete(0), Result));
	TestEqual(TEXT("The wall blocks"), Environment->GetCell(), 0);
	TestFalse(TEXT("An unknown action is refused"), IRLEnvironment::Execute_StepRLEnvironment(Environment, Discrete(2), Result));
	int32 Steps = 1;
	while (Steps < 200 && IRLEnvironment::Execute_StepRLEnvironment(Environment, Discrete(0), Result) && !Result.bTruncated)
	{
		++Steps;
	}
	TestEqual(TEXT("The episode truncates after 50 steps"), Steps + 1, 50);
	TestTrue(TEXT("Truncation is not termination"), Result.bTruncated && !Result.bTerminated);

	bool bStartsInLeftHalf = true;
	TSet<int32> Starts;
	for (int32 Episode = 0; Episode < 40; ++Episode)
	{
		IRLEnvironment::Execute_ResetRLEnvironment(Environment, Seeded(99, Episode), Observation);
		bStartsInLeftHalf &= Environment->GetCell() >= 0 && Environment->GetCell() <= 3;
		Starts.Add(Environment->GetCell());
	}
	TestTrue(TEXT("Seeded starts are in the left half"), bStartsInLeftHalf);
	TestTrue(TEXT("Seeded starts vary"), Starts.Num() > 1);
	IRLEnvironment::Execute_ResetRLEnvironment(Environment, Seeded(99, 7), Observation);
	const int32 CellOfEpisode7 = Environment->GetCell();
	IRLEnvironment::Execute_ResetRLEnvironment(Environment, Seeded(99, 7), Observation);
	TestEqual(TEXT("The same seed and episode give the same start"), Environment->GetCell(), CellOfEpisode7);

	TestFalse(TEXT("The goal cell is not a start"), IRLEnvironment::Execute_ResetRLEnvironment(Environment, Explicit({ 7.0f }), Observation));
	TestFalse(TEXT("A fractional cell is refused"), IRLEnvironment::Execute_ResetRLEnvironment(Environment, Explicit({ 1.5f }), Observation));

	TMap<FName, float> Settings;
	Settings.Add(TEXT("Length"), 4.0f);
	Settings.Add(TEXT("MaxEpisodeSteps"), 6.0f);
	TestTrue(TEXT("Valid parameters are applied"), IRLEnvironment::Execute_ApplyRLEnvironmentParameters(Environment, Settings, Error));
	IRLEnvironment::Execute_GetRLEnvironmentSpec(Environment, Spec);
	TestEqual(TEXT("The observation follows the length"), Spec.GetObservationSize(), 4);
	TestEqual(TEXT("The step limit follows"), Spec.MaxEpisodeSteps, 6);
	Settings.Add(TEXT("Length"), 2.5f);
	TestFalse(TEXT("A fractional length is refused"), IRLEnvironment::Execute_ApplyRLEnvironmentParameters(Environment, Settings, Error));
	TestEqual(TEXT("A refused set changes nothing"), Environment->GetLength(), 4);
	Settings.Reset();
	Settings.Add(TEXT("Width"), 2.0f);
	TestFalse(TEXT("An unknown parameter is refused"), IRLEnvironment::Execute_ApplyRLEnvironmentParameters(Environment, Settings, Error));
	return true;
}

IMPLEMENT_SIMPLE_AUTOMATION_TEST(FRLEnvironmentInvalidOutputTest,
	"DeepRL.Environment.InvalidOutputStopsRun",
	EAutomationTestFlags::EditorContext | EAutomationTestFlags::EngineFilter)
bool FRLEnvironmentInvalidOutputTest::RunTest(const FString& Parameters)
{
	using namespace RLEnvironmentTestHelpers;
	const FRLExperimentConfig Config = MakeScriptedConfig(40);
	FString Error;

	// A healthy double runs to its budget.
	{
		URLScriptedTestEnvironment* Environment = MakeScripted();
		URLExperimentRunner* Runner = NewObject<URLExperimentRunner>(GetTransientPackage());
		TestTrue(TEXT("A healthy environment initializes"), Runner->Initialize(Config, 1, Environment, nullptr, Error));
		TestEqual(TEXT("It runs its whole budget"), RLExperimentTestHelpers::RunToEnd(Runner, 9), 40);
		TestFalse(TEXT("It does not fail"), Runner->HasFailed());
		TestEqual(TEXT("External control was acquired once"), Environment->ControlCalls, TArray<bool>({ true }));
		Runner->Shutdown();
		TestEqual(TEXT("Shutdown releases external control"), Environment->ControlCalls, TArray<bool>({ true, false }));
		TestEqual(TEXT("Nothing runs after shutdown"), Runner->RunSteps(5), 0);
	}

	// A fault on step 7 (0-based): seven valid steps, then a stop with a message, nothing recorded.
	struct FStepFault
	{
		ERLTestEnvironmentFault Fault;
		const TCHAR* ExpectedText;
	};
	const TArray<FStepFault> StepFaults = {
		{ ERLTestEnvironmentFault::NaNObservation, TEXT("not finite") },
		{ ERLTestEnvironmentFault::WrongSizeObservation, TEXT("3 values but the spec declares 2") },
		{ ERLTestEnvironmentFault::NaNReward, TEXT("reward is not finite") },
		{ ERLTestEnvironmentFault::RefuseStep, TEXT("refused the step") },
	};
	for (const FStepFault& Case : StepFaults)
	{
		URLScriptedTestEnvironment* Environment = MakeScripted(Case.Fault, 7);
		URLExperimentRunner* Runner = NewObject<URLExperimentRunner>(GetTransientPackage());
		TestTrue(TEXT("The environment initializes"), Runner->Initialize(Config, 1, Environment, nullptr, Error));
		const int32 Executed = RLExperimentTestHelpers::RunToEnd(Runner, 3);
		TestEqual(TEXT("Only the valid steps count"), Executed, 7);
		TestEqual(TEXT("The counter agrees"), Runner->GetCounters().TotalSteps, 7);
		TestTrue(TEXT("The run failed"), Runner->HasFailed() && Runner->IsFinished());
		TestEqual(TEXT("The stop reason is Failed"), Runner->GetStopReason(), FString(TEXT("Failed")));
		TestTrue(FString::Printf(TEXT("The message explains: %s"), *Runner->GetLastError()), Runner->GetLastError().Contains(Case.ExpectedText));
		TestTrue(TEXT("The message gives the step"), Runner->GetLastError().Contains(TEXT("step 7")));
		const UDDPGAgent* Agent = Cast<UDDPGAgent>(Runner->GetAgent());
		TestNotNull(TEXT("The agent is DDPG"), Agent);
		if (Agent)
		{
			TestEqual(TEXT("The invalid transition was not recorded"), Agent->GetReplayBufferSize(), 7);
		}
		TestEqual(TEXT("A failed run executes nothing more"), Runner->RunSteps(10), 0);
	}

	// Faults at reset time.
	{
		URLScriptedTestEnvironment* Environment = MakeScripted(ERLTestEnvironmentFault::RefuseReset);
		URLExperimentRunner* Runner = NewObject<URLExperimentRunner>(GetTransientPackage());
		TestTrue(TEXT("Initialization does not reset"), Runner->Initialize(Config, 1, Environment, nullptr, Error));
		TestEqual(TEXT("No step runs"), Runner->RunSteps(10), 0);
		TestTrue(TEXT("A refused reset fails the run"), Runner->HasFailed() && Runner->GetLastError().Contains(TEXT("refused the reset")));
	}
	{
		URLScriptedTestEnvironment* Environment = MakeScripted(ERLTestEnvironmentFault::WrongSizeOnReset);
		URLExperimentRunner* Runner = NewObject<URLExperimentRunner>(GetTransientPackage());
		TestTrue(TEXT("Initialization succeeds"), Runner->Initialize(Config, 1, Environment, nullptr, Error));
		TestEqual(TEXT("No step runs"), Runner->RunSteps(10), 0);
		TestTrue(TEXT("A reset observation of the wrong size fails the run"), Runner->HasFailed() && Runner->GetLastError().Contains(TEXT("3 values")));
	}

	// Refusals at initialization: the runner stays unusable and says why.
	struct FInitFault
	{
		ERLTestEnvironmentFault Fault;
		const TCHAR* ExpectedText;
	};
	const TArray<FInitFault> InitFaults = {
		{ ERLTestEnvironmentFault::InvalidSpec, TEXT("spec is invalid") },
		{ ERLTestEnvironmentFault::RefuseSpec, TEXT("returned no spec") },
		{ ERLTestEnvironmentFault::RefuseControl, TEXT("refused external control") },
	};
	for (const FInitFault& Case : InitFaults)
	{
		URLScriptedTestEnvironment* Environment = MakeScripted(Case.Fault);
		URLExperimentRunner* Runner = NewObject<URLExperimentRunner>(GetTransientPackage());
		Error.Reset();
		TestFalse(TEXT("The environment is refused"), Runner->Initialize(Config, 1, Environment, nullptr, Error));
		TestTrue(FString::Printf(TEXT("The message explains: %s"), *Error), Error.Contains(Case.ExpectedText));
		TestFalse(TEXT("The runner stays uninitialized"), Runner->IsInitialized());
		TestEqual(TEXT("An uninitialized runner executes nothing"), Runner->RunSteps(10), 0);
		TestTrue(TEXT("External control is not left acquired"), Environment->ControlCalls.IsEmpty() || !Environment->ControlCalls.Last());
	}
	{
		URLExperimentRunner* Runner = NewObject<URLExperimentRunner>(GetTransientPackage());
		TestFalse(TEXT("A null environment is refused"), Runner->Initialize(Config, 1, nullptr, nullptr, Error));
		TestFalse(TEXT("An object that is not an environment is refused"), Runner->Initialize(Config, 1, GetTransientPackage(), nullptr, Error));
		TestTrue(TEXT("The message names the interface"), Error.Contains(TEXT("RL Environment")));

		FRLExperimentConfig WithParameter = Config;
		WithParameter.Environment.Parameters.Add(TEXT("Speed"), 1.0f);
		TestFalse(TEXT("An unknown parameter is refused"), Runner->Initialize(WithParameter, 1, MakeScripted(), nullptr, Error));
		TestTrue(TEXT("The message names the parameter"), Error.Contains(TEXT("Speed")));

		URLScriptedTestEnvironment* Shared = MakeScripted();
		FRLExperimentConfig WithEvaluation = Config;
		WithEvaluation.Evaluation.bEvaluateAtEnd = true;
		TestFalse(TEXT("Evaluation without an evaluation environment is refused"), Runner->Initialize(WithEvaluation, 1, Shared, nullptr, Error));
		TestFalse(TEXT("One instance for training and evaluation is refused"), Runner->Initialize(WithEvaluation, 1, Shared, Shared, Error));
		TestTrue(TEXT("The message asks for a second instance"), Error.Contains(TEXT("second instance")));

		FRLExperimentConfig WithStarts = WithEvaluation;
		WithStarts.Evaluation.StartStates.AddDefaulted(1);
		WithStarts.Evaluation.StartStates[0].State = { 0.0f, 0.0f };
		TestFalse(TEXT("Explicit starts need an environment that supports them"), Runner->Initialize(WithStarts, 1, MakeScripted(), MakeScripted(), Error));
		TestTrue(TEXT("The message says so"), Error.Contains(TEXT("explicit-state")));
		URLScriptedTestEnvironment* TrainingWithState = MakeScripted();
		URLScriptedTestEnvironment* EvaluationWithState = MakeScripted();
		TrainingWithState->ExplicitStateSize = 3;
		EvaluationWithState->ExplicitStateSize = 3;
		TestFalse(TEXT("Explicit starts of the wrong size are refused"), Runner->Initialize(WithStarts, 1, TrainingWithState, EvaluationWithState, Error));
		TestTrue(TEXT("The message gives both sizes"), Error.Contains(TEXT("2 values")) && Error.Contains(TEXT("expects 3")));

		FRLExperimentConfig InvalidConfig = Config;
		InvalidConfig.Ddpg.Tau = 2.0f;
		TestFalse(TEXT("An invalid configuration is refused"), Runner->Initialize(InvalidConfig, 1, MakeScripted(), nullptr, Error));
		TestTrue(TEXT("The message names the field"), Error.Contains(TEXT("Ddpg.Tau")));
		TestFalse(TEXT("After all these refusals the runner is still uninitialized"), Runner->IsInitialized());

		TestTrue(TEXT("The same runner then accepts a valid setup"), Runner->Initialize(Config, 1, MakeScripted(), nullptr, Error));
		TestFalse(TEXT("A runner is initialized once"), Runner->Initialize(Config, 1, MakeScripted(), nullptr, Error));
	}
	return true;
}

#endif // WITH_DEV_AUTOMATION_TESTS
