// Copyright (c) 2026 Génialmanos. See LICENSE.txt.

// Tests of the native experiment runner: exact budgets, warmup, evaluation isolation, episode end
// flags, determinism, and saving and loading a policy.

#include "Misc/AutomationTest.h"

#if WITH_DEV_AUTOMATION_TESTS

#include "DDPGAgent.h"
#include "DeepQLearningAgent.h"
#include "Experience/RLExperienceTypes.h"
#include "HAL/FileManager.h"
#include "IO/RLPathPolicy.h"
#include "Math/RandomStream.h"
#include "Misc/Guid.h"
#include "PPOAgent.h"
#include "RLExperimentTestHelpers.h"
#include "RLTestEnvironments.h"
#include "SACAgent.h"

namespace RLRunnerTestHelpers
{
	using namespace RLExperimentTestHelpers;

	FString ModelsFolder(const FString& Relative)
	{
		FString Absolute;
		FString Error;
		RLPathPolicy::ResolveUnderRoot(RLPathPolicy::ERoot::SavedModels, Relative, Absolute, Error);
		return Absolute;
	}

	FString UniqueModelFolder()
	{
		return TEXT("Tests/NativeRunner/") + FGuid::NewGuid().ToString(EGuidFormats::Digits);
	}

	/** Everything a run produced that two identical runs must share. */
	FString Summary(URLExperimentRunner* Runner)
	{
		const FRLRunCounters& Counters = Runner->GetCounters();
		FString Text = FString::Printf(TEXT("steps=%d episodes=%d terminated=%d truncated=%d requests=%d updates=%d warmup=%d reason=%s returns="),
			Counters.TotalSteps, Counters.Episodes, Counters.TerminatedEpisodes, Counters.TruncatedEpisodes, Counters.UpdateRequests,
			Counters.Updates, Counters.WarmupActions, *Runner->GetStopReason());
		for (const float Return : Runner->GetTrainingEpisodeReturns())
		{
			Text += FString::Printf(TEXT("%.9g,"), Return);
		}
		for (const FRLEvaluationBlock& Block : Runner->GetEvaluationBlocks())
		{
			Text += FString::Printf(TEXT(" block@%d mean=%.17g steps=%.17g"), Block.AtStep, Block.MeanReturn, Block.MeanSteps);
			for (const FRLEvaluationEpisode& Episode : Block.Episodes)
			{
				Text += FString::Printf(TEXT(" [%d:%d:%.17g]"), Episode.Index, Episode.Steps, Episode.Return);
			}
		}
		return Text + TEXT(" fingerprint=") + Fingerprint(Runner);
	}

	/** DDPG on the scripted double, which records the actions it receives. */
	FRLExperimentConfig MakeScriptedRunConfig(int32 Budget, int32 Warmup)
	{
		FRLExperimentConfig Config = MakeSmallConfig(ERLAlgorithm::DDPG, Budget);
		Config.Environment.ClassPath = TEXT("/Script/NativeDeepRLTests.RLScriptedTestEnvironment");
		Config.Ddpg.BatchSize = 4;
		Config.Ddpg.WarmupSteps = Warmup;
		Config.Ddpg.ReplayBufferSize = 512;
		return Config;
	}
}

IMPLEMENT_SIMPLE_AUTOMATION_TEST(FRLRunnerReplayBudgetTest,
	"DeepRL.Runner.ExactBudgetReplayAgents",
	EAutomationTestFlags::EditorContext | EAutomationTestFlags::EngineFilter)
bool FRLRunnerReplayBudgetTest::RunTest(const FString& Parameters)
{
	using namespace RLRunnerTestHelpers;
	const int32 Budget = 300;
	const int32 Warmup = 100;
	for (const ERLAlgorithm Algorithm : { ERLAlgorithm::DDPG, ERLAlgorithm::TD3, ERLAlgorithm::SAC })
	{
		FString Error;
		URLExperimentRunner* Runner = MakeRunner(MakeSmallConfig(Algorithm, Budget), 4444, Error);
		TestNotNull(FString::Printf(TEXT("The runner initializes (%s)"), *Error), Runner);
		if (!Runner)
		{
			continue;
		}
		// Odd slices: the budget must hold whatever the slicing.
		const int32 Executed = RunToEnd(Runner, 7);
		const FRLRunCounters& Counters = Runner->GetCounters();
		TestFalse(FString::Printf(TEXT("The run does not fail (%s)"), *Runner->GetLastError()), Runner->HasFailed());
		TestEqual(TEXT("RunSteps returned the budget in total"), Executed, Budget);
		TestEqual(TEXT("Exactly the budget was executed"), Counters.TotalSteps, Budget);
		TestEqual(TEXT("The stop reason is the step budget"), Runner->GetStopReason(), FString(TEXT("MaxTotalSteps")));
		TestEqual(TEXT("One update request per step"), Counters.UpdateRequests, Budget);
		// The update follows the record, and learning starts when the replay holds the warmup count.
		TestEqual(TEXT("Updates are budget - warmup + 1"), Counters.Updates, Budget - Warmup + 1);
		TestEqual(TEXT("Warmup actions are the first warmup steps"), Counters.WarmupActions, Warmup);
		TestEqual(TEXT("A finished run executes nothing more"), Runner->RunSteps(50), 0);
		TestEqual(TEXT("The counter does not move"), Runner->GetCounters().TotalSteps, Budget);
		TestEqual(TEXT("Episode records match the episode counter"), Runner->GetTrainingEpisodeReturns().Num(), Counters.Episodes);
		TestEqual(TEXT("Ended episodes are terminated or truncated"), Counters.TerminatedEpisodes + Counters.TruncatedEpisodes, Counters.Episodes);
	}

	// Two update requests per step double the requests and the updates after warmup.
	FRLExperimentConfig TwoUpdates = MakeSmallConfig(ERLAlgorithm::DDPG, Budget);
	TwoUpdates.Common.UpdatesPerStep = 2;
	FString Error;
	if (URLExperimentRunner* Runner = MakeRunner(TwoUpdates, 4444, Error))
	{
		RunToEnd(Runner);
		TestEqual(TEXT("Two requests per step"), Runner->GetCounters().UpdateRequests, 2 * Budget);
		TestEqual(TEXT("Two updates per step after warmup"), Runner->GetCounters().Updates, 2 * (Budget - Warmup + 1));
	}
	else
	{
		AddError(TEXT("The two-update runner did not initialize: ") + Error);
	}
	return true;
}

IMPLEMENT_SIMPLE_AUTOMATION_TEST(FRLRunnerPpoBudgetTest,
	"DeepRL.Runner.ExactBudgetPPO",
	EAutomationTestFlags::EditorContext | EAutomationTestFlags::EngineFilter)
bool FRLRunnerPpoBudgetTest::RunTest(const FString& Parameters)
{
	using namespace RLRunnerTestHelpers;
	const int32 Budget = 300;
	FString Error;
	URLExperimentRunner* Runner = MakeRunner(MakeSmallConfig(ERLAlgorithm::PPO, Budget), 4444, Error);
	TestNotNull(FString::Printf(TEXT("The runner initializes (%s)"), *Error), Runner);
	if (!Runner)
	{
		return true;
	}
	TestEqual(TEXT("RunSteps returned the budget in total"), RunToEnd(Runner, 11), Budget);
	const FRLRunCounters& Counters = Runner->GetCounters();
	TestFalse(FString::Printf(TEXT("The run does not fail (%s)"), *Runner->GetLastError()), Runner->HasFailed());
	TestEqual(TEXT("Exactly the budget was executed"), Counters.TotalSteps, Budget);
	// Rollout 64: four complete rollouts in 300 steps; the 44 remaining samples are not flushed.
	TestEqual(TEXT("Updates are floor(budget / rollout)"), Counters.Updates, Budget / 64);
	TestEqual(TEXT("PPO takes no warmup draw"), Counters.WarmupActions, 0);
	const UPPOAgent* Agent = Cast<UPPOAgent>(Runner->GetAgent());
	TestNotNull(TEXT("The agent is PPO"), Agent);
	if (Agent)
	{
		TestEqual(TEXT("The agent counted the same updates"), Agent->GetUpdateCounter(), Budget / 64);
		TestEqual(TEXT("The partial rollout is kept, not flushed"), Agent->GetRolloutSize(), Budget % 64);
	}
	return true;
}

IMPLEMENT_SIMPLE_AUTOMATION_TEST(FRLRunnerWarmupTest,
	"DeepRL.Runner.WarmupIsUniformAndSeeded",
	EAutomationTestFlags::EditorContext | EAutomationTestFlags::EngineFilter)
bool FRLRunnerWarmupTest::RunTest(const FString& Parameters)
{
	using namespace RLRunnerTestHelpers;
	const int32 Seed = 777;
	const int32 Warmup = 20;
	FString Error;

	URLScriptedTestEnvironment* Environment = NewObject<URLScriptedTestEnvironment>(GetTransientPackage());
	URLExperimentRunner* Runner = NewObject<URLExperimentRunner>(GetTransientPackage());
	TestTrue(TEXT("The runner initializes"), Runner->Initialize(MakeScriptedRunConfig(30, Warmup), Seed, Environment, nullptr, Error));
	RunToEnd(Runner);
	TestEqual(TEXT("Thirty actions reached the environment"), Environment->Actions.Num(), 30);
	TestEqual(TEXT("The warmup draws are counted"), Runner->GetCounters().WarmupActions, Warmup);

	// The documented rule: one stream per stored step, FRandomStream(Seed + Stored * 7919).
	bool bMatchesRule = Environment->Actions.Num() >= Warmup;
	bool bInsideBox = true;
	for (int32 Step = 0; Step < Warmup && bMatchesRule; ++Step)
	{
		FRandomStream Stream(Seed + Step * 7919);
		bMatchesRule = Environment->Actions[Step] == static_cast<float>(Stream.FRandRange(-1.0f, 1.0f));
		bInsideBox &= Environment->Actions[Step] >= -1.0f && Environment->Actions[Step] <= 1.0f;
	}
	TestTrue(TEXT("Warmup actions follow the seeded uniform rule"), bMatchesRule);
	TestTrue(TEXT("Warmup actions are inside the action box"), bInsideBox);
	if (Environment->Actions.Num() == 30)
	{
		FRandomStream Stream(Seed + Warmup * 7919);
		TestTrue(TEXT("After warmup the action is the policy's"), Environment->Actions[Warmup] != static_cast<float>(Stream.FRandRange(-1.0f, 1.0f)));
	}

	// Another seed, other draws; the same seed, the same draws.
	URLScriptedTestEnvironment* OtherEnvironment = NewObject<URLScriptedTestEnvironment>(GetTransientPackage());
	URLExperimentRunner* OtherRunner = NewObject<URLExperimentRunner>(GetTransientPackage());
	TestTrue(TEXT("A second runner initializes"), OtherRunner->Initialize(MakeScriptedRunConfig(30, Warmup), Seed + 1, OtherEnvironment, nullptr, Error));
	RunToEnd(OtherRunner);
	TestNotEqual(TEXT("Another seed gives other warmup actions"), OtherEnvironment->Actions, Environment->Actions);
	URLScriptedTestEnvironment* SameEnvironment = NewObject<URLScriptedTestEnvironment>(GetTransientPackage());
	URLExperimentRunner* SameRunner = NewObject<URLExperimentRunner>(GetTransientPackage());
	TestTrue(TEXT("A third runner initializes"), SameRunner->Initialize(MakeScriptedRunConfig(30, Warmup), Seed, SameEnvironment, nullptr, Error));
	RunToEnd(SameRunner);
	TestEqual(TEXT("The same seed gives the same actions, warmup and policy"), SameEnvironment->Actions, Environment->Actions);

	// With the switch off the policy acts from the first step.
	FRLExperimentConfig NoWarmupDraws = MakeScriptedRunConfig(30, Warmup);
	NoWarmupDraws.Ddpg.bUniformWarmupActions = false;
	URLScriptedTestEnvironment* PolicyEnvironment = NewObject<URLScriptedTestEnvironment>(GetTransientPackage());
	URLExperimentRunner* PolicyRunner = NewObject<URLExperimentRunner>(GetTransientPackage());
	TestTrue(TEXT("A runner without warmup draws initializes"), PolicyRunner->Initialize(NoWarmupDraws, Seed, PolicyEnvironment, nullptr, Error));
	RunToEnd(PolicyRunner);
	TestEqual(TEXT("No warmup draw is taken"), PolicyRunner->GetCounters().WarmupActions, 0);
	TestEqual(TEXT("Learning still starts at the warmup count"), PolicyRunner->GetCounters().Updates, 30 - Warmup + 1);
	if (PolicyEnvironment->Actions.Num() == 30)
	{
		FRandomStream Stream(Seed);
		TestTrue(TEXT("The first action is not the uniform draw"), PolicyEnvironment->Actions[0] != static_cast<float>(Stream.FRandRange(-1.0f, 1.0f)));
	}
	return true;
}

IMPLEMENT_SIMPLE_AUTOMATION_TEST(FRLRunnerEvaluationIsolationTest,
	"DeepRL.Runner.EvaluationLeavesPolicyUntouched",
	EAutomationTestFlags::EditorContext | EAutomationTestFlags::EngineFilter)
bool FRLRunnerEvaluationIsolationTest::RunTest(const FString& Parameters)
{
	using namespace RLRunnerTestHelpers;
	for (const ERLAlgorithm Algorithm : { ERLAlgorithm::DDPG, ERLAlgorithm::TD3, ERLAlgorithm::SAC, ERLAlgorithm::PPO, ERLAlgorithm::DQN })
	{
		FString Error;
		// The budget is not reached here: the run is stopped mid-training, past warmup.
		FRLExperimentConfig Config = MakeSmallConfig(Algorithm, 1000);
		const FString Scratch = UniqueModelFolder();
		URLExperimentRunner* Runner = NewObject<URLExperimentRunner>(GetTransientPackage());
		Runner->SetScratchPrefix(Scratch);
		TestTrue(FString::Printf(TEXT("The runner initializes (%s)"), *Error),
			Runner->Initialize(Config, 2026, MakeReferenceEnvironment(Algorithm), MakeReferenceEnvironment(Algorithm), Error));
		TestEqual(TEXT("Training steps run"), Runner->RunSteps(150), 150);
		TestTrue(TEXT("Learning has started"), Runner->GetCounters().Updates > 0);

		const FString Before = Fingerprint(Runner);
		const FRLRunCounters CountersBefore = Runner->GetCounters();
		FRLEvaluationBlock Block;
		TestTrue(FString::Printf(TEXT("The evaluation block runs (%s)"), *Error), Runner->Evaluate(Block, Error));
		TestTrue(TEXT("The block reports the isolation check"), Block.bIsolationVerified);
		TestEqual(TEXT("The block ran the configured episodes"), Block.Episodes.Num(), 2);
		TestEqual(TEXT("The block is stamped with the training step"), Block.AtStep, 150);
		TestTrue(TEXT("Evaluation episodes took steps"), Block.MeanSteps > 0.0);
		TestEqual(TEXT("The saved policy is identical after evaluation"), Fingerprint(Runner), Before);

		const FRLRunCounters& CountersAfter = Runner->GetCounters();
		TestEqual(TEXT("Evaluation steps are not training steps"), CountersAfter.TotalSteps, CountersBefore.TotalSteps);
		TestEqual(TEXT("Evaluation requests no update"), CountersAfter.UpdateRequests, CountersBefore.UpdateRequests);
		TestEqual(TEXT("Evaluation makes no update"), CountersAfter.Updates, CountersBefore.Updates);
		TestEqual(TEXT("Evaluation ends no training episode"), CountersAfter.Episodes, CountersBefore.Episodes);
		TestEqual(TEXT("Evaluate does not add a block to the run"), Runner->GetEvaluationBlocks().Num(), 0);
		TestFalse(TEXT("The temporary saves are deleted"), IFileManager::Get().DirectoryExists(*ModelsFolder(Scratch)));

		// The same block again gives the same episodes: evaluation is deterministic and leaves no trace.
		FRLEvaluationBlock Again;
		TestTrue(TEXT("A second block runs"), Runner->Evaluate(Again, Error));
		TestEqual(TEXT("The second block has the same mean return"), Again.MeanReturn, Block.MeanReturn);
		TestEqual(TEXT("The second block has the same length"), Again.MeanSteps, Block.MeanSteps);

		// The fingerprint is sensitive: one more training step changes it.
		TestEqual(TEXT("One more step runs"), Runner->RunSteps(1), 1);
		TestNotEqual(TEXT("A training step changes the saved policy"), Fingerprint(Runner), Before);
		// The policy is back in training mode: the step above recorded and updated.
		TestEqual(TEXT("Training continues after evaluation"), Runner->GetCounters().UpdateRequests, CountersBefore.UpdateRequests + 1);
	}
	return true;
}

IMPLEMENT_SIMPLE_AUTOMATION_TEST(FRLRunnerEvaluationSideEffectTest,
	"DeepRL.Runner.EvaluationDoesNotDisturbTrainingEpisode",
	EAutomationTestFlags::EditorContext | EAutomationTestFlags::EngineFilter)
bool FRLRunnerEvaluationSideEffectTest::RunTest(const FString& Parameters)
{
	using namespace RLRunnerTestHelpers;
	for (const ERLAlgorithm Algorithm : { ERLAlgorithm::SAC, ERLAlgorithm::PPO, ERLAlgorithm::DQN })
	{
		FString Error;
		const FRLExperimentConfig Plain = MakeSmallConfig(Algorithm, 220);
		FRLExperimentConfig WithEvaluation = Plain;
		// Checkpoints in the middle of training episodes, before and after learning starts.
		WithEvaluation.Evaluation.CheckpointSteps = { 0, 37, 150 };
		WithEvaluation.Evaluation.bEvaluateAtEnd = true;

		URLExperimentRunner* PlainRunner = MakeRunner(Plain, 31, Error);
		URLExperimentRunner* EvaluatedRunner = MakeRunner(WithEvaluation, 31, Error);
		TestTrue(FString::Printf(TEXT("Both runners initialize (%s)"), *Error), PlainRunner && EvaluatedRunner);
		if (!PlainRunner || !EvaluatedRunner)
		{
			continue;
		}
		RunToEnd(PlainRunner, 50);
		RunToEnd(EvaluatedRunner, 50);
		TestFalse(FString::Printf(TEXT("The evaluated run does not fail (%s)"), *EvaluatedRunner->GetLastError()), EvaluatedRunner->HasFailed());

		const TArray<FRLEvaluationBlock>& Blocks = EvaluatedRunner->GetEvaluationBlocks();
		TestEqual(TEXT("Three checkpoints and the final block ran"), Blocks.Num(), 4);
		if (Blocks.Num() == 4)
		{
			TestEqual(TEXT("First block at step 0"), Blocks[0].AtStep, 0);
			TestEqual(TEXT("Second block at step 37"), Blocks[1].AtStep, 37);
			TestEqual(TEXT("Third block at step 150"), Blocks[2].AtStep, 150);
			TestEqual(TEXT("Final block at the budget"), Blocks[3].AtStep, 220);
		}
		TestEqual(TEXT("The plain run has no block"), PlainRunner->GetEvaluationBlocks().Num(), 0);

		// Training went exactly the same way with and without the evaluation blocks.
		TestEqual(TEXT("Same number of training episodes"), EvaluatedRunner->GetCounters().Episodes, PlainRunner->GetCounters().Episodes);
		TestEqual(TEXT("Same number of updates"), EvaluatedRunner->GetCounters().Updates, PlainRunner->GetCounters().Updates);
		TestEqual(TEXT("Same training episode returns"), EvaluatedRunner->GetTrainingEpisodeReturns(), PlainRunner->GetTrainingEpisodeReturns());
		TestEqual(TEXT("Same training episode lengths"), EvaluatedRunner->GetTrainingEpisodeSteps(), PlainRunner->GetTrainingEpisodeSteps());
		TestEqual(TEXT("Same final learner state"), Fingerprint(EvaluatedRunner), Fingerprint(PlainRunner));
	}

	// A checkpoint at the budget is the final block: it is not run twice.
	FString Error;
	FRLExperimentConfig AtBudget = MakeSmallConfig(ERLAlgorithm::PPO, 100);
	AtBudget.Evaluation.CheckpointSteps = { 100 };
	AtBudget.Evaluation.bEvaluateAtEnd = true;
	if (URLExperimentRunner* Runner = MakeRunner(AtBudget, 5, Error))
	{
		RunToEnd(Runner);
		TestEqual(TEXT("One block for a checkpoint at the budget"), Runner->GetEvaluationBlocks().Num(), 1);
	}
	else
	{
		AddError(TEXT("The checkpoint-at-budget runner did not initialize: ") + Error);
	}
	return true;
}

IMPLEMENT_SIMPLE_AUTOMATION_TEST(FRLRunnerEndFlagsTest,
	"DeepRL.Runner.TerminationAndTruncationReachTheAdapter",
	EAutomationTestFlags::EditorContext | EAutomationTestFlags::EngineFilter)
bool FRLRunnerEndFlagsTest::RunTest(const FString& Parameters)
{
	using namespace RLRunnerTestHelpers;
	FString Error;

	// Episodes of five steps cut by the limit: truncations, and the bootstrap is kept.
	{
		URLScriptedTestEnvironment* Environment = NewObject<URLScriptedTestEnvironment>(GetTransientPackage());
		URLExperimentRunner* Runner = NewObject<URLExperimentRunner>(GetTransientPackage());
		TestTrue(TEXT("The runner initializes"), Runner->Initialize(MakeScriptedRunConfig(23, 8), 1, Environment, nullptr, Error));
		RunToEnd(Runner);
		const FRLRunCounters& Counters = Runner->GetCounters();
		TestEqual(TEXT("Four complete episodes"), Counters.Episodes, 4);
		TestEqual(TEXT("All four were truncated"), Counters.TruncatedEpisodes, 4);
		TestEqual(TEXT("None terminated"), Counters.TerminatedEpisodes, 0);
		TestEqual(TEXT("Episode lengths are recorded"), Runner->GetTrainingEpisodeSteps(), TArray<int32>({ 5, 5, 5, 5 }));
		TestEqual(TEXT("Each episode was reset once, plus the running one"), Environment->Resets.Num(), 5);
		bool bEpisodeIndicesIncrease = true;
		for (int32 Index = 0; Index < Environment->Resets.Num(); ++Index)
		{
			bEpisodeIndicesIncrease &= Environment->Resets[Index].EpisodeIndex == Index && Environment->Resets[Index].Seed == 1
				&& !Environment->Resets[Index].bEvaluation && !Environment->Resets[Index].bUseExplicitState;
		}
		TestTrue(TEXT("Resets carry the run seed and increasing episode indices"), bEpisodeIndicesIncrease);

		const UDDPGAgent* Agent = Cast<UDDPGAgent>(Runner->GetAgent());
		TestNotNull(TEXT("The agent is DDPG"), Agent);
		if (Agent)
		{
			const FRLExperienceStore& Store = Agent->GetExperienceStore();
			TestEqual(TEXT("Every step was recorded"), Store.GetCount(), 23);
			bool bNoTermination = true;
			bool bBoundaryAtLimit = true;
			for (int32 Logical = 0; Logical < Store.GetCount(); ++Logical)
			{
				FRLExperienceStepInfo Info;
				Store.GetStepInfo(Logical, Info);
				bNoTermination &= (Info.Flags & RLExperienceFlags::Terminated) == 0;
				// The fifth step of a finished episode ends it without removing the bootstrap.
				if (Logical % 5 == 4 && Logical < 20)
				{
					bBoundaryAtLimit &= (Info.Flags & RLExperienceFlags::EpisodeEnd) != 0;
				}
			}
			TestTrue(TEXT("A truncation is never stored as a termination"), bNoTermination);
			TestTrue(TEXT("A truncated step still closes its episode in the replay"), bBoundaryAtLimit);
		}
	}

	// Episodes that end physically on their third step: terminations.
	{
		URLScriptedTestEnvironment* Environment = NewObject<URLScriptedTestEnvironment>(GetTransientPackage());
		Environment->TerminateAtStep = 3;
		URLExperimentRunner* Runner = NewObject<URLExperimentRunner>(GetTransientPackage());
		TestTrue(TEXT("The runner initializes"), Runner->Initialize(MakeScriptedRunConfig(20, 8), 1, Environment, nullptr, Error));
		RunToEnd(Runner);
		const FRLRunCounters& Counters = Runner->GetCounters();
		TestEqual(TEXT("Six complete episodes"), Counters.Episodes, 6);
		TestEqual(TEXT("All six terminated"), Counters.TerminatedEpisodes, 6);
		TestEqual(TEXT("None truncated"), Counters.TruncatedEpisodes, 0);
		if (const UDDPGAgent* Agent = Cast<UDDPGAgent>(Runner->GetAgent()))
		{
			const FRLExperienceStore& Store = Agent->GetExperienceStore();
			bool bFlagsMatch = Store.GetCount() == 20;
			for (int32 Logical = 0; Logical < Store.GetCount(); ++Logical)
			{
				FRLExperienceStepInfo Info;
				Store.GetStepInfo(Logical, Info);
				const bool bStoredTerminated = (Info.Flags & RLExperienceFlags::Terminated) != 0;
				bFlagsMatch &= bStoredTerminated == (Logical % 3 == 2);
			}
			TestTrue(TEXT("Exactly the third step of each episode is stored as terminal"), bFlagsMatch);
		}
	}

	// A step that both terminates and reaches the limit is a termination.
	{
		URLScriptedTestEnvironment* Environment = NewObject<URLScriptedTestEnvironment>(GetTransientPackage());
		Environment->TerminateAtStep = 5;
		URLExperimentRunner* Runner = NewObject<URLExperimentRunner>(GetTransientPackage());
		TestTrue(TEXT("The runner initializes"), Runner->Initialize(MakeScriptedRunConfig(10, 8), 1, Environment, nullptr, Error));
		RunToEnd(Runner);
		TestEqual(TEXT("Termination takes precedence over truncation"), Runner->GetCounters().TerminatedEpisodes, 2);
		TestEqual(TEXT("It is not also counted as truncated"), Runner->GetCounters().TruncatedEpisodes, 0);
	}

	// PPO receives the same flags through its adapter (value bootstrap on truncation) without failing.
	{
		FRLExperimentConfig Config = MakeSmallConfig(ERLAlgorithm::PPO, 70);
		Config.Environment.ClassPath = TEXT("/Script/NativeDeepRLTests.RLScriptedTestEnvironment");
		Config.Ppo.RolloutSize = 16;
		Config.Ppo.MinibatchSize = 8;
		URLScriptedTestEnvironment* Environment = NewObject<URLScriptedTestEnvironment>(GetTransientPackage());
		URLExperimentRunner* Runner = NewObject<URLExperimentRunner>(GetTransientPackage());
		TestTrue(TEXT("The PPO runner initializes"), Runner->Initialize(Config, 1, Environment, nullptr, Error));
		RunToEnd(Runner);
		TestFalse(FString::Printf(TEXT("PPO runs through truncated episodes (%s)"), *Runner->GetLastError()), Runner->HasFailed());
		TestEqual(TEXT("PPO made its rollout updates"), Runner->GetCounters().Updates, 70 / 16);
		TestEqual(TEXT("PPO episodes were truncated"), Runner->GetCounters().TruncatedEpisodes, 14);
	}
	return true;
}

IMPLEMENT_SIMPLE_AUTOMATION_TEST(FRLRunnerDiscreteTest,
	"DeepRL.Runner.DiscreteRunWithDQN",
	EAutomationTestFlags::EditorContext | EAutomationTestFlags::EngineFilter)
bool FRLRunnerDiscreteTest::RunTest(const FString& Parameters)
{
	using namespace RLRunnerTestHelpers;
	const int32 Budget = 1500;
	FRLExperimentConfig Config = MakeSmallConfig(ERLAlgorithm::DQN, Budget);
	Config.Evaluation.bEvaluateAtEnd = true;
	Config.Evaluation.CheckpointSteps = { 0 };
	Config.Evaluation.MaxStepsPerEpisode = 0;
	for (const float Cell : { 0.0f, 1.0f, 2.0f, 3.0f })
	{
		Config.Evaluation.StartStates.AddDefaulted_GetRef().State = { Cell };
	}

	FString Error;
	URLExperimentRunner* Runner = MakeRunner(Config, 9001, Error);
	TestNotNull(FString::Printf(TEXT("The runner initializes (%s)"), *Error), Runner);
	if (!Runner)
	{
		return true;
	}
	TestEqual(TEXT("The budget is executed"), RunToEnd(Runner, 64), Budget);
	const FRLRunCounters& Counters = Runner->GetCounters();
	TestFalse(FString::Printf(TEXT("The run does not fail (%s)"), *Runner->GetLastError()), Runner->HasFailed());
	TestEqual(TEXT("Exactly the budget"), Counters.TotalSteps, Budget);
	TestEqual(TEXT("Updates are budget - minimum experience + 1"), Counters.Updates, Budget - 32 + 1);
	TestEqual(TEXT("DQN takes no uniform warmup draw from the runner"), Counters.WarmupActions, 0);
	TestTrue(TEXT("Episodes ended"), Counters.Episodes > 0);

	const UDeepQLearningAgent* Agent = Cast<UDeepQLearningAgent>(Runner->GetAgent());
	TestNotNull(TEXT("The agent is DQN"), Agent);
	if (Agent)
	{
		TestEqual(TEXT("Every step is in the replay"), Agent->GetReplayBufferSize(), Budget);
		TestTrue(TEXT("Epsilon decayed to its floor"), FMath::IsNearlyEqual(Agent->GetEpsilon(), 0.05f, 1.e-6f));
		TestFalse(TEXT("The agent is back in training mode"), Agent->IsEvaluationMode());
	}

	// Fixed starts: the corridor is solved by walking right, 7 - cell steps from each start.
	const TArray<FRLEvaluationBlock>& Blocks = Runner->GetEvaluationBlocks();
	TestEqual(TEXT("An initial and a final block"), Blocks.Num(), 2);
	if (Blocks.Num() == 2)
	{
		const FRLEvaluationBlock& Final = Blocks[1];
		TestEqual(TEXT("One episode per start"), Final.Episodes.Num(), 4);
		TestEqual(TEXT("Every start reaches the goal after training"), Final.TerminatedCount, 4);
		bool bShortestPaths = Final.Episodes.Num() == 4;
		for (int32 Index = 0; Index < Final.Episodes.Num() && bShortestPaths; ++Index)
		{
			bShortestPaths = Final.Episodes[Index].Steps == 7 - Index && Final.Episodes[Index].StartState == TArray<float>({ static_cast<float>(Index) });
		}
		TestTrue(TEXT("The trained policy walks straight to the goal"), bShortestPaths);
		TestTrue(TEXT("The trained policy beats the untrained one"), Final.MeanReturn > Blocks[0].MeanReturn);
		TestTrue(TEXT("Both blocks passed the isolation check"), Blocks[0].bIsolationVerified && Final.bIsolationVerified);
	}
	return true;
}

IMPLEMENT_SIMPLE_AUTOMATION_TEST(FRLRunnerDeterminismTest,
	"DeepRL.Runner.DeterministicAcrossRuns",
	EAutomationTestFlags::EditorContext | EAutomationTestFlags::EngineFilter)
bool FRLRunnerDeterminismTest::RunTest(const FString& Parameters)
{
	using namespace RLRunnerTestHelpers;
	for (const ERLAlgorithm Algorithm : { ERLAlgorithm::DDPG, ERLAlgorithm::TD3, ERLAlgorithm::SAC, ERLAlgorithm::PPO, ERLAlgorithm::DQN })
	{
		FRLExperimentConfig Config = MakeSmallConfig(Algorithm, 260);
		Config.Evaluation.CheckpointSteps = { 130 };
		Config.Evaluation.bEvaluateAtEnd = true;
		FString Error;
		URLExperimentRunner* First = MakeRunner(Config, 4444, Error);
		URLExperimentRunner* Second = MakeRunner(Config, 4444, Error);
		URLExperimentRunner* OtherSeed = MakeRunner(Config, 5555, Error);
		TestTrue(FString::Printf(TEXT("The runners initialize (%s)"), *Error), First && Second && OtherSeed);
		if (!First || !Second || !OtherSeed)
		{
			continue;
		}
		RunToEnd(First);
		RunToEnd(Second);
		RunToEnd(OtherSeed);
		const FString FirstSummary = Summary(First);
		TestFalse(TEXT("The run does not fail"), First->HasFailed());
		TestTrue(TEXT("The fingerprint was computed"), !FirstSummary.Contains(TEXT("fingerprint failed")));
		TestEqual(TEXT("The same configuration and seed give the same run"), Summary(Second), FirstSummary);
		TestNotEqual(TEXT("Another seed gives another run"), Summary(OtherSeed), FirstSummary);
	}
	return true;
}

IMPLEMENT_SIMPLE_AUTOMATION_TEST(FRLRunnerSliceTest,
	"DeepRL.Runner.SliceSizeDoesNotChangeResults",
	EAutomationTestFlags::EditorContext | EAutomationTestFlags::EngineFilter)
bool FRLRunnerSliceTest::RunTest(const FString& Parameters)
{
	using namespace RLRunnerTestHelpers;
	for (const ERLAlgorithm Algorithm : { ERLAlgorithm::SAC, ERLAlgorithm::PPO })
	{
		FRLExperimentConfig Config = MakeSmallConfig(Algorithm, 200);
		Config.Evaluation.CheckpointSteps = { 0, 64, 150 };
		Config.Evaluation.bEvaluateAtEnd = true;
		FString Error;
		URLExperimentRunner* OneByOne = MakeRunner(Config, 12, Error);
		URLExperimentRunner* Uneven = MakeRunner(Config, 12, Error);
		URLExperimentRunner* AtOnce = MakeRunner(Config, 12, Error);
		TestTrue(FString::Printf(TEXT("The runners initialize (%s)"), *Error), OneByOne && Uneven && AtOnce);
		if (!OneByOne || !Uneven || !AtOnce)
		{
			continue;
		}
		TestEqual(TEXT("One step per call reaches the budget"), RunToEnd(OneByOne, 1), 200);
		TestEqual(TEXT("Uneven slices reach the budget"), RunToEnd(Uneven, 37), 200);
		TestEqual(TEXT("One call reaches the budget"), AtOnce->RunSteps(1000000), 200);
		TestTrue(TEXT("One call is enough to finish"), AtOnce->IsFinished());
		const FString Reference = Summary(AtOnce);
		TestEqual(TEXT("One step per call gives the same run"), Summary(OneByOne), Reference);
		TestEqual(TEXT("Uneven slices give the same run"), Summary(Uneven), Reference);
		TestEqual(TEXT("Four blocks ran"), AtOnce->GetEvaluationBlocks().Num(), 4);
	}
	return true;
}

IMPLEMENT_SIMPLE_AUTOMATION_TEST(FRLRunnerStopTest,
	"DeepRL.Runner.StopConditionsAndCheckpoints",
	EAutomationTestFlags::EditorContext | EAutomationTestFlags::EngineFilter)
bool FRLRunnerStopTest::RunTest(const FString& Parameters)
{
	using namespace RLRunnerTestHelpers;
	FString Error;

	// An episode limit stops the run when the episode ends; a later checkpoint never runs.
	{
		FRLExperimentConfig Config = MakeScriptedRunConfig(0, 8);
		Config.Stop.MaxEpisodes = 3;
		URLScriptedTestEnvironment* Environment = NewObject<URLScriptedTestEnvironment>(GetTransientPackage());
		URLExperimentRunner* Runner = NewObject<URLExperimentRunner>(GetTransientPackage());
		TestTrue(TEXT("An episode-limited run initializes"), Runner->Initialize(Config, 1, Environment, nullptr, Error));
		TestEqual(TEXT("Three five-step episodes run"), RunToEnd(Runner, 4), 15);
		TestEqual(TEXT("The stop reason is the episode limit"), Runner->GetStopReason(), FString(TEXT("MaxEpisodes")));
		TestFalse(TEXT("It is not a failure"), Runner->HasFailed());
	}

	// Both limits: the first one reached wins, and the documented priority names the reason on a tie.
	{
		FRLExperimentConfig Config = MakeScriptedRunConfig(12, 8);
		Config.Stop.MaxEpisodes = 3;
		URLExperimentRunner* Runner = NewObject<URLExperimentRunner>(GetTransientPackage());
		TestTrue(TEXT("A doubly limited run initializes"), Runner->Initialize(Config, 1,
			NewObject<URLScriptedTestEnvironment>(GetTransientPackage()), nullptr, Error));
		TestEqual(TEXT("The step budget is reached first"), RunToEnd(Runner), 12);
		TestEqual(TEXT("The reason is the step budget"), Runner->GetStopReason(), FString(TEXT("MaxTotalSteps")));

		Config.Stop.MaxTotalSteps = 15;
		URLExperimentRunner* Tie = NewObject<URLExperimentRunner>(GetTransientPackage());
		TestTrue(TEXT("A tied run initializes"), Tie->Initialize(Config, 1,
			NewObject<URLScriptedTestEnvironment>(GetTransientPackage()), nullptr, Error));
		TestEqual(TEXT("Both limits fall on step 15"), RunToEnd(Tie), 15);
		TestEqual(TEXT("Episodes come first in the reason"), Tie->GetStopReason(), FString(TEXT("MaxEpisodes")));
	}

	// Cancellation: no further step, no final evaluation, and the reason is kept.
	{
		FRLExperimentConfig Config = MakeSmallConfig(ERLAlgorithm::PPO, 500);
		Config.Evaluation.bEvaluateAtEnd = true;
		URLExperimentRunner* Runner = MakeRunner(Config, 3, Error);
		TestNotNull(TEXT("A run to cancel initializes"), Runner);
		if (Runner)
		{
			TestEqual(TEXT("Some steps run"), Runner->RunSteps(40), 40);
			Runner->RequestStop(TEXT("Cancelled"));
			TestTrue(TEXT("The run is finished"), Runner->IsFinished());
			TestFalse(TEXT("A cancelled run is not a failed run"), Runner->HasFailed());
			TestEqual(TEXT("The reason is the one given"), Runner->GetStopReason(), FString(TEXT("Cancelled")));
			TestEqual(TEXT("No step after cancellation"), Runner->RunSteps(40), 0);
			TestEqual(TEXT("No final evaluation after cancellation"), Runner->GetEvaluationBlocks().Num(), 0);
			TestEqual(TEXT("The counters stay where they were"), Runner->GetCounters().TotalSteps, 40);
		}
	}

	// Evaluation step cap: an episode that would run 40 steps is cut at 6 and reported as capped.
	{
		FRLExperimentConfig Config = MakeSmallConfig(ERLAlgorithm::PPO, 10);
		Config.Evaluation.bEvaluateAtEnd = true;
		Config.Evaluation.EpisodeCount = 3;
		Config.Evaluation.MaxStepsPerEpisode = 6;
		Config.Evaluation.bSaveTraces = true;
		URLExperimentRunner* Runner = MakeRunner(Config, 3, Error);
		TestNotNull(TEXT("A capped run initializes"), Runner);
		if (Runner)
		{
			RunToEnd(Runner);
			TestEqual(TEXT("The final block ran"), Runner->GetEvaluationBlocks().Num(), 1);
			if (Runner->GetEvaluationBlocks().Num() == 1)
			{
				const FRLEvaluationBlock& Block = Runner->GetEvaluationBlocks()[0];
				TestEqual(TEXT("Three episodes"), Block.Episodes.Num(), 3);
				bool bAllCapped = true;
				bool bTraces = true;
				for (const FRLEvaluationEpisode& Episode : Block.Episodes)
				{
					bAllCapped &= Episode.bCapped && Episode.Steps == 6 && !Episode.bTerminated && !Episode.bTruncated;
					// Five observation values, one action, reward and the two flags per step.
					bTraces &= Episode.TraceWidth == 9 && Episode.Trace.Num() == 6 * 9;
				}
				TestTrue(TEXT("Every episode stops at the cap and says so"), bAllCapped);
				TestTrue(TEXT("Traces hold one row per step"), bTraces);
				TestEqual(TEXT("Mean length is the cap"), Block.MeanSteps, 6.0);
				TestTrue(TEXT("Seeded evaluation starts differ between episodes"),
					Block.Episodes[0].Trace != Block.Episodes[1].Trace);
			}
		}
	}
	return true;
}

IMPLEMENT_SIMPLE_AUTOMATION_TEST(FRLRunnerSaveLoadTest,
	"DeepRL.Runner.SaveAndLoadContinue",
	EAutomationTestFlags::EditorContext | EAutomationTestFlags::EngineFilter)
bool FRLRunnerSaveLoadTest::RunTest(const FString& Parameters)
{
	using namespace RLRunnerTestHelpers;
	const FString Folder = UniqueModelFolder();
	ON_SCOPE_EXIT
	{
		IFileManager::Get().DeleteDirectory(*ModelsFolder(Folder), false, true);
	};

	for (const ERLAlgorithm Algorithm : { ERLAlgorithm::SAC, ERLAlgorithm::PPO, ERLAlgorithm::DQN })
	{
		const FString Prefix = Folder / FString::Printf(TEXT("Algo%d/Agent"), static_cast<int32>(Algorithm));
		const FRLExperimentConfig Config = MakeSmallConfig(Algorithm, 400);
		FString Error;
		URLExperimentRunner* Trained = MakeRunner(Config, 77, Error);
		TestNotNull(FString::Printf(TEXT("The runner initializes (%s)"), *Error), Trained);
		if (!Trained)
		{
			continue;
		}
		Trained->RunSteps(200);
		TestTrue(FString::Printf(TEXT("The policy saves (%s)"), *Error), Trained->SavePolicy(Prefix, Error));
		TestTrue(TEXT("The description file is written beside the model"),
			IFileManager::Get().FileExists(*(ModelsFolder(Prefix) + URLExperimentRunner::GetPolicyInfoSuffix())));
		FRLEvaluationBlock TrainedBlock;
		TestTrue(TEXT("The trained policy evaluates"), Trained->Evaluate(TrainedBlock, Error));

		// A fresh runner with the same configuration loads it and acts the same.
		URLExperimentRunner* Loaded = MakeRunner(Config, 78, Error);
		TestNotNull(TEXT("A second runner initializes"), Loaded);
		if (!Loaded)
		{
			continue;
		}
		const FString UntrainedFingerprint = Fingerprint(Loaded);
		TestTrue(FString::Printf(TEXT("The saved policy loads (%s)"), *Error), Loaded->LoadPolicy(Prefix, Error));
		FRLEvaluationBlock LoadedBlock;
		TestTrue(TEXT("The loaded policy evaluates"), Loaded->Evaluate(LoadedBlock, Error));
		TestEqual(TEXT("The loaded policy acts like the saved one"), LoadedBlock.MeanReturn, TrainedBlock.MeanReturn);
		TestEqual(TEXT("Same episode lengths"), LoadedBlock.MeanSteps, TrainedBlock.MeanSteps);
		TestNotEqual(TEXT("The load replaced the untrained learner state"), Fingerprint(Loaded), UntrainedFingerprint);

		// Training continues on the loaded policy and reaches the exact budget.
		TestEqual(TEXT("The loaded runner trains to its budget"), RunToEnd(Loaded, 90), 400);
		TestFalse(FString::Printf(TEXT("Training after a load does not fail (%s)"), *Loaded->GetLastError()), Loaded->HasFailed());
		TestTrue(TEXT("Updates happen after the load"), Loaded->GetCounters().Updates > 0);
	}

	// A model only fits a run configured with the same hidden layers.
	{
		const FString Prefix = Folder / TEXT("Shape/Agent");
		FString Error;
		const FRLExperimentConfig Config = MakeSmallConfig(ERLAlgorithm::SAC, 300);
		URLExperimentRunner* Source = MakeRunner(Config, 5, Error);
		TestNotNull(TEXT("The source runner initializes"), Source);
		if (Source)
		{
			Source->RunSteps(150);
			TestTrue(TEXT("The source policy saves"), Source->SavePolicy(Prefix, Error));
		}

		FRLExperimentConfig OtherShape = Config;
		OtherShape.Sac.Network.HiddenLayerSizes = { 8, 8 };
		URLExperimentRunner* Mismatched = MakeRunner(OtherShape, 6, Error);
		TestNotNull(TEXT("A runner with other hidden layers initializes"), Mismatched);
		if (Mismatched)
		{
			Mismatched->RunSteps(120);
			const FString Before = Fingerprint(Mismatched);
			Error.Reset();
			TestFalse(TEXT("A model with other hidden layers is refused"), Mismatched->LoadPolicy(Prefix, Error));
			TestTrue(FString::Printf(TEXT("The message gives both shapes: %s"), *Error), Error.Contains(TEXT("[16]")) && Error.Contains(TEXT("[8, 8]")));
			TestEqual(TEXT("A refused load leaves the current policy unchanged"), Fingerprint(Mismatched), Before);
			TestEqual(TEXT("Training continues after a refused load"), Mismatched->RunSteps(10), 10);
		}

		FRLExperimentConfig OtherAlgorithm = MakeSmallConfig(ERLAlgorithm::TD3, 300);
		if (URLExperimentRunner* Td3 = MakeRunner(OtherAlgorithm, 6, Error))
		{
			TestFalse(TEXT("A model of another algorithm is refused"), Td3->LoadPolicy(Prefix, Error));
			TestTrue(TEXT("The message says so"), Error.Contains(TEXT("another algorithm")));
		}
		FRLExperimentConfig OtherActivation = Config;
		OtherActivation.Sac.Network.HiddenActivation = ENNActivationFunction::Tanh;
		if (URLExperimentRunner* Tanh = MakeRunner(OtherActivation, 6, Error))
		{
			TestFalse(TEXT("A model with another activation is refused"), Tanh->LoadPolicy(Prefix, Error));
		}
		if (URLExperimentRunner* Same = MakeRunner(Config, 6, Error))
		{
			const FString Before = Fingerprint(Same);
			TestFalse(TEXT("A missing model is refused"), Same->LoadPolicy(Folder / TEXT("Shape/Missing"), Error));
			TestTrue(TEXT("The message names the missing description"), Error.Contains(TEXT("description is missing")));
			TestFalse(TEXT("A path leaving the models folder is refused"), Same->LoadPolicy(TEXT("../Outside/Agent"), Error));
			TestFalse(TEXT("A save path leaving the models folder is refused"), Same->SavePolicy(TEXT("../Outside/Agent"), Error));
			TestEqual(TEXT("Refused loads leave the policy unchanged"), Fingerprint(Same), Before);
		}
	}
	return true;
}

#endif // WITH_DEV_AUTOMATION_TESTS
