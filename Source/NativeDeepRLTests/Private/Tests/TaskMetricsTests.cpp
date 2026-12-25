// Copyright (c) 2026 Génialmanos. See LICENSE.txt.

// Tests of the evaluation metrics: the generic episode values, the cart-pole swing-up metrics
// against recorded episodes of the October 2026 study, their edge cases, and the 12-start protocol.

#include "Misc/AutomationTest.h"

#if WITH_DEV_AUTOMATION_TESTS

#include "Experiment/RLCartPoleTaskMetrics.h"
#include "Experiment/RLTaskMetrics.h"
#include "Interfaces/IPluginManager.h"
#include "Misc/FileHelper.h"
#include "Misc/Paths.h"
#include "RLExperimentTestHelpers.h"
#include "RLTestEnvironments.h"

namespace RLTaskMetricsTestHelpers
{
	using namespace RLExperimentTestHelpers;

	/** The spec of the swing-up environments: five observations, one action, 20 ms, 1000 steps. */
	FRLEnvironmentSpec SwingUpSpec()
	{
		return URLEnvironmentLibrary::MakeContinuousEnvironmentSpec(5, { -1.0 }, { 1.0 }, 0.02, 4, 1000);
	}

	/** Feeds one physical sample the way an environment reports it: as a single-precision observation. */
	void AddSample(IRLTaskMetrics& Metrics, double Position, double Velocity, double AngleError, double AngularVelocity,
		double Action = 0.0, double Reward = 0.0, bool bTerminated = false, bool bTruncated = false, double HalfTrack = 2.4)
	{
		const TArray<float> Observation = {
			static_cast<float>(Position / HalfTrack),
			static_cast<float>(Velocity / 3.0),
			static_cast<float>(FMath::Sin(AngleError)),
			static_cast<float>(FMath::Cos(AngleError)),
			static_cast<float>(AngularVelocity / 6.0),
		};
		FRLEnvironmentAction EnvironmentAction;
		EnvironmentAction.ContinuousAction = { static_cast<float>(Action) };
		Metrics.AddStep(Observation, EnvironmentAction, static_cast<float>(Reward), bTerminated, bTruncated);
	}

	TSharedPtr<IRLTaskMetrics> BeginSwingUp(const TMap<FName, float>& Parameters = TMap<FName, float>())
	{
		TSharedPtr<IRLTaskMetrics> Metrics = RLCartPoleSwingUpMetrics::Create();
		FString Error;
		return Metrics->BeginEpisode(SwingUpSpec(), Parameters, Error) ? Metrics : nullptr;
	}

	double Value(const TMap<FName, double>& Values, const TCHAR* Name, double Missing = -12345.0)
	{
		const double* Found = Values.Find(FName(Name));
		return Found ? *Found : Missing;
	}

	bool Near(double Actual, double Expected, double RelativeTolerance = 1.e-5, double AbsoluteTolerance = 1.e-7)
	{
		return FMath::Abs(Actual - Expected) <= AbsoluteTolerance + RelativeTolerance * FMath::Abs(Expected);
	}

	struct FGoldenEpisode
	{
		FString Name;
		bool bTerminated = false;
		bool bTruncated = false;
		/** Recorded metrics in file order; unset where the harness left the value blank. */
		TArray<TPair<FString, TOptional<double>>> Expected;
		/** x, v, angle error, omega, normalized action, reward. */
		TArray<TArray<double>> Rows;
	};

	struct FGoldenFixture
	{
		TArray<TArray<double>> Starts;
		TArray<FGoldenEpisode> Episodes;
	};

	/**
	 * Reads the text fixture shipped with the test sources: one "start", "episode", "expect" or "row"
	 * per line. The fixture is found from the installed plugin, so the test also runs in another host
	 * project; the path of this source file at compile time is the fallback.
	 */
	bool LoadGoldenFixture(FGoldenFixture& OutFixture, FString& OutPath)
	{
		const TSharedPtr<IPlugin> Plugin = IPluginManager::Get().FindPlugin(TEXT("Deep_Learning_and_Reinforcement_Learning"));
		OutPath = Plugin.IsValid()
			? Plugin->GetBaseDir() / TEXT("Source/NativeDeepRLTests/Private/Tests/Fixtures/CartPoleSwingUpGolden.txt")
			: FString();
		if (OutPath.IsEmpty() || !FPaths::FileExists(OutPath))
		{
			OutPath = FPaths::GetPath(FString(ANSI_TO_TCHAR(__FILE__))) / TEXT("Fixtures/CartPoleSwingUpGolden.txt");
		}
		TArray<FString> Lines;
		if (!FFileHelper::LoadFileToStringArray(Lines, *OutPath))
		{
			return false;
		}
		OutFixture = FGoldenFixture();
		for (const FString& Line : Lines)
		{
			TArray<FString> Tokens;
			Line.ParseIntoArrayWS(Tokens);
			if (Tokens.IsEmpty() || Tokens[0].StartsWith(TEXT("#")))
			{
				continue;
			}
			const auto Numbers = [&Tokens](int32 First)
			{
				TArray<double> Values;
				for (int32 Index = First; Index < Tokens.Num(); ++Index)
				{
					Values.Add(FCString::Atod(*Tokens[Index]));
				}
				return Values;
			};
			if (Tokens[0] == TEXT("start") && Tokens.Num() == 5)
			{
				OutFixture.Starts.Add(Numbers(1));
			}
			else if (Tokens[0] == TEXT("episode") && Tokens.Num() == 6)
			{
				FGoldenEpisode& Episode = OutFixture.Episodes.AddDefaulted_GetRef();
				Episode.Name = Tokens[1];
				Episode.bTerminated = Tokens[4] == TEXT("1");
				Episode.bTruncated = Tokens[5] == TEXT("1");
			}
			else if (Tokens[0] == TEXT("expect") && Tokens.Num() == 3 && !OutFixture.Episodes.IsEmpty())
			{
				TOptional<double> Recorded;
				if (Tokens[2] != TEXT("absent"))
				{
					Recorded = FCString::Atod(*Tokens[2]);
				}
				OutFixture.Episodes.Last().Expected.Emplace(Tokens[1], Recorded);
			}
			else if (Tokens[0] == TEXT("row") && Tokens.Num() == 7 && !OutFixture.Episodes.IsEmpty())
			{
				OutFixture.Episodes.Last().Rows.Add(Numbers(1));
			}
			else
			{
				return false; // An unreadable line would silently shorten an episode.
			}
		}
		return true;
	}
}

IMPLEMENT_SIMPLE_AUTOMATION_TEST(FRLMetricsGoldenTest,
	"DeepRL.Metrics.CartPoleGoldenEpisodes",
	EAutomationTestFlags::EditorContext | EAutomationTestFlags::EngineFilter)
bool FRLMetricsGoldenTest::RunTest(const FString& Parameters)
{
	using namespace RLTaskMetricsTestHelpers;
	FString FixturePath;
	FGoldenFixture Fixture;
	if (!LoadGoldenFixture(Fixture, FixturePath))
	{
		AddError(TEXT("The golden fixture could not be read: ") + FixturePath);
		return true;
	}
	TestEqual(TEXT("The fixture holds four recorded episodes"), Fixture.Episodes.Num(), 4);

	// Names of the recorded values that are counts of samples times 20 ms, or flags: these must match
	// exactly. The others are sums of squares and maxima and may differ by single-precision rounding.
	const TSet<FString> ExactNames = { TEXT("steps"), TEXT("terminated"), TEXT("truncated"), TEXT("rail_failure"), TEXT("captured"),
		TEXT("final_success"), TEXT("time_to_balance_seconds"), TEXT("longest_stable_seconds"), TEXT("stable_seconds"), TEXT("upright_seconds") };
	TSet<FString> SeenKinds;
	double LargestRelativeError = 0.0;
	int32 ComparedValues = 0;

	for (const FGoldenEpisode& Episode : Fixture.Episodes)
	{
		SeenKinds.Add(Episode.Name);
		const TSharedPtr<IRLTaskMetrics> Metrics = BeginSwingUp();
		TestTrue(TEXT("The metrics accept the swing-up spec"), Metrics.IsValid());
		if (!Metrics.IsValid())
		{
			return true;
		}
		for (int32 RowIndex = 0; RowIndex < Episode.Rows.Num(); ++RowIndex)
		{
			const TArray<double>& Row = Episode.Rows[RowIndex];
			const bool bLast = RowIndex == Episode.Rows.Num() - 1;
			AddSample(*Metrics, Row[0], Row[1], Row[2], Row[3], Row[4], Row[5], bLast && Episode.bTerminated, bLast && Episode.bTruncated);
		}
		TMap<FName, double> Values;
		Metrics->FinishEpisode(Values);

		TestTrue(TEXT("The recorded metrics were read"), Episode.Expected.Num() >= 20);
		for (const TPair<FString, TOptional<double>>& Recorded : Episode.Expected)
		{
			const FString Label = Episode.Name + TEXT(".") + Recorded.Key;
			const double* Actual = Values.Find(FName(*Recorded.Key));
			if (!Recorded.Value.IsSet())
			{
				// The harness left the value blank: it must be absent here as well, not zero.
				TestTrue(FString::Printf(TEXT("%s is absent, as recorded"), *Label), Actual == nullptr);
				continue;
			}
			const double Expected = Recorded.Value.GetValue();
			if (!Actual)
			{
				AddError(FString::Printf(TEXT("%s is missing (recorded %g)"), *Label, Expected));
				continue;
			}
			++ComparedValues;
			if (ExactNames.Contains(Recorded.Key))
			{
				TestTrue(FString::Printf(TEXT("%s is %.9g, recorded %.9g"), *Label, *Actual, Expected), Near(*Actual, Expected, 0.0, 1.e-9));
			}
			else
			{
				TestTrue(FString::Printf(TEXT("%s is %.9g, recorded %.9g"), *Label, *Actual, Expected), Near(*Actual, Expected));
				if (FMath::Abs(Expected) > 1.e-6)
				{
					LargestRelativeError = FMath::Max(LargestRelativeError, FMath::Abs(*Actual - Expected) / FMath::Abs(Expected));
				}
			}
		}
	}
	TestTrue(TEXT("Recorded values were compared"), ComparedValues >= 80);
	TestTrue(TEXT("The four kinds of episode are covered"), SeenKinds.Contains(TEXT("final_success"))
		&& SeenKinds.Contains(TEXT("captured_without_final_success")) && SeenKinds.Contains(TEXT("rail_failure"))
		&& SeenKinds.Contains(TEXT("complete_without_capture")));
	AddInfo(FString::Printf(TEXT("Largest relative difference from the recorded continuous values: %.3g"), LargestRelativeError));
	return true;
}

IMPLEMENT_SIMPLE_AUTOMATION_TEST(FRLMetricsGenericTest,
	"DeepRL.Metrics.GenericEpisodeMetrics",
	EAutomationTestFlags::EditorContext | EAutomationTestFlags::EngineFilter)
bool FRLMetricsGenericTest::RunTest(const FString& Parameters)
{
	using namespace RLTaskMetricsTestHelpers;
	// The scripted double rewards each step with the action it received, so the evaluation
	// environment's own record gives the expected returns.
	FRLExperimentConfig Config = MakeSmallConfig(ERLAlgorithm::DDPG, 20);
	Config.Environment.ClassPath = TEXT("/Script/NativeDeepRLTests.RLScriptedTestEnvironment");
	Config.Ddpg.BatchSize = 4;
	Config.Ddpg.WarmupSteps = 8;
	Config.Ddpg.ReplayBufferSize = 256;
	Config.Evaluation.bEvaluateAtEnd = true;
	Config.Evaluation.EpisodeCount = 3;
	Config.Evaluation.MaxStepsPerEpisode = 0;
	Config.Evaluation.EvaluationSeed = 555;

	for (const int32 TerminateAtStep : { 0, 2 })
	{
		URLScriptedTestEnvironment* Training = NewObject<URLScriptedTestEnvironment>(GetTransientPackage());
		URLScriptedTestEnvironment* Evaluation = NewObject<URLScriptedTestEnvironment>(GetTransientPackage());
		Evaluation->TerminateAtStep = TerminateAtStep;
		URLExperimentRunner* Runner = NewObject<URLExperimentRunner>(GetTransientPackage());
		FString Error;
		TestTrue(FString::Printf(TEXT("The runner initializes (%s)"), *Error), Runner->Initialize(Config, 9, Training, Evaluation, Error));
		RunToEnd(Runner);
		TestFalse(FString::Printf(TEXT("The run does not fail (%s)"), *Runner->GetLastError()), Runner->HasFailed());
		if (Runner->GetEvaluationBlocks().Num() != 1)
		{
			AddError(TEXT("One final block was expected"));
			continue;
		}
		const FRLEvaluationBlock& Block = Runner->GetEvaluationBlocks()[0];
		const int32 EpisodeLength = TerminateAtStep > 0 ? TerminateAtStep : 5;
		TestEqual(TEXT("Three episodes"), Block.Episodes.Num(), 3);
		TestEqual(TEXT("The evaluation environment took the evaluation steps"), Evaluation->Actions.Num(), 3 * EpisodeLength);
		TestEqual(TEXT("The training environment took only the training steps"), Training->Actions.Num(), 20);

		double ReturnSum = 0.0;
		bool bEpisodesMatch = Block.Episodes.Num() == 3 && Evaluation->Actions.Num() == 3 * EpisodeLength;
		for (int32 Index = 0; Index < 3 && bEpisodesMatch; ++Index)
		{
			double Expected = 0.0;
			for (int32 Step = 0; Step < EpisodeLength; ++Step)
			{
				Expected += Evaluation->Actions[Index * EpisodeLength + Step];
			}
			const FRLEvaluationEpisode& Episode = Block.Episodes[Index];
			bEpisodesMatch = Episode.Index == Index && Episode.Steps == EpisodeLength && FMath::IsNearlyEqual(Episode.Return, Expected, 1.e-9)
				&& Episode.bTerminated == (TerminateAtStep > 0) && Episode.bTruncated == (TerminateAtStep == 0) && !Episode.bCapped
				&& Episode.StartState.IsEmpty() && Episode.TaskMetrics.IsEmpty();
			ReturnSum += Expected;
		}
		TestTrue(TEXT("Each episode reports its index, length, return and end flags"), bEpisodesMatch);
		TestTrue(TEXT("The block's mean return is the mean of its episodes"), FMath::IsNearlyEqual(Block.MeanReturn, ReturnSum / 3.0, 1.e-9));
		TestEqual(TEXT("The block's mean length"), Block.MeanSteps, static_cast<double>(EpisodeLength));
		TestEqual(TEXT("Terminated count"), Block.TerminatedCount, TerminateAtStep > 0 ? 3 : 0);
		TestEqual(TEXT("Truncated count"), Block.TruncatedCount, TerminateAtStep > 0 ? 0 : 3);
		TestTrue(TEXT("No task metric without a name"), Block.TaskMetricSums.IsEmpty() && Block.TaskMetricCounts.IsEmpty());

		// Evaluation resets carry the evaluation seed, the episode index and the evaluation flag.
		bool bResetsMatch = Evaluation->Resets.Num() == 3;
		for (int32 Index = 0; Index < Evaluation->Resets.Num() && bResetsMatch; ++Index)
		{
			const FRLEnvironmentResetRequest& Request = Evaluation->Resets[Index];
			bResetsMatch = Request.Seed == 555 && Request.EpisodeIndex == Index && Request.bEvaluation && !Request.bUseExplicitState;
		}
		TestTrue(TEXT("Evaluation resets are seeded and flagged"), bResetsMatch);
	}
	return true;
}

IMPLEMENT_SIMPLE_AUTOMATION_TEST(FRLMetricsFinalWindowTest,
	"DeepRL.Metrics.EpisodeShorterThanFinalWindow",
	EAutomationTestFlags::EditorContext | EAutomationTestFlags::EngineFilter)
bool FRLMetricsFinalWindowTest::RunTest(const FString& Parameters)
{
	using namespace RLTaskMetricsTestHelpers;
	TMap<FName, double> Values;

	// 100 balanced samples and then the evaluation cap: captured, but there is no final window.
	TSharedPtr<IRLTaskMetrics> Metrics = BeginSwingUp();
	for (int32 Step = 0; Step < 100; ++Step)
	{
		AddSample(*Metrics, 0.1, 0.0, 0.01, 0.0, 0.5, 1.0);
	}
	Metrics->FinishEpisode(Values);
	TestEqual(TEXT("Steps"), Value(Values, TEXT("steps")), 100.0);
	TestEqual(TEXT("Captured"), Value(Values, TEXT("captured")), 1.0);
	TestTrue(TEXT("Balance starts on the first sample"), Near(Value(Values, TEXT("time_to_balance_seconds")), 0.02, 0.0, 1.e-12));
	TestTrue(TEXT("Stable for the whole two seconds"), Near(Value(Values, TEXT("longest_stable_seconds")), 2.0, 0.0, 1.e-12));
	TestEqual(TEXT("A short episode is not a final success"), Value(Values, TEXT("final_success")), 0.0);
	TestFalse(TEXT("No final-window value for a short episode"), Values.Contains(TEXT("final_position_rms_m"))
		|| Values.Contains(TEXT("final_angle_rms_rad")) || Values.Contains(TEXT("final_speed_rms_m_s")) || Values.Contains(TEXT("final_angular_speed_rms_rad_s")));
	TestTrue(TEXT("Whole-episode values exist"), Near(Value(Values, TEXT("position_rms_m")), 0.1) && Near(Value(Values, TEXT("angle_rms_rad")), 0.01));
	TestTrue(TEXT("Return is the sum of rewards"), Near(Value(Values, TEXT("return")), 100.0));
	TestTrue(TEXT("Force RMS is the maximum force times the action RMS"), Near(Value(Values, TEXT("force_rms_N")), 5.0));
	TestTrue(TEXT("Force integral is the sum of F^2 dt"), Near(Value(Values, TEXT("force_squared_integral_N2_s")), 100 * 25.0 * 0.02));

	// A complete episode: the final window is exactly the last 250 samples.
	const auto RunComplete = [](int32 UnstableIndex, bool bTerminatedAtEnd, TMap<FName, double>& OutValues)
	{
		const TSharedPtr<IRLTaskMetrics> Complete = BeginSwingUp();
		for (int32 Step = 0; Step < 1000; ++Step)
		{
			const bool bLast = Step == 999;
			AddSample(*Complete, 0.0, 0.0, Step == UnstableIndex ? 1.0 : 0.0, 0.0, 0.0, 0.0, bLast && bTerminatedAtEnd, bLast && !bTerminatedAtEnd);
		}
		Complete->FinishEpisode(OutValues);
	};
	RunComplete(INDEX_NONE, false, Values);
	TestEqual(TEXT("A complete balanced episode is a final success"), Value(Values, TEXT("final_success")), 1.0);
	TestTrue(TEXT("Final-window values exist for a complete episode"), Values.Contains(TEXT("final_position_rms_m")));
	RunComplete(749, false, Values);
	TestEqual(TEXT("An unstable sample just before the final window does not matter"), Value(Values, TEXT("final_success")), 1.0);
	TestTrue(TEXT("It still shortens the longest stable run"), Near(Value(Values, TEXT("longest_stable_seconds")), 0.02 * 749, 0.0, 1.e-9));
	RunComplete(750, false, Values);
	TestEqual(TEXT("An unstable first sample of the final window prevents final success"), Value(Values, TEXT("final_success")), 0.0);
	TestTrue(TEXT("The final angle RMS sees it"), Near(Value(Values, TEXT("final_angle_rms_rad")), FMath::Sqrt(1.0 / 250.0)));
	RunComplete(999, false, Values);
	TestEqual(TEXT("An unstable last sample prevents final success"), Value(Values, TEXT("final_success")), 0.0);
	RunComplete(INDEX_NONE, true, Values);
	TestEqual(TEXT("A physical failure on the last step prevents final success"), Value(Values, TEXT("final_success")), 0.0);

	// 999 samples: one short of the limit is not complete.
	Metrics = BeginSwingUp();
	for (int32 Step = 0; Step < 999; ++Step)
	{
		AddSample(*Metrics, 0.0, 0.0, 0.0, 0.0);
	}
	Metrics->FinishEpisode(Values);
	TestEqual(TEXT("An episode cut one step early is not a final success"), Value(Values, TEXT("final_success")), 0.0);
	TestFalse(TEXT("And has no final window"), Values.Contains(TEXT("final_position_rms_m")));

	// No sample at all: only the counters.
	Metrics = BeginSwingUp();
	Metrics->FinishEpisode(Values);
	TestEqual(TEXT("An empty episode has zero steps"), Value(Values, TEXT("steps")), 0.0);
	TestFalse(TEXT("And no derived value"), Values.Contains(TEXT("position_rms_m")) || Values.Contains(TEXT("captured")));

	// BeginEpisode forgets the previous episode.
	Metrics = BeginSwingUp();
	AddSample(*Metrics, 1.0, 0.0, 0.0, 0.0);
	FString Error;
	TestTrue(TEXT("A second episode begins"), Metrics->BeginEpisode(SwingUpSpec(), TMap<FName, float>(), Error));
	AddSample(*Metrics, 0.0, 0.0, 0.0, 0.0);
	Metrics->FinishEpisode(Values);
	TestEqual(TEXT("Only the new episode's sample is counted"), Value(Values, TEXT("steps")), 1.0);
	TestEqual(TEXT("The old displacement is forgotten"), Value(Values, TEXT("maximum_displacement_m")), 0.0);
	return true;
}

IMPLEMENT_SIMPLE_AUTOMATION_TEST(FRLMetricsRailFailureTest,
	"DeepRL.Metrics.RailFailure",
	EAutomationTestFlags::EditorContext | EAutomationTestFlags::EngineFilter)
bool FRLMetricsRailFailureTest::RunTest(const FString& Parameters)
{
	using namespace RLTaskMetricsTestHelpers;
	TMap<FName, double> Values;

	TSharedPtr<IRLTaskMetrics> Metrics = BeginSwingUp();
	for (int32 Step = 0; Step < 9; ++Step)
	{
		AddSample(*Metrics, 0.25 * Step, 1.0, 3.0, 0.0, 1.0, 0.1);
	}
	AddSample(*Metrics, 2.45, 1.0, 3.0, 0.0, 1.0, -1.0, /*bTerminated*/ true, false);
	Metrics->FinishEpisode(Values);
	TestEqual(TEXT("Leaving the rail is a rail failure"), Value(Values, TEXT("rail_failure")), 1.0);
	TestEqual(TEXT("Terminated"), Value(Values, TEXT("terminated")), 1.0);
	TestEqual(TEXT("Not truncated"), Value(Values, TEXT("truncated")), 0.0);
	TestEqual(TEXT("Ten samples"), Value(Values, TEXT("steps")), 10.0);
	TestEqual(TEXT("Not captured"), Value(Values, TEXT("captured")), 0.0);
	TestFalse(TEXT("No time to balance without a capture"), Values.Contains(TEXT("time_to_balance_seconds")));
	TestFalse(TEXT("No stable-sample RMS without a stable sample"), Values.Contains(TEXT("captured_position_rms_m")));
	TestFalse(TEXT("No final window after a failure"), Values.Contains(TEXT("final_position_rms_m")));
	TestTrue(TEXT("Whole-episode values stop at the failure"), Near(Value(Values, TEXT("maximum_displacement_m")), 2.45));
	TestTrue(TEXT("Return includes the failure reward"), Near(Value(Values, TEXT("return")), 9 * 0.1 - 1.0));

	// A termination inside the rail (not possible in this task, but the rule is on the position).
	Metrics = BeginSwingUp();
	AddSample(*Metrics, 1.0, 0.0, 3.0, 0.0, 0.0, 0.0, true, false);
	Metrics->FinishEpisode(Values);
	TestEqual(TEXT("A termination inside the rail is not a rail failure"), Value(Values, TEXT("rail_failure")), 0.0);

	// A time limit beyond the rail position is not a failure either.
	Metrics = BeginSwingUp();
	AddSample(*Metrics, 2.45, 0.0, 3.0, 0.0, 0.0, 0.0, false, true);
	Metrics->FinishEpisode(Values);
	TestEqual(TEXT("A truncation is never a rail failure"), Value(Values, TEXT("rail_failure")), 0.0);

	// The half track and the force follow the environment parameters.
	TMap<FName, float> LongTrack;
	LongTrack.Add(TEXT("TrackLengthMeters"), 6.0f);
	LongTrack.Add(TEXT("MaxForceNewtons"), 20.0f);
	Metrics = BeginSwingUp(LongTrack);
	AddSample(*Metrics, 2.9, 0.0, 3.0, 0.0, 0.5, 0.0, true, false, 3.0);
	Metrics->FinishEpisode(Values);
	TestEqual(TEXT("2.9 m is inside a 6 m track"), Value(Values, TEXT("rail_failure")), 0.0);
	TestTrue(TEXT("The position is decoded with the configured half track"), Near(Value(Values, TEXT("maximum_displacement_m")), 2.9));
	TestTrue(TEXT("The force uses the configured maximum"), Near(Value(Values, TEXT("force_rms_N")), 10.0));
	Metrics = BeginSwingUp(LongTrack);
	AddSample(*Metrics, 3.1, 0.0, 3.0, 0.0, 0.0, 0.0, true, false, 3.0);
	Metrics->FinishEpisode(Values);
	TestEqual(TEXT("3.1 m is beyond a 6 m track"), Value(Values, TEXT("rail_failure")), 1.0);

	// Specs the metrics cannot work with are refused with a reason.
	const TSharedPtr<IRLTaskMetrics> Refused = RLCartPoleSwingUpMetrics::Create();
	FString Error;
	TestFalse(TEXT("A discrete environment is refused"), Refused->BeginEpisode(URLEnvironmentLibrary::MakeDiscreteEnvironmentSpec(5, 2, 0.02, 0, 1000), TMap<FName, float>(), Error));
	TestFalse(TEXT("Another observation size is refused"), Refused->BeginEpisode(
		URLEnvironmentLibrary::MakeContinuousEnvironmentSpec(4, { -1.0 }, { 1.0 }, 0.02, 0, 500), TMap<FName, float>(), Error));
	TestTrue(TEXT("The message says what is needed"), Error.Contains(TEXT("five observation values")));
	TestFalse(TEXT("A spec without a step duration is refused"), Refused->BeginEpisode(
		URLEnvironmentLibrary::MakeContinuousEnvironmentSpec(5, { -1.0 }, { 1.0 }, 0.0, 0, 1000), TMap<FName, float>(), Error));
	TestFalse(TEXT("A spec without a step limit is refused"), Refused->BeginEpisode(
		URLEnvironmentLibrary::MakeContinuousEnvironmentSpec(5, { -1.0 }, { 1.0 }, 0.02, 0, 0), TMap<FName, float>(), Error));
	return true;
}

IMPLEMENT_SIMPLE_AUTOMATION_TEST(FRLMetricsCaptureTest,
	"DeepRL.Metrics.CaptureNeedsFiftyConsecutiveSamples",
	EAutomationTestFlags::EditorContext | EAutomationTestFlags::EngineFilter)
bool FRLMetricsCaptureTest::RunTest(const FString& Parameters)
{
	using namespace RLTaskMetricsTestHelpers;
	TMap<FName, double> Values;

	// 49 stable, one unstable, 49 stable: 98 stable samples but no capture.
	TSharedPtr<IRLTaskMetrics> Metrics = BeginSwingUp();
	for (int32 Step = 0; Step < 99; ++Step)
	{
		AddSample(*Metrics, 0.0, 0.0, Step == 49 ? 0.5 : 0.0, 0.0);
	}
	Metrics->FinishEpisode(Values);
	TestEqual(TEXT("Two runs of 49 samples are not a capture"), Value(Values, TEXT("captured")), 0.0);
	TestTrue(TEXT("The longest run is 0.98 s"), Near(Value(Values, TEXT("longest_stable_seconds")), 0.98, 0.0, 1.e-12));
	TestTrue(TEXT("The stable time adds both runs"), Near(Value(Values, TEXT("stable_seconds")), 1.96, 0.0, 1.e-12));
	TestFalse(TEXT("No time to balance"), Values.Contains(TEXT("time_to_balance_seconds")));
	TestTrue(TEXT("Stable samples still give their position RMS"), Values.Contains(TEXT("captured_position_rms_m")));

	// 30 swinging samples, then exactly 50 stable ones: captured, and the balance starts at sample 30.
	Metrics = BeginSwingUp();
	for (int32 Step = 0; Step < 80; ++Step)
	{
		AddSample(*Metrics, 0.0, 0.0, Step < 30 ? 2.0 : 0.0, 0.0);
	}
	Metrics->FinishEpisode(Values);
	TestEqual(TEXT("Fifty consecutive stable samples are a capture"), Value(Values, TEXT("captured")), 1.0);
	TestTrue(TEXT("Time to balance is the time of the run's first sample"), Near(Value(Values, TEXT("time_to_balance_seconds")), 0.02 * 31, 0.0, 1.e-12));
	TestTrue(TEXT("Upright time counts the angle alone"), Near(Value(Values, TEXT("upright_seconds")), 1.0, 0.0, 1.e-12));

	// A later, longer run does not move the time to balance.
	Metrics = BeginSwingUp();
	for (int32 Step = 0; Step < 300; ++Step)
	{
		const bool bUnstable = Step < 10 || (Step >= 70 && Step < 80);
		AddSample(*Metrics, 0.0, 0.0, bUnstable ? 2.0 : 0.0, 0.0);
	}
	Metrics->FinishEpisode(Values);
	TestTrue(TEXT("The first capture gives the time to balance"), Near(Value(Values, TEXT("time_to_balance_seconds")), 0.02 * 11, 0.0, 1.e-12));
	TestTrue(TEXT("The longest run is the later one"), Near(Value(Values, TEXT("longest_stable_seconds")), 0.02 * 220, 0.0, 1.e-9));

	// Each of the four conditions is needed. Values are taken clear of the thresholds: observations
	// are single precision, so a sample exactly on a threshold has no guaranteed side.
	struct FCase
	{
		const TCHAR* What;
		double Position, Velocity, AngleError, AngularVelocity;
		bool bStable;
	};
	const double TenDegrees = UE_DOUBLE_PI / 18.0;
	const TArray<FCase> Cases = {
		{ TEXT("inside every limit"), 0.4999, 0.4999, TenDegrees * 0.999, 0.4999, true },
		{ TEXT("negative values inside every limit"), -0.4999, -0.4999, -TenDegrees * 0.999, -0.4999, true },
		{ TEXT("position beyond 0.5 m"), 0.5001, 0.0, 0.0, 0.0, false },
		{ TEXT("speed beyond 0.5 m/s"), 0.0, -0.5001, 0.0, 0.0, false },
		{ TEXT("angle beyond 10 degrees"), 0.0, 0.0, TenDegrees * 1.001, 0.0, false },
		{ TEXT("angular speed beyond 0.5 rad/s"), 0.0, 0.0, 0.0, 0.5001, false },
		{ TEXT("hanging"), 0.0, 0.0, UE_DOUBLE_PI, 0.0, false },
	};
	for (const FCase& Case : Cases)
	{
		Metrics = BeginSwingUp();
		for (int32 Step = 0; Step < 50; ++Step)
		{
			AddSample(*Metrics, Case.Position, Case.Velocity, Case.AngleError, Case.AngularVelocity);
		}
		Metrics->FinishEpisode(Values);
		TestEqual(FString::Printf(TEXT("Capture with %s"), Case.What), Value(Values, TEXT("captured")), Case.bStable ? 1.0 : 0.0);
	}
	return true;
}

IMPLEMENT_SIMPLE_AUTOMATION_TEST(FRLMetricsProtocolTest,
	"DeepRL.Metrics.SwingUpProtocolHasTwelveStarts",
	EAutomationTestFlags::EditorContext | EAutomationTestFlags::EngineFilter)
bool FRLMetricsProtocolTest::RunTest(const FString& Parameters)
{
	using namespace RLTaskMetricsTestHelpers;
	TArray<FRLEvaluationStart> Starts;
	TestTrue(TEXT("The protocol is registered"), RLTaskMetrics::GetProtocolStarts(RLCartPoleSwingUpMetrics::GetProtocolName(), Starts));
	TestEqual(TEXT("Twelve starts"), Starts.Num(), 12);
	TestTrue(TEXT("The protocol is listed"), RLTaskMetrics::GetProtocolNames().Contains(FName(TEXT("CartPoleSwingUp12"))));
	TestTrue(TEXT("The metrics are listed"), RLTaskMetrics::GetMetricsNames().Contains(FName(TEXT("CartPoleSwingUp"))));
	TestFalse(TEXT("An unknown protocol is not found"), RLTaskMetrics::GetProtocolStarts(TEXT("NoSuchProtocol"), Starts));
	TestFalse(TEXT("Unknown metrics are not created"), RLTaskMetrics::CreateMetrics(TEXT("NoSuchMetrics")).IsValid());
	RLTaskMetrics::GetProtocolStarts(RLCartPoleSwingUpMetrics::GetProtocolName(), Starts);

	// The starts recorded with the October study's trials.
	FString FixturePath;
	FGoldenFixture Fixture;
	if (!LoadGoldenFixture(Fixture, FixturePath))
	{
		AddError(TEXT("The golden fixture could not be read: ") + FixturePath);
		return true;
	}
	TestEqual(TEXT("Twelve recorded starts"), Fixture.Starts.Num(), 12);
	bool bMatchesRecorded = Fixture.Starts.Num() == Starts.Num();
	for (int32 Index = 0; Index < Starts.Num() && bMatchesRecorded; ++Index)
	{
		const TArray<double>& State = Fixture.Starts[Index];
		bMatchesRecorded = State.Num() == 4 && Starts[Index].State.Num() == 4;
		for (int32 Component = 0; Component < 4 && bMatchesRecorded; ++Component)
		{
			// Single-precision start states: equal to the recorded doubles within float rounding.
			bMatchesRecorded = FMath::Abs(static_cast<double>(Starts[Index].State[Component]) - State[Component]) < 5.e-7;
		}
	}
	TestTrue(TEXT("The starts are the recorded ones, in the recorded order"), bMatchesRecorded);

	// Six centred tilts at rest, then three offsets each followed by its mirror.
	bool bShape = Starts.Num() == 12;
	for (int32 Index = 0; Index < 6 && bShape; ++Index)
	{
		bShape = Starts[Index].State[0] == 0.0f && Starts[Index].State[1] == 0.0f && Starts[Index].State[3] == 0.0f;
	}
	for (int32 Index = 6; Index < 12 && bShape; Index += 2)
	{
		const TArray<float>& A = Starts[Index].State;
		const TArray<float>& B = Starts[Index + 1].State;
		bShape = A[0] == -B[0] && A[1] == -B[1] && A[3] == -B[3]
			&& FMath::Abs((static_cast<double>(A[2]) - UE_DOUBLE_PI) + (static_cast<double>(B[2]) - UE_DOUBLE_PI)) < 1.e-6;
	}
	TestTrue(TEXT("Centred tilts first, then mirrored pairs"), bShape);

	// The runner uses the protocol's starts for every block.
	FRLExperimentConfig Config = MakeSmallConfig(ERLAlgorithm::PPO, 20);
	Config.Evaluation.bEvaluateAtEnd = true;
	Config.Evaluation.Protocol = RLCartPoleSwingUpMetrics::GetProtocolName();
	Config.Evaluation.MaxStepsPerEpisode = 5;
	FString Error;
	URLExperimentRunner* Runner = MakeRunner(Config, 1, Error);
	TestNotNull(FString::Printf(TEXT("A runner with the protocol initializes (%s)"), *Error), Runner);
	if (Runner)
	{
		TestEqual(TEXT("The runner holds the twelve starts"), Runner->GetEvaluationStarts().Num(), 12);
		RunToEnd(Runner);
		TestEqual(TEXT("One block"), Runner->GetEvaluationBlocks().Num(), 1);
		if (Runner->GetEvaluationBlocks().Num() == 1)
		{
			const FRLEvaluationBlock& Block = Runner->GetEvaluationBlocks()[0];
			bool bStartsUsed = Block.Episodes.Num() == 12;
			for (int32 Index = 0; Index < Block.Episodes.Num() && bStartsUsed; ++Index)
			{
				bStartsUsed = Block.Episodes[Index].StartState == Starts[Index].State;
			}
			TestTrue(TEXT("Each episode starts from its protocol state"), bStartsUsed);
		}
	}

	// Refusals at run start.
	FRLExperimentConfig Unknown = Config;
	Unknown.Evaluation.Protocol = TEXT("NoSuchProtocol");
	TestNull(TEXT("An unknown protocol is refused"), MakeRunner(Unknown, 1, Error));
	TestTrue(TEXT("The message lists the registered protocols"), Error.Contains(TEXT("NoSuchProtocol")) && Error.Contains(TEXT("CartPoleSwingUp12")));

	FRLExperimentConfig OnChain = MakeSmallConfig(ERLAlgorithm::DQN, 20);
	OnChain.Evaluation.bEvaluateAtEnd = true;
	OnChain.Evaluation.Protocol = RLCartPoleSwingUpMetrics::GetProtocolName();
	TestNull(TEXT("Starts of another size than the environment's state are refused"), MakeRunner(OnChain, 1, Error));
	TestTrue(TEXT("The message gives both sizes"), Error.Contains(TEXT("4 values")) && Error.Contains(TEXT("expects 1")));
	return true;
}

IMPLEMENT_SIMPLE_AUTOMATION_TEST(FRLMetricsRunnerTest,
	"DeepRL.Metrics.RunnerProducesTaskMetrics",
	EAutomationTestFlags::EditorContext | EAutomationTestFlags::EngineFilter)
bool FRLMetricsRunnerTest::RunTest(const FString& Parameters)
{
	using namespace RLTaskMetricsTestHelpers;
	FRLExperimentConfig Config = MakeSmallConfig(ERLAlgorithm::SAC, 150);
	Config.Evaluation.bEvaluateAtEnd = true;
	Config.Evaluation.Protocol = RLCartPoleSwingUpMetrics::GetProtocolName();
	Config.Evaluation.TaskMetrics = RLCartPoleSwingUpMetrics::GetMetricsName();
	Config.Evaluation.MaxStepsPerEpisode = 0;
	Config.Evaluation.bSaveTraces = true;
	FString Error;
	URLExperimentRunner* Runner = MakeRunner(Config, 4444, Error);
	TestNotNull(FString::Printf(TEXT("The runner initializes (%s)"), *Error), Runner);
	if (!Runner)
	{
		return true;
	}
	RunToEnd(Runner);
	TestFalse(FString::Printf(TEXT("The run does not fail (%s)"), *Runner->GetLastError()), Runner->HasFailed());
	if (Runner->GetEvaluationBlocks().Num() != 1)
	{
		AddError(TEXT("One final block was expected"));
		return true;
	}
	const FRLEvaluationBlock& Block = Runner->GetEvaluationBlocks()[0];
	TestEqual(TEXT("Twelve episodes"), Block.Episodes.Num(), 12);
	TestTrue(TEXT("The block passed the isolation check"), Block.bIsolationVerified);

	// The metrics in the result are those of the episode the runner ran: recomputing them from the
	// saved trace gives the same values.
	bool bConsistent = true;
	double StepSum = 0.0;
	double CaptureSum = 0.0;
	int32 BalanceTimes = 0;
	for (const FRLEvaluationEpisode& Episode : Block.Episodes)
	{
		const TSharedPtr<IRLTaskMetrics> Metrics = BeginSwingUp();
		const int32 Width = Episode.TraceWidth;
		bConsistent &= Width == 9 && Episode.Trace.Num() == Episode.Steps * Width;
		for (int32 Step = 0; Step < Episode.Steps && bConsistent; ++Step)
		{
			const float* Row = Episode.Trace.GetData() + Step * Width;
			FRLEnvironmentAction Action;
			Action.ContinuousAction = { Row[5] };
			Metrics->AddStep(TArray<float>(Row, 5), Action, Row[6], Row[7] != 0.0f, Row[8] != 0.0f);
		}
		TMap<FName, double> Recomputed;
		Metrics->FinishEpisode(Recomputed);
		bConsistent &= Recomputed.Num() == Episode.TaskMetrics.Num();
		for (const TPair<FName, double>& Metric : Recomputed)
		{
			const double* Reported = Episode.TaskMetrics.Find(Metric.Key);
			bConsistent &= Reported && *Reported == Metric.Value;
		}
		bConsistent &= Value(Episode.TaskMetrics, TEXT("steps")) == Episode.Steps
			&& Near(Value(Episode.TaskMetrics, TEXT("return")), Episode.Return, 1.e-9, 1.e-9)
			&& (Value(Episode.TaskMetrics, TEXT("terminated")) == 1.0) == Episode.bTerminated
			&& (Value(Episode.TaskMetrics, TEXT("truncated")) == 1.0) == Episode.bTruncated;
		StepSum += Episode.Steps;
		CaptureSum += Value(Episode.TaskMetrics, TEXT("captured"));
		BalanceTimes += Episode.TaskMetrics.Contains(TEXT("time_to_balance_seconds")) ? 1 : 0;
	}
	TestTrue(TEXT("Reported metrics equal those recomputed from the saved traces"), bConsistent);
	TestEqual(TEXT("The block sums each metric"), Block.TaskMetricSums.FindRef(TEXT("steps")), StepSum);
	TestEqual(TEXT("Every episode produced the unconditional metrics"), Block.TaskMetricCounts.FindRef(TEXT("steps")), 12);
	TestEqual(TEXT("The capture sum counts captured episodes"), Block.TaskMetricSums.FindRef(TEXT("captured")), CaptureSum);
	TestEqual(TEXT("A conditional metric is counted only where it exists"), Block.TaskMetricCounts.FindRef(TEXT("time_to_balance_seconds")), BalanceTimes);
	TestEqual(TEXT("Rail failures equal terminated episodes in this task"), Block.TaskMetricSums.FindRef(TEXT("rail_failure")), static_cast<double>(Block.TerminatedCount));

	// Names are checked when the run starts.
	FRLExperimentConfig Unknown = Config;
	Unknown.Evaluation.TaskMetrics = TEXT("NoSuchMetrics");
	TestNull(TEXT("Unknown task metrics are refused"), MakeRunner(Unknown, 1, Error));
	TestTrue(TEXT("The message lists the registered metrics"), Error.Contains(TEXT("NoSuchMetrics")) && Error.Contains(TEXT("CartPoleSwingUp")));

	FRLExperimentConfig OnChain = MakeSmallConfig(ERLAlgorithm::DQN, 20);
	OnChain.Evaluation.bEvaluateAtEnd = true;
	OnChain.Evaluation.TaskMetrics = RLCartPoleSwingUpMetrics::GetMetricsName();
	TestNull(TEXT("Metrics that do not fit the environment are refused"), MakeRunner(OnChain, 1, Error));
	TestTrue(TEXT("The message says they do not fit"), Error.Contains(TEXT("do not fit the environment")));

	// A task registers its own metrics and protocol under a name.
	class FCountingMetrics : public IRLTaskMetrics
	{
	public:
		virtual bool BeginEpisode(const FRLEnvironmentSpec&, const TMap<FName, float>&, FString&) override { Steps = 0; return true; }
		virtual void AddStep(const TArray<float>&, const FRLEnvironmentAction& Action, float, bool, bool) override { Steps += Action.DiscreteAction == 1 ? 1 : 0; }
		virtual void FinishEpisode(TMap<FName, double>& OutValues) override { OutValues.Reset(); OutValues.Add(TEXT("right_moves"), Steps); }
		int32 Steps = 0;
	};
	RLTaskMetrics::RegisterMetrics(TEXT("AutomationTestRightMoves"), []() { return MakeShared<FCountingMetrics>(); });
	RLTaskMetrics::RegisterProtocol(TEXT("AutomationTestChainStarts"), []()
	{
		TArray<FRLEvaluationStart> Starts;
		Starts.AddDefaulted_GetRef().State = { 5.0f };
		Starts.AddDefaulted_GetRef().State = { 6.0f };
		return Starts;
	});
	FRLExperimentConfig Custom = MakeSmallConfig(ERLAlgorithm::DQN, 1500);
	Custom.Evaluation.bEvaluateAtEnd = true;
	Custom.Evaluation.MaxStepsPerEpisode = 0;
	Custom.Evaluation.TaskMetrics = TEXT("AutomationTestRightMoves");
	Custom.Evaluation.Protocol = TEXT("AutomationTestChainStarts");
	URLExperimentRunner* CustomRunner = MakeRunner(Custom, 9001, Error);
	TestNotNull(FString::Printf(TEXT("A runner with registered metrics initializes (%s)"), *Error), CustomRunner);
	if (CustomRunner)
	{
		RunToEnd(CustomRunner);
		if (CustomRunner->GetEvaluationBlocks().Num() == 1)
		{
			const FRLEvaluationBlock& CustomBlock = CustomRunner->GetEvaluationBlocks()[0];
			TestEqual(TEXT("Two protocol starts, two episodes"), CustomBlock.Episodes.Num(), 2);
			// The trained policy walks right: two moves from cell 5 and one from cell 6.
			TestEqual(TEXT("The registered metrics are summed in the block"), CustomBlock.TaskMetricSums.FindRef(TEXT("right_moves")), 3.0);
		}
		else
		{
			AddError(TEXT("The custom run produced no block"));
		}
	}
	return true;
}

#endif // WITH_DEV_AUTOMATION_TESTS
