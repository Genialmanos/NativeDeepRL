// Copyright (c) 2026 Génialmanos. See LICENSE.txt.

// Tests of the native campaign engine on the reference environments: two-row campaigns for both
// action kinds, journal, results, resume, failed runs, cancellation, and coexistence with the
// Grid World campaign path.

#include "Misc/AutomationTest.h"

#if WITH_DEV_AUTOMATION_TESTS

#include "Campaign/RLCampaignEngine.h"
#include "Experiment/RLCartPoleTaskMetrics.h"
#include "Misc/Paths.h"
#include "RLCampaignDefinitionFunctionLibrary.h"
#include "RLCampaignTestHelpers.h"

namespace RLCampaignEngineTestHelpers
{
	using namespace RLCampaignTestHelpers;

	/** Names of the entries directly inside a folder, sorted; used to see that nothing appeared. */
	TArray<FString> ListFolder(const FString& Folder, bool bRecursive)
	{
		TArray<FString> Entries;
		if (bRecursive)
		{
			IFileManager::Get().FindFilesRecursive(Entries, *Folder, TEXT("*"), true, true);
		}
		else
		{
			IFileManager::Get().FindFiles(Entries, *(Folder / TEXT("*")), true, true);
		}
		Entries.Sort();
		return Entries;
	}

	/** Everything in Saved/Campaigns, to check that a refusal wrote nothing. */
	TArray<FString> ListCampaignFolder()
	{
		return ListFolder(URLCampaignFunctionLibrary::GetCampaignDirectory(), true);
	}

	FString ReadText(const FString& AbsolutePath)
	{
		FString Text;
		FFileHelper::LoadFileToString(Text, *AbsolutePath);
		return Text;
	}

	/**
	 * Starts a campaign and stops it (as a crash would) after FinishedRuns runs are journaled and the
	 * next one is under way. Returns its identifier.
	 */
	FString StartAndInterrupt(const FRLCampaignDefinition& Definition, int32 FinishedRuns, TArray<FRLCampaignRunResult>& OutResults)
	{
		FRLObjectEnvironmentProvider Provider;
		FRLCampaignEngine Engine(Provider);
		FString CampaignId;
		FString Error;
		if (!Engine.Start(Definition, CampaignId, Error))
		{
			return FString();
		}
		for (int32 Guard = 0; Guard < 200000 && Engine.IsRunning() && Engine.GetStatus().FinishedRuns < FinishedRuns; ++Guard)
		{
			Engine.Advance(0.0);
		}
		for (int32 Step = 0; Step < 5 && Engine.IsRunning(); ++Step)
		{
			Engine.Advance(0.0); // A few steps into the next run.
		}
		OutResults = Engine.GetSessionResults();
		return CampaignId; // The engine's destructor drops the run in progress, like a stopped process.
	}

	/** An executor that finishes after a number of Advance calls, or refuses to start. */
	class FScriptedExecutor : public IRLCampaignRunExecutor
	{
	public:
		FScriptedExecutor(int32 InAdvancesNeeded, bool bInRefuseStart, int32& InAdvanceCounter)
			: AdvancesNeeded(InAdvancesNeeded), bRefuseStart(bInRefuseStart), AdvanceCounter(InAdvanceCounter)
		{
		}

		virtual bool Start(const FRLCampaignRunRequest& Request, FString& OutError) override
		{
			Result.CampaignId = Request.CampaignId;
			Result.RowName = Request.RowName.ToString();
			Result.RepeatIndex = Request.RepeatIndex;
			Result.Seed = Request.Seed;
			Result.RunName = Request.RunName;
			Result.StartedAt = URLCampaignFunctionLibrary::NowTimestamp();
			if (bRefuseStart)
			{
				OutError = TEXT("scripted refusal");
				return false;
			}
			return true;
		}

		virtual void Advance(double TimeBudgetSeconds) override
		{
			++AdvanceCounter;
			if (++Advances >= AdvancesNeeded)
			{
				Result.Status = TEXT("Completed");
				Result.StopReason = TEXT("Scripted");
				Result.Counters.TotalSteps = Advances;
				Result.EndedAt = URLCampaignFunctionLibrary::NowTimestamp();
				bFinished = true;
			}
		}

		virtual bool IsFinished() const override { return bFinished; }
		virtual void Cancel() override { Result.Status = TEXT("Cancelled"); bFinished = true; }
		virtual const FRLCampaignRunResult& GetResult() const override { return Result; }

	private:
		FRLCampaignRunResult Result;
		int32 AdvancesNeeded = 1;
		int32 Advances = 0;
		bool bRefuseStart = false;
		bool bFinished = false;
		int32& AdvanceCounter;
	};
}

IMPLEMENT_SIMPLE_AUTOMATION_TEST(FRLCampaignContinuousTest,
	"DeepRL.NativeCampaign.TwoRowContinuousCampaign",
	EAutomationTestFlags::EditorContext | EAutomationTestFlags::EngineFilter)
bool FRLCampaignContinuousTest::RunTest(const FString& Parameters)
{
	using namespace RLCampaignEngineTestHelpers;
	FScopedCampaignCleanup Cleanup;
	FRLCampaignDefinition Definition = MakeContinuousDefinition();
	// The SAC row uses the swing-up metrics and the 12-start protocol, cut short to stay fast.
	Definition.Rows[0].Experiment.Config.Evaluation.Protocol = RLCartPoleSwingUpMetrics::GetProtocolName();
	Definition.Rows[0].Experiment.Config.Evaluation.TaskMetrics = RLCartPoleSwingUpMetrics::GetMetricsName();
	Definition.Rows[0].Experiment.Config.Evaluation.CheckpointSteps = { 0 };

	FRLObjectEnvironmentProvider Provider;
	FRLCampaignEngine Engine(Provider);
	FString CampaignId;
	FString Error;
	TestTrue(FString::Printf(TEXT("The campaign starts (%s)"), *Error), Engine.Start(Definition, CampaignId, Error));
	Cleanup.CampaignIds.Add(CampaignId);
	TestTrue(TEXT("The identifier keeps the campaign name"), CampaignId.StartsWith(TEXT("automation_continuous_")));
	TestEqual(TEXT("Three runs are planned"), Engine.GetStatus().TotalRuns, 3);
	TestEqual(TEXT("The campaign is running"), Engine.GetStatus().State, ERLCampaignState::Running);
	// The snapshot and the journal exist before the first step.
	TestTrue(TEXT("The definition snapshot is written at start"), FileExists(SnapshotPath(CampaignId)));
	TestTrue(TEXT("The journal is created at start"), URLCampaignFunctionLibrary::HasCampaignInProgress(CampaignId));
	TestTrue(TEXT("A running campaign has no outcome file"), ReadOutcome(CampaignId).IsEmpty());
	FString Second;
	TestFalse(TEXT("A second campaign cannot start while one runs"), Engine.Start(Definition, Second, Error));
	TestEqual(TEXT("The running campaign is not disturbed"), Engine.GetStatus().CampaignId, CampaignId);

	TestTrue(TEXT("The campaign ends"), RunCampaignToEnd(Engine));
	const FRLCampaignStatus& Status = Engine.GetStatus();
	TestEqual(FString::Printf(TEXT("Every run completed (%s)"), *Status.LastError), Status.State, ERLCampaignState::Completed);
	TestEqual(TEXT("Exit code 0"), FRLCampaignEngine::GetExitCode(Status.State), 0);
	TestEqual(TEXT("Three runs finished"), Status.FinishedRuns, 3);
	TestEqual(TEXT("None failed"), Status.FailedRuns, 0);
	const FString Outcome = ReadOutcome(CampaignId);
	TestTrue(FString::Printf(TEXT("The outcome file records a completed campaign and exit code 0: %s"), *Outcome),
		Outcome.Contains(TEXT("\"state\": \"Completed\"")) && Outcome.Contains(TEXT("\"exitCode\": 0")) && Outcome.Contains(TEXT("\"finishedRuns\": 3")));

	// Journal: renamed to .done.csv, one line per run, in plan order, with the derived seeds.
	TestFalse(TEXT("The journal in progress is gone"), URLCampaignFunctionLibrary::HasCampaignInProgress(CampaignId));
	const TArray<FString> Lines = JournalLines(URLCampaignFunctionLibrary::GetCampaignDonePath(CampaignId));
	TestEqual(TEXT("The finished journal holds three lines"), Lines.Num(), 3);
	if (Lines.Num() == 3)
	{
		TestTrue(TEXT("First line: row sac, repeat 0, seed 100"), Lines[0].StartsWith(TEXT("sac,0,100,")));
		TestTrue(TEXT("Second line: row sac, repeat 1, seed 110"), Lines[1].StartsWith(TEXT("sac,1,110,")));
		TestTrue(TEXT("Third line: row ppo, repeat 0, seed 7"), Lines[2].StartsWith(TEXT("ppo,0,7,")));
		TestTrue(TEXT("Lines carry the status and the stop reason"), Lines[0].Contains(TEXT(",Completed,")) && Lines[0].Contains(TEXT(",MaxTotalSteps,")));
		TestTrue(TEXT("Lines carry the step count"), Lines[2].Contains(TEXT(",150,")));
	}

	// Results: one file and one summary line per run, and the final policy of each.
	const TArray<FRLCampaignRunResult>& Results = Engine.GetSessionResults();
	TestEqual(TEXT("Three results"), Results.Num(), 3);
	TSet<FString> RunNames;
	for (const FRLCampaignRunResult& Result : Results)
	{
		RunNames.Add(Result.RunName);
		TestEqual(TEXT("Status"), Result.Status, FString(TEXT("Completed")));
		TestEqual(TEXT("Exact budget"), Result.Counters.TotalSteps, 150);
		TestEqual(TEXT("Continuous action kind"), Result.ActionKind, FString(TEXT("ContinuousBox")));
		TestEqual(TEXT("Observation size"), Result.ObservationSize, 5);
		TestTrue(TEXT("The stop is reproducible"), Result.bReproducibleStop);
		TestTrue(TEXT("The result file exists"), FileExists(SavedPath(RLCampaignResults::GetRunResultPath(CampaignId, Result.RunName))));
		TestEqual(TEXT("The model prefix is under the campaign"), Result.ModelPrefix, RLCampaignResults::GetModelPrefix(CampaignId, Result.RunName));
		TestTrue(TEXT("The policy description is saved"), FileExists(SavedPath(TEXT("Models/") + Result.ModelPrefix + URLExperimentRunner::GetPolicyInfoSuffix())));
		const FString ModelFolder = SavedPath(TEXT("Models/") + RLCampaignResults::GetCampaignFolder(CampaignId) + TEXT("/") + Result.RunName);
		TestTrue(TEXT("Model files are saved"), ListFolder(ModelFolder, false).Num() >= 2);
		TestFalse(TEXT("The isolation scratch folder is removed"), IFileManager::Get().DirectoryExists(*(ModelFolder / TEXT("_isolation"))));
		const FString ResultText = ReadText(SavedPath(RLCampaignResults::GetRunResultPath(CampaignId, Result.RunName)));
		TestTrue(TEXT("The result file names its run and its configuration"), ResultText.Contains(Result.RunName)
			&& ResultText.Contains(TEXT("\"evaluationBlocks\"")) && ResultText.Contains(TEXT("\"hiddenLayerSizes\"")));
	}
	TestEqual(TEXT("Run names are unique"), RunNames.Num(), 3);
	if (Results.Num() == 3)
	{
		TestEqual(TEXT("The SAC row ran its checkpoint and its final block"), Results[0].EvaluationBlocks.Num(), 2);
		if (Results[0].EvaluationBlocks.Num() == 2)
		{
			TestEqual(TEXT("The protocol's twelve starts were used"), Results[0].EvaluationBlocks[1].Episodes.Num(), 12);
			TestEqual(TEXT("Task metrics are in the result"), Results[0].EvaluationBlocks[1].TaskMetricCounts.FindRef(TEXT("final_success")), 12);
			TestTrue(TEXT("Blocks passed the isolation check"), Results[0].EvaluationBlocks[0].bIsolationVerified && Results[0].EvaluationBlocks[1].bIsolationVerified);
		}
		TestEqual(TEXT("SAC updates are budget - warmup + 1"), Results[0].Counters.Updates, 150 - 100 + 1);
		TestEqual(TEXT("PPO updates are floor(budget / rollout)"), Results[2].Counters.Updates, 150 / 64);
		TestNotEqual(TEXT("Two seeds of one row give different runs"), RunSummary(Results[1]).Replace(TEXT("r1 s110"), TEXT("r0 s100")), RunSummary(Results[0]));
	}
	TArray<FString> SummaryLines;
	FFileHelper::LoadFileToStringArray(SummaryLines, *SavedPath(RLCampaignResults::GetSummaryPath(CampaignId)));
	SummaryLines.RemoveAll([](const FString& Line) { return Line.IsEmpty(); });
	TestEqual(TEXT("The summary holds a header and three lines"), SummaryLines.Num(), 4);
	if (SummaryLines.Num() == 4)
	{
		TestTrue(TEXT("Summary header"), SummaryLines[0].StartsWith(TEXT("RowName,RepeatIndex,Seed,RunName,Status,")));
		TestTrue(TEXT("Summary line of the first run"), SummaryLines[1].StartsWith(TEXT("sac,0,100,")) && SummaryLines[1].Contains(TEXT("final_success=")));
	}

	// The same definition again gives the same runs (other names, same numbers).
	FRLCampaignEngine Repeat(Provider);
	FString RepeatId;
	TestTrue(TEXT("The same definition starts again"), Repeat.Start(Definition, RepeatId, Error));
	Cleanup.CampaignIds.Add(RepeatId);
	TestNotEqual(TEXT("Each start has its own identifier"), RepeatId, CampaignId);
	RunCampaignToEnd(Repeat);
	const TArray<FRLCampaignRunResult>& RepeatResults = Repeat.GetSessionResults();
	bool bSameRuns = RepeatResults.Num() == Results.Num();
	for (int32 Index = 0; Index < Results.Num() && bSameRuns; ++Index)
	{
		bSameRuns = RunSummary(RepeatResults[Index]) == RunSummary(Results[Index]) && RepeatResults[Index].RunName != Results[Index].RunName;
	}
	TestTrue(TEXT("Two campaigns of one definition produce identical runs under different names"), bSameRuns);
	return true;
}

IMPLEMENT_SIMPLE_AUTOMATION_TEST(FRLCampaignDiscreteTest,
	"DeepRL.NativeCampaign.TwoRowDiscreteCampaign",
	EAutomationTestFlags::EditorContext | EAutomationTestFlags::EngineFilter)
bool FRLCampaignDiscreteTest::RunTest(const FString& Parameters)
{
	using namespace RLCampaignEngineTestHelpers;
	FScopedCampaignCleanup Cleanup;
	FRLCampaignDefinition Definition;
	Definition.Name = TEXT("automation discrete");
	FRLExperimentConfig Plain = MakeRowConfig(ERLAlgorithm::DQN, 1500);
	Plain.Evaluation.MaxStepsPerEpisode = 0;
	for (const float Cell : { 0.0f, 3.0f })
	{
		Plain.Evaluation.StartStates.AddDefaulted_GetRef().State = { Cell };
	}
	FRLExperimentConfig Double = Plain;
	Double.Dqn.bUseDoubleDQN = true;
	Double.Dqn.Network.HiddenLayerSizes = { 24, 24 };
	Double.Environment.Parameters.Add(TEXT("Length"), 6.0f);
	Definition.Rows.Add(MakeRow(TEXT("dqn"), Plain, 1, 9001));
	Definition.Rows.Add(MakeRow(TEXT("double-dqn"), Double, 2, 9001, 1));

	FRLObjectEnvironmentProvider Provider;
	FRLCampaignEngine Engine(Provider);
	FString CampaignId;
	FString Error;
	TestTrue(FString::Printf(TEXT("The campaign starts (%s)"), *Error), Engine.Start(Definition, CampaignId, Error));
	Cleanup.CampaignIds.Add(CampaignId);
	TestTrue(TEXT("The campaign ends"), RunCampaignToEnd(Engine));
	TestEqual(FString::Printf(TEXT("Every run completed (%s)"), *Engine.GetStatus().LastError), Engine.GetStatus().State, ERLCampaignState::Completed);

	const TArray<FRLCampaignRunResult>& Results = Engine.GetSessionResults();
	TestEqual(TEXT("Three results"), Results.Num(), 3);
	for (const FRLCampaignRunResult& Result : Results)
	{
		TestEqual(TEXT("Discrete action kind"), Result.ActionKind, FString(TEXT("Discrete")));
		TestEqual(TEXT("Two actions"), Result.ActionSize, 2);
		TestEqual(TEXT("Exact budget"), Result.Counters.TotalSteps, 1500);
		TestEqual(TEXT("Updates are budget - minimum experience + 1"), Result.Counters.Updates, 1500 - 32 + 1);
		TestEqual(TEXT("One final block"), Result.EvaluationBlocks.Num(), 1);
		if (Result.EvaluationBlocks.Num() == 1)
		{
			TestEqual(TEXT("Both fixed starts reach the goal after training"), Result.EvaluationBlocks[0].TerminatedCount, 2);
		}
		TestTrue(TEXT("The model is saved"), FileExists(SavedPath(TEXT("Models/") + Result.ModelPrefix + URLExperimentRunner::GetPolicyInfoSuffix())));
	}
	if (Results.Num() == 3)
	{
		TestEqual(TEXT("The first row sees the eight-cell corridor"), Results[0].ObservationSize, 8);
		TestEqual(TEXT("The second row's parameter shortened it"), Results[1].ObservationSize, 6);
		TestEqual(TEXT("Seeds of the second row"), Results[2].Seed, 9002);
	}
	TestEqual(TEXT("The finished journal holds three lines"), JournalLines(URLCampaignFunctionLibrary::GetCampaignDonePath(CampaignId)).Num(), 3);
	return true;
}

IMPLEMENT_SIMPLE_AUTOMATION_TEST(FRLCampaignRejectedTest,
	"DeepRL.NativeCampaign.RejectedDefinitionWritesNothing",
	EAutomationTestFlags::EditorContext | EAutomationTestFlags::EngineFilter)
bool FRLCampaignRejectedTest::RunTest(const FString& Parameters)
{
	using namespace RLCampaignEngineTestHelpers;
	const TArray<FString> Before = ListCampaignFolder();
	const TArray<FString> ResumableBefore = FRLCampaignEngine::ListResumableCampaigns();
	FRLObjectEnvironmentProvider Provider;
	FString CampaignId;
	FString Error;

	struct FCase
	{
		const TCHAR* What;
		const TCHAR* ExpectedText;
		TFunction<void(FRLCampaignDefinition&)> Break;
	};
	const TArray<FCase> Cases = {
		{ TEXT("an invalid configuration"), TEXT("Sac.Tau"), [](FRLCampaignDefinition& D) { D.Rows[0].Experiment.Config.Sac.Tau = 9.0f; } },
		{ TEXT("no enabled row"), TEXT("no enabled row"), [](FRLCampaignDefinition& D) { D.Rows[0].bEnabled = false; D.Rows[1].bEnabled = false; } },
		{ TEXT("an environment class that does not exist"), TEXT("was not found"), [](FRLCampaignDefinition& D)
			{ D.Rows[1].Experiment.Config.Environment.ClassPath = TEXT("/Script/NativeDeepRL.NoSuchEnvironment"); } },
		{ TEXT("a class that is not an environment"), TEXT("does not implement"), [](FRLCampaignDefinition& D)
			{ D.Rows[1].Experiment.Config.Environment.ClassPath = TEXT("/Script/NativeDeepRL.RLExperimentRunner"); } },
		{ TEXT("an actor class without a world"), TEXT("does not implement"), [](FRLCampaignDefinition& D)
			{ D.Rows[1].Experiment.Config.Environment.ClassPath = TEXT("/Script/Engine.Actor"); } },
	};
	for (const FCase& Case : Cases)
	{
		FRLCampaignDefinition Definition = MakeContinuousDefinition();
		Case.Break(Definition);
		FRLCampaignEngine Engine(Provider);
		Error.Reset();
		TestFalse(FString::Printf(TEXT("A definition with %s is refused"), Case.What), Engine.Start(Definition, CampaignId, Error));
		TestTrue(FString::Printf(TEXT("The message explains: %s"), *Error), Error.Contains(Case.ExpectedText));
		TestEqual(TEXT("The state is Rejected"), Engine.GetStatus().State, ERLCampaignState::Rejected);
		TestEqual(TEXT("Exit code 2"), FRLCampaignEngine::GetExitCode(Engine.GetStatus().State), 2);
		TestTrue(TEXT("No identifier is given"), CampaignId.IsEmpty());
		TestEqual(TEXT("The status keeps the reason"), Engine.GetStatus().LastError, Error);
		Engine.Advance(0.01);
		TestEqual(TEXT("Advancing a rejected campaign does nothing"), Engine.GetStatus().State, ERLCampaignState::Rejected);
	}
	// A disabled row with an unknown class does not block the campaign: its class is never created.
	TestEqual(TEXT("Refusals wrote nothing under Saved/Campaigns"), ListCampaignFolder(), Before);
	TestEqual(TEXT("No refused campaign became resumable"), FRLCampaignEngine::ListResumableCampaigns(), ResumableBefore);
	return true;
}

IMPLEMENT_SIMPLE_AUTOMATION_TEST(FRLCampaignResumeTest,
	"DeepRL.NativeCampaign.ResumeAfterInterruptedJournal",
	EAutomationTestFlags::EditorContext | EAutomationTestFlags::EngineFilter)
bool FRLCampaignResumeTest::RunTest(const FString& Parameters)
{
	using namespace RLCampaignEngineTestHelpers;
	FScopedCampaignCleanup Cleanup;
	const FRLCampaignDefinition Definition = MakeContinuousDefinition();
	FRLObjectEnvironmentProvider Provider;
	FString Error;

	// The reference: the same definition run without interruption.
	FRLCampaignEngine Reference(Provider);
	FString ReferenceId;
	TestTrue(TEXT("The reference campaign starts"), Reference.Start(Definition, ReferenceId, Error));
	Cleanup.CampaignIds.Add(ReferenceId);
	RunCampaignToEnd(Reference);
	const TArray<FRLCampaignRunResult> ReferenceResults = Reference.GetSessionResults();
	TestEqual(TEXT("The reference ran three runs"), ReferenceResults.Num(), 3);

	// Interrupted after one journaled run, in the middle of the second.
	TArray<FRLCampaignRunResult> FirstSession;
	const FString CampaignId = StartAndInterrupt(Definition, 1, FirstSession);
	Cleanup.CampaignIds.Add(CampaignId);
	TestFalse(TEXT("The interrupted campaign has an identifier"), CampaignId.IsEmpty());
	TestEqual(TEXT("One run finished before the interruption"), FirstSession.Num(), 1);
	TestTrue(TEXT("Its journal is still in progress"), URLCampaignFunctionLibrary::HasCampaignInProgress(CampaignId));
	TestEqual(TEXT("The journal holds the finished run only"), JournalLines(URLCampaignFunctionLibrary::GetCampaignProgressPath(CampaignId)).Num(), 1);
	TestTrue(TEXT("The campaign is listed as resumable"), FRLCampaignEngine::ListResumableCampaigns().Contains(CampaignId));

	// A torn last line, as a crash during an append leaves it, is tolerated.
	FFileHelper::SaveStringToFile(TEXT("sac,1,110,torn"), *URLCampaignFunctionLibrary::GetCampaignProgressPath(CampaignId),
		FFileHelper::EEncodingOptions::ForceUTF8WithoutBOM, &IFileManager::Get(), FILEWRITE_Append);
	// The torn text has no line end: terminate it so that later appends start on their own line.
	FFileHelper::SaveStringToFile(TEXT("\n"), *URLCampaignFunctionLibrary::GetCampaignProgressPath(CampaignId),
		FFileHelper::EEncodingOptions::ForceUTF8WithoutBOM, &IFileManager::Get(), FILEWRITE_Append);

	FRLCampaignEngine Resumed(Provider);
	TestTrue(FString::Printf(TEXT("The campaign resumes (%s)"), *Error), Resumed.Resume(CampaignId, Error));
	TestEqual(TEXT("The resumed campaign keeps its identifier"), Resumed.GetStatus().CampaignId, CampaignId);
	TestEqual(TEXT("Three runs in total"), Resumed.GetStatus().TotalRuns, 3);
	TestEqual(TEXT("One already journaled"), Resumed.GetStatus().FinishedRuns, 1);
	TestEqual(TEXT("It continues with the second repeat of the first row"), Resumed.GetStatus().CurrentRepeat, 1);
	TestEqual(TEXT("With its seed"), Resumed.GetStatus().CurrentSeed, 110);
	TestTrue(TEXT("The resumed campaign ends"), RunCampaignToEnd(Resumed));
	TestEqual(FString::Printf(TEXT("It completes (%s)"), *Resumed.GetStatus().LastError), Resumed.GetStatus().State, ERLCampaignState::Completed);
	TestEqual(TEXT("All three runs are journaled"), Resumed.GetStatus().FinishedRuns, 3);

	const TArray<FRLCampaignRunResult>& SecondSession = Resumed.GetSessionResults();
	TestEqual(TEXT("The resume ran the two missing runs only"), SecondSession.Num(), 2);
	if (FirstSession.Num() == 1 && SecondSession.Num() == 2 && ReferenceResults.Num() == 3)
	{
		// The interrupted run restarted from its beginning: with the completed run kept, the campaign
		// produced exactly what the uninterrupted one produced.
		TestEqual(TEXT("The run finished before the interruption equals the reference"), RunSummary(FirstSession[0]), RunSummary(ReferenceResults[0]));
		TestEqual(TEXT("The replayed run equals the reference"), RunSummary(SecondSession[0]), RunSummary(ReferenceResults[1]));
		TestEqual(TEXT("The last run equals the reference"), RunSummary(SecondSession[1]), RunSummary(ReferenceResults[2]));
	}
	const TArray<FString> DoneLines = JournalLines(URLCampaignFunctionLibrary::GetCampaignDonePath(CampaignId));
	int32 CompleteLines = 0;
	for (const FString& Line : DoneLines)
	{
		CompleteLines += Line.Contains(TEXT(",Completed,")) ? 1 : 0;
	}
	TestEqual(TEXT("The finished journal holds the three runs"), CompleteLines, 3);
	if (FirstSession.Num() == 1 && DoneLines.Num() > 0)
	{
		TestTrue(TEXT("The first run was not replayed: its line is the one written before the interruption"), DoneLines[0].Contains(FirstSession[0].RunName));
	}
	TestFalse(TEXT("A finished campaign is no longer resumable"), FRLCampaignEngine::ListResumableCampaigns().Contains(CampaignId));
	FRLCampaignEngine Late(Provider);
	TestFalse(TEXT("Resuming a finished campaign is refused"), Late.Resume(CampaignId, Error));
	TestTrue(TEXT("The message says it is finished"), Error.Contains(TEXT("already finished")));
	TestFalse(TEXT("Resuming an unknown campaign is refused"), Late.Resume(TEXT("automation_no_such_campaign_0000"), Error));
	TestTrue(TEXT("The message says there is no journal"), Error.Contains(TEXT("no journal")));

	// Journals that do not match their definition are refused and left as they are.
	struct FDamage
	{
		const TCHAR* What;
		const TCHAR* ExpectedText;
		TFunction<void(const FString&)> Apply;
	};
	const auto AppendLine = [](const FString& Id, const TCHAR* Line)
	{
		FFileHelper::SaveStringToFile(FString(Line) + TEXT("\n"), *URLCampaignFunctionLibrary::GetCampaignProgressPath(Id),
			FFileHelper::EEncodingOptions::ForceUTF8WithoutBOM, &IFileManager::Get(), FILEWRITE_Append);
	};
	const TArray<FDamage> Damages = {
		{ TEXT("two unreadable lines"), TEXT("unreadable lines"), [&AppendLine](const FString& Id) { AppendLine(Id, TEXT("torn,1")); AppendLine(Id, TEXT("torn,2")); } },
		{ TEXT("a line with another seed"), TEXT("does not match"), [&AppendLine](const FString& Id)
			{ AppendLine(Id, TEXT("sac,1,999,name,Completed,1,150,0,0,MaxTotalSteps,2026-01-01T00:00:00Z,2026-01-01T00:00:01Z")); } },
		{ TEXT("a line of an unknown row"), TEXT("does not match"), [&AppendLine](const FString& Id)
			{ AppendLine(Id, TEXT("td3,0,100,name,Completed,1,150,0,0,MaxTotalSteps,2026-01-01T00:00:00Z,2026-01-01T00:00:01Z")); } },
		{ TEXT("a repeat beyond the row's count"), TEXT("does not match"), [&AppendLine](const FString& Id)
			{ AppendLine(Id, TEXT("ppo,1,17,name,Completed,1,150,0,0,MaxTotalSteps,2026-01-01T00:00:00Z,2026-01-01T00:00:01Z")); } },
		{ TEXT("the same run twice"), TEXT("does not match"), [&AppendLine](const FString& Id)
			{ AppendLine(Id, TEXT("sac,0,100,name,Completed,1,150,0,0,MaxTotalSteps,2026-01-01T00:00:00Z,2026-01-01T00:00:01Z")); } },
		{ TEXT("a changed snapshot"), TEXT("differs from the one the journal was started with"), [](const FString& Id)
			{ FFileHelper::SaveStringToFile(ReadText(SnapshotPath(Id)) + TEXT(" "), *SnapshotPath(Id), FFileHelper::EEncodingOptions::ForceUTF8WithoutBOM); } },
		{ TEXT("a missing snapshot"), TEXT("snapshot of the campaign is missing"), [](const FString& Id)
			{ IFileManager::Get().Delete(*SnapshotPath(Id), false, true, true); } },
	};
	for (const FDamage& Damage : Damages)
	{
		TArray<FRLCampaignRunResult> Ignored;
		const FString DamagedId = StartAndInterrupt(Definition, 1, Ignored);
		Cleanup.CampaignIds.Add(DamagedId);
		Damage.Apply(DamagedId);
		const FString JournalBefore = ReadText(URLCampaignFunctionLibrary::GetCampaignProgressPath(DamagedId));
		FRLCampaignEngine Engine(Provider);
		Error.Reset();
		TestFalse(FString::Printf(TEXT("A journal with %s is refused"), Damage.What), Engine.Resume(DamagedId, Error));
		TestTrue(FString::Printf(TEXT("The message explains: %s"), *Error), Error.Contains(Damage.ExpectedText));
		TestEqual(TEXT("The state is Rejected"), Engine.GetStatus().State, ERLCampaignState::Rejected);
		TestEqual(TEXT("A refused resume leaves the journal as it was"), ReadText(URLCampaignFunctionLibrary::GetCampaignProgressPath(DamagedId)), JournalBefore);
	}
	return true;
}

IMPLEMENT_SIMPLE_AUTOMATION_TEST(FRLCampaignFailedRunTest,
	"DeepRL.NativeCampaign.FailedRunIsJournaledAndCampaignContinues",
	EAutomationTestFlags::EditorContext | EAutomationTestFlags::EngineFilter)
bool FRLCampaignFailedRunTest::RunTest(const FString& Parameters)
{
	using namespace RLCampaignEngineTestHelpers;
	FScopedCampaignCleanup Cleanup;
	FRLCampaignDefinition Definition;
	Definition.Name = TEXT("automation failures");
	// A run that breaks on its sixth step, a run that cannot even start, then a healthy run.
	Definition.Rows.Add(MakeRow(TEXT("breaks"), MakeScriptedRowConfig(ERLTestEnvironmentFault::NaNReward, 5)));
	FRLExperimentConfig WrongMetrics = MakeRowConfig(ERLAlgorithm::DQN, 50);
	WrongMetrics.Evaluation.TaskMetrics = RLCartPoleSwingUpMetrics::GetMetricsName();
	Definition.Rows.Add(MakeRow(TEXT("cannot-start"), WrongMetrics));
	Definition.Rows.Add(MakeRow(TEXT("healthy"), MakeScriptedRowConfig(ERLTestEnvironmentFault::None, 0), 2));

	FRLObjectEnvironmentProvider Provider;
	FRLCampaignEngine Engine(Provider);
	FString CampaignId;
	FString Error;
	TestTrue(FString::Printf(TEXT("The campaign starts (%s)"), *Error), Engine.Start(Definition, CampaignId, Error));
	Cleanup.CampaignIds.Add(CampaignId);
	TestTrue(TEXT("The campaign ends"), RunCampaignToEnd(Engine));

	const FRLCampaignStatus& Status = Engine.GetStatus();
	TestEqual(TEXT("The campaign finished with failures"), Status.State, ERLCampaignState::CompletedWithFailures);
	TestEqual(TEXT("Exit code 3"), FRLCampaignEngine::GetExitCode(Status.State), 3);
	TestEqual(TEXT("Four runs were executed"), Status.FinishedRuns, 4);
	TestEqual(TEXT("Two failed"), Status.FailedRuns, 2);
	TestTrue(TEXT("The status names the last failure"), Status.LastError.Contains(TEXT("cannot-start")));
	TestTrue(TEXT("The outcome file records the failures and exit code 3"), ReadOutcome(CampaignId).Contains(TEXT("\"state\": \"CompletedWithFailures\""))
		&& ReadOutcome(CampaignId).Contains(TEXT("\"exitCode\": 3")) && ReadOutcome(CampaignId).Contains(TEXT("\"failedRuns\": 2")));

	const TArray<FRLCampaignRunResult>& Results = Engine.GetSessionResults();
	TestEqual(TEXT("Four results"), Results.Num(), 4);
	if (Results.Num() == 4)
	{
		TestEqual(TEXT("The broken run is Failed"), Results[0].Status, FString(TEXT("Failed")));
		TestTrue(FString::Printf(TEXT("Its reason is kept: %s"), *Results[0].Error), Results[0].Error.Contains(TEXT("reward is not finite")) && Results[0].Error.Contains(TEXT("step 5")));
		TestEqual(TEXT("It counts the steps before the fault"), Results[0].Counters.TotalSteps, 5);
		TestTrue(TEXT("No model is saved for a failed run"), Results[0].ModelPrefix.IsEmpty());
		TestFalse(TEXT("No model file exists for it"), FileExists(SavedPath(TEXT("Models/") + RLCampaignResults::GetModelPrefix(CampaignId, Results[0].RunName)
			+ URLExperimentRunner::GetPolicyInfoSuffix())));
		TestEqual(TEXT("The run that could not start is Failed"), Results[1].Status, FString(TEXT("Failed")));
		TestTrue(TEXT("Its reason is kept"), Results[1].Error.Contains(TEXT("do not fit the environment")));
		TestEqual(TEXT("It ran no step"), Results[1].Counters.TotalSteps, 0);
		TestEqual(TEXT("The healthy runs completed"), Results[2].Status + Results[3].Status, FString(TEXT("CompletedCompleted")));
		for (const FRLCampaignRunResult& Result : Results)
		{
			TestTrue(TEXT("Every run has a result file, failed or not"), FileExists(SavedPath(RLCampaignResults::GetRunResultPath(CampaignId, Result.RunName))));
		}
	}
	const TArray<FString> Lines = JournalLines(URLCampaignFunctionLibrary::GetCampaignDonePath(CampaignId));
	TestEqual(TEXT("The journal holds the four runs"), Lines.Num(), 4);
	if (Lines.Num() == 4)
	{
		TestTrue(TEXT("The failed run is journaled as Failed with its reason"), Lines[0].StartsWith(TEXT("breaks,0,100,")) && Lines[0].Contains(TEXT(",Failed,"))
			&& Lines[0].Contains(TEXT("Failed: step 5")));
		TestTrue(TEXT("So is the run that could not start"), Lines[1].StartsWith(TEXT("cannot-start,0,100,")) && Lines[1].Contains(TEXT(",Failed,")));
		TestTrue(TEXT("The healthy runs are journaled as Completed"), Lines[2].Contains(TEXT(",Completed,")) && Lines[3].Contains(TEXT(",Completed,")));
	}
	// The journal stays readable by the existing reader, with every reason in one cell.
	TArray<FString> SummaryLines;
	FFileHelper::LoadFileToStringArray(SummaryLines, *SavedPath(RLCampaignResults::GetSummaryPath(CampaignId)));
	SummaryLines.RemoveAll([](const FString& Line) { return Line.IsEmpty(); });
	TestEqual(TEXT("The summary holds a header and four lines"), SummaryLines.Num(), 5);
	return true;
}

IMPLEMENT_SIMPLE_AUTOMATION_TEST(FRLCampaignStopOnFailureTest,
	"DeepRL.NativeCampaign.StopOnFailurePolicy",
	EAutomationTestFlags::EditorContext | EAutomationTestFlags::EngineFilter)
bool FRLCampaignStopOnFailureTest::RunTest(const FString& Parameters)
{
	using namespace RLCampaignEngineTestHelpers;
	FScopedCampaignCleanup Cleanup;
	FRLCampaignDefinition Definition;
	Definition.Name = TEXT("automation stop");
	Definition.OnRunFailure = ERLCampaignFailurePolicy::Stop;
	Definition.Rows.Add(MakeRow(TEXT("first"), MakeScriptedRowConfig(ERLTestEnvironmentFault::None, 0)));
	Definition.Rows.Add(MakeRow(TEXT("breaks"), MakeScriptedRowConfig(ERLTestEnvironmentFault::RefuseStep, 3)));
	Definition.Rows.Add(MakeRow(TEXT("after"), MakeScriptedRowConfig(ERLTestEnvironmentFault::None, 0)));

	FRLObjectEnvironmentProvider Provider;
	FRLCampaignEngine Engine(Provider);
	FString CampaignId;
	FString Error;
	TestTrue(FString::Printf(TEXT("The campaign starts (%s)"), *Error), Engine.Start(Definition, CampaignId, Error));
	Cleanup.CampaignIds.Add(CampaignId);
	TestTrue(TEXT("The campaign ends"), RunCampaignToEnd(Engine));
	TestEqual(TEXT("The campaign stopped on the failure"), Engine.GetStatus().State, ERLCampaignState::StoppedOnFailure);
	TestEqual(TEXT("Exit code 4"), FRLCampaignEngine::GetExitCode(Engine.GetStatus().State), 4);
	TestEqual(TEXT("Two runs were executed"), Engine.GetStatus().FinishedRuns, 2);
	TestEqual(TEXT("One failed"), Engine.GetStatus().FailedRuns, 1);
	TestEqual(TEXT("The row after the failure did not run"), Engine.GetSessionResults().Num(), 2);
	TestTrue(TEXT("The outcome file records the stop and exit code 4"), ReadOutcome(CampaignId).Contains(TEXT("\"state\": \"StoppedOnFailure\""))
		&& ReadOutcome(CampaignId).Contains(TEXT("\"exitCode\": 4")));
	TestTrue(TEXT("The journal stays in progress"), URLCampaignFunctionLibrary::HasCampaignInProgress(CampaignId));
	TestFalse(TEXT("It is not renamed as finished"), FileExists(URLCampaignFunctionLibrary::GetCampaignDonePath(CampaignId)));
	const TArray<FString> Lines = JournalLines(URLCampaignFunctionLibrary::GetCampaignProgressPath(CampaignId));
	TestEqual(TEXT("Two journal lines"), Lines.Num(), 2);
	Engine.Advance(0.01);
	TestEqual(TEXT("A stopped campaign does not advance"), Engine.GetSessionResults().Num(), 2);

	// A resume does not replay the failed run: it goes on with the rows after it.
	FRLCampaignEngine Resumed(Provider);
	TestTrue(FString::Printf(TEXT("The stopped campaign resumes (%s)"), *Error), Resumed.Resume(CampaignId, Error));
	TestEqual(TEXT("The failed run counts as done"), Resumed.GetStatus().FinishedRuns, 2);
	TestEqual(TEXT("The failure is remembered"), Resumed.GetStatus().FailedRuns, 1);
	TestEqual(TEXT("The next run is the row after the failure"), Resumed.GetStatus().CurrentRow, FName(TEXT("after")));
	TestTrue(TEXT("A resumed campaign drops the outcome of its earlier session"), ReadOutcome(CampaignId).IsEmpty());
	RunCampaignToEnd(Resumed);
	TestEqual(TEXT("The resumed campaign finishes with its earlier failure"), Resumed.GetStatus().State, ERLCampaignState::CompletedWithFailures);
	TestEqual(TEXT("Only the remaining run was executed"), Resumed.GetSessionResults().Num(), 1);
	TestEqual(TEXT("The finished journal holds three lines"), JournalLines(URLCampaignFunctionLibrary::GetCampaignDonePath(CampaignId)).Num(), 3);
	return true;
}

IMPLEMENT_SIMPLE_AUTOMATION_TEST(FRLCampaignCancellationTest,
	"DeepRL.NativeCampaign.Cancellation",
	EAutomationTestFlags::EditorContext | EAutomationTestFlags::EngineFilter)
bool FRLCampaignCancellationTest::RunTest(const FString& Parameters)
{
	using namespace RLCampaignEngineTestHelpers;
	FScopedCampaignCleanup Cleanup;
	const FRLCampaignDefinition Definition = MakeContinuousDefinition();
	FRLObjectEnvironmentProvider Provider;
	FRLCampaignEngine Engine(Provider);
	FString CampaignId;
	FString Error;
	TestTrue(TEXT("The campaign starts"), Engine.Start(Definition, CampaignId, Error));
	Cleanup.CampaignIds.Add(CampaignId);
	for (int32 Guard = 0; Guard < 200000 && Engine.IsRunning() && Engine.GetStatus().FinishedRuns < 1; ++Guard)
	{
		Engine.Advance(0.0);
	}
	Engine.Advance(0.0);
	TestEqual(TEXT("One run is journaled and the next is under way"), Engine.GetStatus().FinishedRuns, 1);

	Engine.Cancel();
	TestEqual(TEXT("The campaign is cancelled"), Engine.GetStatus().State, ERLCampaignState::Cancelled);
	TestEqual(TEXT("Exit code 5"), FRLCampaignEngine::GetExitCode(Engine.GetStatus().State), 5);
	TestFalse(TEXT("It no longer runs"), Engine.IsRunning());
	TestTrue(TEXT("The outcome file records the cancellation and exit code 5"), ReadOutcome(CampaignId).Contains(TEXT("\"state\": \"Cancelled\""))
		&& ReadOutcome(CampaignId).Contains(TEXT("\"exitCode\": 5")));
	TestEqual(TEXT("The interrupted run is not journaled"), JournalLines(URLCampaignFunctionLibrary::GetCampaignProgressPath(CampaignId)).Num(), 1);
	TestEqual(TEXT("Nor reported as a result"), Engine.GetSessionResults().Num(), 1);
	TestTrue(TEXT("The journal stays in progress"), URLCampaignFunctionLibrary::HasCampaignInProgress(CampaignId));
	Engine.Advance(0.05);
	Engine.Cancel();
	TestEqual(TEXT("A cancelled campaign stays cancelled"), Engine.GetStatus().State, ERLCampaignState::Cancelled);
	TestEqual(TEXT("And writes nothing more"), JournalLines(URLCampaignFunctionLibrary::GetCampaignProgressPath(CampaignId)).Num(), 1);

	// The same engine can resume what it cancelled.
	TestTrue(FString::Printf(TEXT("The cancelled campaign resumes (%s)"), *Error), Engine.Resume(CampaignId, Error));
	TestTrue(TEXT("It ends"), RunCampaignToEnd(Engine));
	TestEqual(TEXT("It completes"), Engine.GetStatus().State, ERLCampaignState::Completed);
	TestEqual(TEXT("All three runs are journaled"), JournalLines(URLCampaignFunctionLibrary::GetCampaignDonePath(CampaignId)).Num(), 3);
	TestTrue(TEXT("The outcome file now records the completion"), ReadOutcome(CampaignId).Contains(TEXT("\"state\": \"Completed\"")));
	return true;
}

IMPLEMENT_SIMPLE_AUTOMATION_TEST(FRLCampaignOutputLocationTest,
	"DeepRL.NativeCampaign.NoOutputOutsideSaved",
	EAutomationTestFlags::EditorContext | EAutomationTestFlags::EngineFilter)
bool FRLCampaignOutputLocationTest::RunTest(const FString& Parameters)
{
	using namespace RLCampaignEngineTestHelpers;
	FScopedCampaignCleanup Cleanup;
	const FString ProjectDir = FPaths::ConvertRelativePathToFull(FPaths::ProjectDir());
	const FString SavedDir = FPaths::ConvertRelativePathToFull(FPaths::ProjectSavedDir());
	// The project root (without descending), and the tracked folders a campaign could be tempted to
	// write to, must look the same before and after.
	const TArray<FString> RootBefore = ListFolder(ProjectDir, false);
	const TArray<FString> PresetsBefore = ListFolder(ProjectDir / TEXT("CampaignPresets"), true);
	const TArray<FString> ConfigBefore = ListFolder(ProjectDir / TEXT("Config"), true);
	const TArray<FString> DocsBefore = ListFolder(ProjectDir / TEXT("Docs"), true);

	FRLCampaignDefinition Definition = MakeContinuousDefinition();
	Definition.Rows[0].Experiment.Config.Evaluation.bSaveTraces = true;
	FRLObjectEnvironmentProvider Provider;
	FRLCampaignEngine Engine(Provider);
	FString CampaignId;
	FString Error;
	TestTrue(TEXT("The campaign starts"), Engine.Start(Definition, CampaignId, Error));
	Cleanup.CampaignIds.Add(CampaignId);
	RunCampaignToEnd(Engine);
	TestEqual(TEXT("The campaign completes"), Engine.GetStatus().State, ERLCampaignState::Completed);

	TestEqual(TEXT("Nothing appeared in the project root"), ListFolder(ProjectDir, false), RootBefore);
	TestEqual(TEXT("Nothing appeared in CampaignPresets"), ListFolder(ProjectDir / TEXT("CampaignPresets"), true), PresetsBefore);
	TestEqual(TEXT("Nothing appeared in Config"), ListFolder(ProjectDir / TEXT("Config"), true), ConfigBefore);
	TestEqual(TEXT("Nothing appeared in Docs"), ListFolder(ProjectDir / TEXT("Docs"), true), DocsBefore);

	// Every file of the campaign is under Saved, in the three documented places.
	const TArray<FString> Places = {
		URLCampaignFunctionLibrary::GetCampaignDonePath(CampaignId),
		SnapshotPath(CampaignId),
		SavedPath(RLCampaignResults::GetSummaryPath(CampaignId)),
		SavedPath(RLCampaignResults::GetCampaignFolder(CampaignId) + TEXT("/runs")),
		SavedPath(TEXT("Models/") + RLCampaignResults::GetCampaignFolder(CampaignId)),
	};
	for (const FString& Place : Places)
	{
		const FString Full = FPaths::ConvertRelativePathToFull(Place);
		TestTrue(FString::Printf(TEXT("%s is under Saved"), *Place), Full.StartsWith(SavedDir));
		TestTrue(FString::Printf(TEXT("%s exists"), *Place), FileExists(Full) || IFileManager::Get().DirectoryExists(*Full));
	}
	TestEqual(TEXT("One result file per run"), ListFolder(SavedPath(RLCampaignResults::GetCampaignFolder(CampaignId) + TEXT("/runs")), false).Num(), 3);
	TArray<FString> Temporary;
	IFileManager::Get().FindFilesRecursive(Temporary, *SavedPath(RLCampaignResults::GetCampaignFolder(CampaignId)), TEXT("*.tmp"), true, false);
	TestEqual(TEXT("No temporary file remains"), Temporary.Num(), 0);
	return true;
}

IMPLEMENT_SIMPLE_AUTOMATION_TEST(FRLCampaignLegacyCoexistenceTest,
	"DeepRL.NativeCampaign.LegacyResumeRejectsNativeCampaign",
	EAutomationTestFlags::EditorContext | EAutomationTestFlags::EngineFilter)
bool FRLCampaignLegacyCoexistenceTest::RunTest(const FString& Parameters)
{
	using namespace RLCampaignEngineTestHelpers;
	FScopedCampaignCleanup Cleanup;
	FRLObjectEnvironmentProvider Provider;
	FString Error;

	// An interrupted native campaign appears in the Grid World menu's list of journals in progress.
	TArray<FRLCampaignRunResult> Ignored;
	const FString NativeId = StartAndInterrupt(MakeContinuousDefinition(), 1, Ignored);
	Cleanup.CampaignIds.Add(NativeId);
	TestTrue(TEXT("The native journal is visible to the existing listing"), URLCampaignFunctionLibrary::ListCampaignsInProgress().Contains(NativeId));

	// Choosing it there calls the Grid World resume, which must refuse it and touch nothing.
	const FString JournalBefore = ReadText(URLCampaignFunctionLibrary::GetCampaignProgressPath(NativeId));
	const FString SnapshotBefore = ReadText(SnapshotPath(NativeId));
	UDataTable* Table = nullptr;
	TArray<FName> RowNames;
	TArray<int32> RepeatCounts;
	TArray<FRLCampaignProgressEntry> Progress;
	int32 Remaining = 0;
	TestFalse(TEXT("The Grid World resume refuses a native campaign"), URLCampaignDefinitionFunctionLibrary::ResumeCampaignSession(
		NativeId, TEXT(""), nullptr, Table, RowNames, RepeatCounts, Progress, Remaining, Error));
	TestTrue(FString::Printf(TEXT("It says the version is not its own: %s"), *Error), Error.Contains(TEXT("Unsupported campaign definition version")));
	TestTrue(TEXT("It returns no table"), Table == nullptr);
	TestEqual(TEXT("The native journal is unchanged"), ReadText(URLCampaignFunctionLibrary::GetCampaignProgressPath(NativeId)), JournalBefore);
	TestEqual(TEXT("The native snapshot is unchanged"), ReadText(SnapshotPath(NativeId)), SnapshotBefore);
	FRLCampaignEngine Engine(Provider);
	TestTrue(FString::Printf(TEXT("The native engine still resumes it (%s)"), *Error), Engine.Resume(NativeId, Error));
	Engine.Cancel();

	// The reverse: a Grid World journal is not resumable by the native engine and is left alone.
	const FString LegacyId = TEXT("automation_legacy_") + FGuid::NewGuid().ToString(EGuidFormats::Digits);
	Cleanup.CampaignIds.Add(LegacyId);
	TestTrue(TEXT("A Grid World journal is created"), URLCampaignFunctionLibrary::BeginCampaignProgress(LegacyId, TEXT("CSV/DT_RLCampaign_DQL_preflight_v2.csv")));
	FRLCampaignProgressEntry Entry;
	Entry.RowName = TEXT("Baseline");
	Entry.Seed = 1111;
	Entry.RunName = TEXT("Baseline_seed1111");
	Entry.Status = TEXT("Completed");
	Entry.Wins = 3;
	Entry.Losses = 1;
	URLCampaignFunctionLibrary::AppendCampaignProgress(LegacyId, Entry);
	const FString LegacyBefore = ReadText(URLCampaignFunctionLibrary::GetCampaignProgressPath(LegacyId));
	TestFalse(TEXT("A Grid World journal is not listed as a native campaign"), FRLCampaignEngine::ListResumableCampaigns().Contains(LegacyId));
	FRLCampaignEngine Other(Provider);
	TestFalse(TEXT("The native engine refuses a Grid World journal"), Other.Resume(LegacyId, Error));
	TestTrue(TEXT("It says the snapshot is missing"), Error.Contains(TEXT("snapshot")));
	TestEqual(TEXT("The Grid World journal is unchanged"), ReadText(URLCampaignFunctionLibrary::GetCampaignProgressPath(LegacyId)), LegacyBefore);

	// The native journal uses the existing format: the existing reader reads its lines.
	TArray<FRLCampaignProgressEntry> NativeEntries;
	FString Header;
	int32 Discarded = 0;
	TestTrue(TEXT("The existing reader reads a native journal"), URLCampaignFunctionLibrary::ReadCampaignProgress(NativeId, NativeEntries, Header, Discarded));
	TestEqual(TEXT("No line is discarded"), Discarded, 0);
	TestTrue(TEXT("The header carries the snapshot fingerprint"), Header.StartsWith(TEXT("snapshot:")));
	TestEqual(TEXT("One entry"), NativeEntries.Num(), 1);
	if (NativeEntries.Num() == 1)
	{
		TestEqual(TEXT("Row"), NativeEntries[0].RowName, FName(TEXT("sac")));
		TestEqual(TEXT("Seed"), NativeEntries[0].Seed, 100);
		TestEqual(TEXT("Status"), NativeEntries[0].Status, FString(TEXT("Completed")));
		TestEqual(TEXT("Steps"), NativeEntries[0].TotalSteps, 150);
		TestEqual(TEXT("Wins and losses are zero for a native run"), NativeEntries[0].Wins + NativeEntries[0].Losses, 0);
	}
	return true;
}

IMPLEMENT_SIMPLE_AUTOMATION_TEST(FRLCampaignCustomExecutorTest,
	"DeepRL.NativeCampaign.CustomExecutor",
	EAutomationTestFlags::EditorContext | EAutomationTestFlags::EngineFilter)
bool FRLCampaignCustomExecutorTest::RunTest(const FString& Parameters)
{
	using namespace RLCampaignEngineTestHelpers;
	FScopedCampaignCleanup Cleanup;
	// The engine only knows the executor interface: a run may need several calls, or refuse to start.
	FRLCampaignDefinition Definition = MakeContinuousDefinition();
	FRLObjectEnvironmentProvider Provider;
	FRLCampaignEngine Engine(Provider);
	int32 Created = 0;
	int32 AdvanceCalls = 0;
	Engine.SetExecutorFactory([&Created, &AdvanceCalls]() -> TUniquePtr<IRLCampaignRunExecutor>
	{
		++Created;
		// The second run refuses to start; the others need three calls each.
		return MakeUnique<FScriptedExecutor>(3, Created == 2, AdvanceCalls);
	});
	FString CampaignId;
	FString Error;
	TestTrue(TEXT("The campaign starts"), Engine.Start(Definition, CampaignId, Error));
	Cleanup.CampaignIds.Add(CampaignId);
	TestEqual(TEXT("One executor is created at start"), Created, 1);
	Engine.Advance(0.0);
	TestEqual(TEXT("A zero time budget still advances once"), AdvanceCalls, 1);
	TestEqual(TEXT("The run is not finished after one call"), Engine.GetStatus().FinishedRuns, 0);
	TestTrue(TEXT("The campaign ends"), RunCampaignToEnd(Engine));
	TestEqual(TEXT("One executor per run"), Created, 3);
	TestEqual(TEXT("Two runs of three calls"), AdvanceCalls, 6);
	TestEqual(TEXT("The refused start is a failed run"), Engine.GetStatus().State, ERLCampaignState::CompletedWithFailures);
	const TArray<FRLCampaignRunResult>& Results = Engine.GetSessionResults();
	TestEqual(TEXT("Three results"), Results.Num(), 3);
	if (Results.Num() == 3)
	{
		TestEqual(TEXT("Statuses"), Results[0].Status + TEXT(" ") + Results[1].Status + TEXT(" ") + Results[2].Status, FString(TEXT("Completed Failed Completed")));
		TestEqual(TEXT("The refusal's reason is the run's error"), Results[1].Error, FString(TEXT("scripted refusal")));
		TestEqual(TEXT("The failed run keeps its identity"), Results[1].RowName + FString::FromInt(Results[1].Seed), FString(TEXT("sac110")));
		TestEqual(TEXT("The executor's own stop reason is journaled"), Results[0].StopReason, FString(TEXT("Scripted")));
	}
	const TArray<FString> Lines = JournalLines(URLCampaignFunctionLibrary::GetCampaignDonePath(CampaignId));
	TestEqual(TEXT("Three journal lines"), Lines.Num(), 3);
	if (Lines.Num() == 3)
	{
		TestTrue(TEXT("The refused start is journaled with its reason"), Lines[1].Contains(TEXT(",Failed,")) && Lines[1].Contains(TEXT("Failed: scripted refusal")));
	}
	return true;
}

#endif // WITH_DEV_AUTOMATION_TESTS
