// Copyright (c) 2026 Génialmanos. See LICENSE.txt.

#include "Misc/AutomationTest.h"

#if WITH_DEV_AUTOMATION_TESTS

#include "RLCampaignFunctionLibrary.h"
#include "HAL/FileManager.h"
#include "HAL/PlatformFileManager.h"
#include "Misc/FileHelper.h"

namespace
{
	/** Identifier reserved for tests, cleaned before and after each case so that Saved/Campaigns/ stays clean. */
	FString MakeTestCampaignId(const FString& Suffix)
	{
		return TEXT("automation_test_") + Suffix;
	}

	void RemoveCampaignFiles(const FString& CampaignId)
	{
		IPlatformFile& PlatformFile = FPlatformFileManager::Get().GetPlatformFile();
		PlatformFile.DeleteFile(*URLCampaignFunctionLibrary::GetCampaignProgressPath(CampaignId));
		PlatformFile.DeleteFile(*URLCampaignFunctionLibrary::GetCampaignDonePath(CampaignId));
	}

	FRLCampaignProgressEntry MakeEntry(const FString& RowName, int32 RepeatIndex, int32 Seed)
	{
		FRLCampaignProgressEntry Entry;
		Entry.RowName = FName(*RowName);
		Entry.RepeatIndex = RepeatIndex;
		Entry.Seed = Seed;
		Entry.RunName = FString::Printf(TEXT("%s_seed%d"), *RowName, Seed);
		Entry.Status = TEXT("Completed");
		Entry.Episodes = 200;
		Entry.TotalSteps = 20000;
		Entry.Wins = 180;
		Entry.Losses = 20;
		Entry.StopReason = TEXT("MaxEpisodes");
		Entry.StartedAt = TEXT("2026-07-30T10:00:00Z");
		Entry.EndedAt = TEXT("2026-07-30T10:12:00Z");
		return Entry;
	}
}

// --- Seeds ---------------------------------------------------------------------------------------

IMPLEMENT_SIMPLE_AUTOMATION_TEST(
	FDeepRLCampaignSeedTest,
	"DeepRL.Campaign.SeedDerivation",
	EAutomationTestFlags::EditorContext | EAutomationTestFlags::EngineFilter)

bool FDeepRLCampaignSeedTest::RunTest(const FString& Parameters)
{
	TestEqual(TEXT("The first repetition uses SeedStart unchanged"), URLCampaignFunctionLibrary::DeriveCampaignSeed(12345, 1, 0), 12345);
	TestEqual(TEXT("The step applies per repetition"), URLCampaignFunctionLibrary::DeriveCampaignSeed(12345, 1, 9), 12354);
	TestEqual(TEXT("A different step spaces the seeds"), URLCampaignFunctionLibrary::DeriveCampaignSeed(1000, 100, 3), 1300);
	TestEqual(TEXT("A zero step gives the same seed everywhere"), URLCampaignFunctionLibrary::DeriveCampaignSeed(7, 0, 5), 7);

	// A negative index must not move the seed below SeedStart: otherwise two distinct rows could
	// land on the same value.
	TestEqual(TEXT("A negative index is treated as zero"), URLCampaignFunctionLibrary::DeriveCampaignSeed(500, 10, -3), 500);

	// The internal arithmetic is 64-bit: the result is clamped, never wrapped to a negative value.
	TestEqual(TEXT("An overflow is clamped, not wrapped"), URLCampaignFunctionLibrary::DeriveCampaignSeed(MAX_int32 - 5, 1000, 10), MAX_int32);

	return true;
}

// --- Stop conditions -----------------------------------------------------------------------------

IMPLEMENT_SIMPLE_AUTOMATION_TEST(
	FDeepRLCampaignStopConditionsTest,
	"DeepRL.Campaign.StopConditions",
	EAutomationTestFlags::EditorContext | EAutomationTestFlags::EngineFilter)

bool FDeepRLCampaignStopConditionsTest::RunTest(const FString& Parameters)
{
	FString Reason;

	// All limits at zero: no stop. This is the behaviour of a manual run.
	TestFalse(TEXT("No active limit triggers no stop"),
		URLCampaignFunctionLibrary::EvaluateStopConditions(999999, 999999, 999999, 999999, 99999.0f, 0, 0, 0, 0, 0.0f, Reason));
	TestTrue(TEXT("The reason is empty while the run continues"), Reason.IsEmpty());

	TestFalse(TEXT("A negative limit is inactive"),
		URLCampaignFunctionLibrary::EvaluateStopConditions(100, 0, 0, 0, 0.0f, -1, 0, 0, 0, 0.0f, Reason));

	// Each criterion on its own.
	TestTrue(TEXT("Stops on the episode count"),
		URLCampaignFunctionLibrary::EvaluateStopConditions(200, 0, 0, 0, 0.0f, 200, 0, 0, 0, 0.0f, Reason));
	TestEqual(TEXT("Reason MaxEpisodes"), Reason, TEXT("MaxEpisodes"));

	TestTrue(TEXT("Stops on the cumulated steps"),
		URLCampaignFunctionLibrary::EvaluateStopConditions(0, 20000, 0, 0, 0.0f, 0, 20000, 0, 0, 0.0f, Reason));
	TestEqual(TEXT("Reason MaxTotalSteps"), Reason, TEXT("MaxTotalSteps"));

	TestTrue(TEXT("Stops on wins"),
		URLCampaignFunctionLibrary::EvaluateStopConditions(0, 0, 50, 0, 0.0f, 0, 0, 50, 0, 0.0f, Reason));
	TestEqual(TEXT("Reason MaxWin"), Reason, TEXT("MaxWin"));

	TestTrue(TEXT("Stops on losses"),
		URLCampaignFunctionLibrary::EvaluateStopConditions(0, 0, 0, 50, 0.0f, 0, 0, 0, 50, 0.0f, Reason));
	TestEqual(TEXT("Reason MaxLose"), Reason, TEXT("MaxLose"));

	TestTrue(TEXT("Stops on elapsed time"),
		URLCampaignFunctionLibrary::EvaluateStopConditions(0, 0, 0, 0, 600.0f, 0, 0, 0, 0, 600.0f, Reason));
	TestEqual(TEXT("Reason MaxWallClock"), Reason, TEXT("MaxWallClock"));

	// The threshold is reached on equality: a budget of 20k steps must stop AT 20k, not at 20001.
	TestFalse(TEXT("One step before the threshold, the run continues"),
		URLCampaignFunctionLibrary::EvaluateStopConditions(0, 19999, 0, 0, 0.0f, 0, 20000, 0, 0, 0.0f, Reason));

	// Fixed priority order when several criteria trigger together.
	TestTrue(TEXT("Several reached criteria trigger the stop"),
		URLCampaignFunctionLibrary::EvaluateStopConditions(200, 20000, 50, 50, 600.0f, 200, 20000, 50, 50, 600.0f, Reason));
	TestEqual(TEXT("Episodes takes priority over the other reasons"), Reason, TEXT("MaxEpisodes"));

	TestTrue(TEXT("Steps takes priority over wins"),
		URLCampaignFunctionLibrary::EvaluateStopConditions(0, 20000, 50, 0, 0.0f, 0, 20000, 50, 0, 0.0f, Reason));
	TestEqual(TEXT("Reason MaxTotalSteps when Episodes is inactive"), Reason, TEXT("MaxTotalSteps"));

	// Form guard.
	TestFalse(TEXT("No active condition is detected"), URLCampaignFunctionLibrary::HasAnyStopCondition(0, 0, 0, 0, 0.0f));
	TestTrue(TEXT("A single condition is enough"), URLCampaignFunctionLibrary::HasAnyStopCondition(0, 0, 0, 0, 1.5f));

	return true;
}

// --- Progress log --------------------------------------------------------------------------------

IMPLEMENT_SIMPLE_AUTOMATION_TEST(
	FDeepRLCampaignProgressRoundTripTest,
	"DeepRL.Campaign.ProgressRoundTrip",
	EAutomationTestFlags::EditorContext | EAutomationTestFlags::EngineFilter)

bool FDeepRLCampaignProgressRoundTripTest::RunTest(const FString& Parameters)
{
	const FString CampaignId = MakeTestCampaignId(TEXT("roundtrip"));
	RemoveCampaignFiles(CampaignId);

	const FString TablePath = TEXT("/Deep_Learning_and_Reinforcement_Learning/Demo_Plugin/Table/DT_RLCampaign.DT_RLCampaign");

	TestTrue(TEXT("The log is created"), URLCampaignFunctionLibrary::BeginCampaignProgress(CampaignId, TablePath));
	TestTrue(TEXT("The log is detected as in progress"), URLCampaignFunctionLibrary::HasCampaignInProgress(CampaignId));

	// Second call: this is the Resume path, it must not overwrite anything.
	FRLCampaignProgressEntry First = MakeEntry(TEXT("baseline"), 0, 12345);
	TestTrue(TEXT("First line appended"), URLCampaignFunctionLibrary::AppendCampaignProgress(CampaignId, First));
	TestTrue(TEXT("Begin on an existing log does nothing"), URLCampaignFunctionLibrary::BeginCampaignProgress(CampaignId, TablePath));

	// Fields containing the three characters that break a naive CSV.
	FRLCampaignProgressEntry Nasty = MakeEntry(TEXT("plus_double"), 1, 12346);
	Nasty.StopReason = TEXT("MaxEpisodes, after resume");
	Nasty.RunName = TEXT("run \"quotes\" and,comma");
	Nasty.Status = TEXT("Failed");
	TestTrue(TEXT("Line with commas and quotes appended"), URLCampaignFunctionLibrary::AppendCampaignProgress(CampaignId, Nasty));

	TArray<FRLCampaignProgressEntry> Entries;
	FString ReadTablePath;
	int32 Discarded = -1;
	TestTrue(TEXT("The log is read back"), URLCampaignFunctionLibrary::ReadCampaignProgress(CampaignId, Entries, ReadTablePath, Discarded));

	TestEqual(TEXT("Two entries read back, header and column line excluded"), Entries.Num(), 2);
	TestEqual(TEXT("No line rejected"), Discarded, 0);
	TestEqual(TEXT("The table path is found in the header"), ReadTablePath, TablePath);

	if (Entries.Num() == 2)
	{
		TestEqual(TEXT("Row name preserved"), Entries[0].RowName, First.RowName);
		TestEqual(TEXT("Seed preserved"), Entries[0].Seed, First.Seed);
		TestEqual(TEXT("Steps preserved"), Entries[0].TotalSteps, First.TotalSteps);

		// The heart of the test: RFC 4180 escaping is reversible.
		TestEqual(TEXT("A reason containing a comma survives the round trip"), Entries[1].StopReason, Nasty.StopReason);
		TestEqual(TEXT("A name containing quotes and a comma survives the round trip"), Entries[1].RunName, Nasty.RunName);
		TestEqual(TEXT("The Failed status is preserved"), Entries[1].Status, TEXT("Failed"));
		TestEqual(TEXT("The repetition index is preserved"), Entries[1].RepeatIndex, 1);
	}

	// Finalization: rename, and the log must no longer show as in progress.
	TestTrue(TEXT("The log is finalized"), URLCampaignFunctionLibrary::FinalizeCampaignProgress(CampaignId));
	TestFalse(TEXT("No campaign in progress after finalization"), URLCampaignFunctionLibrary::HasCampaignInProgress(CampaignId));
	TestTrue(TEXT("The done file exists"),
		FPlatformFileManager::Get().GetPlatformFile().FileExists(*URLCampaignFunctionLibrary::GetCampaignDonePath(CampaignId)));

	// The log is never deleted: finalizing again without progress must fail, not erase the done file.
	TestFalse(TEXT("Finalizing without a log in progress fails"), URLCampaignFunctionLibrary::FinalizeCampaignProgress(CampaignId));

	RemoveCampaignFiles(CampaignId);
	return true;
}

IMPLEMENT_SIMPLE_AUTOMATION_TEST(
	FDeepRLCampaignTornLineTest,
	"DeepRL.Campaign.TornLineIsReplayed",
	EAutomationTestFlags::EditorContext | EAutomationTestFlags::EngineFilter)

bool FDeepRLCampaignTornLineTest::RunTest(const FString& Parameters)
{
	const FString CampaignId = MakeTestCampaignId(TEXT("tornline"));
	RemoveCampaignFiles(CampaignId);

	TestTrue(TEXT("The log is created"), URLCampaignFunctionLibrary::BeginCampaignProgress(CampaignId, TEXT("/Game/Table/DT_RLCampaign")));
	URLCampaignFunctionLibrary::AppendCampaignProgress(CampaignId, MakeEntry(TEXT("baseline"), 0, 12345));

	// Simulates a crash during the append: incomplete last line, without a final line break.
	FFileHelper::SaveStringToFile(
		TEXT("baseline,1,12346,baseline_seed12346,Compl"),
		*URLCampaignFunctionLibrary::GetCampaignProgressPath(CampaignId),
		FFileHelper::EEncodingOptions::ForceUTF8WithoutBOM,
		&IFileManager::Get(),
		FILEWRITE_Append);

	TArray<FRLCampaignProgressEntry> Entries;
	FString ReadTablePath;
	int32 Discarded = -1;
	TestTrue(TEXT("The log stays readable"), URLCampaignFunctionLibrary::ReadCampaignProgress(CampaignId, Entries, ReadTablePath, Discarded));

	TestEqual(TEXT("Only the complete line is kept"), Entries.Num(), 1);
	TestEqual(TEXT("The truncated line is counted as rejected"), Discarded, 1);

	// Expected consequence: the run whose line was lost must be executed again.
	const TArray<FName> RowNames = { FName(TEXT("baseline")) };
	const TArray<int32> RepeatCounts = { 2 };

	int32 RowIndex = -1;
	int32 RepeatIndex = -1;
	int32 Remaining = -1;
	TestTrue(TEXT("One run is left to execute"),
		URLCampaignFunctionLibrary::ComputeCampaignResumePoint(RowNames, RepeatCounts, Entries, RowIndex, RepeatIndex, Remaining));
	TestEqual(TEXT("Resume targets the lost repetition"), RepeatIndex, 1);
	TestEqual(TEXT("A single run left"), Remaining, 1);

	RemoveCampaignFiles(CampaignId);
	return true;
}

// --- Resume --------------------------------------------------------------------------------------

IMPLEMENT_SIMPLE_AUTOMATION_TEST(
	FDeepRLCampaignResumePointTest,
	"DeepRL.Campaign.ResumePoint",
	EAutomationTestFlags::EditorContext | EAutomationTestFlags::EngineFilter)

bool FDeepRLCampaignResumePointTest::RunTest(const FString& Parameters)
{
	const TArray<FName> RowNames = { FName(TEXT("baseline")), FName(TEXT("double")), FName(TEXT("rainbow")) };
	const TArray<int32> RepeatCounts = { 2, 1, 3 };

	TestEqual(TEXT("The run total sums the repetitions"), URLCampaignFunctionLibrary::CountCampaignRuns(RepeatCounts), 6);

	// Repeat_count <= 1 means one execution, including 0 and negative values.
	const TArray<int32> Degenerate = { 0, -5, 1 };
	TestEqual(TEXT("A zero or negative Repeat_count means one execution"), URLCampaignFunctionLibrary::CountCampaignRuns(Degenerate), 3);

	int32 RowIndex = -1;
	int32 RepeatIndex = -1;
	int32 Remaining = -1;

	// Empty log: start from the very first pair.
	TArray<FRLCampaignProgressEntry> Entries;
	TestTrue(TEXT("A new campaign starts at the first run"),
		URLCampaignFunctionLibrary::ComputeCampaignResumePoint(RowNames, RepeatCounts, Entries, RowIndex, RepeatIndex, Remaining));
	TestEqual(TEXT("First row"), RowIndex, 0);
	TestEqual(TEXT("First repetition"), RepeatIndex, 0);
	TestEqual(TEXT("Six runs left"), Remaining, 6);

	// Partial progress: resume skips what is done.
	Entries.Add(MakeEntry(TEXT("baseline"), 0, 12345));
	Entries.Add(MakeEntry(TEXT("baseline"), 1, 12346));
	TestTrue(TEXT("Resume moves to the next row"),
		URLCampaignFunctionLibrary::ComputeCampaignResumePoint(RowNames, RepeatCounts, Entries, RowIndex, RepeatIndex, Remaining));
	TestEqual(TEXT("Second row"), RowIndex, 1);
	TestEqual(TEXT("First repetition of the second row"), RepeatIndex, 0);
	TestEqual(TEXT("Four runs left"), Remaining, 4);

	// A failed run counts as done: replaying it loops forever if the configuration is invalid.
	FRLCampaignProgressEntry Failed = MakeEntry(TEXT("double"), 0, 999);
	Failed.Status = TEXT("Failed");
	Entries.Add(Failed);
	TestTrue(TEXT("A Failed run is not replayed"),
		URLCampaignFunctionLibrary::ComputeCampaignResumePoint(RowNames, RepeatCounts, Entries, RowIndex, RepeatIndex, Remaining));
	TestEqual(TEXT("Moves to the third row"), RowIndex, 2);
	TestEqual(TEXT("Three runs left"), Remaining, 3);

	// A hole in the middle is filled first, and Remaining counts every missing run.
	TArray<FRLCampaignProgressEntry> WithHole;
	WithHole.Add(MakeEntry(TEXT("baseline"), 1, 12346));
	TestTrue(TEXT("A hole is detected"),
		URLCampaignFunctionLibrary::ComputeCampaignResumePoint(RowNames, RepeatCounts, WithHole, RowIndex, RepeatIndex, Remaining));
	TestEqual(TEXT("Resume fills the hole first"), RowIndex, 0);
	TestEqual(TEXT("Missing repetition targeted"), RepeatIndex, 0);
	TestEqual(TEXT("Five runs left"), Remaining, 5);

	// Finished campaign.
	TArray<FRLCampaignProgressEntry> All;
	All.Add(MakeEntry(TEXT("baseline"), 0, 1));
	All.Add(MakeEntry(TEXT("baseline"), 1, 2));
	All.Add(MakeEntry(TEXT("double"), 0, 3));
	All.Add(MakeEntry(TEXT("rainbow"), 0, 4));
	All.Add(MakeEntry(TEXT("rainbow"), 1, 5));
	All.Add(MakeEntry(TEXT("rainbow"), 2, 6));
	TestFalse(TEXT("A complete campaign returns no more runs"),
		URLCampaignFunctionLibrary::ComputeCampaignResumePoint(RowNames, RepeatCounts, All, RowIndex, RepeatIndex, Remaining));
	TestEqual(TEXT("No run left"), Remaining, 0);
	TestEqual(TEXT("Invalid row index"), RowIndex, INDEX_NONE);

	// Misaligned arrays: explicit refusal rather than resuming on the wrong row.
	const TArray<int32> Mismatched = { 1, 2 };
	TestFalse(TEXT("Misaligned arrays are refused"),
		URLCampaignFunctionLibrary::ComputeCampaignResumePoint(RowNames, Mismatched, Entries, RowIndex, RepeatIndex, Remaining));

	return true;
}

// --- Identifiers ---------------------------------------------------------------------------------

IMPLEMENT_SIMPLE_AUTOMATION_TEST(
	FDeepRLCampaignIdTest,
	"DeepRL.Campaign.CampaignId",
	EAutomationTestFlags::EditorContext | EAutomationTestFlags::EngineFilter)

bool FDeepRLCampaignIdTest::RunTest(const FString& Parameters)
{
	TestEqual(TEXT("Spaces and forbidden characters are replaced"),
		URLCampaignFunctionLibrary::MakeCampaignId(TEXT("  Ablation Rainbow: 5x5  "), false), TEXT("Ablation_Rainbow__5x5"));

	TestEqual(TEXT("An empty label falls back to a default"),
		URLCampaignFunctionLibrary::MakeCampaignId(TEXT("   "), false), TEXT("campaign"));

	// The path must stay derivable from the identifier, otherwise Resume cannot find its log.
	const FString Id = URLCampaignFunctionLibrary::MakeCampaignId(TEXT("ablation"), false);
	TestTrue(TEXT("The progress path has the expected extension"),
		URLCampaignFunctionLibrary::GetCampaignProgressPath(Id).EndsWith(TEXT("ablation.progress.csv")));
	TestTrue(TEXT("The final path has the expected extension"),
		URLCampaignFunctionLibrary::GetCampaignDonePath(Id).EndsWith(TEXT("ablation.done.csv")));

	return true;
}

#endif
