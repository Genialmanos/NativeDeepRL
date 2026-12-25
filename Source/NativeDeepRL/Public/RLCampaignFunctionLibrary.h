// Copyright (c) 2026 Génialmanos. See LICENSE.txt.

#pragma once

#include "CoreMinimal.h"
#include "Kismet/BlueprintFunctionLibrary.h"
#include "RLCampaignFunctionLibrary.generated.h"

/**
 * One line of a campaign's progress journal: one finished run, successful or not.
 *
 * The fields are scalars on purpose. The queue is held by the GameInstance and works with
 * ST_RLPreset and ST_RLExperimentConfig, which are UserDefinedStructs in Content/: C++ cannot use
 * their types. Only the information a resume needs crosses the boundary, plus enough to link a
 * RunName to its table row.
 */
USTRUCT(BlueprintType)
struct FRLCampaignProgressEntry
{
	GENERATED_BODY()

	/** Row name in the campaign DataTable (DT_RLCampaign). */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "RL Campaign")
	FName RowName;

	/** Repeat index within this row, from 0 to Repeat_count - 1. */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "RL Campaign")
	int32 RepeatIndex = 0;

	/** Seed actually used, as returned by DeriveCampaignSeed. */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "RL Campaign")
	int32 Seed = 0;

	/** Run identifier: the name of the CSV, .bin and .replay files it produced. */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "RL Campaign")
	FString RunName;

	/**
	 * "Completed", "Failed" or "Skipped". A string on purpose, not E_RLCampaignRowStatus: that enum
	 * is a UserDefinedEnum in Content/, which C++ cannot reach. The Blueprint maps one to the other;
	 * the enum order (Pending, Running, Completed, Failed, Skipped) is fixed so that this mapping
	 * stays stable.
	 */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "RL Campaign")
	FString Status;

	/** Number of episodes finished during the run. */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "RL Campaign")
	int32 Episodes = 0;

	/** Environment steps accumulated over the run (Nb_frames in the runner). */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "RL Campaign")
	int32 TotalSteps = 0;

	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "RL Campaign")
	int32 Wins = 0;

	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "RL Campaign")
	int32 Losses = 0;

	/** Stop condition that ended the run, as returned by EvaluateStopConditions. */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "RL Campaign")
	FString StopReason;

	/** ISO-8601 timestamps. Strings, not FDateTime: an unreadable timestamp must not lose the line. */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "RL Campaign")
	FString StartedAt;

	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "RL Campaign")
	FString EndedAt;
};

/**
 * Scheduling of an experiment campaign: seed derivation, stop conditions and a progress journal
 * on disk.
 *
 * None of these functions knows the project's configuration structs. They only handle scalars,
 * which makes them testable outside the editor and reusable in another project.
 *
 * ## Why an append-only journal rather than a rewritten state file
 *
 * The current index is never stored: it is deduced from the runs already journaled
 * (ComputeCampaignResumePoint). The file is therefore never rewritten, only extended, and there is
 * no moment when it is truncated. A crash during a write can only damage the last line, which the
 * reader detects by its column count and ignores: that run is simply played again. A state
 * changed in place would not give this guarantee.
 */
UCLASS()
class NATIVEDEEPRL_API URLCampaignFunctionLibrary : public UBlueprintFunctionLibrary
{
	GENERATED_BODY()

public:
	// --- Seeds -----------------------------------------------------------------------------------

	/**
	 * Seed of the Nth repeat of a row: SeedStart + SeedStep * RepeatIndex.
	 *
	 * Single source of truth, called both by the runner and by the Python generator, so that two
	 * campaigns started from the same table produce exactly the same seeds.
	 * The value is computed in 64 bits and then clamped: otherwise an overflowing multiplication
	 * would return an arbitrary negative seed, and two different repeats could collide.
	 *
	 * @param SeedStep A step of 0 gives every repeat the same seed. This is allowed (useful to
	 *                 measure run-to-run variance at a constant seed) but it is almost never what
	 *                 you want: prefer 1.
	 */
	UFUNCTION(BlueprintPure, Category = "RL Campaign|Seeds")
	static int32 DeriveCampaignSeed(int32 SeedStart, int32 SeedStep, int32 RepeatIndex);

	// --- Stop conditions -------------------------------------------------------------------------

	/**
	 * Decides whether the current run must stop. Connect the last five pins to a
	 * Break ST_RLStopConditions.
	 *
	 * The same convention applies to all five criteria: a limit <= 0 disables the criterion. A
	 * configuration whose five limits are all <= 0 never stops. This is legal (a manual run, stopped
	 * by hand from the HUD) but must not be used in an unattended campaign.
	 *
	 * When several criteria are met at the same step, the returned reason follows a fixed order:
	 * Episodes, TotalSteps, Wins, Losses, WallClock. Without this order, the StopReason column of
	 * the journal would depend on the evaluation order, and two identical runs could be labelled
	 * differently.
	 *
	 * @param OutStopReason "MaxEpisodes", "MaxTotalSteps", "MaxWin", "MaxLose", "MaxWallClock", or
	 *                      empty if the run continues.
	 * @return true if the run must stop now.
	 */
	UFUNCTION(BlueprintPure, Category = "RL Campaign|Stop", meta = (DisplayName = "Evaluate Stop Conditions"))
	static bool EvaluateStopConditions(
		int32 Episodes,
		int32 TotalSteps,
		int32 Wins,
		int32 Losses,
		float ElapsedSeconds,
		int32 MaxEpisodes,
		int32 MaxTotalSteps,
		int32 MaxWin,
		int32 MaxLose,
		float MaxWallClockSeconds,
		FString& OutStopReason);

	/**
	 * True if at least one criterion is active. Call it when the form is validated and when a
	 * campaign starts: a row without any stop condition would block the queue forever on its first
	 * run.
	 */
	UFUNCTION(BlueprintPure, Category = "RL Campaign|Stop")
	static bool HasAnyStopCondition(int32 MaxEpisodes, int32 MaxTotalSteps, int32 MaxWin, int32 MaxLose, float MaxWallClockSeconds);

	// --- Progress journal ------------------------------------------------------------------------

	/** Folder of the campaign journals: <Project>/Saved/Campaigns/. */
	UFUNCTION(BlueprintPure, Category = "RL Campaign|Progress")
	static FString GetCampaignDirectory();

	/** Absolute path of the journal of a campaign in progress: Saved/Campaigns/<CampaignId>.progress.csv */
	UFUNCTION(BlueprintPure, Category = "RL Campaign|Progress")
	static FString GetCampaignProgressPath(const FString& CampaignId);

	/** Absolute path of the journal of a finished campaign: Saved/Campaigns/<CampaignId>.done.csv */
	UFUNCTION(BlueprintPure, Category = "RL Campaign|Progress")
	static FString GetCampaignDonePath(const FString& CampaignId);

	/** True if a journal in progress exists for this identifier, meaning a campaign can be resumed. */
	UFUNCTION(BlueprintPure, Category = "RL Campaign|Progress")
	static bool HasCampaignInProgress(const FString& CampaignId);

	/** Identifiers of the interrupted campaigns, to fill a "Resume" list in the menu. */
	UFUNCTION(BlueprintCallable, Category = "RL Campaign|Progress")
	static TArray<FString> ListCampaignsInProgress();

	/**
	 * Creates the journal if it does not exist, with its commented header line and its column line.
	 *
	 * DOES NOTHING if the file already exists, and this is intended: it is what makes Start and
	 * Resume identical for the caller. Overwriting here would destroy the very progress the caller
	 * is trying to recover.
	 *
	 * @param TablePath Path of the campaign DataTable, written in the header so that a resume can
	 *                  check that it resumes the same table.
	 * @return false if the folder or the file could not be created.
	 */
	UFUNCTION(BlueprintCallable, Category = "RL Campaign|Progress")
	static bool BeginCampaignProgress(const FString& CampaignId, const FString& TablePath);

	/**
	 * Adds one line to the journal. A single append, without reading or rewriting the file.
	 * Call it once per finished run, right after the model is saved.
	 */
	UFUNCTION(BlueprintCallable, Category = "RL Campaign|Progress")
	static bool AppendCampaignProgress(const FString& CampaignId, const FRLCampaignProgressEntry& Entry);

	/**
	 * Reads the journal back.
	 *
	 * @param OutTablePath Table path read from the header, empty if missing.
	 * @param OutDiscardedLines Number of lines rejected because they do not have the right number of
	 *                          columns. A value of 1 on the last line is normal after a crash. A
	 *                          higher value means a file edited by hand or corrupted: show it, do
	 *                          not ignore it.
	 * @return false if the file does not exist or could not be read.
	 */
	UFUNCTION(BlueprintCallable, Category = "RL Campaign|Progress")
	static bool ReadCampaignProgress(const FString& CampaignId, TArray<FRLCampaignProgressEntry>& OutEntries, FString& OutTablePath, int32& OutDiscardedLines);

	/**
	 * Renames <CampaignId>.progress.csv to <CampaignId>.done.csv.
	 *
	 * The journal is never deleted: it is the only place that links each RunName to its
	 * configuration row and its seed. Without it, 320 result CSV files cannot be told apart.
	 */
	UFUNCTION(BlueprintCallable, Category = "RL Campaign|Progress")
	static bool FinalizeCampaignProgress(const FString& CampaignId);

	// --- Resume ----------------------------------------------------------------------------------

	/**
	 * Finds the next run to execute from what is already journaled.
	 *
	 * The campaign is seen as a flat sequence of (row, repeat) pairs, visited in row order. A pair
	 * present in Entries counts as done, WHATEVER its status: a "Failed" run must not be played
	 * again automatically, otherwise a row with an invalid configuration locks the campaign in an
	 * endless loop. A missing pair must be executed, which naturally plays again the run whose
	 * journal line was lost in a crash.
	 *
	 * @param RowNames Selected rows, IN EXECUTION ORDER, with disabled rows already removed.
	 *                 Passing disabled rows here would shift the resume point.
	 * @param RepeatCounts Repeat_count of each row, same length as RowNames. A value <= 1 counts as
	 *                     a single run.
	 * @param OutRemaining Number of runs left, including the returned one. Used for progress.
	 * @return false if everything is done, or if the inputs are inconsistent; the indices are then -1.
	 */
	UFUNCTION(BlueprintCallable, Category = "RL Campaign|Progress")
	static bool ComputeCampaignResumePoint(
		const TArray<FName>& RowNames,
		const TArray<int32>& RepeatCounts,
		const TArray<FRLCampaignProgressEntry>& Entries,
		int32& OutRowIndex,
		int32& OutRepeatIndex,
		int32& OutRemaining);

	/**
	 * Total number of runs in a campaign: the sum of the Repeat_count values. Used to show
	 * "n / total" without repeating the rule "Repeat_count <= 1 counts as 1" in the Blueprint.
	 */
	UFUNCTION(BlueprintPure, Category = "RL Campaign|Progress")
	static int32 CountCampaignRuns(const TArray<int32>& RepeatCounts);

	/**
	 * Campaign identifier that can be used as a file name, derived from a free label and a
	 * timestamp. Same normalization as MakeSafeRunName, so that both families of files stay
	 * consistent.
	 */
	UFUNCTION(BlueprintPure, Category = "RL Campaign|Progress")
	static FString MakeCampaignId(const FString& Label, bool bAppendTimestamp = true);

	/**
	 * UTC timestamp in ISO-8601 format, for the StartedAt and EndedAt columns of the journal.
	 *
	 * Blueprint cannot produce ISO-8601: `Now` followed by `To String` gives a localized format
	 * that does not sort and is ambiguous across machines. Going through this function guarantees
	 * that the 320 lines of a campaign can be compared with each other and analysed directly in
	 * Python.
	 */
	UFUNCTION(BlueprintPure, Category = "RL Campaign|Progress")
	static FString NowTimestamp();
};
