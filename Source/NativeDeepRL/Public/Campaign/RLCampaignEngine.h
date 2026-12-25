// Copyright (c) 2026 Génialmanos. See LICENSE.txt.

#pragma once

#include "CoreMinimal.h"
#include "Campaign/RLCampaignDefinitionV2.h"
#include "Campaign/RLCampaignRunExecutor.h"
#include "RLCampaignFunctionLibrary.h"
#include "RLCampaignEngine.generated.h"

UENUM(BlueprintType)
enum class ERLCampaignState : uint8
{
	/** No campaign was started. */
	Idle UMETA(DisplayName = "Idle"),
	Running UMETA(DisplayName = "Running"),
	/** Every run completed. */
	Completed UMETA(DisplayName = "Completed"),
	/** Every run was executed and at least one failed. */
	CompletedWithFailures UMETA(DisplayName = "Completed With Failures"),
	/** A run failed and the definition asks to stop on failure. The journal stays resumable. */
	StoppedOnFailure UMETA(DisplayName = "Stopped On Failure"),
	/** Cancelled; the interrupted run was not journaled and will be replayed by a resume. */
	Cancelled UMETA(DisplayName = "Cancelled"),
	/** The definition or the resume was refused; nothing was started or written. */
	Rejected UMETA(DisplayName = "Rejected"),
	/** A result or journal file could not be written; the campaign stopped. */
	Aborted UMETA(DisplayName = "Aborted"),
};

USTRUCT(BlueprintType)
struct NATIVEDEEPRL_API FRLCampaignStatus
{
	GENERATED_BODY()

	UPROPERTY(BlueprintReadOnly, Category = "Experimental|RL|Campaign")
	ERLCampaignState State = ERLCampaignState::Idle;

	UPROPERTY(BlueprintReadOnly, Category = "Experimental|RL|Campaign")
	FString CampaignId;

	/** Runs of the whole campaign, earlier sessions included. */
	UPROPERTY(BlueprintReadOnly, Category = "Experimental|RL|Campaign")
	int32 TotalRuns = 0;

	/** Runs present in the journal, whatever their status. */
	UPROPERTY(BlueprintReadOnly, Category = "Experimental|RL|Campaign")
	int32 FinishedRuns = 0;

	UPROPERTY(BlueprintReadOnly, Category = "Experimental|RL|Campaign")
	int32 FailedRuns = 0;

	/** The run in progress, when State is Running. */
	UPROPERTY(BlueprintReadOnly, Category = "Experimental|RL|Campaign")
	FName CurrentRow;

	UPROPERTY(BlueprintReadOnly, Category = "Experimental|RL|Campaign")
	int32 CurrentRepeat = 0;

	UPROPERTY(BlueprintReadOnly, Category = "Experimental|RL|Campaign")
	int32 CurrentSeed = 0;

	/** Reason of a rejection, of an abort, or of the last failed run. */
	UPROPERTY(BlueprintReadOnly, Category = "Experimental|RL|Campaign")
	FString LastError;
};

/**
 * How a campaign ended; written as Campaigns/<id>/outcome.json when the campaign leaves the
 * Running state. The process exit code of a headless launch is not honored by every platform, so
 * this file is the reliable record of the outcome. It is absent while the campaign runs and after
 * a killed process.
 */
USTRUCT()
struct NATIVEDEEPRL_API FRLCampaignOutcome
{
	GENERATED_BODY()

	UPROPERTY()
	int32 SchemaVersion = 1;

	/** The exit code this outcome maps to (0 only when every run completed). */
	UPROPERTY()
	int32 ExitCode = 0;

	/** UTC, ISO 8601. */
	UPROPERTY()
	FString EndedAt;

	UPROPERTY()
	FRLCampaignStatus Status;
};

/**
 * Native campaign engine (Experimental tier): runs the rows of a definition one run at a time,
 * journals each finished run, writes its results and can resume after an interruption.
 *
 * The engine is plain C++ and knows no world: environments come from the provider, runs from an
 * executor. It is driven from the game thread by Advance, in bounded slices.
 *
 * Files, all under <Project>/Saved:
 *   Campaigns/<id>.definition.json   immutable snapshot of the definition, written first
 *   Campaigns/<id>.progress.csv      journal, one line per finished run; <id>.done.csv at the end
 *   Campaigns/<id>/...               results (see RLCampaignResults) and outcome.json at the end
 *   Models/Campaigns/<id>/<RunName>/ final policy of each completed run
 * The journal uses the existing helpers and format of URLCampaignFunctionLibrary unchanged; Wins
 * and Losses are written as 0.
 *
 * Rules, shared with the Grid World campaigns: a run present in the journal is done whatever its
 * status (a failed run is not replayed); an interrupted run restarts from its beginning; the seeds
 * in the journal must be those of the definition.
 */
class NATIVEDEEPRL_API FRLCampaignEngine
{
public:
	using FExecutorFactory = TFunction<TUniquePtr<IRLCampaignRunExecutor>()>;

	/** The provider must outlive the engine. */
	explicit FRLCampaignEngine(IRLEnvironmentProvider& InProvider);
	~FRLCampaignEngine();

	/**
	 * Validates the definition and every enabled row's environment class, then writes the snapshot
	 * and the journal. A refusal writes nothing and leaves the state Rejected.
	 */
	bool Start(const FRLCampaignDefinition& Definition, FString& OutCampaignId, FString& OutError);

	/** Loads a definition source (see RLCampaignDefinitionV2::ResolveSource) and starts it. */
	bool StartFromSource(const FString& Source, FString& OutCampaignId, FString& OutError);

	/** Continues an interrupted campaign from its snapshot and journal. */
	bool Resume(const FString& CampaignId, FString& OutError);

	/** Works on the current run for about TimeBudgetSeconds; moves to the next run when one ends. */
	void Advance(double TimeBudgetSeconds);

	/** Stops now. The run in progress is dropped without a journal line. */
	void Cancel();

	bool IsRunning() const { return Status.State == ERLCampaignState::Running; }
	const FRLCampaignStatus& GetStatus() const { return Status; }
	const FRLCampaignDefinition& GetDefinition() const { return Definition; }

	/** Results of the runs finished by this engine instance, in order. */
	const TArray<FRLCampaignRunResult>& GetSessionResults() const { return SessionResults; }

	/** Replaces the executor used for each run; the default is the native executor. For tests and future executors. */
	void SetExecutorFactory(FExecutorFactory InFactory) { ExecutorFactory = MoveTemp(InFactory); }

	/** Process exit code of a headless campaign that ended in State. */
	static int32 GetExitCode(ERLCampaignState State);

	/** Identifiers of the native campaigns that can be resumed (a journal in progress with a version 2 snapshot). */
	static TArray<FString> ListResumableCampaigns();

private:
	bool Reject(const FString& Error, FString& OutError);
	bool BeginRuns(FString& OutError);
	bool StartNextRun();
	void FinishCurrentRun();
	void Abort(const FString& Error);
	/** Records the final state of the campaign; a failure to write it is only logged. */
	void WriteOutcome() const;

	IRLEnvironmentProvider& Provider;
	FExecutorFactory ExecutorFactory;
	TUniquePtr<IRLCampaignRunExecutor> Executor;
	/** Result of a run whose start was refused, waiting to be journaled by the next Advance. */
	TUniquePtr<FRLCampaignRunResult> PendingFailedStart;
	FRLCampaignDefinition Definition;
	FRLCampaignStatus Status;
	TArray<FName> RowNames;
	TArray<int32> RepeatCounts;
	TArray<FRLCampaignProgressEntry> Journal;
	TArray<FRLCampaignRunResult> SessionResults;
};
