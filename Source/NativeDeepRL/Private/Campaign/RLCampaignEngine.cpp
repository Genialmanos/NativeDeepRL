// Copyright (c) 2026 Génialmanos. See LICENSE.txt.

#include "Campaign/RLCampaignEngine.h"

#include "Campaign/RLNativeRunExecutor.h"
#include "Config/RLConfigValidation.h"
#include "NativeDeepRL.h"
#include "HAL/FileManager.h"
#include "HAL/PlatformTime.h"
#include "JsonObjectConverter.h"
#include "Misc/FileHelper.h"
#include "Misc/Guid.h"
#include "Misc/Paths.h"
#include "RLCampaignDefinitionFunctionLibrary.h"

namespace RLCampaignEnginePrivate
{
	const TCHAR* const RLEngineSnapshotPrefix = TEXT("snapshot:");

	FString RLEngineSnapshotRelativePath(const FString& CampaignId)
	{
		return TEXT("Campaigns/") + CampaignId + TEXT(".definition.json");
	}

	/** Campaign identifiers are file stems made by this engine: letters, digits, '_', '-' and '.'. */
	bool RLEngineIsSafeCampaignId(const FString& CampaignId)
	{
		if (CampaignId.IsEmpty() || CampaignId.Len() > 80 || CampaignId.Contains(TEXT("..")))
		{
			return false;
		}
		for (const TCHAR Character : CampaignId)
		{
			if (!FChar::IsAlnum(Character) && Character != TEXT('_') && Character != TEXT('-') && Character != TEXT('.'))
			{
				return false;
			}
		}
		return true;
	}

	bool RLEngineLoadSnapshot(const FString& CampaignId, FString& OutText)
	{
		FString AbsolutePath;
		FString Error;
		return RLPathPolicy::ResolveUnderRoot(RLPathPolicy::ERoot::Saved, RLEngineSnapshotRelativePath(CampaignId), AbsolutePath, Error)
			&& FFileHelper::LoadFileToString(OutText, *AbsolutePath);
	}

	/** One journal cell: a single line of bounded length. */
	FString RLEngineJournalText(const FString& Text)
	{
		FString Out = Text.Left(300);
		Out.ReplaceInline(TEXT("\r"), TEXT(" "));
		Out.ReplaceInline(TEXT("\n"), TEXT(" "));
		return Out;
	}
}

FRLCampaignEngine::FRLCampaignEngine(IRLEnvironmentProvider& InProvider)
	: Provider(InProvider)
{
}

FRLCampaignEngine::~FRLCampaignEngine()
{
	Cancel();
}

bool FRLCampaignEngine::Reject(const FString& Error, FString& OutError)
{
	Status = FRLCampaignStatus();
	Status.State = ERLCampaignState::Rejected;
	Status.LastError = Error;
	OutError = Error;
	UE_LOG(LogDeepRL, Display, TEXT("Native campaign rejected: %s"), *Error);
	return false;
}

void FRLCampaignEngine::Abort(const FString& Error)
{
	Executor.Reset();
	Status.State = ERLCampaignState::Aborted;
	Status.LastError = Error;
	UE_LOG(LogDeepRL, Display, TEXT("Native campaign %s aborted: %s"), *Status.CampaignId, *Error);
	WriteOutcome();
}

void FRLCampaignEngine::WriteOutcome() const
{
	if (Status.CampaignId.IsEmpty())
	{
		return;
	}
	FRLCampaignOutcome Outcome;
	Outcome.ExitCode = GetExitCode(Status.State);
	Outcome.EndedAt = URLCampaignFunctionLibrary::NowTimestamp();
	Outcome.Status = Status;
	FString Json;
	FString Error;
	if (!FJsonObjectConverter::UStructToJsonObjectString(Outcome, Json)
		|| !RLCampaignResults::WriteTextFile(RLCampaignResults::GetOutcomePath(Status.CampaignId), Json, /*bMustBeNew*/ false, Error))
	{
		UE_LOG(LogDeepRL, Display, TEXT("Native campaign %s: the outcome file could not be written: %s"), *Status.CampaignId, *Error);
	}
}

int32 FRLCampaignEngine::GetExitCode(ERLCampaignState State)
{
	switch (State)
	{
	case ERLCampaignState::Completed: return 0;
	case ERLCampaignState::Rejected: return 2;
	case ERLCampaignState::CompletedWithFailures: return 3;
	case ERLCampaignState::StoppedOnFailure: return 4;
	case ERLCampaignState::Cancelled: return 5;
	case ERLCampaignState::Aborted: return 6;
	default: return 1; // Idle or still running: not a campaign outcome.
	}
}

bool FRLCampaignEngine::Start(const FRLCampaignDefinition& InDefinition, FString& OutCampaignId, FString& OutError)
{
	using namespace RLCampaignEnginePrivate;
	OutCampaignId.Reset();
	if (IsRunning())
	{
		OutError = TEXT("a campaign is already running in this engine");
		return false;
	}
	TArray<FString> Errors;
	if (!RLCampaignDefinitionV2::Validate(InDefinition, Errors))
	{
		return Reject(RLConfigValidation::JoinErrors(Errors), OutError);
	}
	for (const FRLCampaignRow& Row : InDefinition.Rows)
	{
		FString ClassError;
		if (Row.bEnabled && !Provider.ValidateEnvironmentClass(Row.Experiment.Config.Environment.ClassPath, ClassError))
		{
			return Reject(FString::Printf(TEXT("row %s: %s"), *Row.Name, *ClassError), OutError);
		}
	}
	FString Snapshot;
	if (!RLCampaignDefinitionV2::ToJson(InDefinition, Snapshot))
	{
		return Reject(TEXT("the definition could not be serialized"), OutError);
	}

	// Same identity rule as the Grid World campaigns: a readable stem and a GUID.
	const FString CampaignId = URLCampaignFunctionLibrary::MakeCampaignId(InDefinition.Name, /*bAppendTimestamp*/ false).Left(47)
		+ TEXT("_") + FGuid::NewGuid().ToString(EGuidFormats::Digits);
	FString WriteError;
	if (!RLCampaignResults::WriteTextFile(RLEngineSnapshotRelativePath(CampaignId), Snapshot, /*bMustBeNew*/ true, WriteError))
	{
		return Reject(TEXT("the definition snapshot could not be written: ") + WriteError, OutError);
	}
	if (!URLCampaignFunctionLibrary::BeginCampaignProgress(CampaignId, RLEngineSnapshotPrefix + RLCampaignDefinitionV2::Fingerprint(Snapshot)))
	{
		// Without its journal the snapshot would be an orphan.
		FString SnapshotPath;
		FString Ignored;
		if (RLPathPolicy::ResolveUnderRoot(RLPathPolicy::ERoot::Saved, RLEngineSnapshotRelativePath(CampaignId), SnapshotPath, Ignored))
		{
			IFileManager::Get().Delete(*SnapshotPath, false, true, true);
		}
		return Reject(TEXT("the progress journal could not be created"), OutError);
	}

	Definition = InDefinition;
	Journal.Reset();
	SessionResults.Reset();
	Status = FRLCampaignStatus();
	Status.CampaignId = CampaignId;
	OutCampaignId = CampaignId;
	return BeginRuns(OutError);
}

bool FRLCampaignEngine::StartFromSource(const FString& Source, FString& OutCampaignId, FString& OutError)
{
	OutCampaignId.Reset();
	if (IsRunning())
	{
		OutError = TEXT("a campaign is already running in this engine");
		return false;
	}
	FRLCampaignDefinition Loaded;
	FString LoadError;
	if (!RLCampaignDefinitionV2::LoadSource(Source, Loaded, LoadError))
	{
		return Reject(LoadError, OutError);
	}
	if (Loaded.Name.IsEmpty())
	{
		Loaded.Name = FPaths::GetBaseFilename(Source);
	}
	return Start(Loaded, OutCampaignId, OutError);
}

bool FRLCampaignEngine::Resume(const FString& CampaignId, FString& OutError)
{
	using namespace RLCampaignEnginePrivate;
	if (IsRunning())
	{
		OutError = TEXT("a campaign is already running in this engine");
		return false;
	}
	if (!RLEngineIsSafeCampaignId(CampaignId))
	{
		return Reject(TEXT("the campaign identifier is not valid"), OutError);
	}
	if (!URLCampaignFunctionLibrary::HasCampaignInProgress(CampaignId))
	{
		const bool bDone = IFileManager::Get().FileExists(*URLCampaignFunctionLibrary::GetCampaignDonePath(CampaignId));
		return Reject(bDone ? FString::Printf(TEXT("campaign %s is already finished"), *CampaignId)
			: FString::Printf(TEXT("campaign %s has no journal in progress"), *CampaignId), OutError);
	}
	TArray<FRLCampaignProgressEntry> Entries;
	FString JournalFingerprint;
	int32 DiscardedLines = 0;
	if (!URLCampaignFunctionLibrary::ReadCampaignProgress(CampaignId, Entries, JournalFingerprint, DiscardedLines))
	{
		return Reject(TEXT("the progress journal could not be read"), OutError);
	}
	if (DiscardedLines > 1)
	{
		// One torn line is what a crash during an append leaves; more means an edited or damaged file.
		return Reject(FString::Printf(TEXT("the journal holds %d unreadable lines; keep it and inspect it before resuming"), DiscardedLines), OutError);
	}
	FString Snapshot;
	if (!RLEngineLoadSnapshot(CampaignId, Snapshot))
	{
		return Reject(TEXT("the definition snapshot of the campaign is missing"), OutError);
	}
	if (JournalFingerprint != RLEngineSnapshotPrefix + RLCampaignDefinitionV2::Fingerprint(Snapshot))
	{
		return Reject(TEXT("the definition snapshot differs from the one the journal was started with"), OutError);
	}
	FRLCampaignDefinition Loaded;
	FString LoadError;
	if (!RLCampaignDefinitionV2::FromJson(Snapshot, Loaded, LoadError))
	{
		return Reject(TEXT("the definition snapshot is not a native campaign: ") + LoadError, OutError);
	}
	for (const FRLCampaignRow& Row : Loaded.Rows)
	{
		FString ClassError;
		if (Row.bEnabled && !Provider.ValidateEnvironmentClass(Row.Experiment.Config.Environment.ClassPath, ClassError))
		{
			return Reject(FString::Printf(TEXT("row %s: %s"), *Row.Name, *ClassError), OutError);
		}
	}

	// Every journal line must be a run of this definition, once, with the definition's seed.
	TSet<FString> Seen;
	for (const FRLCampaignProgressEntry& Entry : Entries)
	{
		const FRLCampaignRow* Row = RLCampaignDefinitionV2::FindEnabledRow(Loaded, Entry.RowName);
		const FString Key = Entry.RowName.ToString().ToLower() + TEXT(":") + FString::FromInt(Entry.RepeatIndex);
		if (!Row || Entry.RepeatIndex < 0 || Entry.RepeatIndex >= FMath::Max(1, Row->RepeatCount) || Seen.Contains(Key)
			|| Entry.Seed != URLCampaignFunctionLibrary::DeriveCampaignSeed(Row->SeedStart, Row->SeedStep, Entry.RepeatIndex))
		{
			return Reject(FString::Printf(TEXT("journal line %s repeat %d seed %d does not match the campaign definition"),
				*Entry.RowName.ToString(), Entry.RepeatIndex, Entry.Seed), OutError);
		}
		Seen.Add(Key);
	}

	Definition = MoveTemp(Loaded);
	Journal = MoveTemp(Entries);
	SessionResults.Reset();
	Status = FRLCampaignStatus();
	Status.CampaignId = CampaignId;
	return BeginRuns(OutError);
}

bool FRLCampaignEngine::BeginRuns(FString& OutError)
{
	RLCampaignDefinitionV2::GetRunPlan(Definition, RowNames, RepeatCounts);
	Status.TotalRuns = URLCampaignFunctionLibrary::CountCampaignRuns(RepeatCounts);
	Status.FinishedRuns = Journal.Num();
	Status.FailedRuns = 0;
	for (const FRLCampaignProgressEntry& Entry : Journal)
	{
		Status.FailedRuns += Entry.Status == TEXT("Failed") ? 1 : 0;
	}
	Status.State = ERLCampaignState::Running;
	// An outcome left by an earlier session of this campaign no longer describes it.
	FString OutcomePath;
	FString Ignored;
	if (RLPathPolicy::ResolveUnderRoot(RLPathPolicy::ERoot::Saved, RLCampaignResults::GetOutcomePath(Status.CampaignId), OutcomePath, Ignored))
	{
		IFileManager::Get().Delete(*OutcomePath, false, true, true);
	}
	UE_LOG(LogDeepRL, Display, TEXT("Native campaign %s: %d run(s), %d already journaled."), *Status.CampaignId, Status.TotalRuns, Status.FinishedRuns);
	StartNextRun();
	if (Status.State == ERLCampaignState::Aborted)
	{
		OutError = Status.LastError;
		return false;
	}
	return true;
}

bool FRLCampaignEngine::StartNextRun()
{
	int32 RowIndex = INDEX_NONE;
	int32 RepeatIndex = INDEX_NONE;
	int32 Remaining = 0;
	if (!URLCampaignFunctionLibrary::ComputeCampaignResumePoint(RowNames, RepeatCounts, Journal, RowIndex, RepeatIndex, Remaining))
	{
		// Nothing left: the journal becomes the record of a finished campaign.
		if (!URLCampaignFunctionLibrary::FinalizeCampaignProgress(Status.CampaignId))
		{
			Abort(TEXT("the journal could not be renamed to .done.csv"));
			return false;
		}
		Status.CurrentRow = NAME_None;
		Status.State = Status.FailedRuns > 0 ? ERLCampaignState::CompletedWithFailures : ERLCampaignState::Completed;
		UE_LOG(LogDeepRL, Display, TEXT("Native campaign %s finished: %d run(s), %d failed."), *Status.CampaignId, Status.FinishedRuns, Status.FailedRuns);
		WriteOutcome();
		return false;
	}

	const FRLCampaignRow* Row = RLCampaignDefinitionV2::FindEnabledRow(Definition, RowNames[RowIndex]);
	if (!Row)
	{
		Abort(TEXT("a row of the run plan is missing from the definition"));
		return false;
	}
	FRLCampaignRunRequest Request;
	Request.CampaignId = Status.CampaignId;
	Request.RowName = RowNames[RowIndex];
	Request.RepeatIndex = RepeatIndex;
	Request.Seed = URLCampaignFunctionLibrary::DeriveCampaignSeed(Row->SeedStart, Row->SeedStep, RepeatIndex);
	Request.RunName = URLCampaignDefinitionFunctionLibrary::MakeCampaignRunIdentity(Status.CampaignId, Request.RowName, RepeatIndex, Request.Seed);
	Request.Experiment = Row->Experiment;
	Status.CurrentRow = Request.RowName;
	Status.CurrentRepeat = RepeatIndex;
	Status.CurrentSeed = Request.Seed;
	UE_LOG(LogDeepRL, Display, TEXT("Native campaign %s: run %d of %d, row %s repeat %d seed %d (%s)."), *Status.CampaignId,
		Status.FinishedRuns + 1, Status.TotalRuns, *Request.RowName.ToString(), RepeatIndex, Request.Seed, *Request.RunName);

	Executor = ExecutorFactory ? ExecutorFactory() : MakeUnique<FRLNativeRunExecutor>(Provider);
	FString StartError;
	if (!Executor.IsValid() || !Executor->Start(Request, StartError))
	{
		// The run failed before its first step: journal it as a failed run like any other.
		FRLCampaignRunResult Failed = Executor.IsValid() ? Executor->GetResult() : FRLCampaignRunResult();
		Failed.CampaignId = Request.CampaignId;
		Failed.RowName = Request.RowName.ToString();
		Failed.RepeatIndex = Request.RepeatIndex;
		Failed.Seed = Request.Seed;
		Failed.RunName = Request.RunName;
		Failed.Experiment = Request.Experiment;
		Failed.Status = TEXT("Failed");
		Failed.StopReason = TEXT("Failed");
		if (Failed.Error.IsEmpty())
		{
			Failed.Error = StartError.IsEmpty() ? FString(TEXT("the run could not be started")) : StartError;
		}
		if (Failed.StartedAt.IsEmpty())
		{
			Failed.StartedAt = URLCampaignFunctionLibrary::NowTimestamp();
		}
		if (Failed.EndedAt.IsEmpty())
		{
			Failed.EndedAt = Failed.StartedAt;
		}
		Executor.Reset();
		PendingFailedStart = MakeUnique<FRLCampaignRunResult>(MoveTemp(Failed));
	}
	return true;
}

void FRLCampaignEngine::FinishCurrentRun()
{
	FRLCampaignRunResult Result;
	if (PendingFailedStart.IsValid())
	{
		Result = MoveTemp(*PendingFailedStart);
		PendingFailedStart.Reset();
	}
	else
	{
		Result = Executor->GetResult();
		Executor.Reset();
	}
	if (Result.Status == TEXT("Cancelled"))
	{
		return; // Not journaled: a resume replays it.
	}
	const bool bFailed = Result.Status != TEXT("Completed");

	FString WriteError;
	if (!RLCampaignResults::WriteRunResult(Result, WriteError) || !RLCampaignResults::AppendSummary(Result, WriteError))
	{
		Abort(TEXT("the results of a run could not be written: ") + WriteError);
		return;
	}
	FRLCampaignProgressEntry Entry;
	Entry.RowName = FName(*Result.RowName);
	Entry.RepeatIndex = Result.RepeatIndex;
	Entry.Seed = Result.Seed;
	Entry.RunName = Result.RunName;
	Entry.Status = bFailed ? TEXT("Failed") : TEXT("Completed");
	Entry.Episodes = Result.Counters.Episodes;
	Entry.TotalSteps = Result.Counters.TotalSteps;
	Entry.StopReason = bFailed ? RLCampaignEnginePrivate::RLEngineJournalText(TEXT("Failed: ") + Result.Error) : Result.StopReason;
	Entry.StartedAt = Result.StartedAt;
	Entry.EndedAt = Result.EndedAt;
	if (!URLCampaignFunctionLibrary::AppendCampaignProgress(Status.CampaignId, Entry))
	{
		Abort(TEXT("the progress journal could not be appended"));
		return;
	}
	Journal.Add(Entry);
	++Status.FinishedRuns;
	if (bFailed)
	{
		++Status.FailedRuns;
		Status.LastError = FString::Printf(TEXT("row %s repeat %d: %s"), *Result.RowName, Result.RepeatIndex, *Result.Error);
		UE_LOG(LogDeepRL, Display, TEXT("Native campaign %s: run %s failed: %s"), *Status.CampaignId, *Result.RunName, *Result.Error);
	}
	else
	{
		UE_LOG(LogDeepRL, Display, TEXT("Native campaign %s: run %s completed, %d steps, %d updates, %.1f s."), *Status.CampaignId,
			*Result.RunName, Result.Counters.TotalSteps, Result.Counters.Updates, Result.Counters.ElapsedSeconds);
	}
	SessionResults.Add(MoveTemp(Result));

	if (bFailed && Definition.OnRunFailure == ERLCampaignFailurePolicy::Stop)
	{
		Status.State = ERLCampaignState::StoppedOnFailure;
		UE_LOG(LogDeepRL, Display, TEXT("Native campaign %s stopped on its first failed run."), *Status.CampaignId);
		WriteOutcome();
		return;
	}
	StartNextRun();
}

void FRLCampaignEngine::Advance(double TimeBudgetSeconds)
{
	if (!IsRunning())
	{
		return;
	}
	const double Deadline = FPlatformTime::Seconds() + FMath::Max(0.0, TimeBudgetSeconds);
	do
	{
		if (PendingFailedStart.IsValid())
		{
			FinishCurrentRun();
			continue;
		}
		if (!Executor.IsValid())
		{
			return; // Every state change that leaves no executor also leaves the Running state.
		}
		if (!Executor->IsFinished())
		{
			Executor->Advance(FMath::Max(0.0, Deadline - FPlatformTime::Seconds()));
		}
		if (Executor->IsFinished())
		{
			FinishCurrentRun();
		}
	}
	while (IsRunning() && FPlatformTime::Seconds() < Deadline);
}

void FRLCampaignEngine::Cancel()
{
	if (!IsRunning())
	{
		return;
	}
	if (Executor.IsValid())
	{
		Executor->Cancel();
		Executor.Reset();
	}
	PendingFailedStart.Reset();
	Status.State = ERLCampaignState::Cancelled;
	UE_LOG(LogDeepRL, Display, TEXT("Native campaign %s cancelled after %d of %d run(s)."), *Status.CampaignId, Status.FinishedRuns, Status.TotalRuns);
	WriteOutcome();
}

TArray<FString> FRLCampaignEngine::ListResumableCampaigns()
{
	TArray<FString> Resumable;
	for (const FString& CampaignId : URLCampaignFunctionLibrary::ListCampaignsInProgress())
	{
		FString Snapshot;
		FRLCampaignDefinition Loaded;
		FString Error;
		if (RLCampaignEnginePrivate::RLEngineIsSafeCampaignId(CampaignId) && RLCampaignEnginePrivate::RLEngineLoadSnapshot(CampaignId, Snapshot)
			&& RLCampaignDefinitionV2::FromJson(Snapshot, Loaded, Error))
		{
			Resumable.Add(CampaignId);
		}
	}
	return Resumable;
}
