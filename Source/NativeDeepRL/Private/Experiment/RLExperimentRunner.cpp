// Copyright (c) 2026 Génialmanos. See LICENSE.txt.

#include "Experiment/RLExperimentRunner.h"

#include "Config/RLConfigValidation.h"
#include "Dom/JsonObject.h"
#include "HAL/FileManager.h"
#include "HAL/PlatformTime.h"
#include "IO/RLPathPolicy.h"
#include "JsonObjectConverter.h"
#include "Math/RandomStream.h"
#include "Misc/FileHelper.h"
#include "Misc/Guid.h"
#include "Misc/Paths.h"
#include "Misc/ScopeExit.h"
#include "Misc/SecureHash.h"
#include "RLCampaignFunctionLibrary.h"
#include "Serialization/JsonReader.h"
#include "Serialization/JsonSerializer.h"
#include "Serialization/JsonWriter.h"

namespace RLExperimentRunnerPrivate
{
	/** Step cap of an evaluation episode when neither the configuration nor the environment gives one. */
	constexpr int32 RLRunnerFallbackEpisodeCap = 100000;

	FString RLRunnerJoinInts(const TArray<int32>& Values)
	{
		return TEXT("[") + FString::JoinBy(Values, TEXT(", "), [](int32 Value) { return FString::FromInt(Value); }) + TEXT("]");
	}

	/** Environment calls go through Execute_ so that Blueprint implementations are reached. */
	bool RLRunnerGetSpec(UObject* Environment, FRLEnvironmentSpec& OutSpec)
	{
		return IRLEnvironment::Execute_GetRLEnvironmentSpec(Environment, OutSpec);
	}
}

bool URLExperimentRunner::PrepareEnvironment(UObject* Environment, const TCHAR* Label, const TMap<FName, float>& Parameters,
	FRLEnvironmentSpec& OutSpec, FString& OutError)
{
	FString Detail;
	if (!RLEnvironmentValidation::ImplementsEnvironment(Environment, Detail))
	{
		OutError = FString::Printf(TEXT("%s environment: %s"), Label, *Detail);
		return false;
	}
	if (!IRLEnvironment::Execute_ApplyRLEnvironmentParameters(Environment, Parameters, Detail))
	{
		OutError = FString::Printf(TEXT("%s environment refused its parameters: %s"), Label, *Detail);
		return false;
	}
	FRLEnvironmentSpec Spec;
	if (!RLExperimentRunnerPrivate::RLRunnerGetSpec(Environment, Spec))
	{
		OutError = FString::Printf(TEXT("%s environment returned no spec"), Label);
		return false;
	}
	if (!Spec.Validate(Detail))
	{
		OutError = FString::Printf(TEXT("%s environment spec is invalid: %s"), Label, *Detail);
		return false;
	}
	if (!IRLEnvironment::Execute_SetRLExternalControl(Environment, true))
	{
		OutError = FString::Printf(TEXT("%s environment refused external control"), Label);
		return false;
	}
	OutSpec = MoveTemp(Spec);
	return true;
}

bool URLExperimentRunner::Initialize(const FRLExperimentConfig& InConfig, int32 InSeed, UObject* InTrainingEnvironment,
	UObject* InEvaluationEnvironment, FString& OutError)
{
	if (bInitialized)
	{
		OutError = TEXT("the runner is already initialized; create a new runner for a new run");
		return false;
	}
	TArray<FString> ConfigErrors;
	if (!RLConfigValidation::ValidateExperiment(InConfig, ConfigErrors))
	{
		OutError = RLConfigValidation::JoinErrors(ConfigErrors);
		return false;
	}
	const auto JoinNames = [](const TArray<FName>& Names)
	{
		return FString::JoinBy(Names, TEXT(", "), [](FName Name) { return Name.ToString(); });
	};
	TArray<FRLEvaluationStart> NewStarts = InConfig.Evaluation.StartStates;
	if (!InConfig.Evaluation.Protocol.IsNone() && !RLTaskMetrics::GetProtocolStarts(InConfig.Evaluation.Protocol, NewStarts))
	{
		OutError = FString::Printf(TEXT("unknown evaluation protocol \"%s\"; registered: %s"),
			*InConfig.Evaluation.Protocol.ToString(), *JoinNames(RLTaskMetrics::GetProtocolNames()));
		return false;
	}
	TSharedPtr<IRLTaskMetrics> NewMetrics;
	if (!InConfig.Evaluation.TaskMetrics.IsNone())
	{
		NewMetrics = RLTaskMetrics::CreateMetrics(InConfig.Evaluation.TaskMetrics);
		if (!NewMetrics.IsValid())
		{
			OutError = FString::Printf(TEXT("unknown task metrics \"%s\"; registered: %s"),
				*InConfig.Evaluation.TaskMetrics.ToString(), *JoinNames(RLTaskMetrics::GetMetricsNames()));
			return false;
		}
	}

	// Everything is prepared on locals; members change only once nothing can fail any more. A refused
	// initialization gives back the external control it may have acquired.
	bool bCommitted = false;
	ON_SCOPE_EXIT
	{
		if (!bCommitted)
		{
			for (UObject* Environment : { InTrainingEnvironment, InEvaluationEnvironment })
			{
				FString Ignored;
				if (RLEnvironmentValidation::ImplementsEnvironment(Environment, Ignored))
				{
					IRLEnvironment::Execute_SetRLExternalControl(Environment, false);
				}
			}
		}
	};
	const TMap<FName, float>& Parameters = InConfig.Environment.Parameters;
	FRLEnvironmentSpec TrainingSpec;
	if (!PrepareEnvironment(InTrainingEnvironment, TEXT("training"), Parameters, TrainingSpec, OutError))
	{
		return false;
	}

	const FRLEvaluationConfig& Evaluation = InConfig.Evaluation;
	const bool bEvaluates = !Evaluation.CheckpointSteps.IsEmpty() || Evaluation.bEvaluateAtEnd;
	if (InEvaluationEnvironment)
	{
		if (InEvaluationEnvironment == InTrainingEnvironment)
		{
			OutError = TEXT("the evaluation environment must be a second instance, not the training environment");
			return false;
		}
		FRLEnvironmentSpec EvaluationSpec;
		if (!PrepareEnvironment(InEvaluationEnvironment, TEXT("evaluation"), Parameters, EvaluationSpec, OutError))
		{
			return false;
		}
		if (EvaluationSpec.GetObservationSize() != TrainingSpec.GetObservationSize()
			|| EvaluationSpec.Action.Kind != TrainingSpec.Action.Kind
			|| EvaluationSpec.Action.NumActions != TrainingSpec.Action.NumActions
			|| EvaluationSpec.Action.Low != TrainingSpec.Action.Low
			|| EvaluationSpec.Action.High != TrainingSpec.Action.High)
		{
			OutError = TEXT("the evaluation environment declares another observation or action spec than the training environment");
			return false;
		}
	}
	else if (bEvaluates)
	{
		OutError = TEXT("the configuration asks for evaluation blocks but no evaluation environment was given");
		return false;
	}
	if (!InConfig.Evaluation.Protocol.IsNone() && NewStarts.IsEmpty())
	{
		OutError = FString::Printf(TEXT("evaluation protocol \"%s\" gives no start"), *InConfig.Evaluation.Protocol.ToString());
		return false;
	}
	if (!NewStarts.IsEmpty())
	{
		if (TrainingSpec.ExplicitStateSize <= 0)
		{
			OutError = TEXT("explicit evaluation starts are set but the environment does not support explicit-state resets");
			return false;
		}
		for (const FRLEvaluationStart& Start : NewStarts)
		{
			if (Start.State.Num() != TrainingSpec.ExplicitStateSize)
			{
				OutError = FString::Printf(TEXT("an explicit evaluation start holds %d values but the environment expects %d"),
					Start.State.Num(), TrainingSpec.ExplicitStateSize);
				return false;
			}
		}
	}
	FString MetricsError;
	if (NewMetrics.IsValid() && !NewMetrics->BeginEpisode(TrainingSpec, Parameters, MetricsError))
	{
		OutError = FString::Printf(TEXT("task metrics \"%s\" do not fit the environment: %s"),
			*InConfig.Evaluation.TaskMetrics.ToString(), *MetricsError);
		return false;
	}

	FRLBuiltAgent NewAgent;
	if (!RLAgentBuilder::Build(InConfig, TrainingSpec.Observation, TrainingSpec.Action, InSeed, this, NewAgent, OutError))
	{
		return false;
	}

	bCommitted = true;
	Config = InConfig;
	EvaluationStarts = MoveTemp(NewStarts);
	TaskMetrics = MoveTemp(NewMetrics);
	BuiltAgent = MoveTemp(NewAgent);
	Agent = BuiltAgent.Agent;
	TrainingEnvironment = InTrainingEnvironment;
	EvaluationEnvironment = InEvaluationEnvironment;
	EnvironmentSpec = MoveTemp(TrainingSpec);
	Seed = InSeed;
	Counters = FRLRunCounters();
	EvaluationBlocks.Reset();
	TrainingEpisodeReturns.Reset();
	TrainingEpisodeSteps.Reset();
	StopReason.Reset();
	LastError.Reset();
	if (ScratchPrefix.IsEmpty())
	{
		ScratchPrefix = TEXT("NativeRuns/Isolation_") + FGuid::NewGuid().ToString(EGuidFormats::Digits);
	}
	EpisodeIndex = 0;
	EpisodeSteps = 0;
	EpisodeReturn = 0.0;
	NextCheckpointIndex = 0;
	bEpisodeActive = false;
	bFinished = false;
	bFailed = false;
	bShutDown = false;
	bInitialized = true;
	return true;
}

bool URLExperimentRunner::CheckStop(FString& OutReason) const
{
	return URLCampaignFunctionLibrary::EvaluateStopConditions(Counters.Episodes, Counters.TotalSteps, 0, 0,
		static_cast<float>(Counters.ElapsedSeconds), Config.Stop.MaxEpisodes, Config.Stop.MaxTotalSteps, 0, 0,
		Config.Stop.MaxWallClockSeconds, OutReason);
}

void URLExperimentRunner::Fail(const FString& Error)
{
	LastError = Error;
	StopReason = TEXT("Failed");
	bFailed = true;
	bFinished = true;
}

void URLExperimentRunner::Finish(const FString& Reason)
{
	if (Config.Evaluation.bEvaluateAtEnd
		&& (EvaluationBlocks.IsEmpty() || EvaluationBlocks.Last().AtStep != Counters.TotalSteps))
	{
		FRLEvaluationBlock Block;
		FString Error;
		if (!RunEvaluationBlock(Block, Error))
		{
			Fail(TEXT("final evaluation: ") + Error);
			return;
		}
		EvaluationBlocks.Add(MoveTemp(Block));
	}
	StopReason = Reason;
	bFinished = true;
}

void URLExperimentRunner::RequestStop(const FString& Reason)
{
	if (bInitialized && !bFinished)
	{
		StopReason = Reason.IsEmpty() ? FString(TEXT("Cancelled")) : Reason;
		bFinished = true;
	}
}

void URLExperimentRunner::Shutdown()
{
	if (!bInitialized || bShutDown)
	{
		return;
	}
	for (UObject* Environment : { TrainingEnvironment.Get(), EvaluationEnvironment.Get() })
	{
		if (IsValid(Environment))
		{
			IRLEnvironment::Execute_SetRLExternalControl(Environment, false);
		}
	}
	RequestStop(TEXT("Cancelled"));
	bShutDown = true;
}

bool URLExperimentRunner::RunDueEvaluation()
{
	const TArray<int32>& Checkpoints = Config.Evaluation.CheckpointSteps;
	// A checkpoint the run stepped past (an episode-count stop) can never fall due again.
	while (NextCheckpointIndex < Checkpoints.Num() && Checkpoints[NextCheckpointIndex] < Counters.TotalSteps)
	{
		++NextCheckpointIndex;
	}
	if (NextCheckpointIndex >= Checkpoints.Num() || Checkpoints[NextCheckpointIndex] != Counters.TotalSteps)
	{
		return true;
	}
	++NextCheckpointIndex;
	FRLEvaluationBlock Block;
	FString Error;
	if (!RunEvaluationBlock(Block, Error))
	{
		Fail(FString::Printf(TEXT("evaluation at step %d: %s"), Counters.TotalSteps, *Error));
		return false;
	}
	EvaluationBlocks.Add(MoveTemp(Block));
	return true;
}

int32 URLExperimentRunner::RunSteps(int32 MaxSteps)
{
	if (!bInitialized || bFinished || bShutDown || MaxSteps <= 0)
	{
		return 0;
	}
	const double StartSeconds = FPlatformTime::Seconds();
	const double ElapsedBefore = Counters.ElapsedSeconds;
	int32 Executed = 0;
	FString Reason;
	while (!bFinished)
	{
		Counters.ElapsedSeconds = ElapsedBefore + (FPlatformTime::Seconds() - StartSeconds);
		if (!RunDueEvaluation())
		{
			break;
		}
		if (CheckStop(Reason))
		{
			Finish(Reason);
			break;
		}
		if (Executed >= MaxSteps)
		{
			break;
		}
		if (!StepOnce())
		{
			break;
		}
		++Executed;
	}
	Counters.ElapsedSeconds = ElapsedBefore + (FPlatformTime::Seconds() - StartSeconds);
	return Executed;
}

bool URLExperimentRunner::ChooseAction(const TArray<float>& Observation, bool bAllowWarmup, FRLEnvironmentAction& OutAction, FString& OutError)
{
	OutAction = FRLEnvironmentAction();
	const FRLActionSpec& ActionSpec = EnvironmentSpec.Action;
	if (bAllowWarmup && BuiltAgent.bUniformWarmupActions && BuiltAgent.GetStoredSteps
		&& ActionSpec.Kind == ERLActionKind::ContinuousBox)
	{
		const int32 StoredSteps = BuiltAgent.GetStoredSteps();
		if (StoredSteps < BuiltAgent.WarmupSteps)
		{
			// One stream per stored step, so the draws depend only on the seed and the replay count.
			FRandomStream Stream(static_cast<int32>(static_cast<uint32>(Seed) + static_cast<uint32>(StoredSteps) * 7919u));
			OutAction.ContinuousAction.Reserve(ActionSpec.Low.Num());
			for (int32 Index = 0; Index < ActionSpec.Low.Num(); ++Index)
			{
				OutAction.ContinuousAction.Add(Stream.FRandRange(ActionSpec.Low[Index], ActionSpec.High[Index]));
			}
			++Counters.WarmupActions;
			return true;
		}
	}

	FRLDecisionRequest Request;
	Request.Observation = Observation;
	Request.Task = ERLDecisionTask::Action;
	FRLDecisionResult Decision;
	if (!BuiltAgent.Policy->Decide(Request, Decision) || Decision.Status != ERLDecisionStatus::Ok)
	{
		OutError = TEXT("the policy produced no action: ") + Decision.Error;
		return false;
	}
	OutAction.DiscreteAction = Decision.DiscreteAction;
	OutAction.ContinuousAction = MoveTemp(Decision.ContinuousAction);
	return true;
}

bool URLExperimentRunner::StepOnce()
{
	FString Error;
	if (!IsValid(TrainingEnvironment) || !BuiltAgent.Policy.IsValid() || !IsValid(Agent))
	{
		Fail(TEXT("the training environment or the agent no longer exists"));
		return false;
	}

	if (!bEpisodeActive)
	{
		FRLEnvironmentResetRequest Request;
		Request.Seed = Seed;
		Request.EpisodeIndex = EpisodeIndex;
		Request.bEvaluation = false;
		TArray<float> Observation;
		if (!IRLEnvironment::Execute_ResetRLEnvironment(TrainingEnvironment, Request, Observation))
		{
			Fail(FString::Printf(TEXT("the environment refused the reset of episode %d"), EpisodeIndex));
			return false;
		}
		if (!RLEnvironmentValidation::ValidateObservation(EnvironmentSpec, Observation, Error))
		{
			Fail(FString::Printf(TEXT("reset of episode %d: %s"), EpisodeIndex, *Error));
			return false;
		}
		BuiltAgent.Policy->ResetEpisode(EpisodeIndex, Seed);
		CurrentObservation = MoveTemp(Observation);
		EpisodeSteps = 0;
		EpisodeReturn = 0.0;
		bEpisodeActive = true;
	}

	FRLEnvironmentAction Action;
	if (!ChooseAction(CurrentObservation, /*bAllowWarmup*/ true, Action, Error)
		|| !RLEnvironmentValidation::ValidateAction(EnvironmentSpec, Action, Error))
	{
		Fail(FString::Printf(TEXT("step %d: %s"), Counters.TotalSteps, *Error));
		return false;
	}

	FRLEnvironmentStepResult Result;
	if (!IRLEnvironment::Execute_StepRLEnvironment(TrainingEnvironment, Action, Result))
	{
		Fail(FString::Printf(TEXT("step %d: the environment refused the step"), Counters.TotalSteps));
		return false;
	}
	if (!RLEnvironmentValidation::ValidateStepResult(EnvironmentSpec, Result, Error))
	{
		Fail(FString::Printf(TEXT("step %d: invalid environment output: %s"), Counters.TotalSteps, *Error));
		return false;
	}
	// A physical end takes precedence over a limit reached on the same step.
	const bool bTerminated = Result.bTerminated;
	const bool bTruncated = Result.bTruncated && !bTerminated;

	FRLTransitionRecord Record;
	Record.Observation = CurrentObservation;
	Record.DiscreteAction = Action.DiscreteAction;
	Record.ContinuousAction = Action.ContinuousAction;
	Record.Reward = Result.Reward;
	Record.NextObservation = Result.NextObservation;
	Record.bTerminated = bTerminated;
	Record.bTruncated = bTruncated;
	Record.EpisodeId = EpisodeIndex;
	Record.StepIndex = EpisodeSteps;
	if (!BuiltAgent.Policy->RecordTransition(Record, Error))
	{
		Fail(FString::Printf(TEXT("step %d: the policy refused the transition: %s"), Counters.TotalSteps, *Error));
		return false;
	}

	++Counters.TotalSteps;
	++EpisodeSteps;
	EpisodeReturn += Result.Reward;

	for (int32 UpdateIndex = 0; UpdateIndex < Config.Common.UpdatesPerStep; ++UpdateIndex)
	{
		FRLUpdateReport Report;
		++Counters.UpdateRequests;
		if (!BuiltAgent.Policy->Update(Report))
		{
			Fail(FString::Printf(TEXT("step %d: the update failed: %s"), Counters.TotalSteps, *Report.Error));
			return false;
		}
		if (Report.bUpdated)
		{
			++Counters.Updates;
		}
	}

	if (bTerminated || bTruncated)
	{
		++Counters.Episodes;
		Counters.TerminatedEpisodes += bTerminated ? 1 : 0;
		Counters.TruncatedEpisodes += bTruncated ? 1 : 0;
		TrainingEpisodeReturns.Add(static_cast<float>(EpisodeReturn));
		TrainingEpisodeSteps.Add(EpisodeSteps);
		bEpisodeActive = false;
		++EpisodeIndex;
	}
	else
	{
		CurrentObservation = MoveTemp(Result.NextObservation);
	}
	return true;
}

bool URLExperimentRunner::Evaluate(FRLEvaluationBlock& OutBlock, FString& OutError)
{
	if (!bInitialized || bShutDown)
	{
		OutError = TEXT("the runner is not initialized");
		return false;
	}
	return RunEvaluationBlock(OutBlock, OutError);
}

bool URLExperimentRunner::RunEvaluationEpisode(int32 Index, const FRLEvaluationStart* Start, FRLEvaluationEpisode& OutEpisode, FString& OutError)
{
	using namespace RLExperimentRunnerPrivate;
	const FRLEvaluationConfig& Evaluation = Config.Evaluation;

	FRLEnvironmentResetRequest Request;
	Request.Seed = Evaluation.EvaluationSeed;
	Request.EpisodeIndex = Index;
	Request.bEvaluation = true;
	if (Start)
	{
		Request.bUseExplicitState = true;
		Request.ExplicitState = Start->State;
	}
	TArray<float> Observation;
	if (!IRLEnvironment::Execute_ResetRLEnvironment(EvaluationEnvironment, Request, Observation))
	{
		OutError = FString::Printf(TEXT("the environment refused the reset of evaluation episode %d"), Index);
		return false;
	}
	FString Detail;
	if (!RLEnvironmentValidation::ValidateObservation(EnvironmentSpec, Observation, Detail))
	{
		OutError = FString::Printf(TEXT("reset of evaluation episode %d: %s"), Index, *Detail);
		return false;
	}
	BuiltAgent.Policy->ResetEpisode(Index, Evaluation.EvaluationSeed);
	if (TaskMetrics.IsValid() && !TaskMetrics->BeginEpisode(EnvironmentSpec, Config.Environment.Parameters, Detail))
	{
		OutError = FString::Printf(TEXT("task metrics, evaluation episode %d: %s"), Index, *Detail);
		return false;
	}

	OutEpisode = FRLEvaluationEpisode();
	OutEpisode.Index = Index;
	if (Start)
	{
		OutEpisode.StartState = Start->State;
	}
	const int32 ActionWidth = EnvironmentSpec.Action.GetActionDimension();
	if (Evaluation.bSaveTraces)
	{
		OutEpisode.TraceWidth = Observation.Num() + ActionWidth + 3;
	}
	const int32 StepCap = Evaluation.MaxStepsPerEpisode > 0 ? Evaluation.MaxStepsPerEpisode
		: (EnvironmentSpec.MaxEpisodeSteps > 0 ? EnvironmentSpec.MaxEpisodeSteps : RLRunnerFallbackEpisodeCap);

	while (true)
	{
		FRLEnvironmentAction Action;
		if (!ChooseAction(Observation, /*bAllowWarmup*/ false, Action, Detail)
			|| !RLEnvironmentValidation::ValidateAction(EnvironmentSpec, Action, Detail))
		{
			OutError = FString::Printf(TEXT("evaluation episode %d, step %d: %s"), Index, OutEpisode.Steps, *Detail);
			return false;
		}
		FRLEnvironmentStepResult Result;
		if (!IRLEnvironment::Execute_StepRLEnvironment(EvaluationEnvironment, Action, Result))
		{
			OutError = FString::Printf(TEXT("evaluation episode %d, step %d: the environment refused the step"), Index, OutEpisode.Steps);
			return false;
		}
		if (!RLEnvironmentValidation::ValidateStepResult(EnvironmentSpec, Result, Detail))
		{
			OutError = FString::Printf(TEXT("evaluation episode %d, step %d: invalid environment output: %s"), Index, OutEpisode.Steps, *Detail);
			return false;
		}
		const bool bTerminated = Result.bTerminated;
		const bool bTruncated = Result.bTruncated && !bTerminated;
		++OutEpisode.Steps;
		OutEpisode.Return += Result.Reward;
		if (TaskMetrics.IsValid())
		{
			TaskMetrics->AddStep(Result.NextObservation, Action, Result.Reward, bTerminated, bTruncated);
		}
		if (Evaluation.bSaveTraces)
		{
			OutEpisode.Trace.Append(Result.NextObservation);
			if (EnvironmentSpec.Action.Kind == ERLActionKind::Discrete)
			{
				OutEpisode.Trace.Add(static_cast<float>(Action.DiscreteAction));
			}
			else
			{
				OutEpisode.Trace.Append(Action.ContinuousAction);
			}
			OutEpisode.Trace.Add(Result.Reward);
			OutEpisode.Trace.Add(bTerminated ? 1.0f : 0.0f);
			OutEpisode.Trace.Add(bTruncated ? 1.0f : 0.0f);
		}
		if (bTerminated || bTruncated || OutEpisode.Steps >= StepCap)
		{
			OutEpisode.bTerminated = bTerminated;
			OutEpisode.bTruncated = bTruncated;
			OutEpisode.bCapped = !(bTerminated || bTruncated);
			if (TaskMetrics.IsValid())
			{
				TaskMetrics->FinishEpisode(OutEpisode.TaskMetrics);
			}
			return true;
		}
		Observation = MoveTemp(Result.NextObservation);
	}
}

bool URLExperimentRunner::RunEvaluationBlock(FRLEvaluationBlock& OutBlock, FString& OutError)
{
	if (!IsValid(EvaluationEnvironment) || !BuiltAgent.Policy.IsValid() || !IsValid(Agent))
	{
		OutError = TEXT("no evaluation environment, or the agent no longer exists");
		return false;
	}
	const FRLEvaluationConfig& Evaluation = Config.Evaluation;
	const int32 EpisodeCount = EvaluationStarts.IsEmpty() ? Evaluation.EpisodeCount : EvaluationStarts.Num();
	if (EpisodeCount <= 0)
	{
		OutError = TEXT("the evaluation configuration gives no start");
		return false;
	}

	// Both saves are taken in training mode: the saved files record the evaluation flag.
	FString HashBefore;
	if (Evaluation.bVerifyIsolation && !HashSavedPolicy(TEXT("before"), HashBefore, OutError))
	{
		DeleteScratch();
		return false;
	}

	FRLEvaluationBlock Block;
	Block.AtStep = Counters.TotalSteps;
	Block.Episodes.Reserve(EpisodeCount);
	BuiltAgent.Policy->SetEvaluationMode(true);
	bool bEpisodesOk = true;
	for (int32 Index = 0; Index < EpisodeCount && bEpisodesOk; ++Index)
	{
		FRLEvaluationEpisode Episode;
		const FRLEvaluationStart* Start = EvaluationStarts.IsEmpty() ? nullptr : &EvaluationStarts[Index];
		bEpisodesOk = RunEvaluationEpisode(Index, Start, Episode, OutError);
		if (bEpisodesOk)
		{
			Block.MeanReturn += Episode.Return;
			Block.MeanSteps += Episode.Steps;
			Block.TerminatedCount += Episode.bTerminated ? 1 : 0;
			Block.TruncatedCount += Episode.bTruncated ? 1 : 0;
			for (const TPair<FName, double>& Metric : Episode.TaskMetrics)
			{
				Block.TaskMetricSums.FindOrAdd(Metric.Key) += Metric.Value;
				++Block.TaskMetricCounts.FindOrAdd(Metric.Key);
			}
			Block.Episodes.Add(MoveTemp(Episode));
		}
	}
	// Training mode is restored on every path.
	BuiltAgent.Policy->SetEvaluationMode(false);
	if (!bEpisodesOk)
	{
		DeleteScratch();
		return false;
	}
	Block.MeanReturn /= EpisodeCount;
	Block.MeanSteps /= EpisodeCount;

	if (Evaluation.bVerifyIsolation)
	{
		FString HashAfter;
		const bool bHashed = HashSavedPolicy(TEXT("after"), HashAfter, OutError);
		DeleteScratch();
		if (!bHashed)
		{
			return false;
		}
		if (HashAfter != HashBefore)
		{
			OutError = TEXT("the saved policy differs before and after the evaluation block: evaluation changed the learner");
			return false;
		}
		Block.bIsolationVerified = true;
	}
	OutBlock = MoveTemp(Block);
	return true;
}

bool URLExperimentRunner::HashSavedPolicy(const TCHAR* Tag, FString& OutHash, FString& OutError)
{
	const FString RelativeFolder = ScratchPrefix / Tag;
	FString Detail;
	if (!BuiltAgent.Policy->Save(RelativeFolder / TEXT("Agent"), Detail))
	{
		OutError = TEXT("isolation check: the policy could not be saved: ") + Detail;
		return false;
	}
	FString AbsoluteFolder;
	if (!RLPathPolicy::ResolveUnderRoot(RLPathPolicy::ERoot::SavedModels, RelativeFolder, AbsoluteFolder, Detail))
	{
		OutError = TEXT("isolation check: ") + Detail;
		return false;
	}
	TArray<FString> FileNames;
	IFileManager::Get().FindFiles(FileNames, *(AbsoluteFolder / TEXT("*")), true, false);
	if (FileNames.IsEmpty())
	{
		OutError = TEXT("isolation check: the save produced no file");
		return false;
	}
	FileNames.Sort();
	FSHA1 Hash;
	for (const FString& FileName : FileNames)
	{
		TArray<uint8> Bytes;
		if (!FFileHelper::LoadFileToArray(Bytes, *(AbsoluteFolder / FileName)))
		{
			OutError = TEXT("isolation check: could not read ") + FileName;
			return false;
		}
		const FTCHARToUTF8 Name(*FileName);
		Hash.Update(reinterpret_cast<const uint8*>(Name.Get()), Name.Length());
		Hash.Update(Bytes.GetData(), Bytes.Num());
	}
	Hash.Final();
	uint8 Digest[FSHA1::DigestSize];
	Hash.GetHash(Digest);
	OutHash = BytesToHex(Digest, FSHA1::DigestSize);
	return true;
}

bool URLExperimentRunner::ComputePolicyFingerprint(FString& OutFingerprint, FString& OutError)
{
	if (!bInitialized || !BuiltAgent.Policy.IsValid())
	{
		OutError = TEXT("the runner is not initialized");
		return false;
	}
	const bool bHashed = HashSavedPolicy(TEXT("fingerprint"), OutFingerprint, OutError);
	DeleteScratch();
	return bHashed;
}

void URLExperimentRunner::DeleteScratch() const
{
	FString AbsoluteFolder;
	FString Detail;
	if (!ScratchPrefix.IsEmpty()
		&& RLPathPolicy::ResolveUnderRoot(RLPathPolicy::ERoot::SavedModels, ScratchPrefix, AbsoluteFolder, Detail))
	{
		IFileManager::Get().DeleteDirectory(*AbsoluteFolder, /*bRequireExists*/ false, /*bTree*/ true);
	}
}

FRLSavedPolicyInfo URLExperimentRunner::MakePolicyInfo() const
{
	FRLSavedPolicyInfo Info;
	Info.ObservationSize = EnvironmentSpec.GetObservationSize();
	Info.ActionKind = EnvironmentSpec.Action.Kind;
	Info.ActionSize = EnvironmentSpec.Action.Kind == ERLActionKind::Discrete
		? EnvironmentSpec.Action.NumActions : EnvironmentSpec.Action.GetActionDimension();
	Info.Seed = Seed;
	Info.Experiment.Config = Config;
	return Info;
}

bool URLExperimentRunner::SavePolicy(const FString& Prefix, FString& OutError)
{
	if (!bInitialized || !BuiltAgent.Policy.IsValid())
	{
		OutError = TEXT("the runner is not initialized");
		return false;
	}
	FString InfoPath;
	if (!RLPathPolicy::ResolvePrefixedFile(RLPathPolicy::ERoot::SavedModels, Prefix, GetPolicyInfoSuffix(), InfoPath, OutError))
	{
		return false;
	}
	if (!BuiltAgent.Policy->Save(Prefix, OutError))
	{
		return false;
	}

	const FRLSavedPolicyInfo Info = MakePolicyInfo();
	const TSharedRef<FJsonObject> Object = MakeShared<FJsonObject>();
	FString Json;
	if (!FJsonObjectConverter::UStructToJsonObject(FRLSavedPolicyInfo::StaticStruct(), &Info, Object, 0, 0)
		|| !FJsonSerializer::Serialize(Object, TJsonWriterFactory<>::Create(&Json)))
	{
		OutError = TEXT("the policy description could not be serialized");
		return false;
	}
	const FString TemporaryPath = InfoPath + TEXT(".") + FGuid::NewGuid().ToString(EGuidFormats::Digits) + TEXT(".tmp");
	if (!FFileHelper::SaveStringToFile(Json, *TemporaryPath, FFileHelper::EEncodingOptions::ForceUTF8WithoutBOM)
		|| !IFileManager::Get().Move(*InfoPath, *TemporaryPath, true, true))
	{
		IFileManager::Get().Delete(*TemporaryPath, false, true, true);
		OutError = TEXT("could not write ") + InfoPath;
		return false;
	}
	return true;
}

bool URLExperimentRunner::LoadPolicy(const FString& Prefix, FString& OutError)
{
	using namespace RLExperimentRunnerPrivate;
	if (!bInitialized || bShutDown)
	{
		OutError = TEXT("the runner is not initialized");
		return false;
	}
	FString InfoPath;
	if (!RLPathPolicy::ResolvePrefixedFile(RLPathPolicy::ERoot::SavedModels, Prefix, GetPolicyInfoSuffix(), InfoPath, OutError))
	{
		return false;
	}
	FString Json;
	if (!FFileHelper::LoadFileToString(Json, *InfoPath))
	{
		OutError = TEXT("the policy description is missing: ") + InfoPath;
		return false;
	}
	TSharedPtr<FJsonObject> Object;
	FRLSavedPolicyInfo Saved;
	if (!FJsonSerializer::Deserialize(TJsonReaderFactory<>::Create(Json), Object) || !Object.IsValid()
		|| !FJsonObjectConverter::JsonObjectToUStruct(Object.ToSharedRef(), FRLSavedPolicyInfo::StaticStruct(), &Saved, 0, 0))
	{
		OutError = TEXT("the policy description is not readable: ") + InfoPath;
		return false;
	}
	if (Saved.SchemaVersion != 1)
	{
		OutError = FString::Printf(TEXT("the policy description has schema version %d; this version reads 1"), Saved.SchemaVersion);
		return false;
	}

	// A model only fits an agent built with the same shape; the description makes a mismatch explicit.
	const FRLSavedPolicyInfo Current = MakePolicyInfo();
	const FRLExperimentConfig& SavedConfig = Saved.Experiment.Config;
	if (SavedConfig.Common.Algorithm != Config.Common.Algorithm)
	{
		OutError = TEXT("the saved policy was trained with another algorithm");
		return false;
	}
	const FRLNetworkSpec& SavedNetwork = RLAgentBuilder::GetSelectedNetworkSpec(SavedConfig);
	const FRLNetworkSpec& CurrentNetwork = RLAgentBuilder::GetSelectedNetworkSpec(Config);
	if (SavedNetwork.HiddenLayerSizes != CurrentNetwork.HiddenLayerSizes)
	{
		OutError = FString::Printf(TEXT("the saved policy has hidden layers %s but this run is configured with %s"),
			*RLRunnerJoinInts(SavedNetwork.HiddenLayerSizes), *RLRunnerJoinInts(CurrentNetwork.HiddenLayerSizes));
		return false;
	}
	if (SavedNetwork.HiddenActivation != CurrentNetwork.HiddenActivation)
	{
		OutError = TEXT("the saved policy uses another hidden activation than this run");
		return false;
	}
	if (Saved.ObservationSize != Current.ObservationSize || Saved.ActionKind != Current.ActionKind || Saved.ActionSize != Current.ActionSize)
	{
		OutError = FString::Printf(TEXT("the saved policy expects %d observation values and action size %d; the environment has %d and %d"),
			Saved.ObservationSize, Saved.ActionSize, Current.ObservationSize, Current.ActionSize);
		return false;
	}

	// Load into a candidate so that a failed load leaves the current policy as it was.
	FRLBuiltAgent Candidate;
	if (!RLAgentBuilder::Build(Config, EnvironmentSpec.Observation, EnvironmentSpec.Action, Seed, this, Candidate, OutError))
	{
		return false;
	}
	if (!Candidate.Policy->Load(Prefix, OutError))
	{
		return false;
	}
	Candidate.Policy->SetEvaluationMode(false);
	BuiltAgent = MoveTemp(Candidate);
	Agent = BuiltAgent.Agent;
	return true;
}
