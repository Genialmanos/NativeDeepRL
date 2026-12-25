// Copyright (c) 2026 Génialmanos. See LICENSE.txt.

#include "Campaign/RLNativeRunExecutor.h"

#include "Experiment/RLExperimentRunner.h"
#include "GameFramework/Actor.h"
#include "HAL/PlatformTime.h"
#include "RLCampaignFunctionLibrary.h"
#include "UObject/Package.h"
#include "UObject/UObjectGlobals.h"

// --- Environment providers --------------------------------------------------------------------------

UClass* IRLEnvironmentProvider::ResolveEnvironmentClass(const FString& ClassPath, FString& OutError)
{
	UClass* Class = FindObject<UClass>(nullptr, *ClassPath);
	if (!Class)
	{
		// Asset classes are loaded on demand; a missing one is an ordinary refusal, not a log error.
		Class = StaticLoadClass(UObject::StaticClass(), nullptr, *ClassPath, nullptr, LOAD_NoWarn | LOAD_Quiet);
	}
	if (!Class)
	{
		OutError = FString::Printf(TEXT("environment class \"%s\" was not found"), *ClassPath);
		return nullptr;
	}
	if (Class->HasAnyClassFlags(CLASS_Abstract | CLASS_Deprecated | CLASS_NewerVersionExists))
	{
		OutError = FString::Printf(TEXT("environment class \"%s\" is abstract or out of date"), *ClassPath);
		return nullptr;
	}
	if (!Class->ImplementsInterface(URLEnvironment::StaticClass()))
	{
		OutError = FString::Printf(TEXT("class \"%s\" does not implement the RL Environment interface"), *ClassPath);
		return nullptr;
	}
	return Class;
}

bool FRLObjectEnvironmentProvider::ValidateEnvironmentClass(const FString& ClassPath, FString& OutError)
{
	const UClass* Class = ResolveEnvironmentClass(ClassPath, OutError);
	if (!Class)
	{
		return false;
	}
	if (Class->IsChildOf(AActor::StaticClass()))
	{
		OutError = FString::Printf(TEXT("environment class \"%s\" is an actor and needs a game world; start the campaign from the campaign subsystem"), *ClassPath);
		return false;
	}
	return true;
}

UObject* FRLObjectEnvironmentProvider::CreateEnvironment(const FString& ClassPath, FString& OutError)
{
	if (!ValidateEnvironmentClass(ClassPath, OutError))
	{
		return nullptr;
	}
	return NewObject<UObject>(GetTransientPackage(), ResolveEnvironmentClass(ClassPath, OutError));
}

void FRLObjectEnvironmentProvider::ReleaseEnvironment(UObject* Environment)
{
	// Plain objects are collected once the executor drops its reference.
}

// --- Native executor --------------------------------------------------------------------------------

FRLNativeRunExecutor::FRLNativeRunExecutor(IRLEnvironmentProvider& InProvider)
	: Provider(InProvider)
{
}

FRLNativeRunExecutor::~FRLNativeRunExecutor()
{
	if (bStarted && !bFinished)
	{
		Cancel();
	}
	ReleaseEnvironments();
}

void FRLNativeRunExecutor::ReleaseEnvironments()
{
	if (Runner.IsValid())
	{
		Runner->Shutdown();
	}
	for (TStrongObjectPtr<UObject>* Environment : { &TrainingEnvironment, &EvaluationEnvironment })
	{
		if (Environment->IsValid())
		{
			Provider.ReleaseEnvironment(Environment->Get());
			Environment->Reset();
		}
	}
}

void FRLNativeRunExecutor::Complete(const TCHAR* Status, const FString& Error)
{
	Result.Status = Status;
	Result.Error = Error;
	Result.EndedAt = URLCampaignFunctionLibrary::NowTimestamp();
	if (Runner.IsValid())
	{
		Result.StopReason = Runner->GetStopReason();
		Result.Counters = Runner->GetCounters();
		Result.EvaluationBlocks = Runner->GetEvaluationBlocks();
		Result.Training = RLCampaignResults::MakeTrainingSummary(Runner->GetTrainingEpisodeReturns(), Runner->GetTrainingEpisodeSteps());
	}
	if (Result.StopReason.IsEmpty())
	{
		Result.StopReason = Status;
	}
	bFinished = true;
	ReleaseEnvironments();
}

bool FRLNativeRunExecutor::Start(const FRLCampaignRunRequest& Request, FString& OutError)
{
	if (bStarted)
	{
		OutError = TEXT("an executor runs one run");
		return false;
	}
	bStarted = true;
	const FRLExperimentConfig& Config = Request.Experiment.Config;
	Result = FRLCampaignRunResult();
	Result.CampaignId = Request.CampaignId;
	Result.RowName = Request.RowName.ToString();
	Result.RepeatIndex = Request.RepeatIndex;
	Result.Seed = Request.Seed;
	Result.RunName = Request.RunName;
	Result.Experiment = Request.Experiment;
	Result.StartedAt = URLCampaignFunctionLibrary::NowTimestamp();
	Result.bReproducibleStop = !(Config.Stop.MaxWallClockSeconds > 0.0f);

	const bool bEvaluates = !Config.Evaluation.CheckpointSteps.IsEmpty() || Config.Evaluation.bEvaluateAtEnd;
	TrainingEnvironment.Reset(Provider.CreateEnvironment(Config.Environment.ClassPath, OutError));
	if (TrainingEnvironment.IsValid() && bEvaluates)
	{
		EvaluationEnvironment.Reset(Provider.CreateEnvironment(Config.Environment.ClassPath, OutError));
	}
	if (!TrainingEnvironment.IsValid() || (bEvaluates && !EvaluationEnvironment.IsValid()))
	{
		Complete(TEXT("Failed"), OutError);
		return false;
	}

	Runner.Reset(NewObject<URLExperimentRunner>(GetTransientPackage()));
	Runner->SetScratchPrefix(RLCampaignResults::GetCampaignFolder(Request.CampaignId) + TEXT("/") + Request.RunName + TEXT("/_isolation"));
	if (!Runner->Initialize(Config, Request.Seed, TrainingEnvironment.Get(), EvaluationEnvironment.Get(), OutError))
	{
		Complete(TEXT("Failed"), OutError);
		return false;
	}
	const FRLEnvironmentSpec& Spec = Runner->GetEnvironmentSpec();
	Result.ObservationSize = Spec.GetObservationSize();
	Result.ActionKind = Spec.Action.Kind == ERLActionKind::Discrete ? TEXT("Discrete") : TEXT("ContinuousBox");
	Result.ActionSize = Spec.Action.Kind == ERLActionKind::Discrete ? Spec.Action.NumActions : Spec.Action.GetActionDimension();
	return true;
}

void FRLNativeRunExecutor::Advance(double TimeBudgetSeconds)
{
	if (!bStarted || bFinished || !Runner.IsValid())
	{
		return;
	}
	const double Deadline = FPlatformTime::Seconds() + FMath::Max(0.0, TimeBudgetSeconds);
	do
	{
		Runner->RunSteps(1);
	}
	while (!Runner->IsFinished() && FPlatformTime::Seconds() < Deadline);

	if (!Runner->IsFinished())
	{
		return;
	}
	if (Runner->HasFailed())
	{
		Complete(TEXT("Failed"), Runner->GetLastError());
		return;
	}
	const FString ModelPrefix = RLCampaignResults::GetModelPrefix(Result.CampaignId, Result.RunName);
	FString SaveError;
	if (!Runner->SavePolicy(ModelPrefix, SaveError))
	{
		Complete(TEXT("Failed"), TEXT("the final policy could not be saved: ") + SaveError);
		return;
	}
	Result.ModelPrefix = ModelPrefix;
	Complete(TEXT("Completed"), FString());
}

void FRLNativeRunExecutor::Cancel()
{
	if (!bStarted || bFinished)
	{
		return;
	}
	if (Runner.IsValid())
	{
		Runner->RequestStop(TEXT("Cancelled"));
	}
	Complete(TEXT("Cancelled"), FString());
}
