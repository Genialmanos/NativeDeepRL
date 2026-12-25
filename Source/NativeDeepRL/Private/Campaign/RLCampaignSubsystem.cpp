// Copyright (c) 2026 Génialmanos. See LICENSE.txt.

#include "Campaign/RLCampaignSubsystem.h"

#include "NativeDeepRL.h"
#include "Engine/GameInstance.h"
#include "Engine/World.h"
#include "GameFramework/Actor.h"
#include "HAL/IConsoleManager.h"
#include "Misc/CommandLine.h"
#include "Misc/CoreMisc.h"
#include "RLHeadlessLaunchFunctionLibrary.h"

namespace RLCampaignSubsystemPrivate
{
	/**
	 * Creates environments in the world of a game instance: actors are spawned, other classes are
	 * plain objects. Actors are spawned hidden, with their tick disabled before and after BeginPlay,
	 * so that only the runner steps them once it has taken external control.
	 */
	class FRLWorldEnvironmentProvider : public IRLEnvironmentProvider
	{
	public:
		explicit FRLWorldEnvironmentProvider(UGameInstance* InGameInstance)
			: GameInstance(InGameInstance)
		{
		}

		virtual bool ValidateEnvironmentClass(const FString& ClassPath, FString& OutError) override
		{
			const UClass* Class = ResolveEnvironmentClass(ClassPath, OutError);
			if (!Class)
			{
				return false;
			}
			if (Class->IsChildOf(AActor::StaticClass()) && !GetWorld())
			{
				OutError = FString::Printf(TEXT("environment class \"%s\" is an actor and no game world is loaded"), *ClassPath);
				return false;
			}
			return true;
		}

		virtual UObject* CreateEnvironment(const FString& ClassPath, FString& OutError) override
		{
			UClass* Class = ResolveEnvironmentClass(ClassPath, OutError);
			if (!Class)
			{
				return nullptr;
			}
			if (!Class->IsChildOf(AActor::StaticClass()))
			{
				return NewObject<UObject>(GameInstance.IsValid() ? static_cast<UObject*>(GameInstance.Get()) : GetTransientPackage(), Class);
			}
			UWorld* World = GetWorld();
			if (!World)
			{
				OutError = FString::Printf(TEXT("environment class \"%s\" is an actor and no game world is loaded"), *ClassPath);
				return nullptr;
			}
			AActor* Actor = World->SpawnActorDeferred<AActor>(Class, FTransform::Identity, nullptr, nullptr,
				ESpawnActorCollisionHandlingMethod::AlwaysSpawn);
			if (!Actor)
			{
				OutError = FString::Printf(TEXT("environment class \"%s\" could not be spawned"), *ClassPath);
				return nullptr;
			}
			Actor->SetActorTickEnabled(false);
			Actor->SetActorHiddenInGame(true);
			Actor->FinishSpawning(FTransform::Identity);
			Actor->SetActorTickEnabled(false);
			return Actor;
		}

		virtual void ReleaseEnvironment(UObject* Environment) override
		{
			if (AActor* Actor = Cast<AActor>(Environment))
			{
				if (IsValid(Actor))
				{
					Actor->Destroy();
				}
			}
		}

	private:
		UWorld* GetWorld() const
		{
			return GameInstance.IsValid() ? GameInstance->GetWorld() : nullptr;
		}

		TWeakObjectPtr<UGameInstance> GameInstance;
	};

	URLCampaignSubsystem* RLSubsystemFromWorld(const UWorld* World)
	{
		const UGameInstance* GameInstance = World ? World->GetGameInstance() : nullptr;
		return GameInstance ? GameInstance->GetSubsystem<URLCampaignSubsystem>() : nullptr;
	}

	const TCHAR* RLSubsystemStateName(ERLCampaignState State)
	{
		switch (State)
		{
		case ERLCampaignState::Idle: return TEXT("Idle");
		case ERLCampaignState::Running: return TEXT("Running");
		case ERLCampaignState::Completed: return TEXT("Completed");
		case ERLCampaignState::CompletedWithFailures: return TEXT("CompletedWithFailures");
		case ERLCampaignState::StoppedOnFailure: return TEXT("StoppedOnFailure");
		case ERLCampaignState::Cancelled: return TEXT("Cancelled");
		case ERLCampaignState::Rejected: return TEXT("Rejected");
		case ERLCampaignState::Aborted: return TEXT("Aborted");
		default: return TEXT("Unknown");
		}
	}
}

void URLCampaignSubsystem::Initialize(FSubsystemCollectionBase& Collection)
{
	Super::Initialize(Collection);
	TickHandle = FTSTicker::GetCoreTicker().AddTicker(FTickerDelegate::CreateUObject(this, &URLCampaignSubsystem::Tick));

	// One command-line request per process, and never for a Play-In-Editor session: the editor's own
	// command line is not a request to run a campaign in every game instance it creates.
	static bool bCommandLineConsumed = false;
	if (bCommandLineConsumed || (GIsEditor && !IsRunningGame()))
	{
		return;
	}
	bCommandLineConsumed = true;
	FRLNativeLaunchRequest Request;
	if (!RLNativeHeadlessLaunch::Parse(FCommandLine::Get(), Request))
	{
		return;
	}
	if (!Request.bValid)
	{
		const bool bLegacyConflict = RLNativeHeadlessLaunch::HasLegacySwitch(FCommandLine::Get());
		UE_LOG(LogDeepRL, Error, TEXT("Native campaign request refused: %s"), *Request.Error);
		if (Request.bQuitWhenDone && !bLegacyConflict)
		{
			URLHeadlessLaunchFunctionLibrary::RequestHeadlessExit(FRLCampaignEngine::GetExitCode(ERLCampaignState::Rejected));
		}
		return;
	}
	PendingLaunch = Request;
	bHasPendingLaunch = true;
	bQuitWhenDone = Request.bQuitWhenDone;
	UE_LOG(LogDeepRL, Display, TEXT("Native campaign requested on the command line: %s \"%s\"; it starts when the first world has begun play."),
		Request.bResume ? TEXT("resume") : TEXT("start"), Request.bResume ? *Request.CampaignId : *Request.Source);
}

void URLCampaignSubsystem::Deinitialize()
{
	FTSTicker::GetCoreTicker().RemoveTicker(TickHandle);
	if (Engine.IsValid())
	{
		Engine->Cancel();
	}
	Engine.Reset();
	Provider.Reset();
	Super::Deinitialize();
}

void URLCampaignSubsystem::EnsureEngine()
{
	if (!Provider.IsValid())
	{
		Provider = MakeShared<RLCampaignSubsystemPrivate::FRLWorldEnvironmentProvider>(GetGameInstance());
	}
	if (!Engine.IsValid())
	{
		Engine = MakeShared<FRLCampaignEngine>(*Provider);
	}
}

bool URLCampaignSubsystem::StartCampaign(const FString& DefinitionSource, FString& OutCampaignId, FString& OutError)
{
	EnsureEngine();
	const bool bStarted = Engine->StartFromSource(DefinitionSource, OutCampaignId, OutError);
	// A refused start is reported by the return value, not by the end-of-campaign event.
	bEndReported = !bStarted;
	return bStarted;
}

bool URLCampaignSubsystem::ResumeCampaign(const FString& CampaignId, FString& OutError)
{
	EnsureEngine();
	const bool bResumed = Engine->Resume(CampaignId, OutError);
	bEndReported = !bResumed;
	return bResumed;
}

void URLCampaignSubsystem::CancelCampaign()
{
	if (Engine.IsValid())
	{
		Engine->Cancel();
	}
}

FRLCampaignStatus URLCampaignSubsystem::GetCampaignStatus() const
{
	return Engine.IsValid() ? Engine->GetStatus() : FRLCampaignStatus();
}

bool URLCampaignSubsystem::IsCampaignRunning() const
{
	return Engine.IsValid() && Engine->IsRunning();
}

TArray<FString> URLCampaignSubsystem::ListCampaignSources()
{
	return RLCampaignDefinitionV2::ListSources();
}

TArray<FString> URLCampaignSubsystem::ListResumableCampaigns()
{
	return FRLCampaignEngine::ListResumableCampaigns();
}

void URLCampaignSubsystem::SetSliceSeconds(float InSliceSeconds)
{
	SliceSeconds = FMath::Clamp(InSliceSeconds, 0.0f, 1.0f);
}

void URLCampaignSubsystem::RunPendingLaunch()
{
	bHasPendingLaunch = false;
	FString CampaignId;
	FString Error;
	const bool bOk = PendingLaunch.bResume ? ResumeCampaign(PendingLaunch.CampaignId, Error) : StartCampaign(PendingLaunch.Source, CampaignId, Error);
	if (!bOk)
	{
		UE_LOG(LogDeepRL, Error, TEXT("Native campaign could not start: %s"), *Error);
		if (bQuitWhenDone)
		{
			URLHeadlessLaunchFunctionLibrary::RequestHeadlessExit(FRLCampaignEngine::GetExitCode(ERLCampaignState::Rejected));
		}
	}
}

bool URLCampaignSubsystem::Tick(float DeltaSeconds)
{
	if (bHasPendingLaunch)
	{
		const UGameInstance* GameInstance = GetGameInstance();
		const UWorld* World = GameInstance ? GameInstance->GetWorld() : nullptr;
		if (World && World->HasBegunPlay())
		{
			RunPendingLaunch();
		}
		return true;
	}
	if (!Engine.IsValid())
	{
		return true;
	}
	if (Engine->IsRunning())
	{
		Engine->Advance(SliceSeconds);
	}
	if (!Engine->IsRunning() && !bEndReported)
	{
		bEndReported = true;
		const FRLCampaignStatus& Status = Engine->GetStatus();
		UE_LOG(LogDeepRL, Display, TEXT("Native campaign %s ended: %s (%d of %d run(s), %d failed)."), *Status.CampaignId,
			RLCampaignSubsystemPrivate::RLSubsystemStateName(Status.State), Status.FinishedRuns, Status.TotalRuns, Status.FailedRuns);
		OnCampaignFinished.Broadcast(Status.CampaignId, Status.State);
		if (bQuitWhenDone)
		{
			URLHeadlessLaunchFunctionLibrary::RequestHeadlessExit(FRLCampaignEngine::GetExitCode(Status.State));
		}
	}
	return true;
}

// Console access: the same four operations, for a quick check in a running game or in PIE.
static FAutoConsoleCommandWithWorldAndArgs GRLStartCampaignCommand(
	TEXT("DeepRL.StartCampaign"),
	TEXT("Starts a native campaign: DeepRL.StartCampaign <definition source>."),
	FConsoleCommandWithWorldAndArgsDelegate::CreateLambda([](const TArray<FString>& Args, UWorld* World)
	{
		URLCampaignSubsystem* Subsystem = RLCampaignSubsystemPrivate::RLSubsystemFromWorld(World);
		if (!Subsystem || Args.Num() != 1)
		{
			UE_LOG(LogDeepRL, Display, TEXT("DeepRL.StartCampaign needs a running game and one argument, the definition source."));
			return;
		}
		FString CampaignId;
		FString Error;
		if (Subsystem->StartCampaign(Args[0], CampaignId, Error))
		{
			UE_LOG(LogDeepRL, Display, TEXT("DeepRL.StartCampaign: started %s."), *CampaignId);
		}
		else
		{
			UE_LOG(LogDeepRL, Display, TEXT("DeepRL.StartCampaign: refused: %s"), *Error);
		}
	}));

static FAutoConsoleCommandWithWorldAndArgs GRLResumeCampaignCommand(
	TEXT("DeepRL.ResumeCampaign"),
	TEXT("Resumes an interrupted native campaign: DeepRL.ResumeCampaign <campaign id>."),
	FConsoleCommandWithWorldAndArgsDelegate::CreateLambda([](const TArray<FString>& Args, UWorld* World)
	{
		URLCampaignSubsystem* Subsystem = RLCampaignSubsystemPrivate::RLSubsystemFromWorld(World);
		if (!Subsystem || Args.Num() != 1)
		{
			UE_LOG(LogDeepRL, Display, TEXT("DeepRL.ResumeCampaign needs a running game and one argument, the campaign id."));
			return;
		}
		FString Error;
		if (Subsystem->ResumeCampaign(Args[0], Error))
		{
			UE_LOG(LogDeepRL, Display, TEXT("DeepRL.ResumeCampaign: resumed %s."), *Args[0]);
		}
		else
		{
			UE_LOG(LogDeepRL, Display, TEXT("DeepRL.ResumeCampaign: refused: %s"), *Error);
		}
	}));

static FAutoConsoleCommandWithWorldAndArgs GRLCancelCampaignCommand(
	TEXT("DeepRL.CancelCampaign"),
	TEXT("Cancels the running native campaign."),
	FConsoleCommandWithWorldAndArgsDelegate::CreateLambda([](const TArray<FString>& Args, UWorld* World)
	{
		if (URLCampaignSubsystem* Subsystem = RLCampaignSubsystemPrivate::RLSubsystemFromWorld(World))
		{
			Subsystem->CancelCampaign();
		}
	}));

static FAutoConsoleCommandWithWorldAndArgs GRLCampaignStatusCommand(
	TEXT("DeepRL.CampaignStatus"),
	TEXT("Prints the state of the native campaign and the sources and interrupted campaigns this build can see."),
	FConsoleCommandWithWorldAndArgsDelegate::CreateLambda([](const TArray<FString>& Args, UWorld* World)
	{
		if (const URLCampaignSubsystem* Subsystem = RLCampaignSubsystemPrivate::RLSubsystemFromWorld(World))
		{
			const FRLCampaignStatus Status = Subsystem->GetCampaignStatus();
			UE_LOG(LogDeepRL, Display, TEXT("DeepRL.CampaignStatus: %s id=\"%s\" runs=%d/%d failed=%d current=%s repeat=%d seed=%d error=\"%s\""),
				RLCampaignSubsystemPrivate::RLSubsystemStateName(Status.State), *Status.CampaignId, Status.FinishedRuns, Status.TotalRuns,
				Status.FailedRuns, *Status.CurrentRow.ToString(), Status.CurrentRepeat, Status.CurrentSeed, *Status.LastError);
		}
		for (const FString& Source : URLCampaignSubsystem::ListCampaignSources())
		{
			UE_LOG(LogDeepRL, Display, TEXT("DeepRL.CampaignStatus: source \"%s\""), *Source);
		}
		for (const FString& CampaignId : URLCampaignSubsystem::ListResumableCampaigns())
		{
			UE_LOG(LogDeepRL, Display, TEXT("DeepRL.CampaignStatus: resumable \"%s\""), *CampaignId);
		}
	}));
