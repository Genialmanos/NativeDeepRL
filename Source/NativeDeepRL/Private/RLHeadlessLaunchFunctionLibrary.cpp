// Copyright (c) 2026 Génialmanos. See LICENSE.txt.

#include "RLHeadlessLaunchFunctionLibrary.h"

#include "NativeDeepRL.h"
#include "Engine/DataTable.h"
#include "HAL/IConsoleManager.h"
#include "HAL/PlatformMisc.h"
#include "Misc/App.h"
#include "Misc/CommandLine.h"
#include "Misc/Parse.h"
#include "Misc/Paths.h"
#include "RLCampaignDefinitionFunctionLibrary.h"

namespace DeepRLHeadless
{
	/** Strips the surrounding quotes FParse leaves on values that contained spaces. */
	FString Clean(const FString& In)
	{
		FString Out = In.TrimStartAndEnd();
		Out.RemoveFromStart(TEXT("\""));
		Out.RemoveFromEnd(TEXT("\""));
		return Out.TrimStartAndEnd();
	}

	/** "CSV/DT_Foo.csv" -> "DT_Foo". Used to name a session when no label was supplied. */
	FString StemOf(const FString& Source)
	{
		FString Stem = Source;
		Stem.RemoveFromStart(TEXT("CSV/"));
		Stem.RemoveFromStart(TEXT("Saved/"));
		return FPaths::GetBaseFilename(Stem);
	}

	/** Comparison key: prefix and extension are optional, matching is case-insensitive. */
	FString Key(const FString& Value)
	{
		return StemOf(Value).ToLower();
	}
}

bool URLHeadlessLaunchFunctionLibrary::GetHeadlessLaunchRequest(FRLHeadlessLaunchRequest& OutRequest)
{
	OutRequest = FRLHeadlessLaunchRequest();

	const TCHAR* CommandLine = FCommandLine::Get();
	FString Source, Resume, Label;
	const bool bHasSource = FParse::Value(CommandLine, TEXT("RLCampaign="), Source);
	const bool bHasResume = FParse::Value(CommandLine, TEXT("RLResume="), Resume);
	if (!bHasSource && !bHasResume)
	{
		return false;
	}

	OutRequest.bRequested = true;
	OutRequest.RequestedSource = DeepRLHeadless::Clean(Source);
	OutRequest.ResumeCampaignId = DeepRLHeadless::Clean(Resume);
	OutRequest.bResume = !OutRequest.ResumeCampaignId.IsEmpty();
	OutRequest.bQuitWhenDone = FParse::Param(CommandLine, TEXT("RLQuitWhenDone"));

	if (FParse::Value(CommandLine, TEXT("RLLabel="), Label))
	{
		OutRequest.Label = DeepRLHeadless::Clean(Label);
	}
	if (OutRequest.Label.IsEmpty() && !OutRequest.RequestedSource.IsEmpty())
	{
		OutRequest.Label = DeepRLHeadless::StemOf(OutRequest.RequestedSource);
	}
	return true;
}

bool URLHeadlessLaunchFunctionLibrary::ConsumeHeadlessLaunchRequest(FRLHeadlessLaunchRequest& OutRequest)
{
	// Process-wide, deliberately not reset: one launch request means one campaign.
	static bool bAlreadyConsumed = false;

	if (bAlreadyConsumed)
	{
		OutRequest = FRLHeadlessLaunchRequest();
		return false;
	}
	if (!GetHeadlessLaunchRequest(OutRequest))
	{
		return false;
	}

	bAlreadyConsumed = true;
	UE_LOG(LogDeepRL, Log, TEXT("Headless launch request consumed; later menu rebuilds are ignored."));
	return true;
}

bool URLHeadlessLaunchFunctionLibrary::ResolveCampaignSource(
	const FString& Requested, FString& OutSource, FString& OutError)
{
	OutSource.Reset();
	OutError.Reset();

	const FString Wanted = DeepRLHeadless::Clean(Requested);
	if (Wanted.IsEmpty())
	{
		OutError = TEXT("No campaign source was supplied. Use -RLCampaign=<source>.");
		return false;
	}

	const TArray<FString> Sources = URLCampaignDefinitionFunctionLibrary::ListCampaignSources();

	// An exact listed name wins outright, so an unambiguous request never depends on the loose match.
	for (const FString& Candidate : Sources)
	{
		if (Candidate.Equals(Wanted, ESearchCase::IgnoreCase))
		{
			OutSource = Candidate;
			return true;
		}
	}

	const FString WantedKey = DeepRLHeadless::Key(Wanted);
	TArray<FString> Matches;
	for (const FString& Candidate : Sources)
	{
		if (DeepRLHeadless::Key(Candidate) == WantedKey)
		{
			Matches.Add(Candidate);
		}
	}

	if (Matches.Num() == 1)
	{
		OutSource = Matches[0];
		return true;
	}
	if (Matches.Num() > 1)
	{
		// A CSV preset and a saved definition can share a stem; the caller must then be explicit.
		OutError = FString::Printf(
			TEXT("Campaign source \"%s\" is ambiguous (%d matches). Give the listed name, for example \"%s\"."),
			*Wanted, Matches.Num(), *Matches[0]);
		return false;
	}

	OutError = FString::Printf(TEXT("Unknown campaign source \"%s\". Available: %s"),
		*Wanted, *FString::Join(Sources, TEXT(", ")));
	return false;
}

bool URLHeadlessLaunchFunctionLibrary::PrepareHeadlessCampaign(
	const UDataTable* SchemaTable,
	UDataTable*& OutTable,
	TArray<FName>& OutRowNames,
	TArray<int32>& OutRepeatCounts,
	FString& OutCampaignId,
	int32& OutRemaining,
	FRLHeadlessLaunchRequest& OutRequest,
	FString& OutError)
{
	OutTable = nullptr;
	OutRowNames.Reset();
	OutRepeatCounts.Reset();
	OutCampaignId.Reset();
	OutRemaining = 0;
	OutError.Reset();

	if (!GetHeadlessLaunchRequest(OutRequest))
	{
		OutError = TEXT("No -RLCampaign= or -RLResume= switch on the command line.");
		return false;
	}
	if (!SchemaTable)
	{
		OutError = TEXT("A schema DataTable is required to read campaign rows.");
		return false;
	}

	// Resuming still needs the original source: the journal stores progress, not the row definitions.
	if (!OutRequest.RequestedSource.IsEmpty()
		&& !ResolveCampaignSource(OutRequest.RequestedSource, OutRequest.Source, OutError))
	{
		return false;
	}

	if (OutRequest.bResume)
	{
		if (OutRequest.Source.IsEmpty())
		{
			OutError = TEXT("-RLResume= also requires -RLCampaign= naming the original source.");
			return false;
		}

		TArray<FRLCampaignProgressEntry> Progress;
		if (!URLCampaignDefinitionFunctionLibrary::ResumeCampaignSession(
				OutRequest.ResumeCampaignId, OutRequest.Source, SchemaTable,
				OutTable, OutRowNames, OutRepeatCounts, Progress, OutRemaining, OutError))
		{
			return false;
		}
		OutCampaignId = OutRequest.ResumeCampaignId;
		UE_LOG(LogDeepRL, Log,
			TEXT("Headless resume: campaign %s from %s, %d run(s) remaining."),
			*OutCampaignId, *OutRequest.Source, OutRemaining);
		return true;
	}

	if (!URLCampaignDefinitionFunctionLibrary::LoadCampaignSource(
			OutRequest.Source, SchemaTable, OutTable, OutRowNames, OutRepeatCounts, OutError))
	{
		return false;
	}
	if (!URLCampaignDefinitionFunctionLibrary::StartCampaignSession(
			OutTable, OutRowNames, OutRequest.Label, OutCampaignId, OutError))
	{
		OutTable = nullptr;
		OutRowNames.Reset();
		OutRepeatCounts.Reset();
		return false;
	}

	OutRemaining = URLCampaignFunctionLibrary::CountCampaignRuns(OutRepeatCounts);
	UE_LOG(LogDeepRL, Log,
		TEXT("Headless launch: campaign %s from %s, %d row(s), %d run(s)."),
		*OutCampaignId, *OutRequest.Source, OutRowNames.Num(), OutRemaining);
	return true;
}

bool URLHeadlessLaunchFunctionLibrary::IsHeadlessRun()
{
	return FApp::IsUnattended() || IsRunningCommandlet() || IsRunningDedicatedServer();
}

void URLHeadlessLaunchFunctionLibrary::RequestHeadlessExit(int32 ExitCode)
{
	UE_LOG(LogDeepRL, Log, TEXT("Headless exit requested with code %d."), ExitCode);
	FPlatformMisc::RequestExitWithStatus(/*Force*/ false, static_cast<uint8>(ExitCode));
}

// Diagnostics for headless bring-up: shows what the process parsed and what it could launch.
// Self-registering, so no module startup code has to change.
static FAutoConsoleCommand GRLHeadlessInfoCommand(
	TEXT("RL.HeadlessInfo"),
	TEXT("Prints the parsed -RLCampaign request and the campaign sources this build can see."),
	FConsoleCommandDelegate::CreateLambda([]()
	{
		FRLHeadlessLaunchRequest Request;
		if (URLHeadlessLaunchFunctionLibrary::GetHeadlessLaunchRequest(Request))
		{
			UE_LOG(LogDeepRL, Display,
				TEXT("RL.HeadlessInfo: requested=\"%s\" label=\"%s\" resume=\"%s\" quitWhenDone=%s"),
				*Request.RequestedSource, *Request.Label, *Request.ResumeCampaignId,
				Request.bQuitWhenDone ? TEXT("true") : TEXT("false"));

			FString Resolved, Error;
			if (URLHeadlessLaunchFunctionLibrary::ResolveCampaignSource(Request.RequestedSource, Resolved, Error))
			{
				UE_LOG(LogDeepRL, Display, TEXT("RL.HeadlessInfo: resolves to \"%s\""), *Resolved);
			}
			else
			{
				UE_LOG(LogDeepRL, Warning, TEXT("RL.HeadlessInfo: %s"), *Error);
			}
		}
		else
		{
			UE_LOG(LogDeepRL, Display, TEXT("RL.HeadlessInfo: no -RLCampaign= or -RLResume= switch."));
		}

		UE_LOG(LogDeepRL, Display, TEXT("RL.HeadlessInfo: headless=%s"),
			URLHeadlessLaunchFunctionLibrary::IsHeadlessRun() ? TEXT("true") : TEXT("false"));
		for (const FString& Source : URLCampaignDefinitionFunctionLibrary::ListCampaignSources())
		{
			UE_LOG(LogDeepRL, Display, TEXT("RL.HeadlessInfo: source \"%s\""), *Source);
		}
	}));
