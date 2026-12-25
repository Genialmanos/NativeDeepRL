// Copyright (c) 2026 Génialmanos. See LICENSE.txt.

#include "Campaign/RLNativeHeadlessLaunch.h"

#include "Misc/Parse.h"

namespace RLNativeHeadlessLaunchPrivate
{
	FString RLNativeLaunchClean(const FString& Value)
	{
		FString Out = Value.TrimStartAndEnd();
		Out.RemoveFromStart(TEXT("\""));
		Out.RemoveFromEnd(TEXT("\""));
		Out.TrimStartAndEndInline();
		// A switch given without a value makes the engine's parser return the next switch as the value.
		// No source or identifier starts with '-', so such a value means "missing".
		return Out.StartsWith(TEXT("-")) ? FString() : Out;
	}
}

bool RLNativeHeadlessLaunch::HasLegacySwitch(const TCHAR* CommandLine)
{
	// The same searches as URLHeadlessLaunchFunctionLibrary::GetHeadlessLaunchRequest.
	FString Ignored;
	return FParse::Value(CommandLine, TEXT("RLCampaign="), Ignored) || FParse::Value(CommandLine, TEXT("RLResume="), Ignored);
}

bool RLNativeHeadlessLaunch::Parse(const TCHAR* CommandLine, FRLNativeLaunchRequest& OutRequest)
{
	using namespace RLNativeHeadlessLaunchPrivate;
	OutRequest = FRLNativeLaunchRequest();
	if (!CommandLine)
	{
		return false;
	}
	FString Source;
	FString Resume;
	FString EngineName;
	const bool bHasSource = FParse::Value(CommandLine, TEXT("DeepRLCampaign="), Source);
	const bool bHasResume = FParse::Value(CommandLine, TEXT("DeepRLResume="), Resume);
	const bool bHasEngine = FParse::Value(CommandLine, TEXT("DeepRLEngine="), EngineName);
	OutRequest.bQuitWhenDone = FParse::Param(CommandLine, TEXT("DeepRLQuitWhenDone"));
	if (!bHasSource && !bHasResume)
	{
		// The engine name and the quit switch alone ask for nothing.
		OutRequest.bQuitWhenDone = false;
		return false;
	}

	OutRequest.bRequested = true;
	OutRequest.Source = RLNativeLaunchClean(Source);
	OutRequest.CampaignId = RLNativeLaunchClean(Resume);
	OutRequest.bResume = bHasResume;
	if (HasLegacySwitch(CommandLine))
	{
		OutRequest.Error = TEXT("a Grid World campaign switch (-RLCampaign= or -RLResume=) is also present; the native request is ignored");
	}
	else if (bHasEngine && !RLNativeLaunchClean(EngineName).Equals(TEXT("native"), ESearchCase::IgnoreCase))
	{
		OutRequest.Error = FString::Printf(TEXT("-DeepRLEngine=%s is not supported; the only engine is \"native\""), *RLNativeLaunchClean(EngineName));
	}
	else if (bHasSource && bHasResume)
	{
		OutRequest.Error = TEXT("give either -DeepRLCampaign= or -DeepRLResume=, not both: a resume uses the campaign's own snapshot");
	}
	else if (bHasResume ? OutRequest.CampaignId.IsEmpty() : OutRequest.Source.IsEmpty())
	{
		OutRequest.Error = bHasResume ? TEXT("-DeepRLResume= needs a campaign identifier") : TEXT("-DeepRLCampaign= needs a definition source");
	}
	else
	{
		OutRequest.bValid = true;
	}
	return true;
}
