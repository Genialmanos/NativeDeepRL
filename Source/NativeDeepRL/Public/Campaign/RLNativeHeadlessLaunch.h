// Copyright (c) 2026 Génialmanos. See LICENSE.txt.

#pragma once

#include "CoreMinimal.h"

/**
 * A native campaign asked for on the command line (Experimental tier).
 *
 *   -DeepRLCampaign=<source>     start a campaign; the source forms of RLCampaignDefinitionV2::ResolveSource
 *   -DeepRLResume=<campaign id>  continue an interrupted campaign from its snapshot and journal
 *   -DeepRLQuitWhenDone          end the process when the campaign ends, with the exit code of its outcome
 *   -DeepRLEngine=native         optional; any other value is refused
 *
 * These switches do not overlap with those of the Grid World campaigns (-RLCampaign=, -RLResume=,
 * -RLQuitWhenDone): the engine's switch search only matches a name that starts after a character
 * that is neither a letter nor a digit. When a Grid World switch is present as well, the native
 * request is refused and the Grid World path behaves as if the native switches were absent.
 */
struct NATIVEDEEPRL_API FRLNativeLaunchRequest
{
	/** A native switch was present. */
	bool bRequested = false;

	/** The request can be executed; when false Error says why. */
	bool bValid = false;

	bool bResume = false;
	bool bQuitWhenDone = false;

	/** Value of -DeepRLCampaign=. */
	FString Source;

	/** Value of -DeepRLResume=. */
	FString CampaignId;

	FString Error;
};

namespace RLNativeHeadlessLaunch
{
	/** Reads the switches from a command line. Returns Request.bRequested. Has no side effect. */
	NATIVEDEEPRL_API bool Parse(const TCHAR* CommandLine, FRLNativeLaunchRequest& OutRequest);

	/** True when the command line holds a switch of the Grid World campaign path. */
	NATIVEDEEPRL_API bool HasLegacySwitch(const TCHAR* CommandLine);
}
