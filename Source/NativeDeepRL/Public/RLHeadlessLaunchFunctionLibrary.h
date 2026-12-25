// Copyright (c) 2026 Génialmanos. See LICENSE.txt.

#pragma once

#include "CoreMinimal.h"
#include "Kismet/BlueprintFunctionLibrary.h"
#include "RLCampaignFunctionLibrary.h"
#include "RLHeadlessLaunchFunctionLibrary.generated.h"

class UDataTable;

/** A campaign launch asked for on the command line. Empty when no switch was supplied. */
USTRUCT(BlueprintType)
struct FRLHeadlessLaunchRequest
{
	GENERATED_BODY()

	/** True when -RLCampaign= or -RLResume= was present on the command line. */
	UPROPERTY(BlueprintReadOnly, Category="RL Headless") bool bRequested = false;

	/** Source exactly as ListCampaignSources reports it, once resolved. */
	UPROPERTY(BlueprintReadOnly, Category="RL Headless") FString Source;

	/** Raw text given to -RLCampaign=, kept for error messages. */
	UPROPERTY(BlueprintReadOnly, Category="RL Headless") FString RequestedSource;

	/** Label for the campaign id. Defaults to the source file stem. */
	UPROPERTY(BlueprintReadOnly, Category="RL Headless") FString Label;

	/** Campaign id given to -RLResume=. Empty for a fresh session. */
	UPROPERTY(BlueprintReadOnly, Category="RL Headless") FString ResumeCampaignId;

	/** True when -RLResume= was supplied. */
	UPROPERTY(BlueprintReadOnly, Category="RL Headless") bool bResume = false;

	/** True when -RLQuitWhenDone was supplied, so the runner can request exit. */
	UPROPERTY(BlueprintReadOnly, Category="RL Headless") bool bQuitWhenDone = false;
};

/**
 * Command-line entry point for running a campaign without the menu.
 *
 * The orchestration itself stays in Blueprint: this library only reads the switches, resolves the
 * source against ListCampaignSources and performs the load/start pair the menu button performs, so
 * a headless build has the same table, row names, repeat counts and campaign id to work from.
 *
 * Usage:
 *   UnrealGame ... -RLCampaign="CSV/DT_RLCampaign_DQL_full_v3.csv" -RLQuitWhenDone
 *   UnrealGame ... -RLResume=DQL_campaign_ABC123 -RLCampaign="CSV/DT_RLCampaign_DQL_full_v3.csv"
 *
 * The source argument is matched leniently: the "CSV/" prefix and the ".csv" extension are optional
 * and matching is case-insensitive, so -RLCampaign=DT_RLCampaign_DQL_full_v3 resolves as well.
 */
UCLASS()
class NATIVEDEEPRL_API URLHeadlessLaunchFunctionLibrary : public UBlueprintFunctionLibrary
{
	GENERATED_BODY()

public:
	/** Reads the switches. Returns false and leaves OutRequest empty when none were supplied. */
	UFUNCTION(BlueprintCallable, Category="RL Headless")
	static bool GetHeadlessLaunchRequest(FRLHeadlessLaunchRequest& OutRequest);

	/**
	 * Same as GetHeadlessLaunchRequest, but answers true only on its first call in a process.
	 *
	 * The auto-start hook runs on menu construction, and the menu is rebuilt between campaign
	 * runs; without this guard every rebuild would start another campaign on top of the running
	 * one. Diagnostics keep using GetHeadlessLaunchRequest, which stays free of side effects.
	 */
	UFUNCTION(BlueprintCallable, Category="RL Headless")
	static bool ConsumeHeadlessLaunchRequest(FRLHeadlessLaunchRequest& OutRequest);

	/**
	 * Matches Requested against ListCampaignSources.
	 * Accepts the exact listed string, a bare file name, and a name without its extension.
	 */
	UFUNCTION(BlueprintCallable, Category="RL Headless")
	static bool ResolveCampaignSource(const FString& Requested, FString& OutSource, FString& OutError);

	/**
	 * Reads the command line, resolves the source and performs LoadCampaignSource followed by
	 * StartCampaignSession, or ResumeCampaignSession when -RLResume= was supplied.
	 *
	 * The outputs are exactly what the menu path produces, so the runner consumes them unchanged.
	 * OutRemaining is the number of runs still to execute; it equals the total for a fresh session.
	 */
	UFUNCTION(BlueprintCallable, Category="RL Headless")
	static bool PrepareHeadlessCampaign(
		const UDataTable* SchemaTable,
		UDataTable*& OutTable,
		TArray<FName>& OutRowNames,
		TArray<int32>& OutRepeatCounts,
		FString& OutCampaignId,
		int32& OutRemaining,
		FRLHeadlessLaunchRequest& OutRequest,
		FString& OutError);

	/** True when this process has no interactive user: unattended, a commandlet, or a dedicated server. */
	UFUNCTION(BlueprintPure, Category="RL Headless")
	static bool IsHeadlessRun();

	/** Ends the process with the given code. Intended for -RLQuitWhenDone once a campaign finishes. */
	UFUNCTION(BlueprintCallable, Category="RL Headless")
	static void RequestHeadlessExit(int32 ExitCode = 0);
};
