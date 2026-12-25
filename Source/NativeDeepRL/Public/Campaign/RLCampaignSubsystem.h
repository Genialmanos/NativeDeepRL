// Copyright (c) 2026 Génialmanos. See LICENSE.txt.

#pragma once

#include "CoreMinimal.h"
#include "Campaign/RLCampaignEngine.h"
#include "Campaign/RLNativeHeadlessLaunch.h"
#include "Containers/Ticker.h"
#include "Subsystems/GameInstanceSubsystem.h"
#include "RLCampaignSubsystem.generated.h"

DECLARE_DYNAMIC_MULTICAST_DELEGATE_TwoParams(FRLCampaignFinishedSignature, const FString&, CampaignId, ERLCampaignState, State);

/**
 * Runs native campaigns in a game: from Blueprint, from the console, or from the command line of a
 * headless process (Experimental tier).
 *
 * The subsystem owns one campaign engine and advances it from the game thread for a bounded time
 * each frame, so the game keeps ticking. Environments named by a campaign row are created in the
 * world that is loaded: an actor class is spawned hidden with its tick disabled, any other class is
 * created as a plain object. No map is opened and no placed actor is needed.
 *
 * Command line (see RLNativeHeadlessLaunch.h): the campaign starts once the first world has begun
 * play. With -DeepRLQuitWhenDone the process ends with: 0 every run completed; 2 the definition or
 * the resume was refused and nothing started; 3 finished with at least one failed run; 4 stopped on
 * the first failed run; 5 cancelled; 6 a result or journal file could not be written.
 *
 * Console: DeepRL.StartCampaign <source>, DeepRL.ResumeCampaign <id>, DeepRL.CancelCampaign,
 * DeepRL.CampaignStatus.
 *
 * The Grid World campaigns of the demo content do not go through this subsystem and are not
 * affected by it.
 */
UCLASS()
class NATIVEDEEPRL_API URLCampaignSubsystem : public UGameInstanceSubsystem
{
	GENERATED_BODY()

public:
	virtual void Initialize(FSubsystemCollectionBase& Collection) override;
	virtual void Deinitialize() override;

	/**
	 * Starts the campaign of a definition source: "Project/<path>.json", "Saved/<path>.json", or a file
	 * name looked up in Project/CampaignPresets and Saved/CampaignDefinitions.
	 * @return False with OutError set when the definition is refused or a campaign is already running.
	 */
	UFUNCTION(BlueprintCallable, Category = "Experimental|RL|Campaign", meta = (DisplayName = "Start Native Campaign"))
	bool StartCampaign(const FString& DefinitionSource, FString& OutCampaignId, FString& OutError);

	/** Continues an interrupted campaign; completed runs are kept and the interrupted run restarts. */
	UFUNCTION(BlueprintCallable, Category = "Experimental|RL|Campaign", meta = (DisplayName = "Resume Native Campaign"))
	bool ResumeCampaign(const FString& CampaignId, FString& OutError);

	/** Stops the running campaign; the run in progress is dropped and can be replayed by a resume. */
	UFUNCTION(BlueprintCallable, Category = "Experimental|RL|Campaign", meta = (DisplayName = "Cancel Native Campaign"))
	void CancelCampaign();

	UFUNCTION(BlueprintPure, Category = "Experimental|RL|Campaign", meta = (DisplayName = "Get Native Campaign Status"))
	FRLCampaignStatus GetCampaignStatus() const;

	UFUNCTION(BlueprintPure, Category = "Experimental|RL|Campaign", meta = (DisplayName = "Is Native Campaign Running"))
	bool IsCampaignRunning() const;

	/** Definition files this build can see, in the form StartCampaign accepts. */
	UFUNCTION(BlueprintCallable, Category = "Experimental|RL|Campaign", meta = (DisplayName = "List Native Campaign Sources"))
	static TArray<FString> ListCampaignSources();

	/** Identifiers of interrupted native campaigns. */
	UFUNCTION(BlueprintCallable, Category = "Experimental|RL|Campaign", meta = (DisplayName = "List Resumable Native Campaigns"))
	static TArray<FString> ListResumableCampaigns();

	/** Wall time spent on the campaign each frame, in seconds; at least one training step is always made. */
	UFUNCTION(BlueprintCallable, Category = "Experimental|RL|Campaign")
	void SetSliceSeconds(float InSliceSeconds);

	/** Fired once when a campaign ends, whatever its outcome. */
	UPROPERTY(BlueprintAssignable, Category = "Experimental|RL|Campaign")
	FRLCampaignFinishedSignature OnCampaignFinished;

private:
	bool Tick(float DeltaSeconds);
	void EnsureEngine();
	void RunPendingLaunch();

	TSharedPtr<IRLEnvironmentProvider> Provider;
	TSharedPtr<FRLCampaignEngine> Engine;
	FTSTicker::FDelegateHandle TickHandle;
	FRLNativeLaunchRequest PendingLaunch;
	float SliceSeconds = 0.02f;
	bool bHasPendingLaunch = false;
	bool bQuitWhenDone = false;
	/** The end of the current campaign was already broadcast. */
	bool bEndReported = true;
};
