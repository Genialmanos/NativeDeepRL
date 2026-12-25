// Copyright (c) 2026 Génialmanos. See LICENSE.txt.

#pragma once

#include "CoreMinimal.h"
#include "Config/RLPresetEnvelope.h"
#include "Experiment/RLExperimentRunner.h"
#include "RLCampaignResults.generated.h"

/** Summary of the training episodes of one run. */
USTRUCT()
struct NATIVEDEEPRL_API FRLTrainingSummary
{
	GENERATED_BODY()

	UPROPERTY()
	int32 Episodes = 0;

	UPROPERTY()
	double MeanReturn = 0.0;

	UPROPERTY()
	double MeanSteps = 0.0;

	/** Number of final episodes averaged in LastEpisodesMeanReturn (at most 100). */
	UPROPERTY()
	int32 LastEpisodesCount = 0;

	UPROPERTY()
	double LastEpisodesMeanReturn = 0.0;
};

/**
 * Everything one campaign run produced; written as <RunName>.result.json (Experimental tier).
 * Status is "Completed", "Failed" or "Cancelled". A cancelled run is not journaled and has no file.
 */
USTRUCT()
struct NATIVEDEEPRL_API FRLCampaignRunResult
{
	GENERATED_BODY()

	UPROPERTY()
	int32 SchemaVersion = 1;

	UPROPERTY()
	FString CampaignId;

	UPROPERTY()
	FString RowName;

	UPROPERTY()
	int32 RepeatIndex = 0;

	UPROPERTY()
	int32 Seed = 0;

	UPROPERTY()
	FString RunName;

	UPROPERTY()
	FString Status;

	/** Why training stopped: "MaxTotalSteps", "MaxEpisodes", "MaxWallClock", "Failed" or "Cancelled". */
	UPROPERTY()
	FString StopReason;

	/** Reason of a failed run; empty otherwise. */
	UPROPERTY()
	FString Error;

	/** UTC, ISO 8601. */
	UPROPERTY()
	FString StartedAt;

	UPROPERTY()
	FString EndedAt;

	/** False when a wall-clock limit is set: such a run is not reproducible. */
	UPROPERTY()
	bool bReproducibleStop = true;

	/** Prefix of the saved final policy, relative to Saved/Models; empty when nothing was saved. */
	UPROPERTY()
	FString ModelPrefix;

	UPROPERTY()
	int32 ObservationSize = 0;

	/** "Discrete" or "ContinuousBox". */
	UPROPERTY()
	FString ActionKind;

	/** Action count for a discrete environment, action dimension for a continuous one. */
	UPROPERTY()
	int32 ActionSize = 0;

	UPROPERTY()
	FRLRunCounters Counters;

	UPROPERTY()
	FRLTrainingSummary Training;

	UPROPERTY()
	TArray<FRLEvaluationBlock> EvaluationBlocks;

	/** The configuration the run used. */
	UPROPERTY()
	FRLPresetEnvelope Experiment;
};

/**
 * Output files of a native campaign, all under <Project>/Saved and written through the path policy:
 *   Campaigns/<id>/runs/<RunName>.result.json   one per finished run
 *   Campaigns/<id>/summary.csv                  one line per finished run, appended
 *   Campaigns/<id>/outcome.json                 how the campaign ended (written by the engine)
 * JSON files are written under a temporary name and moved.
 */
namespace RLCampaignResults
{
	/** "Campaigns/<CampaignId>", relative to Saved. */
	NATIVEDEEPRL_API FString GetCampaignFolder(const FString& CampaignId);

	/** Relative path of a run's result file under Saved. */
	NATIVEDEEPRL_API FString GetRunResultPath(const FString& CampaignId, const FString& RunName);

	/** Relative path, under Saved, of the file that records how the campaign ended. */
	NATIVEDEEPRL_API FString GetOutcomePath(const FString& CampaignId);

	/** Relative path of the summary file under Saved. */
	NATIVEDEEPRL_API FString GetSummaryPath(const FString& CampaignId);

	/** "Campaigns/<CampaignId>/<RunName>/Agent", relative to Saved/Models. */
	NATIVEDEEPRL_API FString GetModelPrefix(const FString& CampaignId, const FString& RunName);

	NATIVEDEEPRL_API FRLTrainingSummary MakeTrainingSummary(const TArray<float>& EpisodeReturns, const TArray<int32>& EpisodeSteps);

	NATIVEDEEPRL_API bool WriteRunResult(const FRLCampaignRunResult& Result, FString& OutError);

	/** Creates the file with its header when it does not exist, then appends the run's line. */
	NATIVEDEEPRL_API bool AppendSummary(const FRLCampaignRunResult& Result, FString& OutError);

	/** Writes a text file under Saved through a temporary file. Refuses to replace when bMustBeNew. */
	NATIVEDEEPRL_API bool WriteTextFile(const FString& RelativePath, const FString& Text, bool bMustBeNew, FString& OutError);
}
