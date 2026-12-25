// Copyright (c) 2026 Génialmanos. See LICENSE.txt.

#pragma once

#include "CoreMinimal.h"
#include "Kismet/BlueprintFunctionLibrary.h"
#include "RLCampaignFunctionLibrary.h"
#include "RLCampaignDefinitionFunctionLibrary.generated.h"

class UDataTable;

USTRUCT(BlueprintType)
struct FRLCampaignQueueEntry
{
	GENERATED_BODY()
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category="Campaign") FString PresetFile;
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category="Campaign") int32 RepeatCount = 1;
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category="Campaign") int32 SeedStart = 12345;
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category="Campaign") int32 SeedStep = 1;
};

USTRUCT(BlueprintType)
struct FRLDurationEstimate
{
	GENERATED_BODY()
	UPROPERTY(BlueprintReadOnly, Category="Duration") FString Label;
	UPROPERTY(BlueprintReadOnly, Category="Duration") double Seconds = 0;
	UPROPERTY(BlueprintReadOnly, Category="Duration") double BudgetSteps = 0;
	UPROPERTY(BlueprintReadOnly, Category="Duration") bool Bounded = false;
	UPROPERTY(BlueprintReadOnly, Category="Duration") bool Calibrated = false;
};

/** Explicit-data campaign definitions and persistence. No actor discovery or Blueprint state mutation. */
UCLASS()
class NATIVEDEEPRL_API URLCampaignDefinitionFunctionLibrary : public UBlueprintFunctionLibrary
{
	GENERATED_BODY()
public:
	/** CSV files in Project/CampaignPresets, saved definitions, and the supplied built-in table option. */
	UFUNCTION(BlueprintCallable, Category="Campaign Definition")
	static TArray<FString> ListCampaignSources();

	/** Text inputs retain exact int32 seeds; floating-point spin boxes would round large seeds. */
	UFUNCTION(BlueprintCallable, Category="Campaign Definition")
	static bool ParseCampaignQueueEntry(const FString& PresetFile, const FString& Repeats,
		const FString& SeedStart, const FString& SeedStep, FRLCampaignQueueEntry& Entry, FString& Error);

	UFUNCTION(BlueprintCallable, Category="Campaign Definition")
	static bool BuildPresetCampaign(const TArray<FRLCampaignQueueEntry>& Entries, const UDataTable* SchemaTable,
		UDataTable*& Table, TArray<FName>& RowNames, TArray<int32>& RepeatCounts, FString& Error);

	/** CSV import targets a transient table with the explicitly supplied row schema, never an asset. */
	UFUNCTION(BlueprintCallable, Category="Campaign Definition")
	static bool LoadCampaignSource(const FString& Source, const UDataTable* SchemaTable,
		UDataTable*& Table, TArray<FName>& RowNames, TArray<int32>& RepeatCounts, FString& Error);

	UFUNCTION(BlueprintCallable, Category="Campaign Definition")
	static bool SaveCampaignDefinition(const UDataTable* Table, const TArray<FName>& RowNames,
		const FString& Label, FString& SavedSource, FString& Error);

	/** Writes the immutable snapshot before creating the progress journal. All new identities include a GUID. */
	UFUNCTION(BlueprintCallable, Category="Campaign Definition")
	static bool StartCampaignSession(const UDataTable* Table, const TArray<FName>& RowNames,
		const FString& Label, FString& CampaignId, FString& Error);

	/** Unique attempt name fits the existing log-name limit, including large repeat/seed values. */
	UFUNCTION(BlueprintCallable, Category="Campaign Definition")
	static FString MakeCampaignRunIdentity(const FString& CampaignId, FName RowName, int32 RepeatIndex, int32 Seed);

	/** Legacy journals require an explicitly selected original CSV; completed row/seed identities must match. */
	UFUNCTION(BlueprintCallable, Category="Campaign Definition")
	static bool ResumeCampaignSession(const FString& CampaignId, const FString& OriginalSource,
		const UDataTable* SchemaTable, UDataTable*& Table, TArray<FName>& RowNames,
		TArray<int32>& RepeatCounts, TArray<FRLCampaignProgressEntry>& Progress, int32& Remaining, FString& Error);

	/** Budget estimate includes ordinary evaluations and hard-map episodes. Unbounded criteria stay explicit. */
	UFUNCTION(BlueprintCallable, Category="Campaign Duration")
	static FRLDurationEstimate EstimateExperimentDuration(const FString& ConfigJson, bool HardMaps, int32 HardMapCount);

	UFUNCTION(BlueprintCallable, Category="Campaign Duration")
	static FRLDurationEstimate EstimateCampaignDuration(const UDataTable* Table, const TArray<FName>& RowNames,
		bool HardMaps, int32 HardMapCount);

	/** A bounded sample is supplied by the runner. Only duration calibration data is written. */
	UFUNCTION(BlueprintCallable, Category="Campaign Duration")
	static bool RecordDurationSample(const FString& ConfigJson, int32 ActualSteps, double ElapsedSeconds);

	// Explicit JSON validation entry point for tests and tools; no user-defined-struct migration.
	static bool ValidatePresetJson(const FString& Json, FString& Error);
};
