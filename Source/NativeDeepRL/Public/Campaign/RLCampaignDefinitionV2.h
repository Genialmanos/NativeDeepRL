// Copyright (c) 2026 Génialmanos. See LICENSE.txt.

#pragma once

#include "CoreMinimal.h"
#include "Config/RLPresetEnvelope.h"
#include "IO/RLPathPolicy.h"
#include "RLCampaignDefinitionV2.generated.h"

/**
 * Native campaign definition, schema version 2 (Experimental tier).
 *
 * A campaign is an ordered list of rows; each row runs one experiment configuration RepeatCount
 * times with the seeds SeedStart + SeedStep * repeat. Schema version 1 is the Grid World campaign
 * of the demo content (User Defined Struct rows); it is read by URLCampaignDefinitionFunctionLibrary
 * and is not affected by this file.
 *
 *     { "schemaVersion": 2, "name": "smoke", "onRunFailure": "Continue",
 *       "rows": [ { "name": "sac", "repeatCount": 3, "seedStart": 4444, "seedStep": 1111,
 *                   "experiment": { "schemaVersion": 1, "config": { ... } } } ] }
 *
 * The reading policy is that of the experiment envelope: unknown fields are errors, missing fields
 * take their defaults, a newer schema version is refused, and every problem is reported.
 */

UENUM(BlueprintType)
enum class ERLCampaignFailurePolicy : uint8
{
	/** A failed run is journaled as Failed and the campaign goes on with the next run. */
	Continue UMETA(DisplayName = "Continue"),
	/** The campaign stops after the first failed run. */
	Stop UMETA(DisplayName = "Stop"),
};

USTRUCT(BlueprintType)
struct NATIVEDEEPRL_API FRLCampaignRow
{
	GENERATED_BODY()

	/** Unique in the campaign, without regard to case: letters, digits, '_' and '-', at most 64. */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Experimental|RL|Campaign")
	FString Name;

	/** A disabled row is validated but not run. */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Experimental|RL|Campaign")
	bool bEnabled = true;

	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Experimental|RL|Campaign", meta = (ClampMin = "1"))
	int32 RepeatCount = 1;

	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Experimental|RL|Campaign", meta = (ClampMin = "0"))
	int32 SeedStart = 12345;

	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Experimental|RL|Campaign", meta = (ClampMin = "0"))
	int32 SeedStep = 1;

	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Experimental|RL|Campaign")
	FRLPresetEnvelope Experiment;
};

USTRUCT(BlueprintType)
struct NATIVEDEEPRL_API FRLCampaignDefinition
{
	GENERATED_BODY()

	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Experimental|RL|Campaign")
	int32 SchemaVersion = 2;

	/** Free label, used to build the campaign identifier. */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Experimental|RL|Campaign")
	FString Name;

	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Experimental|RL|Campaign")
	ERLCampaignFailurePolicy OnRunFailure = ERLCampaignFailurePolicy::Continue;

	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Experimental|RL|Campaign")
	TArray<FRLCampaignRow> Rows;
};

namespace RLCampaignDefinitionV2
{
	constexpr int32 CurrentSchemaVersion = 2;
	constexpr int32 MaxRowNameLength = 64;

	/**
	 * Checks row names, repeats, seeds (non-negative, no int32 overflow), every row's experiment
	 * configuration, and that at least one row is enabled. One message per problem.
	 */
	NATIVEDEEPRL_API bool Validate(const FRLCampaignDefinition& Definition, TArray<FString>& OutErrors);

	NATIVEDEEPRL_API bool ToJson(const FRLCampaignDefinition& Definition, FString& OutJson);

	/** Strict read followed by Validate. A refused text leaves OutDefinition as it was. */
	NATIVEDEEPRL_API bool FromJson(const FString& Json, FRLCampaignDefinition& OutDefinition, FString& OutError);

	/** Lower-case SHA-1 of a text, used to tie a journal to its definition snapshot. */
	NATIVEDEEPRL_API FString Fingerprint(const FString& Text);

	/**
	 * Definition files this build can see, as sources: "Project/CampaignPresets/<file>.json" for the
	 * versioned folder of the project and "Saved/CampaignDefinitions/<file>.json".
	 */
	NATIVEDEEPRL_API TArray<FString> ListSources();

	/**
	 * Turns a source into a root and a relative path. Accepted forms: "Project/<relative path>",
	 * "Saved/<relative path>", or a bare file name (with or without ".json") looked up in the two
	 * listed folders; a name found in both is refused as ambiguous. The path policy applies.
	 */
	NATIVEDEEPRL_API bool ResolveSource(const FString& Source, RLPathPolicy::ERoot& OutRoot,
		FString& OutRelativePath, FString& OutError);

	NATIVEDEEPRL_API bool LoadSource(const FString& Source, FRLCampaignDefinition& OutDefinition, FString& OutError);

	/** Row names and repeat counts of the enabled rows, in execution order, for the journal helpers. */
	NATIVEDEEPRL_API void GetRunPlan(const FRLCampaignDefinition& Definition, TArray<FName>& OutRowNames,
		TArray<int32>& OutRepeatCounts);

	/** The enabled row of that name, or null. */
	NATIVEDEEPRL_API const FRLCampaignRow* FindEnabledRow(const FRLCampaignDefinition& Definition, FName RowName);
}
