// Copyright (c) 2026 Génialmanos. See LICENSE.txt.

#pragma once

#include "CoreMinimal.h"
#include "Config/RLConfigTypes.h"
#include "Kismet/BlueprintFunctionLibrary.h"
#include "RLPresetEnvelope.generated.h"

class FJsonObject;

/**
 * Versioned JSON form of one experiment configuration (extension contract 7, Experimental tier).
 *
 *     { "schemaVersion": 1, "name": "sac_default", "config": { "common": { "algorithm": "SAC" }, ... } }
 *
 * Reading policy, the same for a file, a string and a JSON object:
 * - an unknown field is an error that names the field, so a misspelt setting never becomes a default;
 * - a missing field takes its default;
 * - a schemaVersion above CurrentSchemaVersion is refused as written by a newer version; a missing
 *   or non-positive one is refused as well;
 * - the configuration is validated, and every problem is reported in one message;
 * - a refused input leaves the output envelope exactly as it was.
 * Field names are matched without regard to case.
 */
USTRUCT(BlueprintType)
struct NATIVEDEEPRL_API FRLPresetEnvelope
{
	GENERATED_BODY()

	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Experimental|RL|Config")
	int32 SchemaVersion = 1;

	/** Free label; not used as a file name. */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Experimental|RL|Config")
	FString Name;

	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Experimental|RL|Config")
	FRLExperimentConfig Config;
};

namespace RLPresetEnvelope
{
	constexpr int32 CurrentSchemaVersion = 1;

	/** Never fails for a well-formed struct; performs no validation. */
	NATIVEDEEPRL_API TSharedPtr<FJsonObject> ToJsonObject(const FRLPresetEnvelope& Envelope);

	NATIVEDEEPRL_API bool FromJsonObject(const TSharedPtr<FJsonObject>& Object, FRLPresetEnvelope& OutEnvelope, FString& OutError);

	NATIVEDEEPRL_API bool ToJson(const FRLPresetEnvelope& Envelope, FString& OutJson);

	NATIVEDEEPRL_API bool FromJson(const FString& Json, FRLPresetEnvelope& OutEnvelope, FString& OutError);

	/**
	 * Validates the configuration, then writes it under <Project>/Saved through the path policy.
	 * The file is written under a temporary name and moved, so a failure keeps the previous file.
	 */
	NATIVEDEEPRL_API bool SaveToFile(const FRLPresetEnvelope& Envelope, const FString& RelativePath, FString& OutError);

	NATIVEDEEPRL_API bool LoadFromFile(const FString& RelativePath, FRLPresetEnvelope& OutEnvelope, FString& OutError);

	/**
	 * Lists the fields of Object, at any depth, that Struct does not declare. Map properties accept
	 * any key. Shared with the campaign definition reader.
	 * @return True when no unknown field was found.
	 */
	NATIVEDEEPRL_API bool FindUnknownFields(const TSharedRef<FJsonObject>& Object, const UStruct* Struct,
		const FString& Path, TArray<FString>& OutUnknownFields);
}

/** Blueprint nodes over the native configuration: validation and preset files. */
UCLASS()
class NATIVEDEEPRL_API URLExperimentConfigLibrary : public UBlueprintFunctionLibrary
{
	GENERATED_BODY()

public:
	/** Returns false and one message per problem; never changes the configuration. */
	UFUNCTION(BlueprintPure, Category = "Experimental|RL|Config", meta = (DisplayName = "Validate Experiment Config"))
	static bool ValidateExperimentConfig(const FRLExperimentConfig& Config, TArray<FString>& OutErrors);

	UFUNCTION(BlueprintPure, Category = "Experimental|RL|Config", meta = (DisplayName = "Experiment Preset To Json"))
	static bool ExperimentPresetToJson(const FRLPresetEnvelope& Envelope, FString& OutJson);

	/** A refused text leaves OutEnvelope at its defaults and explains why in OutError. */
	UFUNCTION(BlueprintCallable, Category = "Experimental|RL|Config", meta = (DisplayName = "Experiment Preset From Json"))
	static bool ExperimentPresetFromJson(const FString& Json, FRLPresetEnvelope& OutEnvelope, FString& OutError);

	/** RelativePath is relative to the project's Saved folder, for example Presets/Native/sac.json. */
	UFUNCTION(BlueprintCallable, Category = "Experimental|RL|Config", meta = (DisplayName = "Save Experiment Preset"))
	static bool SaveExperimentPreset(const FRLPresetEnvelope& Envelope, const FString& RelativePath, FString& OutError);

	UFUNCTION(BlueprintCallable, Category = "Experimental|RL|Config", meta = (DisplayName = "Load Experiment Preset"))
	static bool LoadExperimentPreset(const FString& RelativePath, FRLPresetEnvelope& OutEnvelope, FString& OutError);
};
