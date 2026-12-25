// Copyright (c) 2026 Génialmanos. See LICENSE.txt.

#pragma once

#include "CoreMinimal.h"
#include "Kismet/BlueprintFunctionLibrary.h"
#include "RLPresetFunctionLibrary.generated.h"

/**
 * Root against which a relative path is resolved.
 *
 * Saved is not tracked by Git: it holds the presets written at run time, including in a Shipping
 * build, where a DataTable cannot be changed. Project is tracked: it holds the versioned campaign
 * definitions, under CampaignPresets/.
 */
UENUM(BlueprintType)
enum class ERLFileRoot : uint8
{
	/** <Project>/Saved/: preset library, journals, run outputs. */
	Saved    UMETA(DisplayName = "Saved"),

	/** <Project>/: versioned definitions, CampaignPresets/. */
	Project  UMETA(DisplayName = "Project")
};

/**
 * File input and output, and generic JSON serialization, for the Campaign tab.
 *
 * ST_RLPreset and ST_RLExperimentConfig are UserDefinedStructs in Content/: C++ cannot declare them
 * as typed parameters. StructToJson and JsonToStruct work around this limit with a CustomThunk
 * that takes a generic struct parameter, accepts any struct and serializes it through reflection.
 *
 * Every file function takes a path *relative* to a root. A path that is absolute or contains ".."
 * is rejected: these paths come from input fields, and nothing may write outside the chosen root.
 */
UCLASS()
class NATIVEDEEPRL_API URLPresetFunctionLibrary : public UBlueprintFunctionLibrary
{
	GENERATED_BODY()

public:
	// --- Paths -----------------------------------------------------------------------------------

	/** Absolute folder of a root, ending with a separator. */
	UFUNCTION(BlueprintPure, Category = "RL Preset|Paths")
	static FString GetRootDirectory(ERLFileRoot Root);

	/**
	 * Resolves a relative path under the chosen root and refuses anything that could leave it.
	 * The rules are those of RLPathPolicy: the path is rejected when it is empty, absolute, has a
	 * drive letter, a UNC prefix, a leading '/' or '\', a ':' anywhere, a ".." segment, a reserved
	 * Windows device name (CON, NUL, COM1, ...) or a segment ending with a dot or a space.
	 *
	 * @param OutAbsolutePath Absolute path, empty when the relative path is rejected.
	 * @return false when the path is rejected.
	 */
	UFUNCTION(BlueprintCallable, Category = "RL Preset|Paths")
	static bool ResolvePath(ERLFileRoot Root, const FString& RelativePath, FString& OutAbsolutePath);

	/**
	 * Turns a free name into a valid file name.
	 *
	 * Same normalization as MakeSafeRunName and SanitizeFileStem: spaces become underscores,
	 * forbidden characters are replaced, and the length is limited to 80. A preset name typed by the
	 * user may contain quotes, commas and accents; it must still work as a file name.
	 */
	UFUNCTION(BlueprintPure, Category = "RL Preset|Paths")
	static FString MakeSafeFileStem(const FString& RawName, const FString& Fallback);

	// --- Listing ---------------------------------------------------------------------------------

	/**
	 * Lists the files of a folder, sorted alphabetically so that the order of a drop-down list
	 * stays the same each time it opens.
	 *
	 * @param RelativeDir     Folder relative to the root. Empty for the root itself.
	 * @param Extension       "json", ".json" or "*.json": all three forms are accepted. Empty to
	 *                        list everything.
	 * @param bStripExtension true returns "baseline_grid5x5", which a ComboBoxString should show;
	 *                        false returns "baseline_grid5x5.json".
	 * @return An empty list if the folder does not exist. This is not an error: a library that is
	 *         still empty is the normal case at first launch.
	 */
	UFUNCTION(BlueprintCallable, Category = "RL Preset|Listing")
	static TArray<FString> ListFiles(
		ERLFileRoot Root,
		const FString& RelativeDir,
		const FString& Extension,
		bool bStripExtension = true);

	/** Direct subfolders, sorted. Useful to browse Saved/Models/Campaigns. */
	UFUNCTION(BlueprintCallable, Category = "RL Preset|Listing")
	static TArray<FString> ListSubdirectories(ERLFileRoot Root, const FString& RelativeDir);

	// --- Text files ------------------------------------------------------------------------------

	/** Whether a file exists. Also false when the path is rejected. */
	UFUNCTION(BlueprintPure, Category = "RL Preset|Files")
	static bool FileExistsAt(ERLFileRoot Root, const FString& RelativePath);

	/** Reads a whole text file. */
	UFUNCTION(BlueprintCallable, Category = "RL Preset|Files")
	static bool LoadTextFile(ERLFileRoot Root, const FString& RelativePath, FString& OutContents);

	/**
	 * Writes a text file, creating the missing folders and overwriting an existing file.
	 *
	 * UTF-8 without a BOM, like the campaign journals: a BOM breaks the reading of a CSV file by
	 * analysis tools and by a DataTable reimport.
	 */
	UFUNCTION(BlueprintCallable, Category = "RL Preset|Files")
	static bool SaveTextFile(ERLFileRoot Root, const FString& RelativePath, const FString& Contents);

	/**
	 * Adds text at the end of a file, creating the file if it does not exist.
	 *
	 * No line break is added: the caller ends its own line, so that the same function can write
	 * either a line of an evaluation curve or a fragment.
	 */
	UFUNCTION(BlueprintCallable, Category = "RL Preset|Files")
	static bool AppendTextFile(ERLFileRoot Root, const FString& RelativePath, const FString& Contents);

	/** Deletes a file. false if it did not exist or if the path is rejected. */
	UFUNCTION(BlueprintCallable, Category = "RL Preset|Files")
	static bool DeleteFileAt(ERLFileRoot Root, const FString& RelativePath);

	// --- Generic JSON ----------------------------------------------------------------------------

	/**
	 * Serializes any Blueprint struct to indented JSON.
	 *
	 * Checked by DeepRL.Preset.JsonRoundTrip: although each field of a UserDefinedStruct carries a
	 * GUID suffix internally, FJsonObjectConverter writes the readable names in camelCase and the
	 * enumerations as text. The file can therefore be edited by hand and read in a diff:
	 *
	 *     { "preset_name": "baseline", "config": { "common": { "mapId": "Grid_world", ... } } }
	 *
	 * A field added to the struct later is simply missing from the presets already saved, and takes
	 * its default value when they are loaded again.
	 *
	 * @param Value   Any struct. The pin is generic.
	 * @param OutJson Indented JSON, empty on failure.
	 */
	UFUNCTION(BlueprintCallable, CustomThunk, Category = "RL Preset|JSON",
		meta = (CustomStructureParam = "Value"))
	static bool StructToJson(const int32& Value, FString& OutJson);
	DECLARE_FUNCTION(execStructToJson);

	/**
	 * Reads a Blueprint struct back from JSON.
	 *
	 * On failure (invalid JSON, truncated JSON, or JSON that describes another struct), Value is
	 * left as it was. A failed load must never produce a half-filled struct.
	 *
	 * @param Json  JSON document.
	 * @param Value Struct to fill. The pin is generic.
	 */
	UFUNCTION(BlueprintCallable, CustomThunk, Category = "RL Preset|JSON",
		meta = (CustomStructureParam = "Value"))
	static bool JsonToStruct(const FString& Json, int32& Value);
	DECLARE_FUNCTION(execJsonToStruct);

	// --- Native access ---------------------------------------------------------------------------
	// Outside Blueprint: C++ code and the tests know the UScriptStruct and do not need the thunk.
	// It is also the only way to exercise the serialization in a test, because a UserDefinedStruct
	// has no FStructProperty until it is a member of something else.

	/** Serializes a struct whose type is known at run time. */
	static bool StructToJsonNative(const UScriptStruct* Struct, const void* Data, FString& OutJson);

	/** Deserializes into a struct whose type is known at run time. */
	static bool JsonToStructNative(const FString& Json, const UScriptStruct* Struct, void* Data);
};
