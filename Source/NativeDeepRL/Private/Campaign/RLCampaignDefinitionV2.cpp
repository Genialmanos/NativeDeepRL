// Copyright (c) 2026 Génialmanos. See LICENSE.txt.

#include "Campaign/RLCampaignDefinitionV2.h"

#include "Config/RLConfigValidation.h"
#include "Dom/JsonObject.h"
#include "HAL/FileManager.h"
#include "JsonObjectConverter.h"
#include "Misc/FileHelper.h"
#include "Misc/Paths.h"
#include "Misc/SecureHash.h"
#include "Serialization/JsonReader.h"
#include "Serialization/JsonSerializer.h"
#include "Serialization/JsonWriter.h"

namespace RLCampaignDefinitionV2Private
{
	const TCHAR* const RLCampaignV2ProjectFolder = TEXT("CampaignPresets");
	const TCHAR* const RLCampaignV2SavedFolder = TEXT("CampaignDefinitions");

	bool RLCampaignV2IsSafeRowName(const FString& Name)
	{
		if (Name.IsEmpty() || Name.Len() > RLCampaignDefinitionV2::MaxRowNameLength)
		{
			return false;
		}
		for (const TCHAR Character : Name)
		{
			const bool bAllowed = (Character >= TEXT('a') && Character <= TEXT('z')) || (Character >= TEXT('A') && Character <= TEXT('Z'))
				|| (Character >= TEXT('0') && Character <= TEXT('9')) || Character == TEXT('_') || Character == TEXT('-');
			if (!bAllowed)
			{
				return false;
			}
		}
		return true;
	}

	/** Reads a positive integer field of the root object without regard to the case of its name. */
	bool RLCampaignV2ReadVersion(const TSharedRef<FJsonObject>& Object, int32& OutVersion)
	{
		for (const auto& Pair : Object->Values)
		{
			if (!FString(*Pair.Key).Equals(TEXT("schemaVersion"), ESearchCase::IgnoreCase))
			{
				continue;
			}
			double Number = 0.0;
			if (!Pair.Value.IsValid() || Pair.Value->Type != EJson::Number || !Pair.Value->TryGetNumber(Number)
				|| Number != FMath::FloorToDouble(Number) || Number < 1.0 || Number > static_cast<double>(MAX_int32))
			{
				return false;
			}
			OutVersion = static_cast<int32>(Number);
			return true;
		}
		return false;
	}

	/** Files of one folder under a root, as sources, sorted. */
	void RLCampaignV2ListFolder(RLPathPolicy::ERoot Root, const TCHAR* RootName, const TCHAR* Folder, TArray<FString>& OutSources)
	{
		TArray<FString> Files;
		IFileManager::Get().FindFiles(Files, *(RLPathPolicy::GetRootDirectory(Root) + Folder + TEXT("/*.json")), true, false);
		Files.Sort();
		for (const FString& File : Files)
		{
			OutSources.Add(FString(RootName) + TEXT("/") + Folder + TEXT("/") + File);
		}
	}
}

bool RLCampaignDefinitionV2::Validate(const FRLCampaignDefinition& Definition, TArray<FString>& OutErrors)
{
	using namespace RLCampaignDefinitionV2Private;
	const int32 ErrorsBefore = OutErrors.Num();
	if (Definition.Rows.IsEmpty())
	{
		OutErrors.Add(TEXT("the campaign has no row"));
	}
	TSet<FName> SeenNames;
	int32 EnabledRows = 0;
	int64 TotalRuns = 0;
	for (int32 RowIndex = 0; RowIndex < Definition.Rows.Num(); ++RowIndex)
	{
		const FRLCampaignRow& Row = Definition.Rows[RowIndex];
		const FString Label = FString::Printf(TEXT("row %d (%s)"), RowIndex, Row.Name.IsEmpty() ? TEXT("unnamed") : *Row.Name);
		if (!RLCampaignV2IsSafeRowName(Row.Name))
		{
			OutErrors.Add(FString::Printf(TEXT("%s: the name must hold 1 to %d letters, digits, '_' or '-'"), *Label, MaxRowNameLength));
		}
		else if (SeenNames.Contains(FName(*Row.Name)))
		{
			// Row names become FName keys of the journal, which ignore case.
			OutErrors.Add(FString::Printf(TEXT("%s: the name is used by an earlier row (names ignore case)"), *Label));
		}
		else
		{
			SeenNames.Add(FName(*Row.Name));
		}
		if (Row.RepeatCount < 1)
		{
			OutErrors.Add(FString::Printf(TEXT("%s: repeatCount must be at least 1 (got %d)"), *Label, Row.RepeatCount));
		}
		if (Row.SeedStart < 0 || Row.SeedStep < 0
			|| static_cast<int64>(Row.SeedStart) + static_cast<int64>(Row.SeedStep) * FMath::Max(0, Row.RepeatCount - 1) > MAX_int32)
		{
			OutErrors.Add(FString::Printf(TEXT("%s: seeds must not be negative and seedStart + seedStep * (repeatCount - 1) must fit in 32 bits"), *Label));
		}
		if (Row.Experiment.SchemaVersion < 1 || Row.Experiment.SchemaVersion > RLPresetEnvelope::CurrentSchemaVersion)
		{
			OutErrors.Add(FString::Printf(TEXT("%s: experiment.schemaVersion %d is not readable by this version (1 to %d)"), *Label,
				Row.Experiment.SchemaVersion, RLPresetEnvelope::CurrentSchemaVersion));
		}
		TArray<FString> ConfigErrors;
		if (!RLConfigValidation::ValidateExperiment(Row.Experiment.Config, ConfigErrors))
		{
			for (const FString& ConfigError : ConfigErrors)
			{
				OutErrors.Add(Label + TEXT(": ") + ConfigError);
			}
		}
		if (Row.bEnabled)
		{
			++EnabledRows;
			TotalRuns += FMath::Max(1, Row.RepeatCount);
		}
	}
	if (!Definition.Rows.IsEmpty() && EnabledRows == 0)
	{
		OutErrors.Add(TEXT("the campaign has no enabled row"));
	}
	if (TotalRuns > MAX_int32)
	{
		OutErrors.Add(TEXT("the total number of runs does not fit in 32 bits"));
	}
	return OutErrors.Num() == ErrorsBefore;
}

bool RLCampaignDefinitionV2::ToJson(const FRLCampaignDefinition& Definition, FString& OutJson)
{
	OutJson.Reset();
	const TSharedRef<FJsonObject> Object = MakeShared<FJsonObject>();
	if (!FJsonObjectConverter::UStructToJsonObject(FRLCampaignDefinition::StaticStruct(), &Definition, Object, 0, 0)
		|| !FJsonSerializer::Serialize(Object, TJsonWriterFactory<>::Create(&OutJson)))
	{
		OutJson.Reset();
		return false;
	}
	return true;
}

bool RLCampaignDefinitionV2::FromJson(const FString& Json, FRLCampaignDefinition& OutDefinition, FString& OutError)
{
	using namespace RLCampaignDefinitionV2Private;
	OutError.Reset();
	TSharedPtr<FJsonObject> Object;
	const TSharedRef<TJsonReader<>> Reader = TJsonReaderFactory<>::Create(Json);
	if (!FJsonSerializer::Deserialize(Reader, Object) || !Object.IsValid())
	{
		OutError = TEXT("the campaign definition is not valid JSON: ") + Reader->GetErrorMessage();
		return false;
	}
	const TSharedRef<FJsonObject> Root = Object.ToSharedRef();
	int32 Version = 0;
	if (!RLCampaignV2ReadVersion(Root, Version))
	{
		OutError = TEXT("schemaVersion is missing or is not a positive integer");
		return false;
	}
	if (Version == 1)
	{
		OutError = TEXT("schemaVersion 1 is the Grid World campaign format; the native engine reads schemaVersion 2");
		return false;
	}
	if (Version > CurrentSchemaVersion)
	{
		OutError = FString::Printf(TEXT("schemaVersion %d was written by a newer version of the plugin; this version reads %d"),
			Version, CurrentSchemaVersion);
		return false;
	}
	TArray<FString> UnknownFields;
	if (!RLPresetEnvelope::FindUnknownFields(Root, FRLCampaignDefinition::StaticStruct(), FString(), UnknownFields))
	{
		OutError = TEXT("unknown field(s): ") + FString::Join(UnknownFields, TEXT(", "));
		return false;
	}
	FRLCampaignDefinition Candidate;
	FText FailReason;
	if (!FJsonObjectConverter::JsonObjectToUStruct(Root, FRLCampaignDefinition::StaticStruct(), &Candidate, 0, 0, false, &FailReason))
	{
		OutError = TEXT("a field has a value of the wrong type: ") + FailReason.ToString();
		return false;
	}
	TArray<FString> Errors;
	if (!Validate(Candidate, Errors))
	{
		OutError = RLConfigValidation::JoinErrors(Errors);
		return false;
	}
	OutDefinition = MoveTemp(Candidate);
	return true;
}

FString RLCampaignDefinitionV2::Fingerprint(const FString& Text)
{
	const FTCHARToUTF8 Bytes(*Text);
	FSHAHash Hash;
	FSHA1::HashBuffer(Bytes.Get(), Bytes.Length(), Hash.Hash);
	return Hash.ToString().ToLower();
}

TArray<FString> RLCampaignDefinitionV2::ListSources()
{
	using namespace RLCampaignDefinitionV2Private;
	TArray<FString> Sources;
	RLCampaignV2ListFolder(RLPathPolicy::ERoot::Project, TEXT("Project"), RLCampaignV2ProjectFolder, Sources);
	RLCampaignV2ListFolder(RLPathPolicy::ERoot::Saved, TEXT("Saved"), RLCampaignV2SavedFolder, Sources);
	return Sources;
}

bool RLCampaignDefinitionV2::ResolveSource(const FString& Source, RLPathPolicy::ERoot& OutRoot, FString& OutRelativePath, FString& OutError)
{
	using namespace RLCampaignDefinitionV2Private;
	OutError.Reset();
	FString Wanted = Source.TrimStartAndEnd();
	Wanted.ReplaceInline(TEXT("\\"), TEXT("/"));
	if (Wanted.IsEmpty())
	{
		OutError = TEXT("no campaign definition was named");
		return false;
	}

	FString Absolute;
	for (const TPair<const TCHAR*, RLPathPolicy::ERoot>& Prefix : { TPair<const TCHAR*, RLPathPolicy::ERoot>(TEXT("Project/"), RLPathPolicy::ERoot::Project),
		TPair<const TCHAR*, RLPathPolicy::ERoot>(TEXT("Saved/"), RLPathPolicy::ERoot::Saved) })
	{
		if (Wanted.StartsWith(Prefix.Key, ESearchCase::IgnoreCase))
		{
			const FString Relative = Wanted.Mid(FCString::Strlen(Prefix.Key));
			if (!Relative.EndsWith(TEXT(".json"), ESearchCase::IgnoreCase))
			{
				OutError = TEXT("a campaign definition is a .json file: ") + Wanted;
				return false;
			}
			if (!RLPathPolicy::ResolveUnderRoot(Prefix.Value, Relative, Absolute, OutError))
			{
				return false;
			}
			OutRoot = Prefix.Value;
			OutRelativePath = Relative;
			return true;
		}
	}

	// A bare file name: look in the two listed folders.
	if (Wanted.Contains(TEXT("/")))
	{
		OutError = FString::Printf(TEXT("\"%s\" must start with Project/ or Saved/, or be a file name"), *Wanted);
		return false;
	}
	const FString FileName = Wanted.EndsWith(TEXT(".json"), ESearchCase::IgnoreCase) ? Wanted : Wanted + TEXT(".json");
	TArray<TPair<RLPathPolicy::ERoot, FString>> Found;
	for (const TPair<RLPathPolicy::ERoot, const TCHAR*>& Folder : { TPair<RLPathPolicy::ERoot, const TCHAR*>(RLPathPolicy::ERoot::Project, RLCampaignV2ProjectFolder),
		TPair<RLPathPolicy::ERoot, const TCHAR*>(RLPathPolicy::ERoot::Saved, RLCampaignV2SavedFolder) })
	{
		const FString Relative = FString(Folder.Value) + TEXT("/") + FileName;
		FString PolicyError;
		if (RLPathPolicy::ResolveUnderRoot(Folder.Key, Relative, Absolute, PolicyError) && IFileManager::Get().FileExists(*Absolute))
		{
			Found.Emplace(Folder.Key, Relative);
		}
	}
	if (Found.Num() == 1)
	{
		OutRoot = Found[0].Key;
		OutRelativePath = Found[0].Value;
		return true;
	}
	if (Found.Num() > 1)
	{
		OutError = FString::Printf(TEXT("\"%s\" exists under both Project/%s and Saved/%s; name one of them in full"),
			*FileName, RLCampaignV2ProjectFolder, RLCampaignV2SavedFolder);
		return false;
	}
	OutError = FString::Printf(TEXT("campaign definition \"%s\" was not found under Project/%s or Saved/%s"),
		*FileName, RLCampaignV2ProjectFolder, RLCampaignV2SavedFolder);
	return false;
}

bool RLCampaignDefinitionV2::LoadSource(const FString& Source, FRLCampaignDefinition& OutDefinition, FString& OutError)
{
	RLPathPolicy::ERoot Root = RLPathPolicy::ERoot::Saved;
	FString Relative;
	if (!ResolveSource(Source, Root, Relative, OutError))
	{
		return false;
	}
	FString Absolute;
	if (!RLPathPolicy::ResolveUnderRoot(Root, Relative, Absolute, OutError))
	{
		return false;
	}
	FString Json;
	if (!FFileHelper::LoadFileToString(Json, *Absolute))
	{
		OutError = TEXT("could not read ") + Absolute;
		return false;
	}
	return FromJson(Json, OutDefinition, OutError);
}

void RLCampaignDefinitionV2::GetRunPlan(const FRLCampaignDefinition& Definition, TArray<FName>& OutRowNames, TArray<int32>& OutRepeatCounts)
{
	OutRowNames.Reset();
	OutRepeatCounts.Reset();
	for (const FRLCampaignRow& Row : Definition.Rows)
	{
		if (Row.bEnabled)
		{
			OutRowNames.Add(FName(*Row.Name));
			OutRepeatCounts.Add(FMath::Max(1, Row.RepeatCount));
		}
	}
}

const FRLCampaignRow* RLCampaignDefinitionV2::FindEnabledRow(const FRLCampaignDefinition& Definition, FName RowName)
{
	for (const FRLCampaignRow& Row : Definition.Rows)
	{
		if (Row.bEnabled && FName(*Row.Name) == RowName)
		{
			return &Row;
		}
	}
	return nullptr;
}
