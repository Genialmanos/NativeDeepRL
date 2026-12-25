// Copyright (c) 2026 Génialmanos. See LICENSE.txt.

#include "Config/RLPresetEnvelope.h"

#include "Config/RLConfigValidation.h"
#include "Dom/JsonObject.h"
#include "HAL/FileManager.h"
#include "IO/RLPathPolicy.h"
#include "JsonObjectConverter.h"
#include "Misc/FileHelper.h"
#include "Misc/Guid.h"
#include "Misc/Paths.h"
#include "Serialization/JsonReader.h"
#include "Serialization/JsonSerializer.h"
#include "Serialization/JsonWriter.h"
#include "UObject/UnrealType.h"

namespace RLPresetEnvelopePrivate
{
	const FProperty* RLEnvelopeFindProperty(const UStruct* Struct, const FString& JsonKey)
	{
		for (TFieldIterator<FProperty> It(Struct); It; ++It)
		{
			if (It->GetAuthoredName().Equals(JsonKey, ESearchCase::IgnoreCase))
			{
				return *It;
			}
		}
		return nullptr;
	}

	void RLEnvelopeCollectUnknownFields(const TSharedRef<FJsonObject>& Object, const UStruct* Struct, const FString& Path,
		TArray<FString>& OutUnknownFields)
	{
		for (const auto& Pair : Object->Values)
		{
			const FString Key(*Pair.Key);
			const FString FieldPath = Path.IsEmpty() ? Key : Path + TEXT(".") + Key;
			const FProperty* Property = RLEnvelopeFindProperty(Struct, Key);
			if (!Property)
			{
				OutUnknownFields.Add(FieldPath);
				continue;
			}
			if (!Pair.Value.IsValid())
			{
				continue;
			}

			const FProperty* ElementProperty = Property;
			if (const FArrayProperty* ArrayProperty = CastField<FArrayProperty>(Property))
			{
				ElementProperty = ArrayProperty->Inner;
			}
			const FStructProperty* StructProperty = CastField<FStructProperty>(ElementProperty);
			if (!StructProperty)
			{
				continue; // Scalars, enums and maps: nothing nested to check.
			}

			if (Pair.Value->Type == EJson::Object)
			{
				RLEnvelopeCollectUnknownFields(Pair.Value->AsObject().ToSharedRef(), StructProperty->Struct, FieldPath, OutUnknownFields);
			}
			else if (Pair.Value->Type == EJson::Array)
			{
				const TArray<TSharedPtr<FJsonValue>>& Elements = Pair.Value->AsArray();
				for (int32 Index = 0; Index < Elements.Num(); ++Index)
				{
					if (Elements[Index].IsValid() && Elements[Index]->Type == EJson::Object)
					{
						RLEnvelopeCollectUnknownFields(Elements[Index]->AsObject().ToSharedRef(), StructProperty->Struct,
							FString::Printf(TEXT("%s[%d]"), *FieldPath, Index), OutUnknownFields);
					}
				}
			}
		}
	}

	/** Reads schemaVersion without regard to the case of its name. */
	bool RLEnvelopeReadSchemaVersion(const TSharedRef<FJsonObject>& Object, FString& OutError)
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
				OutError = TEXT("schemaVersion must be a positive integer");
				return false;
			}
			if (Number > static_cast<double>(RLPresetEnvelope::CurrentSchemaVersion))
			{
				OutError = FString::Printf(
					TEXT("schemaVersion %d was written by a newer version of the plugin; this version reads up to %d"),
					static_cast<int32>(Number), RLPresetEnvelope::CurrentSchemaVersion);
				return false;
			}
			return true;
		}
		OutError = TEXT("schemaVersion is missing");
		return false;
	}
}

TSharedPtr<FJsonObject> RLPresetEnvelope::ToJsonObject(const FRLPresetEnvelope& Envelope)
{
	TSharedRef<FJsonObject> Object = MakeShared<FJsonObject>();
	if (!FJsonObjectConverter::UStructToJsonObject(FRLPresetEnvelope::StaticStruct(), &Envelope, Object, 0, 0))
	{
		return nullptr;
	}
	return Object;
}

bool RLPresetEnvelope::FindUnknownFields(const TSharedRef<FJsonObject>& Object, const UStruct* Struct, const FString& Path,
	TArray<FString>& OutUnknownFields)
{
	const int32 CountBefore = OutUnknownFields.Num();
	if (Struct)
	{
		RLPresetEnvelopePrivate::RLEnvelopeCollectUnknownFields(Object, Struct, Path, OutUnknownFields);
	}
	return OutUnknownFields.Num() == CountBefore;
}

bool RLPresetEnvelope::FromJsonObject(const TSharedPtr<FJsonObject>& Object, FRLPresetEnvelope& OutEnvelope, FString& OutError)
{
	using namespace RLPresetEnvelopePrivate;
	OutError.Reset();
	if (!Object.IsValid())
	{
		OutError = TEXT("the experiment preset is not a JSON object");
		return false;
	}
	const TSharedRef<FJsonObject> Root = Object.ToSharedRef();
	if (!RLEnvelopeReadSchemaVersion(Root, OutError))
	{
		return false;
	}

	TArray<FString> UnknownFields;
	if (!FindUnknownFields(Root, FRLPresetEnvelope::StaticStruct(), FString(), UnknownFields))
	{
		OutError = TEXT("unknown field(s): ") + FString::Join(UnknownFields, TEXT(", "));
		return false;
	}

	// Fill a candidate that starts from the defaults, so a missing field keeps its default and a
	// refused input never reaches the caller's envelope.
	FRLPresetEnvelope Candidate;
	FText FailReason;
	if (!FJsonObjectConverter::JsonObjectToUStruct(Root, FRLPresetEnvelope::StaticStruct(), &Candidate, 0, 0, false, &FailReason))
	{
		OutError = TEXT("a field has a value of the wrong type: ") + FailReason.ToString();
		return false;
	}

	TArray<FString> ValidationErrors;
	if (!RLConfigValidation::ValidateExperiment(Candidate.Config, ValidationErrors))
	{
		OutError = RLConfigValidation::JoinErrors(ValidationErrors);
		return false;
	}

	OutEnvelope = MoveTemp(Candidate);
	return true;
}

bool RLPresetEnvelope::ToJson(const FRLPresetEnvelope& Envelope, FString& OutJson)
{
	OutJson.Reset();
	const TSharedPtr<FJsonObject> Object = ToJsonObject(Envelope);
	if (!Object.IsValid())
	{
		return false;
	}
	const TSharedRef<TJsonWriter<>> Writer = TJsonWriterFactory<>::Create(&OutJson);
	if (!FJsonSerializer::Serialize(Object.ToSharedRef(), Writer))
	{
		OutJson.Reset();
		return false;
	}
	return true;
}

bool RLPresetEnvelope::FromJson(const FString& Json, FRLPresetEnvelope& OutEnvelope, FString& OutError)
{
	TSharedPtr<FJsonObject> Object;
	const TSharedRef<TJsonReader<>> Reader = TJsonReaderFactory<>::Create(Json);
	if (!FJsonSerializer::Deserialize(Reader, Object) || !Object.IsValid())
	{
		OutError = TEXT("the text is not valid JSON: ") + Reader->GetErrorMessage();
		return false;
	}
	return FromJsonObject(Object, OutEnvelope, OutError);
}

bool RLPresetEnvelope::SaveToFile(const FRLPresetEnvelope& Envelope, const FString& RelativePath, FString& OutError)
{
	OutError.Reset();
	TArray<FString> ValidationErrors;
	if (!RLConfigValidation::ValidateExperiment(Envelope.Config, ValidationErrors))
	{
		OutError = RLConfigValidation::JoinErrors(ValidationErrors);
		return false;
	}
	FString AbsolutePath;
	if (!RLPathPolicy::ResolveUnderRoot(RLPathPolicy::ERoot::Saved, RelativePath, AbsolutePath, OutError))
	{
		return false;
	}
	FString Json;
	if (!ToJson(Envelope, Json))
	{
		OutError = TEXT("the experiment preset could not be serialized");
		return false;
	}

	IFileManager& FileManager = IFileManager::Get();
	FileManager.MakeDirectory(*FPaths::GetPath(AbsolutePath), true);
	const FString TemporaryPath = AbsolutePath + TEXT(".") + FGuid::NewGuid().ToString(EGuidFormats::Digits) + TEXT(".tmp");
	if (!FFileHelper::SaveStringToFile(Json, *TemporaryPath, FFileHelper::EEncodingOptions::ForceUTF8WithoutBOM))
	{
		OutError = TEXT("could not write ") + TemporaryPath;
		return false;
	}
	if (!FileManager.Move(*AbsolutePath, *TemporaryPath, /*bReplace*/ true, /*bEvenIfReadOnly*/ true))
	{
		FileManager.Delete(*TemporaryPath, /*bRequireExists*/ false, /*bEvenIfReadOnly*/ true, /*bQuiet*/ true);
		OutError = TEXT("could not replace ") + AbsolutePath;
		return false;
	}
	return true;
}

bool RLPresetEnvelope::LoadFromFile(const FString& RelativePath, FRLPresetEnvelope& OutEnvelope, FString& OutError)
{
	OutError.Reset();
	FString AbsolutePath;
	if (!RLPathPolicy::ResolveUnderRoot(RLPathPolicy::ERoot::Saved, RelativePath, AbsolutePath, OutError))
	{
		return false;
	}
	FString Json;
	if (!FFileHelper::LoadFileToString(Json, *AbsolutePath))
	{
		OutError = TEXT("could not read ") + AbsolutePath;
		return false;
	}
	return FromJson(Json, OutEnvelope, OutError);
}

bool URLExperimentConfigLibrary::ValidateExperimentConfig(const FRLExperimentConfig& Config, TArray<FString>& OutErrors)
{
	OutErrors.Reset();
	return RLConfigValidation::ValidateExperiment(Config, OutErrors);
}

bool URLExperimentConfigLibrary::ExperimentPresetToJson(const FRLPresetEnvelope& Envelope, FString& OutJson)
{
	return RLPresetEnvelope::ToJson(Envelope, OutJson);
}

bool URLExperimentConfigLibrary::ExperimentPresetFromJson(const FString& Json, FRLPresetEnvelope& OutEnvelope, FString& OutError)
{
	OutEnvelope = FRLPresetEnvelope();
	return RLPresetEnvelope::FromJson(Json, OutEnvelope, OutError);
}

bool URLExperimentConfigLibrary::SaveExperimentPreset(const FRLPresetEnvelope& Envelope, const FString& RelativePath, FString& OutError)
{
	return RLPresetEnvelope::SaveToFile(Envelope, RelativePath, OutError);
}

bool URLExperimentConfigLibrary::LoadExperimentPreset(const FString& RelativePath, FRLPresetEnvelope& OutEnvelope, FString& OutError)
{
	OutEnvelope = FRLPresetEnvelope();
	return RLPresetEnvelope::LoadFromFile(RelativePath, OutEnvelope, OutError);
}
