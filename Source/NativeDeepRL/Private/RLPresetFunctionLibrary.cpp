// Copyright (c) 2026 Génialmanos. See LICENSE.txt.

#include "RLPresetFunctionLibrary.h"

#include "NativeDeepRL.h"
#include "IO/RLPathPolicy.h"
#include "HAL/FileManager.h"
#include "HAL/PlatformFileManager.h"
#include "JsonObjectConverter.h"
#include "Misc/FileHelper.h"
#include "Misc/Paths.h"
#include "Serialization/JsonReader.h"
#include "Serialization/JsonSerializer.h"

namespace
{
	/** Maximum file name length, aligned with SanitizeFileStem and MakeSafeRunName. */
	constexpr int32 MaxFileStemLength = 80;

	/**
	 * Accepts "json", ".json" and "*.json", and returns the matching search pattern.
	 * An empty extension lists everything.
	 */
	FString BuildSearchPattern(const FString& Extension)
	{
		FString Ext = Extension.TrimStartAndEnd();
		if (Ext.IsEmpty())
		{
			return TEXT("*");
		}

		Ext.RemoveFromStart(TEXT("*"));
		Ext.RemoveFromStart(TEXT("."));
		return Ext.IsEmpty() ? TEXT("*") : (TEXT("*.") + Ext);
	}
}

FString URLPresetFunctionLibrary::GetRootDirectory(ERLFileRoot Root)
{
	const FString Dir = (Root == ERLFileRoot::Saved)
		? FPaths::ProjectSavedDir()
		: FPaths::ProjectDir();

	return FPaths::ConvertRelativePathToFull(Dir);
}

bool URLPresetFunctionLibrary::ResolvePath(ERLFileRoot Root, const FString& RelativePath, FString& OutAbsolutePath)
{
	OutAbsolutePath.Reset();

	const FString Trimmed = RelativePath.TrimStartAndEnd();
	if (Trimmed.IsEmpty())
	{
		return false;
	}

	// These paths come from input fields. The shared path policy rejects anything that could write
	// outside the chosen root before resolving it, rather than trying to repair it.
	const RLPathPolicy::ERoot PolicyRoot = (Root == ERLFileRoot::Saved)
		? RLPathPolicy::ERoot::Saved
		: RLPathPolicy::ERoot::Project;
	FString Error;
	if (!RLPathPolicy::ResolveUnderRoot(PolicyRoot, Trimmed, OutAbsolutePath, Error))
	{
		UE_LOG(LogDeepRL, Warning, TEXT("ResolvePath: rejected path (%s): %s"), *Error, *Trimmed);
		OutAbsolutePath.Reset();
		return false;
	}
	return true;
}

FString URLPresetFunctionLibrary::MakeSafeFileStem(const FString& RawName, const FString& Fallback)
{
	FString Out = RawName.TrimStartAndEnd();
	Out.ReplaceInline(TEXT(" "), TEXT("_"));
	Out = FPaths::MakeValidFileName(Out, TEXT('_'));
	Out = Out.Left(MaxFileStemLength);

	if (!Out.IsEmpty())
	{
		return Out;
	}

	// An empty fallback would give an empty file name, hence a file silently overwritten at every
	// save. This is exactly what produced Saved/Models/.bin.
	return Fallback.IsEmpty() ? TEXT("unnamed") : Fallback;
}

TArray<FString> URLPresetFunctionLibrary::ListFiles(
	ERLFileRoot Root,
	const FString& RelativeDir,
	const FString& Extension,
	bool bStripExtension)
{
	TArray<FString> Result;

	// An empty folder means the root, which is a valid path: ResolvePath rejects empty input, so
	// this one case is short-circuited.
	FString AbsoluteDir;
	if (RelativeDir.TrimStartAndEnd().IsEmpty())
	{
		AbsoluteDir = GetRootDirectory(Root);
	}
	else if (!ResolvePath(Root, RelativeDir, AbsoluteDir))
	{
		return Result;
	}

	if (!FPaths::DirectoryExists(AbsoluteDir))
	{
		// A library that does not exist yet is the normal case on first launch, not an error.
		return Result;
	}

	const FString SearchPattern = BuildSearchPattern(Extension);
	IFileManager::Get().FindFiles(Result, *FPaths::Combine(AbsoluteDir, SearchPattern), /*Files*/ true, /*Directories*/ false);

	if (bStripExtension)
	{
		for (FString& Name : Result)
		{
			Name = FPaths::GetBaseFilename(Name);
		}
	}

	// FindFiles does not guarantee the order. A drop-down whose entries move from one opening to
	// the next is unusable.
	Result.Sort();
	return Result;
}

TArray<FString> URLPresetFunctionLibrary::ListSubdirectories(ERLFileRoot Root, const FString& RelativeDir)
{
	TArray<FString> Result;

	FString AbsoluteDir;
	if (RelativeDir.TrimStartAndEnd().IsEmpty())
	{
		AbsoluteDir = GetRootDirectory(Root);
	}
	else if (!ResolvePath(Root, RelativeDir, AbsoluteDir))
	{
		return Result;
	}

	if (!FPaths::DirectoryExists(AbsoluteDir))
	{
		return Result;
	}

	IFileManager::Get().FindFiles(Result, *FPaths::Combine(AbsoluteDir, TEXT("*")), /*Files*/ false, /*Directories*/ true);
	Result.Sort();
	return Result;
}

bool URLPresetFunctionLibrary::FileExistsAt(ERLFileRoot Root, const FString& RelativePath)
{
	FString AbsolutePath;
	return ResolvePath(Root, RelativePath, AbsolutePath)
		&& FPaths::FileExists(AbsolutePath);
}

bool URLPresetFunctionLibrary::LoadTextFile(ERLFileRoot Root, const FString& RelativePath, FString& OutContents)
{
	OutContents.Reset();

	FString AbsolutePath;
	if (!ResolvePath(Root, RelativePath, AbsolutePath))
	{
		return false;
	}

	if (!FFileHelper::LoadFileToString(OutContents, *AbsolutePath))
	{
		UE_LOG(LogDeepRL, Warning, TEXT("LoadTextFile: cannot read %s"), *AbsolutePath);
		OutContents.Reset();
		return false;
	}

	return true;
}

bool URLPresetFunctionLibrary::SaveTextFile(ERLFileRoot Root, const FString& RelativePath, const FString& Contents)
{
	FString AbsolutePath;
	if (!ResolvePath(Root, RelativePath, AbsolutePath))
	{
		return false;
	}

	IPlatformFile& PlatformFile = FPlatformFileManager::Get().GetPlatformFile();
	if (!PlatformFile.CreateDirectoryTree(*FPaths::GetPath(AbsolutePath)))
	{
		UE_LOG(LogDeepRL, Error, TEXT("SaveTextFile: cannot create the folder of %s"), *AbsolutePath);
		return false;
	}

	if (!FFileHelper::SaveStringToFile(Contents, *AbsolutePath, FFileHelper::EEncodingOptions::ForceUTF8WithoutBOM))
	{
		UE_LOG(LogDeepRL, Error, TEXT("SaveTextFile: cannot write %s"), *AbsolutePath);
		return false;
	}

	return true;
}

bool URLPresetFunctionLibrary::AppendTextFile(ERLFileRoot Root, const FString& RelativePath, const FString& Contents)
{
	FString AbsolutePath;
	if (!ResolvePath(Root, RelativePath, AbsolutePath))
	{
		return false;
	}

	IPlatformFile& PlatformFile = FPlatformFileManager::Get().GetPlatformFile();
	if (!PlatformFile.CreateDirectoryTree(*FPaths::GetPath(AbsolutePath)))
	{
		UE_LOG(LogDeepRL, Error, TEXT("AppendTextFile: cannot create the folder of %s"), *AbsolutePath);
		return false;
	}

	return FFileHelper::SaveStringToFile(
		Contents,
		*AbsolutePath,
		FFileHelper::EEncodingOptions::ForceUTF8WithoutBOM,
		&IFileManager::Get(),
		FILEWRITE_Append);
}

bool URLPresetFunctionLibrary::DeleteFileAt(ERLFileRoot Root, const FString& RelativePath)
{
	FString AbsolutePath;
	if (!ResolvePath(Root, RelativePath, AbsolutePath))
	{
		return false;
	}

	return IFileManager::Get().Delete(*AbsolutePath, /*RequireExists*/ true, /*EvenReadOnly*/ false, /*Quiet*/ true);
}

// --- Generic JSON --------------------------------------------------------------------------------

bool URLPresetFunctionLibrary::StructToJsonNative(const UScriptStruct* Struct, const void* Data, FString& OutJson)
{
	OutJson.Reset();

	if (Struct == nullptr || Data == nullptr)
	{
		UE_LOG(LogDeepRL, Error, TEXT("StructToJson: the struct pin is not connected or is invalid."));
		return false;
	}

	if (!FJsonObjectConverter::UStructToJsonObjectString(Struct, Data, OutJson, /*CheckFlags*/ 0, /*SkipFlags*/ 0))
	{
		UE_LOG(LogDeepRL, Error, TEXT("StructToJson: cannot serialize %s."), *Struct->GetName());
		OutJson.Reset();
		return false;
	}

	return true;
}

bool URLPresetFunctionLibrary::JsonToStructNative(const FString& Json, const UScriptStruct* Struct, void* Data)
{
	if (Struct == nullptr || Data == nullptr)
	{
		UE_LOG(LogDeepRL, Error, TEXT("JsonToStruct: the struct pin is not connected or is invalid."));
		return false;
	}

	TSharedPtr<FJsonObject> JsonObject;
	const TSharedRef<TJsonReader<>> Reader = TJsonReaderFactory<>::Create(Json);
	if (!FJsonSerializer::Deserialize(Reader, JsonObject) || !JsonObject.IsValid())
	{
		// Typical case of a file truncated by an abrupt stop. The structure stays intact.
		UE_LOG(LogDeepRL, Warning, TEXT("JsonToStruct: invalid or truncated JSON document."));
		return false;
	}

	if (!FJsonObjectConverter::JsonObjectToUStruct(JsonObject.ToSharedRef(), Struct, Data, /*CheckFlags*/ 0, /*SkipFlags*/ 0))
	{
		UE_LOG(LogDeepRL, Warning, TEXT("JsonToStruct: the document does not match %s."), *Struct->GetName());
		return false;
	}

	return true;
}

DEFINE_FUNCTION(URLPresetFunctionLibrary::execStructToJson)
{
	// The stack must be read in exactly the order in which the parameters are declared.
	// A swap does not show at compile time: it reads a wrong address at run time.
	Stack.MostRecentProperty = nullptr;
	Stack.MostRecentPropertyAddress = nullptr;
	Stack.StepCompiledIn<FStructProperty>(nullptr);
	const void* StructData = Stack.MostRecentPropertyAddress;
	const FStructProperty* StructProp = CastField<FStructProperty>(Stack.MostRecentProperty);

	P_GET_PROPERTY_REF(FStrProperty, OutJson);

	P_FINISH;

	bool bSuccess = false;
	P_NATIVE_BEGIN;
	bSuccess = StructToJsonNative(StructProp ? StructProp->Struct : nullptr, StructData, OutJson);
	P_NATIVE_END;

	*static_cast<bool*>(RESULT_PARAM) = bSuccess;
}

DEFINE_FUNCTION(URLPresetFunctionLibrary::execJsonToStruct)
{
	P_GET_PROPERTY(FStrProperty, Json);

	Stack.MostRecentProperty = nullptr;
	Stack.MostRecentPropertyAddress = nullptr;
	Stack.StepCompiledIn<FStructProperty>(nullptr);
	void* StructData = Stack.MostRecentPropertyAddress;
	const FStructProperty* StructProp = CastField<FStructProperty>(Stack.MostRecentProperty);

	P_FINISH;

	bool bSuccess = false;
	P_NATIVE_BEGIN;
	bSuccess = JsonToStructNative(Json, StructProp ? StructProp->Struct : nullptr, StructData);
	P_NATIVE_END;

	*static_cast<bool*>(RESULT_PARAM) = bSuccess;
}
