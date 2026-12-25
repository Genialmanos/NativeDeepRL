// Copyright (c) 2026 Génialmanos. See LICENSE.txt.

// Tests of RLPresetFunctionLibrary: paths, listing for drop-down menus, JSON round trip.

#include "Misc/AutomationTest.h"

#if WITH_DEV_AUTOMATION_TESTS

#include "RLPresetFunctionLibrary.h"
#include "Misc/Paths.h"
#include "UObject/StructOnScope.h"

namespace PresetLibraryTestHelpers
{
	/** Scratch folder of the tests, deleted at the end of every test that uses it. */
	const TCHAR* ScratchDir = TEXT("Tests/PresetLibrary");

	FString ScratchFile(const FString& Name)
	{
		return FString(ScratchDir) / Name;
	}

	void RemoveScratch()
	{
		for (const FString& Name : URLPresetFunctionLibrary::ListFiles(
			ERLFileRoot::Saved, ScratchDir, TEXT(""), /*bStripExtension*/ false))
		{
			URLPresetFunctionLibrary::DeleteFileAt(ERLFileRoot::Saved, ScratchFile(Name));
		}
	}
}

// A path coming from an input field must never be able to write outside its root.
IMPLEMENT_SIMPLE_AUTOMATION_TEST(
	FDeepRLPresetPathTraversalTest,
	"DeepRL.Preset.PathTraversalIsRejected",
	EAutomationTestFlags::EditorContext | EAutomationTestFlags::EngineFilter)
bool FDeepRLPresetPathTraversalTest::RunTest(const FString& Parameters)
{
	FString Resolved;

	TestFalse(TEXT("An empty path is rejected"),
		URLPresetFunctionLibrary::ResolvePath(ERLFileRoot::Saved, TEXT(""), Resolved));
	TestFalse(TEXT("A plain parent traversal is rejected"),
		URLPresetFunctionLibrary::ResolvePath(ERLFileRoot::Saved, TEXT("../secret.json"), Resolved));
	TestFalse(TEXT("A buried parent traversal is rejected"),
		URLPresetFunctionLibrary::ResolvePath(ERLFileRoot::Saved, TEXT("Presets/../../secret.json"), Resolved));
	TestFalse(TEXT("A parent traversal with Windows separators is rejected"),
		URLPresetFunctionLibrary::ResolvePath(ERLFileRoot::Saved, TEXT("Presets\\..\\..\\secret.json"), Resolved));
	TestFalse(TEXT("An absolute path is rejected"),
		URLPresetFunctionLibrary::ResolvePath(ERLFileRoot::Saved, TEXT("C:/Windows/system.ini"), Resolved));
	TestFalse(TEXT("A POSIX root path is rejected"),
		URLPresetFunctionLibrary::ResolvePath(ERLFileRoot::Saved, TEXT("/etc/passwd"), Resolved));

	TestTrue(TEXT("A normal relative path is accepted"),
		URLPresetFunctionLibrary::ResolvePath(ERLFileRoot::Saved, TEXT("Presets/baseline.json"), Resolved));
	TestTrue(TEXT("The resolved path stays under the root"),
		Resolved.StartsWith(URLPresetFunctionLibrary::GetRootDirectory(ERLFileRoot::Saved)));

	// The two roots must be distinct; otherwise campaign versioning and the run library would end
	// up in the same place.
	TestNotEqual(TEXT("Saved and Project are two distinct roots"),
		URLPresetFunctionLibrary::GetRootDirectory(ERLFileRoot::Saved),
		URLPresetFunctionLibrary::GetRootDirectory(ERLFileRoot::Project));

	return true;
}

// A freely typed name must stay usable as a file name.
IMPLEMENT_SIMPLE_AUTOMATION_TEST(
	FDeepRLPresetFileStemTest,
	"DeepRL.Preset.FileStemIsAlwaysUsable",
	EAutomationTestFlags::EditorContext | EAutomationTestFlags::EngineFilter)
bool FDeepRLPresetFileStemTest::RunTest(const FString& Parameters)
{
	const FString Nasty = URLPresetFunctionLibrary::MakeSafeFileStem(
		TEXT("  baseline \"ref\", 5x5 / trial  "), TEXT("preset"));

	AddInfo(FString::Printf(TEXT("Normalized name: %s"), *Nasty));
	TestFalse(TEXT("No quote left"), Nasty.Contains(TEXT("\"")));
	TestFalse(TEXT("No path separator left"), Nasty.Contains(TEXT("/")));
	TestFalse(TEXT("No space left"), Nasty.Contains(TEXT(" ")));
	TestTrue(TEXT("The readable part of the name survives"), Nasty.Contains(TEXT("baseline")));

	// An empty name would give a file without a name, overwritten at every save; this is what
	// produced Saved/Models/.bin.
	TestEqual(TEXT("An empty name falls back to the fallback"),
		URLPresetFunctionLibrary::MakeSafeFileStem(TEXT("   "), TEXT("preset")), FString(TEXT("preset")));
	TestFalse(TEXT("An empty fallback never produces an empty name"),
		URLPresetFunctionLibrary::MakeSafeFileStem(TEXT(""), TEXT("")).IsEmpty());

	TestTrue(TEXT("The length stays bounded"),
		URLPresetFunctionLibrary::MakeSafeFileStem(FString::ChrN(400, 'a'), TEXT("preset")).Len() <= 80);

	return true;
}

// What the preset drop-down consumes: a sorted list, without extension, empty if missing.
IMPLEMENT_SIMPLE_AUTOMATION_TEST(
	FDeepRLPresetListingTest,
	"DeepRL.Preset.ListingFeedsDropdown",
	EAutomationTestFlags::EditorContext | EAutomationTestFlags::EngineFilter)
bool FDeepRLPresetListingTest::RunTest(const FString& Parameters)
{
	using namespace PresetLibraryTestHelpers;
	RemoveScratch();

	// A folder that does not exist yet is the normal case on first launch: empty list, no error.
	TestEqual(TEXT("A missing folder gives an empty list"),
		URLPresetFunctionLibrary::ListFiles(ERLFileRoot::Saved, TEXT("Tests/FolderThatDoesNotExist"), TEXT("json")).Num(), 0);

	// Written out of order on purpose: sorting is what keeps the menu order stable.
	TestTrue(TEXT("Writes zeta"), URLPresetFunctionLibrary::SaveTextFile(ERLFileRoot::Saved, ScratchFile(TEXT("zeta.json")), TEXT("{}")));
	TestTrue(TEXT("Writes alpha"), URLPresetFunctionLibrary::SaveTextFile(ERLFileRoot::Saved, ScratchFile(TEXT("alpha.json")), TEXT("{}")));
	TestTrue(TEXT("Writes midi"), URLPresetFunctionLibrary::SaveTextFile(ERLFileRoot::Saved, ScratchFile(TEXT("midi.json")), TEXT("{}")));
	TestTrue(TEXT("Writes a CSV to ignore"), URLPresetFunctionLibrary::SaveTextFile(ERLFileRoot::Saved, ScratchFile(TEXT("other.csv")), TEXT("a,b")));

	const TArray<FString> Names = URLPresetFunctionLibrary::ListFiles(ERLFileRoot::Saved, ScratchDir, TEXT("json"));
	if (TestEqual(TEXT("Only .json files are listed"), Names.Num(), 3))
	{
		TestEqual(TEXT("Sorted: alpha first"), Names[0], FString(TEXT("alpha")));
		TestEqual(TEXT("Sorted: midi next"), Names[1], FString(TEXT("midi")));
		TestEqual(TEXT("Sorted: zeta last"), Names[2], FString(TEXT("zeta")));
	}

	// The three spellings of the extension must give the same result.
	TestEqual(TEXT("\".json\" is the same as \"json\""),
		URLPresetFunctionLibrary::ListFiles(ERLFileRoot::Saved, ScratchDir, TEXT(".json")).Num(), 3);
	TestEqual(TEXT("\"*.json\" is the same as \"json\""),
		URLPresetFunctionLibrary::ListFiles(ERLFileRoot::Saved, ScratchDir, TEXT("*.json")).Num(), 3);
	TestEqual(TEXT("An empty extension lists everything"),
		URLPresetFunctionLibrary::ListFiles(ERLFileRoot::Saved, ScratchDir, TEXT("")).Num(), 4);

	const TArray<FString> WithExt = URLPresetFunctionLibrary::ListFiles(
		ERLFileRoot::Saved, ScratchDir, TEXT("json"), /*bStripExtension*/ false);
	if (WithExt.Num() > 0)
	{
		TestTrue(TEXT("bStripExtension=false keeps the extension"), WithExt[0].EndsWith(TEXT(".json")));
	}

	// Text round trip, and append at the end of the file.
	FString ReadBack;
	TestTrue(TEXT("Reads back"), URLPresetFunctionLibrary::LoadTextFile(ERLFileRoot::Saved, ScratchFile(TEXT("alpha.json")), ReadBack));
	TestEqual(TEXT("Same content"), ReadBack, FString(TEXT("{}")));

	TestTrue(TEXT("Appends at the end"), URLPresetFunctionLibrary::AppendTextFile(ERLFileRoot::Saved, ScratchFile(TEXT("alpha.json")), TEXT("more")));
	TestTrue(TEXT("Reads back after the append"), URLPresetFunctionLibrary::LoadTextFile(ERLFileRoot::Saved, ScratchFile(TEXT("alpha.json")), ReadBack));
	TestEqual(TEXT("The appended text follows the existing content"), ReadBack, FString(TEXT("{}more")));

	// Appending to a missing file must create it; otherwise the first line of an evaluation curve
	// would be lost.
	TestTrue(TEXT("The append creates the missing file"),
		URLPresetFunctionLibrary::AppendTextFile(ERLFileRoot::Saved, ScratchFile(TEXT("new.csv")), TEXT("header\n")));
	TestTrue(TEXT("The created file exists"),
		URLPresetFunctionLibrary::FileExistsAt(ERLFileRoot::Saved, ScratchFile(TEXT("new.csv"))));

	TestTrue(TEXT("Deletes"), URLPresetFunctionLibrary::DeleteFileAt(ERLFileRoot::Saved, ScratchFile(TEXT("new.csv"))));
	TestFalse(TEXT("The deleted file is gone"),
		URLPresetFunctionLibrary::FileExistsAt(ERLFileRoot::Saved, ScratchFile(TEXT("new.csv"))));

	RemoveScratch();
	return true;
}

// JSON round trip on the project's real UserDefinedStruct.
IMPLEMENT_SIMPLE_AUTOMATION_TEST(
	FDeepRLPresetJsonRoundTripTest,
	"DeepRL.Preset.JsonRoundTrip",
	EAutomationTestFlags::EditorContext | EAutomationTestFlags::EngineFilter)
bool FDeepRLPresetJsonRoundTripTest::RunTest(const FString& Parameters)
{
	const TCHAR* PresetLibraryStructPath = TEXT("/Deep_Learning_and_Reinforcement_Learning/Demo_Plugin/Struct/ST_RLPreset.ST_RLPreset");
	UScriptStruct* PresetStruct = LoadObject<UScriptStruct>(nullptr, PresetLibraryStructPath);
	if (PresetStruct == nullptr)
	{
		AddWarning(FString::Printf(TEXT("Asset missing, test skipped: %s"), PresetLibraryStructPath));
		return true;
	}

	// Finds Preset_name by its readable name: a UserDefinedStruct suffixes its fields with a GUID.
	FProperty* NameProp = nullptr;
	for (TFieldIterator<FProperty> It(PresetStruct); It; ++It)
	{
		if (PresetStruct->GetAuthoredNameForField(*It) == TEXT("Preset_name"))
		{
			NameProp = *It;
			break;
		}
	}
	if (!TestNotNull(TEXT("The Preset_name field exists"), NameProp))
	{
		return false;
	}

	FStructOnScope Source(PresetStruct);
	const FString Nasty = TEXT("baseline \"ref\", 5x5 — naïve café");
	CastFieldChecked<FStrProperty>(NameProp)->SetPropertyValue_InContainer(Source.GetStructMemory(), Nasty);

	FString Json;
	if (!TestTrue(TEXT("Serialization"),
		URLPresetFunctionLibrary::StructToJsonNative(PresetStruct, Source.GetStructMemory(), Json)))
	{
		return false;
	}
	TestFalse(TEXT("The JSON is not empty"), Json.IsEmpty());

	// What FJsonObjectConverter actually produces on a UserDefinedStruct: this trace shows whether
	// the field names carry their GUID suffix.
	AddInfo(FString::Printf(TEXT("JSON (%d characters): %s"), Json.Len(), *Json.Left(600)));

	FStructOnScope Target(PresetStruct);
	if (!TestTrue(TEXT("Deserialization"),
		URLPresetFunctionLibrary::JsonToStructNative(Json, PresetStruct, Target.GetStructMemory())))
	{
		return false;
	}

	const FString RoundTripped = CastFieldChecked<FStrProperty>(NameProp)
		->GetPropertyValue_InContainer(Target.GetStructMemory());
	TestEqual(TEXT("The name survives the round trip, quotes and accents included"), RoundTripped, Nasty);

	// A file truncated by an abrupt stop must not leave a half-filled structure.
	FStructOnScope Untouched(PresetStruct);
	CastFieldChecked<FStrProperty>(NameProp)->SetPropertyValue_InContainer(Untouched.GetStructMemory(), TEXT("intact"));

	AddExpectedError(TEXT("invalid or truncated JSON document"), EAutomationExpectedErrorFlags::Contains, 0);
	TestFalse(TEXT("A truncated JSON fails"),
		URLPresetFunctionLibrary::JsonToStructNative(Json.Left(Json.Len() / 2), PresetStruct, Untouched.GetStructMemory()));
	TestEqual(TEXT("A failure leaves the structure intact"),
		CastFieldChecked<FStrProperty>(NameProp)->GetPropertyValue_InContainer(Untouched.GetStructMemory()),
		FString(TEXT("intact")));

	// A null structure is the case of an unconnected wildcard pin.
	FString Ignored;
	AddExpectedError(TEXT("struct pin is not connected"), EAutomationExpectedErrorFlags::Contains, 0);
	TestFalse(TEXT("A null structure fails cleanly"),
		URLPresetFunctionLibrary::StructToJsonNative(nullptr, Source.GetStructMemory(), Ignored));

	return true;
}

#endif // WITH_DEV_AUTOMATION_TESTS
