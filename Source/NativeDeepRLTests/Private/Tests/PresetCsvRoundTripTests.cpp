// Copyright (c) 2026 Génialmanos. See LICENSE.txt.

#include "Misc/AutomationTest.h"

#if WITH_DEV_AUTOMATION_TESTS && WITH_EDITOR

#include "Engine/DataTable.h"
#include "UObject/Package.h"
#include "UObject/StructOnScope.h"

/**
 * Spike L1b: checks the round trip of an experiment preset between an Unreal struct literal and
 * the DataTable importer.
 *
 * Question settled here: ExportTextItem on a UserDefinedStruct emits the mangled internal names
 * ("Experiment_name_44_38E7038D..."), while the DataTable CSV importer accepts the readable
 * names. If export and import do not speak the same dialect, a preset written by the menu cannot
 * be read back, and the CSV format must be replaced by the DataTable JSON import.
 *
 * The test depends on two project assets. They are optional on purpose: the plugin must stay
 * testable on its own, so their absence produces a warning, not a failure.
 */

namespace
{
	const TCHAR* PresetStructPath = TEXT("/Deep_Learning_and_Reinforcement_Learning/Demo_Plugin/Struct/ST_RLPreset.ST_RLPreset");

	/**
	 * Finds a property by its display name. Required for a UserDefinedStruct: GetFName() returns the
	 * mangled name; only GetAuthoredNameForField exposes "Preset_name".
	 */
	FProperty* FindPropertyByAuthoredName(const UStruct* Struct, const FString& AuthoredName)
	{
		for (TFieldIterator<FProperty> It(Struct); It; ++It)
		{
			if (Struct->GetAuthoredNameForField(*It) == AuthoredName)
			{
				return *It;
			}
		}
		return nullptr;
	}

	/**
	 * Goes one level down into a nested struct, naming the field by its readable name.
	 * Returns nullptr if the field does not exist or is not a struct.
	 */
	void* ResolveNestedStruct(const UStruct* OuterStruct, void* OuterMemory, const FString& AuthoredName, const UStruct*& OutInnerStruct)
	{
		OutInnerStruct = nullptr;

		FProperty* Property = FindPropertyByAuthoredName(OuterStruct, AuthoredName);
		FStructProperty* StructProperty = CastField<FStructProperty>(Property);
		if (StructProperty == nullptr)
		{
			return nullptr;
		}

		OutInnerStruct = StructProperty->Struct;
		return StructProperty->ContainerPtrToValuePtr<void>(OuterMemory);
	}

	/**
	 * RFC 4180 escaping, matching the campaign journal.
	 * Prefixed like every other local symbol in this file: in a unity build the anonymous
	 * namespaces of several .cpp files merge into one translation unit, and
	 * RLCampaignFunctionLibrary.cpp declares an EscapeCsvField of its own. Without the prefix the
	 * build breaks as soon as both files land in the same unity blob, which depends on the
	 * adaptive grouping and can stay dormant for a long time.
	 */
	FString PresetEscapeCsvField(const FString& In)
	{
		if (!In.Contains(TEXT(",")) && !In.Contains(TEXT("\"")) && !In.Contains(TEXT("\n")))
		{
			return In;
		}

		FString Out = In;
		Out.ReplaceInline(TEXT("\""), TEXT("\"\""));
		return FString::Printf(TEXT("\"%s\""), *Out);
	}
}

IMPLEMENT_SIMPLE_AUTOMATION_TEST(
	FDeepRLPresetCsvRoundTripTest,
	"DeepRL.Campaign.PresetCsvRoundTrip",
	EAutomationTestFlags::EditorContext | EAutomationTestFlags::EngineFilter)

bool FDeepRLPresetCsvRoundTripTest::RunTest(const FString& Parameters)
{
	UScriptStruct* PresetStruct = LoadObject<UScriptStruct>(nullptr, PresetStructPath);
	if (PresetStruct == nullptr)
	{
		AddWarning(FString::Printf(TEXT("Asset missing, spike skipped: %s"), PresetStructPath));
		return true;
	}

	// --- Field names actually exposed ------------------------------------------------------------

	TArray<FString> AuthoredNames;
	TArray<FString> InternalNames;
	for (TFieldIterator<FProperty> It(PresetStruct); It; ++It)
	{
		AuthoredNames.Add(PresetStruct->GetAuthoredNameForField(*It));
		InternalNames.Add(It->GetName());
	}

	AddInfo(FString::Printf(TEXT("Authored fields: %s"), *FString::Join(AuthoredNames, TEXT(" | "))));
	AddInfo(FString::Printf(TEXT("Internal fields: %s"), *FString::Join(InternalNames, TEXT(" | "))));

	FProperty* PresetNameProp = FindPropertyByAuthoredName(PresetStruct, TEXT("Preset_name"));
	FProperty* ConfigProp = FindPropertyByAuthoredName(PresetStruct, TEXT("Config"));
	FProperty* RepeatProp = FindPropertyByAuthoredName(PresetStruct, TEXT("Repeat_count"));

	if (!TestNotNull(TEXT("The Preset_name field exists"), PresetNameProp)
		|| !TestNotNull(TEXT("The Config field exists"), ConfigProp)
		|| !TestNotNull(TEXT("The Repeat_count field exists"), RepeatProp))
	{
		return false;
	}

	// --- Export direction: what a preset writer would produce --------------------------------------

	FStructOnScope Instance(PresetStruct);
	uint8* InstanceMemory = Instance.GetStructMemory();

	// Deliberately awkward values: the name contains the three characters that break a naive CSV.
	const FString NastyName = TEXT("baseline \"ref\", 5x5");
	PresetNameProp->ContainerPtrToValuePtr<void>(InstanceMemory);
	CastFieldChecked<FStrProperty>(PresetNameProp)->SetPropertyValue_InContainer(InstanceMemory, NastyName);
	CastFieldChecked<FIntProperty>(RepeatProp)->SetPropertyValue_InContainer(InstanceMemory, 7);

	FString ConfigLiteral;
	ConfigProp->ExportTextItem_Direct(
		ConfigLiteral,
		ConfigProp->ContainerPtrToValuePtr<void>(InstanceMemory),
		nullptr,
		nullptr,
		PPF_None);

	TestTrue(TEXT("The Config literal is not empty"), !ConfigLiteral.IsEmpty());
	AddInfo(FString::Printf(TEXT("Config literal (%d characters): %s"), ConfigLiteral.Len(), *ConfigLiteral.Left(400)));

	// The tipping point of the spike: if the literal carries the mangled names, the CSV importer,
	// which expects the readable names, will not be able to read it back.
	const bool bLiteralUsesMangledNames = ConfigLiteral.Contains(TEXT("Experiment_name_"));
	AddInfo(FString::Printf(TEXT("The exported literal uses the mangled names: %s"), bLiteralUsesMangledNames ? TEXT("YES") : TEXT("NO")));

	// --- Direction import -----------------------------------------------------------------------

	UDataTable* Table = NewObject<UDataTable>(GetTransientPackage());
	Table->RowStruct = PresetStruct;

	const FString Csv = FString::Printf(
		TEXT("Name,Preset_name,Config,Repeat_count,Seed_start,Seed_step,Enabled\n")
		TEXT("baseline,%s,%s,%d,12345,1,True\n"),
		*PresetEscapeCsvField(NastyName),
		*PresetEscapeCsvField(ConfigLiteral),
		7);

	const TArray<FString> Problems = Table->CreateTableFromCSVString(Csv);
	for (const FString& Problem : Problems)
	{
		AddInfo(FString::Printf(TEXT("Import problem: %s"), *Problem));
	}

	TestEqual(TEXT("One row imported"), Table->GetRowNames().Num(), 1);

	uint8* Row = Table->FindRowUnchecked(FName(TEXT("baseline")));
	if (!TestNotNull(TEXT("The baseline row is found"), Row))
	{
		return false;
	}

	// --- Round-trip fidelity ----------------------------------------------------------------------

	const FString ReadName = CastFieldChecked<FStrProperty>(PresetNameProp)->GetPropertyValue_InContainer(Row);
	TestEqual(TEXT("A name with quotes and a comma survives the round trip"), ReadName, NastyName);

	const int32 ReadRepeat = CastFieldChecked<FIntProperty>(RepeatProp)->GetPropertyValue_InContainer(Row);
	TestEqual(TEXT("Repeat_count survives the round trip"), ReadRepeat, 7);

	// The heart of the spike: the nested struct must come back identical, otherwise the CSV format
	// is unusable for presets and for DT_RLCampaign alike.
	FString ReimportedLiteral;
	ConfigProp->ExportTextItem_Direct(
		ReimportedLiteral,
		ConfigProp->ContainerPtrToValuePtr<void>(Row),
		nullptr,
		nullptr,
		PPF_None);

	TestEqual(TEXT("The nested Config struct is identical after the round trip"), ReimportedLiteral, ConfigLiteral);
	TestEqual(TEXT("The import reports no problem"), Problems.Num(), 0);

	return true;
}

/**
 * Deciding question for the DT_RLCampaign Python generator: does the importer accept a literal
 * written with the READABLE NAMES ("Common=(Seed=...)") rather than with the mangled internal
 * names that ExportTextItem produces?
 *
 * If so, the campaign CSV is readable, editable by hand and stable when a struct field is deleted
 * and recreated, whereas the GUID suffixes would change. If not, the 320 rows would have to embed
 * the GUIDs and would become invalid at the slightest rework of the structs.
 *
 * The literal is PARTIAL on purpose: only three fields are given, the others must keep their
 * default value. This is what the generator needs to write only what varies from one ablation
 * configuration to the next.
 */
IMPLEMENT_SIMPLE_AUTOMATION_TEST(
	FDeepRLPresetAuthoredNameImportTest,
	"DeepRL.Campaign.PresetAuthoredNameImport",
	EAutomationTestFlags::EditorContext | EAutomationTestFlags::EngineFilter)

bool FDeepRLPresetAuthoredNameImportTest::RunTest(const FString& Parameters)
{
	UScriptStruct* PresetStruct = LoadObject<UScriptStruct>(nullptr, PresetStructPath);
	if (PresetStruct == nullptr)
	{
		AddWarning(FString::Printf(TEXT("Asset missing, spike skipped: %s"), PresetStructPath));
		return true;
	}

	UDataTable* Table = NewObject<UDataTable>(GetTransientPackage());
	Table->RowStruct = PresetStruct;

	// Literal with readable names, as a Python script would write it. It touches the three sections
	// that vary in the ablation campaign: the seed, the step budget and a Rainbow toggle.
	const FString AuthoredLiteral =
		TEXT("(Common=(Experiment_name=\"\"ablation_double\"\",Seed=4242),")
		TEXT("Stop=(Max_episodes=200,Max_total_steps=20000),")
		TEXT("DQL=(Double_deep_q-learning=True))");

	const FString Csv = FString::Printf(
		TEXT("Name,Preset_name,Config,Repeat_count,Seed_start,Seed_step,Enabled\n")
		TEXT("double,ablation_double,\"%s\",10,12345,1,True\n"),
		*AuthoredLiteral);

	const TArray<FString> Problems = Table->CreateTableFromCSVString(Csv);
	for (const FString& Problem : Problems)
	{
		AddInfo(FString::Printf(TEXT("Import problem (readable names): %s"), *Problem));
	}

	TestEqual(TEXT("One row imported"), Table->GetRowNames().Num(), 1);

	uint8* Row = Table->FindRowUnchecked(FName(TEXT("double")));
	if (!TestNotNull(TEXT("The double row is found"), Row))
	{
		return false;
	}

	const UStruct* ConfigStruct = nullptr;
	void* ConfigMemory = ResolveNestedStruct(PresetStruct, Row, TEXT("Config"), ConfigStruct);
	if (!TestNotNull(TEXT("Config is reachable"), ConfigMemory))
	{
		return false;
	}

	// Common.Seed: the most critical field of the campaign, the one that tells two runs apart.
	const UStruct* CommonStruct = nullptr;
	void* CommonMemory = ResolveNestedStruct(ConfigStruct, ConfigMemory, TEXT("Common"), CommonStruct);
	if (TestNotNull(TEXT("Common is reachable"), CommonMemory))
	{
		FProperty* SeedProp = FindPropertyByAuthoredName(CommonStruct, TEXT("Seed"));
		if (TestNotNull(TEXT("Common.Seed exists"), SeedProp))
		{
			TestEqual(TEXT("Common.Seed is imported from a readable name"),
				CastFieldChecked<FIntProperty>(SeedProp)->GetPropertyValue_InContainer(CommonMemory), 4242);
		}

		// A field NOT mentioned in the literal must keep its default: this is what lets the Python
		// generator write only what varies.
		FProperty* MapIdProp = FindPropertyByAuthoredName(CommonStruct, TEXT("MapId"));
		if (TestNotNull(TEXT("Common.MapId exists"), MapIdProp))
		{
			FString MapId;
			MapIdProp->ExportTextItem_Direct(MapId, MapIdProp->ContainerPtrToValuePtr<void>(CommonMemory), nullptr, nullptr, PPF_None);
			AddInfo(FString::Printf(TEXT("Field omitted from the literal, value kept: MapId=%s"), *MapId));
			TestTrue(TEXT("An omitted field keeps its default value"), !MapId.IsEmpty());
		}
	}

	// Stop: also checks that the field added to ST_RLExperimentConfig is in place.
	const UStruct* StopStruct = nullptr;
	void* StopMemory = ResolveNestedStruct(ConfigStruct, ConfigMemory, TEXT("Stop"), StopStruct);
	if (TestNotNull(TEXT("Stop is reachable in ST_RLExperimentConfig"), StopMemory))
	{
		FProperty* MaxEpisodesProp = FindPropertyByAuthoredName(StopStruct, TEXT("Max_episodes"));
		if (TestNotNull(TEXT("Stop.Max_episodes exists"), MaxEpisodesProp))
		{
			TestEqual(TEXT("Stop.Max_episodes is imported"),
				CastFieldChecked<FIntProperty>(MaxEpisodesProp)->GetPropertyValue_InContainer(StopMemory), 200);
		}

		FProperty* MaxStepsProp = FindPropertyByAuthoredName(StopStruct, TEXT("Max_total_steps"));
		if (TestNotNull(TEXT("Stop.Max_total_steps exists"), MaxStepsProp))
		{
			TestEqual(TEXT("Stop.Max_total_steps is imported"),
				CastFieldChecked<FIntProperty>(MaxStepsProp)->GetPropertyValue_InContainer(StopMemory), 20000);
		}
	}

	// A field name containing a hyphen, matching the real edge case in ST_DQLConfig.
	const UStruct* DqlStruct = nullptr;
	void* DqlMemory = ResolveNestedStruct(ConfigStruct, ConfigMemory, TEXT("DQL"), DqlStruct);
	if (TestNotNull(TEXT("DQL is reachable"), DqlMemory))
	{
		FProperty* DoubleProp = FindPropertyByAuthoredName(DqlStruct, TEXT("Double_deep_q-learning"));
		if (TestNotNull(TEXT("Double_deep_q-learning exists"), DoubleProp))
		{
			TestTrue(TEXT("A field name containing a hyphen is imported"),
				CastFieldChecked<FBoolProperty>(DoubleProp)->GetPropertyValue_InContainer(DqlMemory));
		}
	}

	TestEqual(TEXT("The import with readable names reports no problem"), Problems.Num(), 0);

	return true;
}

#endif
