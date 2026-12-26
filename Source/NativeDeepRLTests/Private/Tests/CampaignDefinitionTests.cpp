// Copyright (c) 2026 Génialmanos. See LICENSE.txt.

#include "Misc/AutomationTest.h"

#if WITH_DEV_AUTOMATION_TESTS
#include "RLCampaignDefinitionFunctionLibrary.h"
#include "RLPresetFunctionLibrary.h"
#include "Engine/DataTable.h"
#include "HAL/FileManager.h"
#include "Misc/FileHelper.h"
#include "Misc/Guid.h"
#include "Misc/Paths.h"

namespace
{
	UDataTable* Schema()
	{
		return LoadObject<UDataTable>(nullptr,TEXT("/Deep_Learning_and_Reinforcement_Learning/Demo_Plugin/Table/DT_RLCampaign.DT_RLCampaign"));
	}
	FString ConfigJson()
	{
		return TEXT(R"({"common":{"algorithm":"Deep_Q-Learning","max_steps_per_episode":100},"stop":{"max_total_steps":1000},"evaluations":{"trigger_at":[500],"trigger_unit":["Steps"],"test_amount":[10],"test_unit":["Episodes"],"eval_after_max_episode":true,"last_eval_amount":20,"last_eval_unit":"Episodes"},"discrete_env":{"map_width":5,"map_height":5,"lava_count":1,"wall_count":1,"bonus_count":1,"view_radius":2},"dql":{"hidden_layers":[102,16,4]}})");
	}
	/**
	 * The campaign CSVs read by these tests are research presets of the supplied host project
	 * (its CampaignPresets folder), not plugin files. In another host project they are absent:
	 * the test is then skipped with a warning instead of failing.
	 */
	bool SkipWithoutHostPreset(FAutomationTestBase& Test,const FString& File)
	{
		if(FPaths::FileExists(FPaths::ProjectDir()/TEXT("CampaignPresets")/File)) return false;
		Test.AddWarning(FString::Printf(TEXT("Skipped: CampaignPresets/%s belongs to the supplied host project and is not in this project."),*File));
		return true;
	}
}

IMPLEMENT_SIMPLE_AUTOMATION_TEST(FCampaignDefinitionRoundTrip,"DeepRL.CampaignDefinition.RoundTrip",
	EAutomationTestFlags::EditorContext|EAutomationTestFlags::EngineFilter)
bool FCampaignDefinitionRoundTrip::RunTest(const FString&)
{
	if(SkipWithoutHostPreset(*this,TEXT("DT_RLCampaign_preflight.csv"))) return true;
	UDataTable* Source=Schema(); if(!TestNotNull(TEXT("Current row schema is available"),Source)) return false;
	UDataTable* Table=nullptr; TArray<FName> Names; TArray<int32> Counts; FString Error;
	if(!TestTrue(TEXT("Existing CSV imports into a transient table"),URLCampaignDefinitionFunctionLibrary::LoadCampaignSource(TEXT("CSV/DT_RLCampaign_preflight.csv"),Source,Table,Names,Counts,Error)))
	{ AddError(Error); return false; }
	TestEqual(TEXT("Existing preflight has eight rows"),Names.Num(),8);
	TestTrue(TEXT("Production table is never the import target"),Table!=Source && Table->HasAnyFlags(RF_Transient)==false && Table->GetOutermost()==GetTransientPackage());
	FString Saved;
	TestTrue(TEXT("Save an isolated definition"),URLCampaignDefinitionFunctionLibrary::SaveCampaignDefinition(Table,Names,TEXT("Tests_CampaignDefinition"),Saved,Error));
	UDataTable* Reload=nullptr; TArray<FName> ReloadNames; TArray<int32> ReloadCounts;
	TestTrue(TEXT("Definition reload validates fingerprint"),URLCampaignDefinitionFunctionLibrary::LoadCampaignSource(Saved,Source,Reload,ReloadNames,ReloadCounts,Error));
	TestTrue(TEXT("Explicit row order survives round trip"),Names==ReloadNames);
	TestTrue(TEXT("Repeat counts survive round trip"),Counts==ReloadCounts);
	FString Path=FPaths::ProjectSavedDir()/TEXT("CampaignDefinitions")/Saved.Mid(6), Text;
	FFileHelper::LoadFileToString(Text,*Path); Text.ReplaceInline(TEXT("\"fingerprint\": \""),TEXT("\"fingerprint\": \"changed"));
	FFileHelper::SaveStringToFile(Text,*Path);
	TestFalse(TEXT("Tampered definition is rejected"),URLCampaignDefinitionFunctionLibrary::LoadCampaignSource(Saved,Source,Reload,ReloadNames,ReloadCounts,Error));
	IFileManager::Get().Delete(*Path);
	TestFalse(TEXT("Source traversal is rejected"),URLCampaignDefinitionFunctionLibrary::LoadCampaignSource(TEXT("CSV/../outside.csv"),Source,Reload,ReloadNames,ReloadCounts,Error));
	TestFalse(TEXT("Unknown source is rejected"),URLCampaignDefinitionFunctionLibrary::LoadCampaignSource(TEXT("Something else"),Source,Reload,ReloadNames,ReloadCounts,Error));
	return true;
}

IMPLEMENT_SIMPLE_AUTOMATION_TEST(FCampaignDefinitionValidation,"DeepRL.CampaignDefinition.ValidationAndDuration",
	EAutomationTestFlags::EditorContext|EAutomationTestFlags::EngineFilter)
bool FCampaignDefinitionValidation::RunTest(const FString&)
{
	const FString Config=ConfigJson();
	const FString Preset=TEXT("{\"preset_name\":\"Test\",\"repeat_count\":2,\"seed_start\":123,\"seed_step\":1,\"config\":")+Config+TEXT("}");
	FString Error;
	{
		// The menu selects this source by default, so the shipped table must pass the campaign checks.
		UDataTable* BuiltIn=nullptr; TArray<FName> Rows; TArray<int32> Repeats;
		if(!TestTrue(TEXT("The built-in campaign is accepted"),URLCampaignDefinitionFunctionLibrary::LoadCampaignSource(TEXT("Built-in DataTable"),Schema(),BuiltIn,Rows,Repeats,Error))) AddError(Error);
		TestTrue(TEXT("The built-in campaign has a bounded duration"),URLCampaignDefinitionFunctionLibrary::EstimateCampaignDuration(BuiltIn,Rows,false,0).Bounded);
	}
	FRLCampaignQueueEntry Queue;
	TestTrue(TEXT("Text seeds retain exact int32 precision"),URLCampaignDefinitionFunctionLibrary::ParseCampaignQueueEntry(TEXT("preset"),TEXT("1"),TEXT("2147483647"),TEXT("0"),Queue,Error));
	TestEqual(TEXT("Seed is not rounded through float"),Queue.SeedStart,MAX_int32);
	TestFalse(TEXT("Trailing numeric garbage rejected"),URLCampaignDefinitionFunctionLibrary::ParseCampaignQueueEntry(TEXT("preset"),TEXT("2x"),TEXT("1"),TEXT("1"),Queue,Error));
	{
		// The menu builds its queue preview with an empty first row; it must not try to read "Presets/.json".
		FRLCampaignQueueEntry Unnamed; Unnamed.RepeatCount=1;
		UDataTable* UnnamedTable=nullptr; TArray<FName> UnnamedNames; TArray<int32> UnnamedCounts;
		TestFalse(TEXT("A queue row without a preset is refused"),URLCampaignDefinitionFunctionLibrary::BuildPresetCampaign({Unnamed},Schema(),UnnamedTable,UnnamedNames,UnnamedCounts,Error));
		TestEqual(TEXT("The refusal asks for a preset"),Error,FString(TEXT("Select a saved preset.")));
		TestNull(TEXT("No table is returned"),UnnamedTable);
	}
	TestTrue(TEXT("Complete checkpoint configuration validates"),URLCampaignDefinitionFunctionLibrary::ValidatePresetJson(Preset,Error));
	TestFalse(TEXT("Empty preset is rejected"),URLCampaignDefinitionFunctionLibrary::ValidatePresetJson(TEXT("{}"),Error));
	FString Invalid=Preset.Replace(TEXT("\"test_amount\":[10]"),TEXT("\"test_amount\":[]"));
	TestFalse(TEXT("Mismatched checkpoint arrays fail"),URLCampaignDefinitionFunctionLibrary::ValidatePresetJson(Invalid,Error));
	Invalid=Preset.Replace(TEXT("\"max_total_steps\":1000"),TEXT("\"max_total_steps\":0"));
	TestFalse(TEXT("Unattended rows need a stop"),URLCampaignDefinitionFunctionLibrary::ValidatePresetJson(Invalid,Error));
	Invalid=Preset.Replace(TEXT("\"max_steps_per_episode\":100"),TEXT("\"max_steps_per_episode\":0"));
	TestFalse(TEXT("Unbounded hard episodes fail"),URLCampaignDefinitionFunctionLibrary::ValidatePresetJson(Invalid,Error));
	Invalid=Preset.Replace(TEXT("\"seed_start\":123"),TEXT("\"seed_start\":2147483647"));
	TestFalse(TEXT("Repeat seed overflow is rejected"),URLCampaignDefinitionFunctionLibrary::ValidatePresetJson(Invalid,Error));
	auto E=URLCampaignDefinitionFunctionLibrary::EstimateExperimentDuration(Config,true,10);
	TestTrue(TEXT("Step-limited experiment has a duration budget"),E.Bounded);
	TestEqual(TEXT("Training, evaluation and both hard suites included"),E.BudgetSteps,6000.0);
	auto Without=URLCampaignDefinitionFunctionLibrary::EstimateExperimentDuration(Config,false,10);
	TestEqual(TEXT("Disabled hard maps remove only their work"),Without.BudgetSteps,4000.0);
	Invalid=Config.Replace(TEXT("\"max_total_steps\":1000"),TEXT("\"max_win\":10"));
	TestFalse(TEXT("Outcome-only stop cannot invent a bounded ETA"),URLCampaignDefinitionFunctionLibrary::EstimateExperimentDuration(Invalid,true,10).Bounded);
	TestFalse(TEXT("Tiny samples do not overwrite calibration"),URLCampaignDefinitionFunctionLibrary::RecordDurationSample(Config,2,1));
	TestFalse(TEXT("Missing hard maps cannot produce an optimistic ETA"),URLCampaignDefinitionFunctionLibrary::EstimateExperimentDuration(Config,true,0).Bounded);
	const FString Attempt=URLCampaignDefinitionFunctionLibrary::MakeCampaignRunIdentity(TEXT("Campaign"),TEXT("VeryLongRowNameForThisTest"),MAX_int32,MAX_int32);
	TestTrue(TEXT("Attempt identity fits existing log limit"),Attempt.Len()<=80);
	TestNotEqual(TEXT("Same row/seed gets a fresh attempt identity"),Attempt,URLCampaignDefinitionFunctionLibrary::MakeCampaignRunIdentity(TEXT("Campaign"),TEXT("VeryLongRowNameForThisTest"),MAX_int32,MAX_int32));
	return true;
}

IMPLEMENT_SIMPLE_AUTOMATION_TEST(FCampaignDefinitionResume,"DeepRL.CampaignDefinition.ResumeSnapshot",
	EAutomationTestFlags::EditorContext|EAutomationTestFlags::EngineFilter)
bool FCampaignDefinitionResume::RunTest(const FString&)
{
	if(SkipWithoutHostPreset(*this,TEXT("DT_RLCampaign_preflight.csv"))) return true;
	UDataTable* Table=nullptr; TArray<FName> Names; TArray<int32> Counts; FString Error;
	if(!URLCampaignDefinitionFunctionLibrary::LoadCampaignSource(TEXT("CSV/DT_RLCampaign_preflight.csv"),Schema(),Table,Names,Counts,Error)) { AddError(Error); return false; }
	FString Id;
	if(!TestTrue(TEXT("New session persists definition before progress"),URLCampaignDefinitionFunctionLibrary::StartCampaignSession(Table,Names,FString::ChrN(120,TEXT('X')),Id,Error))) return false;
	TestEqual(TEXT("Long label retains the complete GUID within the journal limit"),Id.Len(),80);
	TArray<FRLCampaignProgressEntry> Progress; int32 Remaining; UDataTable* Reload=nullptr; TArray<FName> Rows; TArray<int32> Repeats;
	TestTrue(TEXT("Empty journal resumes from immutable snapshot"),URLCampaignDefinitionFunctionLibrary::ResumeCampaignSession(Id,TEXT(""),Schema(),Reload,Rows,Repeats,Progress,Remaining,Error));
	TestEqual(TEXT("All eight runs remain"),Remaining,8);
	FRLCampaignProgressEntry Entry; Entry.RowName=Names[0]; Entry.RepeatIndex=0; Entry.Seed=12345; Entry.RunName=TEXT("Isolated_test_run"); Entry.Status=TEXT("Completed");
	TestTrue(TEXT("Completed row is journaled"),URLCampaignFunctionLibrary::AppendCampaignProgress(Id,Entry));
	TestTrue(TEXT("Completed run is not replayed"),URLCampaignDefinitionFunctionLibrary::ResumeCampaignSession(Id,TEXT(""),Schema(),Reload,Rows,Repeats,Progress,Remaining,Error));
	TestEqual(TEXT("Seven runs remain"),Remaining,7);
	TestEqual(TEXT("One completed progress entry retained"),Progress.Num(),1);
	const FString Snapshot=FPaths::ProjectSavedDir()/TEXT("Campaigns")/(Id+TEXT(".definition.json"));
	FString Text; FFileHelper::LoadFileToString(Text,*Snapshot); FFileHelper::SaveStringToFile(Text+TEXT(" "),*Snapshot);
	TestFalse(TEXT("Journal binds the exact snapshot"),URLCampaignDefinitionFunctionLibrary::ResumeCampaignSession(Id,TEXT(""),Schema(),Reload,Rows,Repeats,Progress,Remaining,Error));
	IFileManager::Get().Delete(*Snapshot); IFileManager::Get().Delete(*URLCampaignFunctionLibrary::GetCampaignProgressPath(Id));
	return true;
}
IMPLEMENT_SIMPLE_AUTOMATION_TEST(FCampaignCsvValues,"DeepRL.CampaignDefinition.ImportedValuesAndQueue",
	EAutomationTestFlags::EditorContext|EAutomationTestFlags::EngineFilter)
bool FCampaignCsvValues::RunTest(const FString&)
{
	for(const TCHAR* File : {TEXT("DT_RLCampaign_preflight.csv"),TEXT("DT_RLCampaign_DQL_preflight_v2.csv"),TEXT("DT_RLCampaign_DQL_full_v2.csv")})
	{
		if(SkipWithoutHostPreset(*this,File)) return true;
	}
	UDataTable* Table=nullptr; TArray<FName> Names; TArray<int32> Counts; FString Error, FirstPreset;
	for(const FString File : {TEXT("DT_RLCampaign_preflight.csv"),TEXT("DT_RLCampaign_DQL_preflight_v2.csv"),TEXT("DT_RLCampaign_DQL_full_v2.csv")})
	{
		if(!TestTrue(*File,URLCampaignDefinitionFunctionLibrary::LoadCampaignSource(TEXT("CSV/")+File,Schema(),Table,Names,Counts,Error))) { AddError(Error); return false; }
		const bool Full=File.Contains(TEXT("full")), Legacy=File==TEXT("DT_RLCampaign_preflight.csv");
		TestEqual(TEXT("All expected rows imported"),Names.Num(),Full ? 192 : 8);
		for(FName Name:Names)
		{
			FString Text; URLPresetFunctionLibrary::StructToJsonNative(Table->GetRowStruct(),Table->GetRowMap().FindChecked(Name),Text);
			FString Compact=Text.Replace(TEXT(" "),TEXT("")).Replace(TEXT("\t"),TEXT("")).Replace(TEXT("\r"),TEXT("")).Replace(TEXT("\n"),TEXT(""));
			TestTrue(TEXT("Imported checkpoints are Steps"),Compact.Contains(Full ? TEXT("\"trigger_unit\":[\"Steps\",\"Steps\",\"Steps\"]") : TEXT("\"trigger_unit\":[\"Steps\",\"Steps\"]")));
			const FString Unit=Full || Legacy ? TEXT("Episodes") : TEXT("Steps");
			TestTrue(TEXT("Imported evaluation unit"),Compact.Contains(TEXT("\"test_unit\":[\"")+Unit+TEXT("\",\"")+Unit+TEXT("\"")));
			TestTrue(TEXT("Imported final unit"),Compact.Contains(TEXT("\"last_eval_unit\":\"")+Unit+TEXT("\"")));

			if(!Full && !Legacy && FirstPreset.IsEmpty()) FirstPreset=Text;
		}
	}
	const FString Filename=TEXT("Tests_Queue_")+FGuid::NewGuid().ToString(EGuidFormats::Digits)+TEXT(".json");
	const FString Path=FPaths::ProjectSavedDir()/TEXT("Presets")/Filename;
	FFileHelper::SaveStringToFile(FirstPreset,*Path);
	FRLCampaignQueueEntry A; A.PresetFile=Filename; A.RepeatCount=2; A.SeedStart=41; A.SeedStep=7;
	FRLCampaignQueueEntry B=A; B.RepeatCount=3; B.SeedStart=101;
	TestTrue(TEXT("Repeated preset creates independent ordered entries"),URLCampaignDefinitionFunctionLibrary::BuildPresetCampaign({A,B},Schema(),Table,Names,Counts,Error));
	TestEqual(TEXT("Two independent rows"),Names.Num(),2);
	TestTrue(TEXT("Independent repeat counts"),Counts==TArray<int32>({2,3}));
	IFileManager::Get().Delete(*Path);
	return true;
}
#endif
