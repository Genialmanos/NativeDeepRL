// Copyright (c) 2026 Génialmanos. See LICENSE.txt.

// Tests of the native campaign definition (schema version 2) and of the headless switches.

#include "Misc/AutomationTest.h"

#if WITH_DEV_AUTOMATION_TESTS

#include "Campaign/RLCampaignDefinitionV2.h"
#include "Campaign/RLNativeHeadlessLaunch.h"
#include "Misc/Guid.h"
#include "Misc/Parse.h"
#include "RLCampaignTestHelpers.h"

namespace RLCampaignDefinitionTestHelpers
{
	using namespace RLCampaignTestHelpers;

	bool FailsWith(const FRLCampaignDefinition& Definition, const TCHAR* ExpectedText)
	{
		TArray<FString> Errors;
		if (RLCampaignDefinitionV2::Validate(Definition, Errors))
		{
			return false;
		}
		for (const FString& Error : Errors)
		{
			if (Error.Contains(ExpectedText))
			{
				return true;
			}
		}
		return false;
	}

	/** A minimal valid definition text with one extra fragment inside the first row's SAC block. */
	FString MakeDefinitionText(const TCHAR* VersionText, const TCHAR* SacFragment = TEXT(""), const TCHAR* RootFragment = TEXT(""))
	{
		return FString::Printf(
			TEXT("{ %s %s \"name\": \"text\", \"rows\": [ { \"name\": \"only\", \"experiment\": { \"schemaVersion\": 1, \"config\": { ")
			TEXT("\"environment\": { \"classPath\": \"%s\" }, \"sac\": { %s } } } } ] }"),
			VersionText, RootFragment, RLExperimentTestHelpers::CartPoleClassPath(), SacFragment);
	}
}

IMPLEMENT_SIMPLE_AUTOMATION_TEST(FRLCampaignDefinitionRoundTripTest,
	"DeepRL.NativeCampaign.DefinitionRoundTrip",
	EAutomationTestFlags::EditorContext | EAutomationTestFlags::EngineFilter)
bool FRLCampaignDefinitionRoundTripTest::RunTest(const FString& Parameters)
{
	using namespace RLCampaignDefinitionTestHelpers;
	FRLCampaignDefinition Original = MakeContinuousDefinition();
	Original.OnRunFailure = ERLCampaignFailurePolicy::Stop;
	Original.Rows.Add(MakeRow(TEXT("disabled-row"), MakeRowConfig(ERLAlgorithm::TD3, 50), 5, 9, 3));
	Original.Rows.Last().bEnabled = false;
	Original.Rows[0].Experiment.Config.Sac.Network.HiddenLayerSizes = { 24, 12 };

	TArray<FString> Errors;
	TestTrue(TEXT("The definition is valid"), RLCampaignDefinitionV2::Validate(Original, Errors));
	FString Json;
	TestTrue(TEXT("The definition serializes"), RLCampaignDefinitionV2::ToJson(Original, Json));
	TestTrue(TEXT("The text carries schema version 2"), Json.Contains(TEXT("\"schemaVersion\": 2")));

	FRLCampaignDefinition Loaded;
	FString Error;
	TestTrue(FString::Printf(TEXT("The text loads (%s)"), *Error), RLCampaignDefinitionV2::FromJson(Json, Loaded, Error));
	FString Again;
	RLCampaignDefinitionV2::ToJson(Loaded, Again);
	TestEqual(TEXT("A second serialization is identical"), Again, Json);
	TestEqual(TEXT("Three rows"), Loaded.Rows.Num(), 3);
	TestEqual(TEXT("Failure policy"), Loaded.OnRunFailure, ERLCampaignFailurePolicy::Stop);
	if (Loaded.Rows.Num() == 3)
	{
		TestEqual(TEXT("Row name"), Loaded.Rows[0].Name, FString(TEXT("sac")));
		TestEqual(TEXT("Repeat count"), Loaded.Rows[0].RepeatCount, 2);
		TestEqual(TEXT("First seed"), Loaded.Rows[0].SeedStart, 100);
		TestEqual(TEXT("Seed step"), Loaded.Rows[0].SeedStep, 10);
		TestEqual(TEXT("The row carries its experiment"), Loaded.Rows[0].Experiment.Config.Sac.Network.HiddenLayerSizes, TArray<int32>({ 24, 12 }));
		TestEqual(TEXT("Environment class"), Loaded.Rows[1].Experiment.Config.Environment.ClassPath, FString(RLExperimentTestHelpers::CartPoleClassPath()));
		TestFalse(TEXT("A disabled row stays disabled"), Loaded.Rows[2].bEnabled);
	}

	// The run plan holds the enabled rows only, in order.
	TArray<FName> RowNames;
	TArray<int32> RepeatCounts;
	RLCampaignDefinitionV2::GetRunPlan(Loaded, RowNames, RepeatCounts);
	TestEqual(TEXT("Enabled rows, in order"), RowNames, TArray<FName>({ FName(TEXT("sac")), FName(TEXT("ppo")) }));
	TestEqual(TEXT("Their repeat counts"), RepeatCounts, TArray<int32>({ 2, 1 }));
	TestNotNull(TEXT("An enabled row is found, without regard to case"), RLCampaignDefinitionV2::FindEnabledRow(Loaded, FName(TEXT("SAC"))));
	TestNull(TEXT("A disabled row is not part of the plan"), RLCampaignDefinitionV2::FindEnabledRow(Loaded, FName(TEXT("disabled-row"))));

	// The fingerprint ties a journal to this exact text.
	TestEqual(TEXT("The fingerprint of a text is stable"), RLCampaignDefinitionV2::Fingerprint(Json), RLCampaignDefinitionV2::Fingerprint(Again));
	TestNotEqual(TEXT("Another text has another fingerprint"), RLCampaignDefinitionV2::Fingerprint(Json + TEXT(" ")), RLCampaignDefinitionV2::Fingerprint(Json));
	TestEqual(TEXT("The fingerprint is a SHA-1 in hexadecimal"), RLCampaignDefinitionV2::Fingerprint(Json).Len(), 40);

	// A hand-written minimal text takes defaults for everything it leaves out.
	TestTrue(FString::Printf(TEXT("A minimal text loads (%s)"), *Error),
		RLCampaignDefinitionV2::FromJson(MakeDefinitionText(TEXT("\"schemaVersion\": 2,"), TEXT("\"tau\": 0.01")), Loaded, Error));
	TestEqual(TEXT("One row"), Loaded.Rows.Num(), 1);
	if (Loaded.Rows.Num() == 1)
	{
		TestTrue(TEXT("A row is enabled by default"), Loaded.Rows[0].bEnabled);
		TestEqual(TEXT("One repetition by default"), Loaded.Rows[0].RepeatCount, 1);
		TestEqual(TEXT("The given setting is read"), Loaded.Rows[0].Experiment.Config.Sac.Tau, 0.01f);
		TestEqual(TEXT("The others keep their defaults"), Loaded.Rows[0].Experiment.Config.Sac.BatchSize, FRLSACConfig().BatchSize);
	}
	TestEqual(TEXT("The default policy continues after a failure"), Loaded.OnRunFailure, ERLCampaignFailurePolicy::Continue);
	return true;
}

IMPLEMENT_SIMPLE_AUTOMATION_TEST(FRLCampaignDefinitionDuplicateTest,
	"DeepRL.NativeCampaign.DuplicateRowNamesRejected",
	EAutomationTestFlags::EditorContext | EAutomationTestFlags::EngineFilter)
bool FRLCampaignDefinitionDuplicateTest::RunTest(const FString& Parameters)
{
	using namespace RLCampaignDefinitionTestHelpers;
	const FRLExperimentConfig Config = MakeRowConfig(ERLAlgorithm::PPO, 50);

	FRLCampaignDefinition Definition;
	Definition.Rows.Add(MakeRow(TEXT("alpha"), Config));
	Definition.Rows.Add(MakeRow(TEXT("alpha"), Config));
	TestTrue(TEXT("Two rows of one name are refused"), FailsWith(Definition, TEXT("used by an earlier row")));

	// Journal identities are case-insensitive names, so "Alpha" would collide with "alpha".
	Definition.Rows[1].Name = TEXT("Alpha");
	TestTrue(TEXT("Names that differ only by case are refused"), FailsWith(Definition, TEXT("used by an earlier row")));

	// A disabled row still owns its name.
	Definition.Rows[1].bEnabled = false;
	TestTrue(TEXT("A disabled duplicate is refused as well"), FailsWith(Definition, TEXT("used by an earlier row")));

	Definition.Rows[1].Name = TEXT("beta");
	TArray<FString> Errors;
	TestTrue(TEXT("Distinct names are accepted"), RLCampaignDefinitionV2::Validate(Definition, Errors));

	for (const TCHAR* BadName : { TEXT(""), TEXT("has space"), TEXT("comma,name"), TEXT("slash/name"), TEXT("dot.name"), TEXT("quote\"name") })
	{
		Definition.Rows[1].Name = BadName;
		TestTrue(FString::Printf(TEXT("Row name \"%s\" is refused"), BadName), FailsWith(Definition, TEXT("the name must hold")));
	}
	Definition.Rows[1].Name = FString::ChrN(65, TEXT('a'));
	TestTrue(TEXT("A name of 65 characters is refused"), FailsWith(Definition, TEXT("the name must hold")));
	Definition.Rows[1].Name = FString::ChrN(64, TEXT('a'));
	Errors.Reset();
	TestTrue(TEXT("A name of 64 characters is accepted"), RLCampaignDefinitionV2::Validate(Definition, Errors));
	return true;
}

IMPLEMENT_SIMPLE_AUTOMATION_TEST(FRLCampaignDefinitionInvalidTest,
	"DeepRL.NativeCampaign.InvalidDefinitionIsRefused",
	EAutomationTestFlags::EditorContext | EAutomationTestFlags::EngineFilter)
bool FRLCampaignDefinitionInvalidTest::RunTest(const FString& Parameters)
{
	using namespace RLCampaignDefinitionTestHelpers;
	const FRLCampaignDefinition Valid = MakeContinuousDefinition();

	FRLCampaignDefinition Definition;
	TestTrue(TEXT("A campaign without rows is refused"), FailsWith(Definition, TEXT("no row")));

	Definition = Valid;
	Definition.Rows[0].RepeatCount = 0;
	TestTrue(TEXT("A zero repeat count is refused"), FailsWith(Definition, TEXT("repeatCount")));
	Definition = Valid;
	Definition.Rows[0].SeedStart = -1;
	TestTrue(TEXT("A negative seed is refused"), FailsWith(Definition, TEXT("seeds must not be negative")));
	Definition = Valid;
	Definition.Rows[0].SeedStart = MAX_int32 - 5;
	Definition.Rows[0].SeedStep = 10;
	TestTrue(TEXT("Seeds that overflow 32 bits are refused"), FailsWith(Definition, TEXT("fit in 32 bits")));
	Definition.Rows[0].RepeatCount = 1;
	TArray<FString> Errors;
	TestTrue(TEXT("The same first seed with one repetition is accepted"), RLCampaignDefinitionV2::Validate(Definition, Errors));

	Definition = Valid;
	Definition.Rows[1].Experiment.Config.Ppo.MinibatchSize = 100000;
	TestTrue(TEXT("An invalid row configuration is refused with the row and the field"), FailsWith(Definition, TEXT("row 1 (ppo): Ppo.MinibatchSize")));
	Definition = Valid;
	Definition.Rows[0].Experiment.Config.Environment.ClassPath.Reset();
	TestTrue(TEXT("A row without an environment class is refused"), FailsWith(Definition, TEXT("row 0 (sac): Environment.ClassPath")));
	Definition = Valid;
	Definition.Rows[0].Experiment.SchemaVersion = 7;
	TestTrue(TEXT("A row experiment of a newer schema is refused"), FailsWith(Definition, TEXT("experiment.schemaVersion 7")));

	Definition = Valid;
	Definition.Rows[0].bEnabled = false;
	Definition.Rows[1].bEnabled = false;
	TestTrue(TEXT("A campaign with every row disabled is refused"), FailsWith(Definition, TEXT("no enabled row")));

	// Every problem is listed.
	Definition = Valid;
	Definition.Rows[0].RepeatCount = 0;
	Definition.Rows[1].Experiment.Config.Ppo.Gamma = 3.0f;
	Errors.Reset();
	TestFalse(TEXT("Two problems fail"), RLCampaignDefinitionV2::Validate(Definition, Errors));
	TestEqual(TEXT("Each has its own message"), Errors.Num(), 2);

	// Text level: versions, unknown fields, malformed text; the target is never touched.
	FRLCampaignDefinition Target = Valid;
	FString TargetBefore;
	RLCampaignDefinitionV2::ToJson(Target, TargetBefore);
	FString Error;
	TestFalse(TEXT("Schema version 1 is refused"), RLCampaignDefinitionV2::FromJson(MakeDefinitionText(TEXT("\"schemaVersion\": 1,")), Target, Error));
	TestTrue(TEXT("The message says it is the Grid World format"), Error.Contains(TEXT("Grid World")));
	TestFalse(TEXT("A newer schema version is refused"), RLCampaignDefinitionV2::FromJson(MakeDefinitionText(TEXT("\"schemaVersion\": 3,")), Target, Error));
	TestTrue(TEXT("The message says the file is newer"), Error.Contains(TEXT("newer version")));
	TestFalse(TEXT("A missing schema version is refused"), RLCampaignDefinitionV2::FromJson(MakeDefinitionText(TEXT("")), Target, Error));
	TestTrue(TEXT("The message names the field"), Error.Contains(TEXT("schemaVersion")));

	TestFalse(TEXT("A misspelt setting inside a row is refused"),
		RLCampaignDefinitionV2::FromJson(MakeDefinitionText(TEXT("\"schemaVersion\": 2,"), TEXT("\"tauu\": 0.01")), Target, Error));
	TestTrue(FString::Printf(TEXT("The message gives its path: %s"), *Error), Error.Contains(TEXT("rows[0].experiment.config.sac.tauu")));
	TestFalse(TEXT("An unknown root field is refused"),
		RLCampaignDefinitionV2::FromJson(MakeDefinitionText(TEXT("\"schemaVersion\": 2,"), TEXT(""), TEXT("\"rowStruct\": \"x\",")), Target, Error));
	TestTrue(TEXT("The message names it"), Error.Contains(TEXT("rowStruct")));
	TestFalse(TEXT("An invalid value inside a row is refused"),
		RLCampaignDefinitionV2::FromJson(MakeDefinitionText(TEXT("\"schemaVersion\": 2,"), TEXT("\"tau\": 5")), Target, Error));
	TestTrue(TEXT("The message names the row and the field"), Error.Contains(TEXT("row 0 (only): Sac.Tau")));
	TestFalse(TEXT("Malformed text is refused"), RLCampaignDefinitionV2::FromJson(TEXT("{ \"schemaVersion\": 2, \"rows\": ["), Target, Error));
	TestTrue(TEXT("The message says so"), Error.Contains(TEXT("not valid JSON")));

	FString TargetAfter;
	RLCampaignDefinitionV2::ToJson(Target, TargetAfter);
	TestEqual(TEXT("Refused texts leave the target unchanged"), TargetAfter, TargetBefore);
	return true;
}

IMPLEMENT_SIMPLE_AUTOMATION_TEST(FRLCampaignDefinitionPathTest,
	"DeepRL.NativeCampaign.PathPolicyViolationsRejected",
	EAutomationTestFlags::EditorContext | EAutomationTestFlags::EngineFilter)
bool FRLCampaignDefinitionPathTest::RunTest(const FString& Parameters)
{
	using namespace RLCampaignDefinitionTestHelpers;
	RLPathPolicy::ERoot Root = RLPathPolicy::ERoot::Saved;
	FString Relative;
	FString Error;

	for (const TCHAR* Source : { TEXT(""), TEXT("../outside.json"), TEXT("Saved/../outside.json"), TEXT("Project/../outside.json"),
		TEXT("Saved/CampaignDefinitions/../../../outside.json"), TEXT("C:/Windows/outside.json"), TEXT("Saved/C:/outside.json"),
		TEXT("/absolute/outside.json"), TEXT("\\\\server\\share\\outside.json"), TEXT("Saved/notes.txt"), TEXT("Project/CampaignPresets/table.csv"),
		TEXT("folder/file.json"), TEXT("Saved/CON.json") })
	{
		Error.Reset();
		TestFalse(FString::Printf(TEXT("Source \"%s\" is refused"), Source), RLCampaignDefinitionV2::ResolveSource(Source, Root, Relative, Error));
		TestFalse(TEXT("The refusal has a reason"), Error.IsEmpty());
	}
	TestFalse(TEXT("An unknown file name is refused"), RLCampaignDefinitionV2::ResolveSource(TEXT("automation_no_such_campaign"), Root, Relative, Error));
	TestTrue(TEXT("The message says where it looked"), Error.Contains(TEXT("CampaignPresets")) && Error.Contains(TEXT("CampaignDefinitions")));

	// A definition saved under Saved/CampaignDefinitions is found by its full source, by its file
	// name and by its name without extension, and it is listed.
	const FString FileStem = TEXT("automation_") + FGuid::NewGuid().ToString(EGuidFormats::Digits);
	const FString RelativeFile = TEXT("CampaignDefinitions/") + FileStem + TEXT(".json");
	FString Json;
	RLCampaignDefinitionV2::ToJson(MakeContinuousDefinition(), Json);
	TestTrue(TEXT("The test definition is written"), RLCampaignResults::WriteTextFile(RelativeFile, Json, true, Error));
	ON_SCOPE_EXIT
	{
		IFileManager::Get().Delete(*SavedPath(RelativeFile), false, true, true);
	};
	for (const FString& Source : { TEXT("Saved/") + RelativeFile, FileStem + TEXT(".json"), FileStem, TEXT("saved/") + RelativeFile })
	{
		Relative.Reset();
		TestTrue(FString::Printf(TEXT("Source \"%s\" resolves (%s)"), *Source, *Error), RLCampaignDefinitionV2::ResolveSource(Source, Root, Relative, Error));
		TestTrue(TEXT("It resolves under Saved"), Root == RLPathPolicy::ERoot::Saved && Relative == RelativeFile);
	}
	TestTrue(TEXT("The definition is listed as a source"), RLCampaignDefinitionV2::ListSources().Contains(TEXT("Saved/") + RelativeFile));
	FRLCampaignDefinition Loaded;
	TestTrue(FString::Printf(TEXT("The source loads (%s)"), *Error), RLCampaignDefinitionV2::LoadSource(FileStem, Loaded, Error));
	TestEqual(TEXT("It holds the rows that were written"), Loaded.Rows.Num(), 2);
	TestFalse(TEXT("A resolvable but missing file is refused"), RLCampaignDefinitionV2::LoadSource(TEXT("Saved/CampaignDefinitions/automation_missing.json"), Loaded, Error));

	// The engine refuses the same sources, and unsafe campaign identifiers, without starting anything.
	FRLObjectEnvironmentProvider Provider;
	FRLCampaignEngine Engine(Provider);
	FString CampaignId;
	TestFalse(TEXT("The engine refuses a source outside its roots"), Engine.StartFromSource(TEXT("Saved/../../outside.json"), CampaignId, Error));
	TestEqual(TEXT("The state is Rejected"), Engine.GetStatus().State, ERLCampaignState::Rejected);
	TestTrue(TEXT("No campaign identifier is given"), CampaignId.IsEmpty());
	for (const TCHAR* BadId : { TEXT(""), TEXT("../other"), TEXT("folder/id"), TEXT("id with space"), TEXT("C:id"), TEXT("a..b") })
	{
		TestFalse(FString::Printf(TEXT("Resume of \"%s\" is refused"), BadId), Engine.Resume(BadId, Error));
		TestEqual(TEXT("The state is Rejected"), Engine.GetStatus().State, ERLCampaignState::Rejected);
	}
	return true;
}

IMPLEMENT_SIMPLE_AUTOMATION_TEST(FRLNativeHeadlessParsingTest,
	"DeepRL.NativeCampaign.Headless.SwitchParsing",
	EAutomationTestFlags::EditorContext | EAutomationTestFlags::EngineFilter)
bool FRLNativeHeadlessParsingTest::RunTest(const FString& Parameters)
{
	FRLNativeLaunchRequest Request;

	TestFalse(TEXT("No switch, no request"), RLNativeHeadlessLaunch::Parse(TEXT("Game.uproject -unattended -nullrhi"), Request));
	TestFalse(TEXT("An empty request is neither requested nor valid"), Request.bRequested || Request.bValid || Request.bQuitWhenDone);
	TestFalse(TEXT("A null command line is no request"), RLNativeHeadlessLaunch::Parse(nullptr, Request));
	TestFalse(TEXT("The quit switch alone is no request"), RLNativeHeadlessLaunch::Parse(TEXT("-DeepRLQuitWhenDone -DeepRLEngine=native"), Request));

	TestTrue(TEXT("A campaign switch is a request"), RLNativeHeadlessLaunch::Parse(TEXT("Game -DeepRLCampaign=smoke.json -DeepRLQuitWhenDone -nullrhi"), Request));
	TestTrue(TEXT("It is valid"), Request.bRequested && Request.bValid && !Request.bResume);
	TestEqual(TEXT("The source is read"), Request.Source, FString(TEXT("smoke.json")));
	TestTrue(TEXT("The quit switch is read"), Request.bQuitWhenDone);

	TestTrue(TEXT("A quoted source is a request"), RLNativeHeadlessLaunch::Parse(TEXT("-DeepRLCampaign=\"Saved/CampaignDefinitions/my file.json\""), Request));
	TestEqual(TEXT("Quotes are removed and spaces kept"), Request.Source, FString(TEXT("Saved/CampaignDefinitions/my file.json")));
	TestFalse(TEXT("Without the quit switch the process stays"), Request.bQuitWhenDone);

	TestTrue(TEXT("Switch names ignore case"), RLNativeHeadlessLaunch::Parse(TEXT("-deeprlcampaign=a.json -deeprlquitwhendone"), Request));
	TestTrue(TEXT("Both are read"), Request.bValid && Request.bQuitWhenDone && Request.Source == TEXT("a.json"));

	TestTrue(TEXT("A resume switch is a request"), RLNativeHeadlessLaunch::Parse(TEXT("-DeepRLResume=smoke_0123abcd -DeepRLEngine=native"), Request));
	TestTrue(TEXT("It is a valid resume"), Request.bValid && Request.bResume);
	TestEqual(TEXT("The identifier is read"), Request.CampaignId, FString(TEXT("smoke_0123abcd")));

	TestTrue(TEXT("Both switches are a request"), RLNativeHeadlessLaunch::Parse(TEXT("-DeepRLCampaign=a.json -DeepRLResume=b"), Request));
	TestFalse(TEXT("But not a valid one"), Request.bValid);
	TestTrue(TEXT("The reason is given"), Request.Error.Contains(TEXT("not both")));

	TestTrue(TEXT("Another engine name is a request"), RLNativeHeadlessLaunch::Parse(TEXT("-DeepRLCampaign=a.json -DeepRLEngine=python"), Request));
	TestFalse(TEXT("But it is refused"), Request.bValid);
	TestTrue(TEXT("The reason names the engine"), Request.Error.Contains(TEXT("python")));

	TestTrue(TEXT("An empty source is a request"), RLNativeHeadlessLaunch::Parse(TEXT("-DeepRLCampaign= -DeepRLQuitWhenDone"), Request));
	TestFalse(TEXT("But it is refused"), Request.bValid);
	TestTrue(TEXT("The quit switch is still read, so the process can exit with an error code"), Request.bQuitWhenDone);
	return true;
}

IMPLEMENT_SIMPLE_AUTOMATION_TEST(FRLNativeHeadlessCollisionTest,
	"DeepRL.NativeCampaign.Headless.SwitchesDoNotCollideWithLegacy",
	EAutomationTestFlags::EditorContext | EAutomationTestFlags::EngineFilter)
bool FRLNativeHeadlessCollisionTest::RunTest(const FString& Parameters)
{
	// The Grid World path looks for "RLCampaign=", "RLResume=" and the parameter "RLQuitWhenDone"
	// (URLHeadlessLaunchFunctionLibrary). Those searches must not see the native switches, whose
	// names end with the same text.
	const TCHAR* NativeLine = TEXT("Game.uproject -DeepRLCampaign=smoke.json -DeepRLResume=abc -DeepRLLabel=x -DeepRLQuitWhenDone -unattended");
	FString Value;
	TestFalse(TEXT("The legacy campaign search does not see -DeepRLCampaign="), FParse::Value(NativeLine, TEXT("RLCampaign="), Value));
	TestFalse(TEXT("The legacy resume search does not see -DeepRLResume="), FParse::Value(NativeLine, TEXT("RLResume="), Value));
	TestFalse(TEXT("The legacy label search does not see -DeepRLLabel="), FParse::Value(NativeLine, TEXT("RLLabel="), Value));
	TestFalse(TEXT("The legacy quit parameter does not see -DeepRLQuitWhenDone"), FParse::Param(NativeLine, TEXT("RLQuitWhenDone")));
	TestFalse(TEXT("No legacy switch is reported"), RLNativeHeadlessLaunch::HasLegacySwitch(NativeLine));

	// And the reverse: a Grid World command line is not a native request.
	const TCHAR* LegacyLine = TEXT("Game.uproject -RLCampaign=\"CSV/DT_RLCampaign_DQL_full_v3.csv\" -RLQuitWhenDone -unattended");
	TestTrue(TEXT("The legacy search sees its own switch"), FParse::Value(LegacyLine, TEXT("RLCampaign="), Value));
	TestTrue(TEXT("The legacy quit parameter sees its own switch"), FParse::Param(LegacyLine, TEXT("RLQuitWhenDone")));
	TestTrue(TEXT("A legacy switch is reported"), RLNativeHeadlessLaunch::HasLegacySwitch(LegacyLine));
	FRLNativeLaunchRequest Request;
	TestFalse(TEXT("A Grid World command line is not a native request"), RLNativeHeadlessLaunch::Parse(LegacyLine, Request));
	TestFalse(TEXT("And its quit switch is not the native one"), Request.bQuitWhenDone);
	TestFalse(TEXT("The native quit parameter does not see -RLQuitWhenDone"), FParse::Param(LegacyLine, TEXT("DeepRLQuitWhenDone")));

	// Both on one line: the native request is refused, so the Grid World path runs alone.
	const TCHAR* BothLine = TEXT("Game.uproject -RLCampaign=grid.csv -DeepRLCampaign=smoke.json -DeepRLQuitWhenDone");
	TestTrue(TEXT("Both switches are seen as a native request"), RLNativeHeadlessLaunch::Parse(BothLine, Request));
	TestFalse(TEXT("It is refused"), Request.bValid);
	TestTrue(TEXT("The reason names the Grid World switch"), Request.Error.Contains(TEXT("-RLCampaign=")));
	TestTrue(TEXT("The legacy search still reads its own value"), FParse::Value(BothLine, TEXT("RLCampaign="), Value) && Value == TEXT("grid.csv"));
	return true;
}

IMPLEMENT_SIMPLE_AUTOMATION_TEST(FRLNativeHeadlessExitCodeTest,
	"DeepRL.NativeCampaign.Headless.ExitCodes",
	EAutomationTestFlags::EditorContext | EAutomationTestFlags::EngineFilter)
bool FRLNativeHeadlessExitCodeTest::RunTest(const FString& Parameters)
{
	TestEqual(TEXT("Completed is 0"), FRLCampaignEngine::GetExitCode(ERLCampaignState::Completed), 0);
	TestEqual(TEXT("Rejected is 2"), FRLCampaignEngine::GetExitCode(ERLCampaignState::Rejected), 2);
	TestEqual(TEXT("Completed with failures is 3"), FRLCampaignEngine::GetExitCode(ERLCampaignState::CompletedWithFailures), 3);
	TestEqual(TEXT("Stopped on failure is 4"), FRLCampaignEngine::GetExitCode(ERLCampaignState::StoppedOnFailure), 4);
	TestEqual(TEXT("Cancelled is 5"), FRLCampaignEngine::GetExitCode(ERLCampaignState::Cancelled), 5);
	TestEqual(TEXT("Aborted is 6"), FRLCampaignEngine::GetExitCode(ERLCampaignState::Aborted), 6);
	// Only a completed campaign reports success, and no outcome uses 1, which the Grid World path uses.
	for (const ERLCampaignState State : { ERLCampaignState::Rejected, ERLCampaignState::CompletedWithFailures, ERLCampaignState::StoppedOnFailure,
		ERLCampaignState::Cancelled, ERLCampaignState::Aborted })
	{
		TestTrue(TEXT("Every other outcome is a distinct code above 1"), FRLCampaignEngine::GetExitCode(State) > 1);
	}
	TestNotEqual(TEXT("A campaign that is not finished never reports success"), FRLCampaignEngine::GetExitCode(ERLCampaignState::Running), 0);
	return true;
}

#endif // WITH_DEV_AUTOMATION_TESTS
