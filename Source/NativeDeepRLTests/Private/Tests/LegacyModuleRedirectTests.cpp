// Copyright (c) 2026 Génialmanos. See LICENSE.txt.

// Tests of the module rename made before the first release: the runtime module
// Deep_Learning_and_Reinforcement_Learning became NativeDeepRL and the test module became
// NativeDeepRLTests. The plugin's Config/DefaultDeep_Learning_and_Reinforcement_Learning.ini
// redirects the old script packages, so assets and campaign definitions saved with the old
// names keep loading.

#include "Misc/AutomationTest.h"

#if WITH_DEV_AUTOMATION_TESTS

#include "Campaign/RLCampaignRunExecutor.h"
#include "Experiment/RLReferenceEnvironments.h"
#include "Misc/Paths.h"
#include "UObject/CoreRedirects.h"

#if WITH_EDITOR
#include "Engine/Blueprint.h"
#include "StructUtils/UserDefinedStruct.h"
#endif

namespace RLLegacyModuleRedirectTestHelpers
{
	const TCHAR* const LegacyRuntimePackage = TEXT("/Script/Deep_Learning_and_Reinforcement_Learning");
	const TCHAR* const LegacyTestsPackage = TEXT("/Script/Deep_Learning_and_Reinforcement_LearningTests");

	FString RedirectedPackage(const TCHAR* OldPackage)
	{
		const FCoreRedirectObjectName Old(NAME_None, NAME_None, FName(OldPackage));
		return FCoreRedirects::GetRedirectedName(ECoreRedirectFlags::Type_Package, Old).PackageName.ToString();
	}
}

IMPLEMENT_SIMPLE_AUTOMATION_TEST(
	FDeepRLLegacyModuleRedirectTest,
	"DeepRL.Packaging.LegacyModuleNamesAreRedirected",
	EAutomationTestFlags::EditorContext | EAutomationTestFlags::EngineFilter)

bool FDeepRLLegacyModuleRedirectTest::RunTest(const FString& Parameters)
{
	using namespace RLLegacyModuleRedirectTestHelpers;

	TestEqual(TEXT("The old runtime script package redirects to NativeDeepRL"),
		RedirectedPackage(LegacyRuntimePackage), FString(TEXT("/Script/NativeDeepRL")));
	TestEqual(TEXT("The old test script package redirects to NativeDeepRLTests"),
		RedirectedPackage(LegacyTestsPackage), FString(TEXT("/Script/NativeDeepRLTests")));

	// A campaign definition written before the rename names its environment with the old path.
	FString Error;
	const UClass* Resolved = IRLEnvironmentProvider::ResolveEnvironmentClass(
		FString(LegacyRuntimePackage) + TEXT(".RLChainReferenceEnvironment"), Error);
	TestTrue(FString::Printf(TEXT("An old environment class path still resolves (%s)"), *Error),
		Resolved == URLChainReferenceEnvironment::StaticClass());
	return true;
}

#if WITH_EDITOR
IMPLEMENT_SIMPLE_AUTOMATION_TEST(
	FDeepRLLegacyModuleAssetsTest,
	"DeepRL.Packaging.AssetsSavedWithOldModuleNameLoad",
	EAutomationTestFlags::EditorContext | EAutomationTestFlags::EngineFilter)

bool FDeepRLLegacyModuleAssetsTest::RunTest(const FString& Parameters)
{
	// The plugin assets that imported native types from the module under its old name on
	// 23 November 2026. They loaded through the redirect and were resaved with the new name on
	// 24 November 2026; they must keep loading, and their Blueprints must keep compiling.
	static const TCHAR* const Assets[] = {
		TEXT("Actor_Agent_DQL"), TEXT("BP_GridDQLRunner"), TEXT("GI_RL_Research"), TEXT("Map_Manager"),
		TEXT("Blueprints/Actor_Agent_DDPG"), TEXT("Blueprints/Actor_Agent_DQN"),
		TEXT("Blueprints/Actor_Agent_DQN_SwingUp"), TEXT("Blueprints/Actor_Agent_PPO"),
		TEXT("Blueprints/Actor_Agent_SAC"), TEXT("Blueprints/Actor_Agent_TD3"),
		TEXT("Blueprints/BP_CartPoleEnvironment"), TEXT("Blueprints/BP_CartPoleCampaignEnvironment"),
		TEXT("Blueprints/BP_CartPoleSwingUpEnvironment"), TEXT("Blueprints/BP_CartPoleSwingUpCampaignEnvironment"),
		TEXT("Blueprints/BP_ContinuousMenuLauncher"),
		TEXT("Struct/Algo_config/ST_DDPG_config"), TEXT("Struct/Algo_config/ST_DQL_config"),
		TEXT("Struct/Algo_config/ST_PPO_config"), TEXT("Struct/Algo_config/ST_SAC_config"),
		TEXT("Struct/Algo_config/ST_TD3_config"), TEXT("Struct/ST_RL_continuous_EnvConfig"),
		TEXT("UI/Score_agent"), TEXT("UI/WBP_CampaignQueueRow"), TEXT("UI/WBP_CartPoleControls"),
		TEXT("UI/WBP_ContinuousAlgorithmSettings"), TEXT("UI/WBP_Evaluation_row"),
		TEXT("UI/WBP_NetworkLayerRow"), TEXT("UI/Widget_menu"),
	};

	for (const TCHAR* Relative : Assets)
	{
		const FString Name = FPaths::GetCleanFilename(Relative);
		const FString ObjectPath = FString::Printf(
			TEXT("/Deep_Learning_and_Reinforcement_Learning/Demo_Plugin/%s.%s"), Relative, *Name);
		const UObject* Asset = LoadObject<UObject>(nullptr, *ObjectPath);
		if (!TestNotNull(*FString::Printf(TEXT("%s loads"), Relative), Asset))
		{
			continue;
		}
		if (const UBlueprint* Blueprint = Cast<UBlueprint>(Asset))
		{
			TestNotNull(*FString::Printf(TEXT("%s has a parent class"), Relative), Blueprint->ParentClass.Get());
			TestNotNull(*FString::Printf(TEXT("%s has a generated class"), Relative), Blueprint->GeneratedClass.Get());
			TestTrue(*FString::Printf(TEXT("%s compiles without error"), Relative), Blueprint->Status != BS_Error);
		}
		else if (const UUserDefinedStruct* Struct = Cast<UUserDefinedStruct>(Asset))
		{
			TestTrue(*FString::Printf(TEXT("%s is not in error"), Relative),
				Struct->Status != EUserDefinedStructureStatus::UDSS_Error);
		}
	}
	return true;
}
#endif // WITH_EDITOR

#endif // WITH_DEV_AUTOMATION_TESTS
