// Copyright (c) 2026 Génialmanos. See LICENSE.txt.

using UnrealBuildTool;

public class NativeDeepRLTests : ModuleRules
{
	public NativeDeepRLTests(ReadOnlyTargetRules Target) : base(Target)
	{
		PCHUsage = ModuleRules.PCHUsageMode.UseExplicitOrSharedPCHs;

		PrivateDependencyModuleNames.AddRange(
			new string[]
			{
				"Core",
				"CoreUObject",
				"Engine",
				"BlueprintGraph",
				"NativeDeepRL",
				// Plugin manager, to find test fixtures in the installed plugin.
				"Projects",
			}
		);
	}
}
