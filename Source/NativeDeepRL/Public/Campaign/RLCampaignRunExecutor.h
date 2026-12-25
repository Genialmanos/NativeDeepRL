// Copyright (c) 2026 Génialmanos. See LICENSE.txt.

#pragma once

#include "CoreMinimal.h"
#include "Campaign/RLCampaignResults.h"
#include "Config/RLConfigTypes.h"

/** One run of a campaign: a row, a repetition and its seed. */
struct FRLCampaignRunRequest
{
	FString CampaignId;
	FName RowName;
	int32 RepeatIndex = 0;
	int32 Seed = 0;
	/** Unique name of the attempt: its result file, its model folder. */
	FString RunName;
	FRLPresetEnvelope Experiment;
};

/**
 * Creates the environment instances of a run from a class path (Experimental tier). The campaign
 * engine never touches a world: the provider decides whether an environment is an object or a
 * spawned actor.
 */
class NATIVEDEEPRL_API IRLEnvironmentProvider
{
public:
	virtual ~IRLEnvironmentProvider() = default;

	/** Checks, without creating anything, that the class exists, implements the interface and can be created here. */
	virtual bool ValidateEnvironmentClass(const FString& ClassPath, FString& OutError) = 0;

	/** A new instance, or null with OutError set. The caller keeps it alive until ReleaseEnvironment. */
	virtual UObject* CreateEnvironment(const FString& ClassPath, FString& OutError) = 0;

	virtual void ReleaseEnvironment(UObject* Environment) = 0;

	/**
	 * Finds or loads the class of a path such as /Script/Module.Class or /Plugin/Folder/BP_X.BP_X_C
	 * and checks that it implements the RL Environment interface. Never creates an instance.
	 */
	static UClass* ResolveEnvironmentClass(const FString& ClassPath, FString& OutError);
};

/** Provider for environments that are plain objects, such as the native reference environments. */
class NATIVEDEEPRL_API FRLObjectEnvironmentProvider : public IRLEnvironmentProvider
{
public:
	virtual bool ValidateEnvironmentClass(const FString& ClassPath, FString& OutError) override;
	virtual UObject* CreateEnvironment(const FString& ClassPath, FString& OutError) override;
	virtual void ReleaseEnvironment(UObject* Environment) override;
};

/**
 * Executes one campaign run in bounded slices (Experimental tier). The interface is asynchronous so
 * that an executor whose run spans several frames, or a level change, fits behind it.
 */
class NATIVEDEEPRL_API IRLCampaignRunExecutor
{
public:
	virtual ~IRLCampaignRunExecutor() = default;

	/**
	 * Prepares the run. A false return means the run failed before its first step; GetResult then
	 * describes the failure and nothing needs to be advanced.
	 */
	virtual bool Start(const FRLCampaignRunRequest& Request, FString& OutError) = 0;

	/** Works for about TimeBudgetSeconds, and at least one step. Does nothing once finished. */
	virtual void Advance(double TimeBudgetSeconds) = 0;

	virtual bool IsFinished() const = 0;

	/** Stops the run now; its result has the status "Cancelled". */
	virtual void Cancel() = 0;

	virtual const FRLCampaignRunResult& GetResult() const = 0;
};
