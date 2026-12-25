// Copyright (c) 2026 Génialmanos. See LICENSE.txt.

#pragma once

#include "CoreMinimal.h"
#include "Campaign/RLCampaignRunExecutor.h"
#include "UObject/StrongObjectPtr.h"

class URLExperimentRunner;

/**
 * Runs one campaign run with the native experiment runner, for discrete and continuous
 * environments alike (Experimental tier).
 *
 * Start creates two environment instances through the provider (training and evaluation), builds
 * the runner and checks everything. Advance steps the runner. When training stops the final policy
 * is saved under Saved/Models/Campaigns/<id>/<RunName>/Agent; a save failure fails the run. The
 * environments are released when the run ends, whatever its outcome.
 */
class NATIVEDEEPRL_API FRLNativeRunExecutor : public IRLCampaignRunExecutor
{
public:
	explicit FRLNativeRunExecutor(IRLEnvironmentProvider& InProvider);
	virtual ~FRLNativeRunExecutor() override;

	virtual bool Start(const FRLCampaignRunRequest& Request, FString& OutError) override;
	virtual void Advance(double TimeBudgetSeconds) override;
	virtual bool IsFinished() const override { return bFinished; }
	virtual void Cancel() override;
	virtual const FRLCampaignRunResult& GetResult() const override { return Result; }

private:
	void Complete(const TCHAR* Status, const FString& Error);
	void ReleaseEnvironments();

	IRLEnvironmentProvider& Provider;
	TStrongObjectPtr<URLExperimentRunner> Runner;
	TStrongObjectPtr<UObject> TrainingEnvironment;
	TStrongObjectPtr<UObject> EvaluationEnvironment;
	FRLCampaignRunResult Result;
	bool bStarted = false;
	bool bFinished = false;
};
