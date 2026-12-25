// Copyright (c) 2026 Génialmanos. See LICENSE.txt.

#pragma once

#include "CoreMinimal.h"
#include "UObject/Object.h"
#include "Contracts/RLDecisionTypes.h"
#include "Contracts/RLSpecs.h"
#include "RLPolicy.generated.h"

/**
 * Policy contract (extension contract 2). Experimental tier: the signatures may still change
 * until a second, genuinely different implementation exists.
 *
 * A policy turns a request into a decision and never mutates gameplay state; the caller executes
 * the action. Policies are used on the game thread.
 */
class NATIVEDEEPRL_API IRLPolicy
{
public:
	virtual ~IRLPolicy() = default;

	virtual FRLPolicyCapabilities GetCapabilities() const = 0;
	virtual const FRLObservationSpec& GetObservationSpec() const = 0;
	virtual const FRLActionSpec& GetActionSpec() const = 0;
	virtual void ResetEpisode(int32 EpisodeIndex, int32 Seed) = 0;
	virtual void SetEvaluationMode(bool bEvaluation) = 0;

	/**
	 * Synchronous path. Returns true when Out.Status is Ok. A request with a wrong observation size,
	 * a non-finite value or an illegal mask gives Status=Invalid and never reaches the model.
	 * Async-only policies return Status=NotReady and expect BeginDecide.
	 */
	virtual bool Decide(const FRLDecisionRequest& In, FRLDecisionResult& Out) = 0;

	/**
	 * Asynchronous path. The default implementation runs Decide at once and keeps the result until
	 * TryGetResult returns it. Identifiers are monotonic and never 0.
	 */
	virtual uint64 BeginDecide(const FRLDecisionRequest& In);

	/**
	 * Returns a completed result once, then forgets it. A result computed before the model generation
	 * changed is returned with Status=Stale.
	 * @return False for an unknown, already returned or still running request.
	 */
	virtual bool TryGetResult(uint64 RequestId, FRLDecisionResult& Out);

	/** Marks a request Cancelled. Unknown identifiers are ignored. */
	virtual void Cancel(uint64 RequestId);

	/** Increases each time the model is replaced, for example by a successful Load. */
	virtual uint32 GetModelGeneration() const { return 0; }

private:
	struct FRLStoredDecision
	{
		uint64 RequestId = 0;
		uint32 ModelGeneration = 0;
		FRLDecisionResult Result;
	};

	/** Results kept for TryGetResult, oldest first. Bounded so unclaimed results cannot grow forever. */
	TArray<FRLStoredDecision> StoredDecisions;
	uint64 LastRequestId = 0;
};

/** A policy that learns from recorded transitions. */
class NATIVEDEEPRL_API IRLLearnablePolicy : public IRLPolicy
{
public:
	/** Refused (false, OutError set) in evaluation mode or for a malformed step. */
	virtual bool RecordTransition(const FRLTransitionRecord& Step, FString& OutError) = 0;

	/** Returns false only on a real failure; OutReport.bUpdated=false is normal during warmup. */
	virtual bool Update(FRLUpdateReport& OutReport) = 0;

	virtual bool Save(const FString& Prefix, FString& OutError) = 0;

	/**
	 * Loads a saved policy. Whether a failed load leaves the policy untouched depends on the wrapped
	 * algorithm; see the adapter documentation.
	 */
	virtual bool Load(const FString& Prefix, FString& OutError) = 0;
};

/** Shared request and transition checks, usable by any policy implementation. */
namespace RLPolicyValidation
{
	/**
	 * Checks the observation size and finiteness, the task and the action mask.
	 * @param bSupportsActionMask False refuses a mask that excludes any action.
	 */
	NATIVEDEEPRL_API bool ValidateRequest(const FRLDecisionRequest& Request,
		const FRLObservationSpec& ObservationSpec, const FRLActionSpec& ActionSpec, bool bSupportsActionMask,
		FString& OutError);

	/** Checks both observations, the reward, and the action against the action spec. */
	NATIVEDEEPRL_API bool ValidateTransition(const FRLTransitionRecord& Step,
		const FRLObservationSpec& ObservationSpec, const FRLActionSpec& ActionSpec, FString& OutError);

	/** Fills Out for a request refused before reaching the model. */
	NATIVEDEEPRL_API void MakeInvalidResult(const FRLDecisionRequest& Request,
		const FString& Error, FRLDecisionResult& Out);
}

/**
 * Blueprint access to a policy. Blueprint users do not subclass it; they hold a policy object
 * (for example one created by URLAgentPolicy) and call these nodes.
 */
UCLASS(Abstract, BlueprintType)
class NATIVEDEEPRL_API URLPolicyBase : public UObject, public IRLPolicy
{
	GENERATED_BODY()

public:
	// IRLPolicy defaults for a policy without a model. Subclasses override them.
	virtual FRLPolicyCapabilities GetCapabilities() const override;
	virtual const FRLObservationSpec& GetObservationSpec() const override;
	virtual const FRLActionSpec& GetActionSpec() const override;
	virtual void ResetEpisode(int32 EpisodeIndex, int32 Seed) override;
	virtual void SetEvaluationMode(bool bEvaluation) override;
	virtual bool Decide(const FRLDecisionRequest& In, FRLDecisionResult& Out) override;

	UFUNCTION(BlueprintCallable, Category = "Experimental|RL|Policy", meta = (DisplayName = "Decide"))
	FRLDecisionResult K2_Decide(const FRLDecisionRequest& Request);

	/** Returns the request identifier to pass to Try Get Result. */
	UFUNCTION(BlueprintCallable, Category = "Experimental|RL|Policy", meta = (DisplayName = "Begin Decide"))
	int64 K2_BeginDecide(const FRLDecisionRequest& Request);

	UFUNCTION(BlueprintCallable, Category = "Experimental|RL|Policy", meta = (DisplayName = "Try Get Result"))
	bool K2_TryGetResult(int64 RequestId, FRLDecisionResult& OutResult);

	UFUNCTION(BlueprintCallable, Category = "Experimental|RL|Policy", meta = (DisplayName = "Cancel"))
	void K2_Cancel(int64 RequestId);

	UFUNCTION(BlueprintPure, Category = "Experimental|RL|Policy", meta = (DisplayName = "Get Capabilities"))
	FRLPolicyCapabilities K2_GetCapabilities() const;

	UFUNCTION(BlueprintPure, Category = "Experimental|RL|Policy", meta = (DisplayName = "Get Observation Spec"))
	FRLObservationSpec K2_GetObservationSpec() const;

	UFUNCTION(BlueprintPure, Category = "Experimental|RL|Policy", meta = (DisplayName = "Get Action Spec"))
	FRLActionSpec K2_GetActionSpec() const;

	UFUNCTION(BlueprintCallable, Category = "Experimental|RL|Policy", meta = (DisplayName = "Reset Episode"))
	void K2_ResetEpisode(int32 EpisodeIndex, int32 Seed);

	UFUNCTION(BlueprintCallable, Category = "Experimental|RL|Policy", meta = (DisplayName = "Set Evaluation Mode"))
	void K2_SetEvaluationMode(bool bEvaluation);
};
