// Copyright (c) 2026 Génialmanos. See LICENSE.txt.

#include "Contracts/RLPolicy.h"

namespace RLPolicyPrivate
{
	/** Unclaimed asynchronous results kept per policy before the oldest are dropped. */
	constexpr int32 RLPolicyMaxStoredDecisions = 256;

	bool RLPolicyAllFinite(const TArray<float>& Values)
	{
		for (const float Value : Values)
		{
			if (!FMath::IsFinite(Value))
			{
				return false;
			}
		}
		return true;
	}

	bool RLPolicyCheckObservation(const TArray<float>& Observation, const FRLObservationSpec& Spec,
		const TCHAR* What, FString& OutError)
	{
		const int64 Expected = Spec.TotalElements();
		if (Expected == INDEX_NONE)
		{
			OutError = TEXT("the policy has no valid observation spec");
			return false;
		}
		if (static_cast<int64>(Observation.Num()) != Expected)
		{
			OutError = FString::Printf(TEXT("%s has %d values, the spec expects %lld"), What, Observation.Num(), Expected);
			return false;
		}
		if (!RLPolicyAllFinite(Observation))
		{
			OutError = FString::Printf(TEXT("%s contains a non-finite value"), What);
			return false;
		}
		return true;
	}
}

uint64 IRLPolicy::BeginDecide(const FRLDecisionRequest& In)
{
	const uint64 RequestId = ++LastRequestId;
	FRLDecisionRequest Request = In;
	Request.RequestId = static_cast<int64>(RequestId);

	FRLStoredDecision& Stored = StoredDecisions.AddDefaulted_GetRef();
	Stored.RequestId = RequestId;
	Stored.ModelGeneration = GetModelGeneration();
	Decide(Request, Stored.Result);
	Stored.Result.RequestId = static_cast<int64>(RequestId);

	if (StoredDecisions.Num() > RLPolicyPrivate::RLPolicyMaxStoredDecisions)
	{
		StoredDecisions.RemoveAt(0, StoredDecisions.Num() - RLPolicyPrivate::RLPolicyMaxStoredDecisions);
	}
	return RequestId;
}

bool IRLPolicy::TryGetResult(uint64 RequestId, FRLDecisionResult& Out)
{
	const int32 Index = StoredDecisions.IndexOfByPredicate(
		[RequestId](const FRLStoredDecision& Stored) { return Stored.RequestId == RequestId; });
	if (Index == INDEX_NONE)
	{
		return false;
	}
	Out = StoredDecisions[Index].Result;
	const bool bModelChanged = StoredDecisions[Index].ModelGeneration != GetModelGeneration();
	StoredDecisions.RemoveAt(Index);
	if (bModelChanged && Out.Status != ERLDecisionStatus::Cancelled)
	{
		Out.Status = ERLDecisionStatus::Stale;
		Out.Error = TEXT("the model was replaced after this request was issued");
	}
	return true;
}

void IRLPolicy::Cancel(uint64 RequestId)
{
	for (FRLStoredDecision& Stored : StoredDecisions)
	{
		if (Stored.RequestId == RequestId)
		{
			Stored.Result.Status = ERLDecisionStatus::Cancelled;
			return;
		}
	}
}

bool RLPolicyValidation::ValidateRequest(const FRLDecisionRequest& Request,
	const FRLObservationSpec& ObservationSpec, const FRLActionSpec& ActionSpec, bool bSupportsActionMask,
	FString& OutError)
{
	if (Request.Task != ERLDecisionTask::Action)
	{
		OutError = TEXT("only the Action task is supported by this policy");
		return false;
	}
	if (!ActionSpec.Validate(OutError))
	{
		OutError = TEXT("the policy has no valid action spec: ") + OutError;
		return false;
	}
	if (!RLPolicyPrivate::RLPolicyCheckObservation(Request.Observation, ObservationSpec, TEXT("observation"), OutError))
	{
		return false;
	}
	if (Request.LegalActionMask.IsEmpty())
	{
		return true;
	}
	if (ActionSpec.Kind == ERLActionKind::ContinuousBox)
	{
		OutError = TEXT("an action mask needs a discrete action spec");
		return false;
	}
	if (Request.LegalActionMask.Num() != ActionSpec.NumActions)
	{
		OutError = FString::Printf(TEXT("action mask has %d entries, the spec has %d actions"),
			Request.LegalActionMask.Num(), ActionSpec.NumActions);
		return false;
	}
	int32 LegalCount = 0;
	for (const uint8 Entry : Request.LegalActionMask)
	{
		if (Entry > 1)
		{
			OutError = TEXT("action mask entries must be 0 or 1");
			return false;
		}
		LegalCount += Entry;
	}
	if (LegalCount == 0)
	{
		OutError = TEXT("action mask leaves no legal action");
		return false;
	}
	if (!bSupportsActionMask && LegalCount != Request.LegalActionMask.Num())
	{
		OutError = TEXT("this policy cannot exclude actions");
		return false;
	}
	return true;
}

bool RLPolicyValidation::ValidateTransition(const FRLTransitionRecord& Step,
	const FRLObservationSpec& ObservationSpec, const FRLActionSpec& ActionSpec, FString& OutError)
{
	if (!RLPolicyPrivate::RLPolicyCheckObservation(Step.Observation, ObservationSpec, TEXT("observation"), OutError)
		|| !RLPolicyPrivate::RLPolicyCheckObservation(Step.NextObservation, ObservationSpec, TEXT("next observation"), OutError))
	{
		return false;
	}
	if (!FMath::IsFinite(Step.Reward))
	{
		OutError = TEXT("reward is not finite");
		return false;
	}
	if (ActionSpec.Kind == ERLActionKind::ContinuousBox)
	{
		if (Step.DiscreteAction != INDEX_NONE || Step.ContinuousAction.Num() != ActionSpec.Low.Num())
		{
			OutError = FString::Printf(TEXT("continuous action needs %d values and no discrete index"), ActionSpec.Low.Num());
			return false;
		}
		for (int32 Index = 0; Index < Step.ContinuousAction.Num(); ++Index)
		{
			const float Value = Step.ContinuousAction[Index];
			if (!FMath::IsFinite(Value) || Value < ActionSpec.Low[Index] || Value > ActionSpec.High[Index])
			{
				OutError = FString::Printf(TEXT("action value %d is outside its bounds"), Index);
				return false;
			}
		}
		return true;
	}
	if (!Step.ContinuousAction.IsEmpty() || Step.DiscreteAction < 0 || Step.DiscreteAction >= ActionSpec.NumActions)
	{
		OutError = FString::Printf(TEXT("discrete action %d is outside [0, %d)"), Step.DiscreteAction, ActionSpec.NumActions);
		return false;
	}
	return true;
}

void RLPolicyValidation::MakeInvalidResult(const FRLDecisionRequest& Request, const FString& Error, FRLDecisionResult& Out)
{
	Out = FRLDecisionResult();
	Out.RequestId = Request.RequestId;
	Out.Status = ERLDecisionStatus::Invalid;
	Out.Error = Error;
}

FRLPolicyCapabilities URLPolicyBase::GetCapabilities() const
{
	return FRLPolicyCapabilities();
}

const FRLObservationSpec& URLPolicyBase::GetObservationSpec() const
{
	static const FRLObservationSpec EmptySpec;
	return EmptySpec;
}

const FRLActionSpec& URLPolicyBase::GetActionSpec() const
{
	static const FRLActionSpec EmptySpec;
	return EmptySpec;
}

void URLPolicyBase::ResetEpisode(int32 EpisodeIndex, int32 Seed)
{
}

void URLPolicyBase::SetEvaluationMode(bool bEvaluation)
{
}

bool URLPolicyBase::Decide(const FRLDecisionRequest& In, FRLDecisionResult& Out)
{
	Out = FRLDecisionResult();
	Out.RequestId = In.RequestId;
	Out.Status = ERLDecisionStatus::Failed;
	Out.Error = TEXT("this policy object has no model");
	return false;
}

FRLDecisionResult URLPolicyBase::K2_Decide(const FRLDecisionRequest& Request)
{
	FRLDecisionResult Result;
	Decide(Request, Result);
	return Result;
}

int64 URLPolicyBase::K2_BeginDecide(const FRLDecisionRequest& Request)
{
	return static_cast<int64>(BeginDecide(Request));
}

bool URLPolicyBase::K2_TryGetResult(int64 RequestId, FRLDecisionResult& OutResult)
{
	return RequestId > 0 && TryGetResult(static_cast<uint64>(RequestId), OutResult);
}

void URLPolicyBase::K2_Cancel(int64 RequestId)
{
	if (RequestId > 0)
	{
		Cancel(static_cast<uint64>(RequestId));
	}
}

FRLPolicyCapabilities URLPolicyBase::K2_GetCapabilities() const
{
	return GetCapabilities();
}

FRLObservationSpec URLPolicyBase::K2_GetObservationSpec() const
{
	return GetObservationSpec();
}

FRLActionSpec URLPolicyBase::K2_GetActionSpec() const
{
	return GetActionSpec();
}

void URLPolicyBase::K2_ResetEpisode(int32 EpisodeIndex, int32 Seed)
{
	ResetEpisode(EpisodeIndex, Seed);
}

void URLPolicyBase::K2_SetEvaluationMode(bool bEvaluation)
{
	SetEvaluationMode(bEvaluation);
}
