// Copyright (c) 2026 Génialmanos. See LICENSE.txt.

#include "Policies/RLAgentPolicyAdapters.h"

#include "DDPGAgent.h"
#include "DeepQLearningAgent.h"
#include "HAL/PlatformTime.h"
#include "PPOAgent.h"
#include "SACAgent.h"
#include "UObject/Package.h"

namespace RLAgentPolicyAdaptersPrivate
{
	void RLAdapterMakeFailedResult(const FRLDecisionRequest& Request, const FString& Error, FRLDecisionResult& Out)
	{
		Out = FRLDecisionResult();
		Out.RequestId = Request.RequestId;
		Out.Status = ERLDecisionStatus::Failed;
		Out.Error = Error;
	}

	FRLPolicyCapabilities RLAdapterLearningCapabilities()
	{
		FRLPolicyCapabilities Capabilities;
		Capabilities.bCanLearn = true;
		Capabilities.bDeterministic = true; // In evaluation mode; training selections explore.
		Capabilities.bStateful = false;
		Capabilities.bAsyncOnly = false;
		Capabilities.bSupportsPersistence = true;
		Capabilities.bSupportsActionMask = false;
		return Capabilities;
	}

	bool RLAdapterCheckSpecs(const FRLObservationSpec& ObservationSpec, const FRLActionSpec& ActionSpec, FString& OutError)
	{
		FString SpecError;
		if (!ObservationSpec.Validate(SpecError))
		{
			OutError = TEXT("observation spec is invalid: ") + SpecError;
			return false;
		}
		if (!ActionSpec.Validate(SpecError))
		{
			OutError = TEXT("action spec is invalid: ") + SpecError;
			return false;
		}
		return true;
	}

	const TCHAR* const RLAdapterEvaluationRefusal = TEXT("evaluation mode records no transition");
	const TCHAR* const RLAdapterMissingAgent = TEXT("the wrapped agent no longer exists");
}

// --- DQN -----------------------------------------------------------------------------------------

FRLDqnPolicyAdapter::FRLDqnPolicyAdapter(UDeepQLearningAgent* InAgent, const FRLObservationSpec& InObservationSpec,
	int32 InNumActions, bool bInDecayEpsilonOnRecord)
	: Agent(InAgent)
	, ObservationSpec(InObservationSpec)
	, ActionSpec(FRLActionSpec::MakeDiscrete(InNumActions))
	, bDecayEpsilonOnRecord(bInDecayEpsilonOnRecord)
	, bRequestedEvaluation(InAgent && InAgent->IsEvaluationMode())
{
}

bool FRLDqnPolicyAdapter::IsUsable(FString& OutError) const
{
	if (!Agent.IsValid())
	{
		OutError = RLAgentPolicyAdaptersPrivate::RLAdapterMissingAgent;
		return false;
	}
	return RLAgentPolicyAdaptersPrivate::RLAdapterCheckSpecs(ObservationSpec, ActionSpec, OutError);
}

FRLPolicyCapabilities FRLDqnPolicyAdapter::GetCapabilities() const
{
	return RLAgentPolicyAdaptersPrivate::RLAdapterLearningCapabilities();
}

void FRLDqnPolicyAdapter::ResetEpisode(int32 EpisodeIndex, int32 Seed)
{
	// Episode boundaries reach the agent through the recorded end flags, and agent seeds are installed
	// before initialization, so a reset has nothing to forward.
}

void FRLDqnPolicyAdapter::SetEvaluationMode(bool bEvaluation)
{
	bRequestedEvaluation = bEvaluation;
	if (UDeepQLearningAgent* Pinned = Agent.Get())
	{
		Pinned->SetEvaluationMode(bEvaluation);
	}
}

bool FRLDqnPolicyAdapter::Decide(const FRLDecisionRequest& In, FRLDecisionResult& Out)
{
	using namespace RLAgentPolicyAdaptersPrivate;
	const double StartSeconds = FPlatformTime::Seconds();
	FString Error;
	if (!IsUsable(Error))
	{
		RLAdapterMakeFailedResult(In, Error, Out);
		return false;
	}
	if (!RLPolicyValidation::ValidateRequest(In, ObservationSpec, ActionSpec, /*bSupportsActionMask*/ false, Error))
	{
		RLPolicyValidation::MakeInvalidResult(In, Error, Out);
		return false;
	}

	TArray<float> QValues;
	const int32 Action = Agent->SelectAction(In.Observation, QValues);
	if (QValues.Num() != ActionSpec.NumActions || Action < 0 || Action >= ActionSpec.NumActions)
	{
		RLAdapterMakeFailedResult(In, TEXT("the agent produced no Q-values matching the action spec"), Out);
		return false;
	}
	Out = FRLDecisionResult();
	Out.RequestId = In.RequestId;
	Out.Status = ERLDecisionStatus::Ok;
	Out.DiscreteAction = Action;
	Out.Scores = MoveTemp(QValues);
	Out.ConfidenceKind = ERLConfidenceKind::None; // Q-values are not probabilities.
	Out.ModelGeneration = static_cast<int32>(ModelGeneration);
	Out.LatencySeconds = FPlatformTime::Seconds() - StartSeconds;
	return true;
}

bool FRLDqnPolicyAdapter::RecordTransition(const FRLTransitionRecord& Step, FString& OutError)
{
	if (!IsUsable(OutError))
	{
		return false;
	}
	if (Agent->IsEvaluationMode())
	{
		OutError = RLAgentPolicyAdaptersPrivate::RLAdapterEvaluationRefusal;
		return false;
	}
	if (!RLPolicyValidation::ValidateTransition(Step, ObservationSpec, ActionSpec, OutError))
	{
		return false;
	}

	// The agent has one done mask: only a termination removes the bootstrap.
	Agent->StoreTransition(Step.Observation, Step.DiscreteAction, Step.Reward, Step.NextObservation, Step.bTerminated);
	if (Step.bTruncated && !Step.bTerminated)
	{
		// Flush shortened n-step returns at a nonterminal reset boundary.
		Agent->NotifyEpisodeEnd();
	}
	if (bDecayEpsilonOnRecord)
	{
		Agent->UpdateEpsilon();
	}
	return true;
}

bool FRLDqnPolicyAdapter::Update(FRLUpdateReport& OutReport)
{
	OutReport = FRLUpdateReport();
	if (!IsUsable(OutReport.Error))
	{
		return false;
	}
	if (Agent->IsEvaluationMode())
	{
		return true;
	}
	OutReport.bUpdated = Agent->TrainAgent();
	return true;
}

bool FRLDqnPolicyAdapter::Save(const FString& Prefix, FString& OutError)
{
	if (!IsUsable(OutError))
	{
		return false;
	}
	if (!Agent->SaveAgent(Prefix))
	{
		OutError = TEXT("SaveAgent failed; see the log");
		return false;
	}
	return true;
}

bool FRLDqnPolicyAdapter::Load(const FString& Prefix, FString& OutError)
{
	if (!IsUsable(OutError))
	{
		return false;
	}
	// LoadAgent can replace the network before failing on its sidecar, so any attempt may change the model.
	++ModelGeneration;
	if (!Agent->LoadAgent(Prefix))
	{
		OutError = TEXT("LoadAgent failed; see the log");
		return false;
	}
	// LoadAgent returns the agent to training mode.
	if (bRequestedEvaluation)
	{
		Agent->SetEvaluationMode(true);
	}
	return true;
}

// --- DDPG, TD3 and SAC -------------------------------------------------------------------------

FRLContinuousPolicyAdapter::FRLContinuousPolicyAdapter(UDDPGAgent* InAgent)
	: DdpgAgent(InAgent)
{
	bRequestedEvaluation = InAgent && InAgent->bEvaluationMode;
	RefreshSpecs();
}

FRLContinuousPolicyAdapter::FRLContinuousPolicyAdapter(USACAgent* InAgent)
	: SacAgent(InAgent)
{
	bRequestedEvaluation = InAgent && InAgent->bEvaluationMode;
	RefreshSpecs();
}

void FRLContinuousPolicyAdapter::RefreshSpecs()
{
	int32 StateDim = 0;
	TArray<float> Low;
	TArray<float> High;
	if (const UDDPGAgent* Ddpg = DdpgAgent.Get())
	{
		StateDim = Ddpg->StateDim;
		Low = Ddpg->ActionLow;
		High = Ddpg->ActionHigh;
	}
	else if (const USACAgent* Sac = SacAgent.Get())
	{
		StateDim = Sac->StateDim;
		Low = Sac->ActionLow;
		High = Sac->ActionHigh;
	}
	ObservationSpec = StateDim > 0 ? FRLObservationSpec::MakeVector(StateDim) : FRLObservationSpec();
	ActionSpec = FRLActionSpec::MakeContinuousBox(Low, High);
}

bool FRLContinuousPolicyAdapter::IsAgentInEvaluation() const
{
	if (const UDDPGAgent* Ddpg = DdpgAgent.Get())
	{
		return Ddpg->bEvaluationMode;
	}
	if (const USACAgent* Sac = SacAgent.Get())
	{
		return Sac->bEvaluationMode;
	}
	return false;
}

bool FRLContinuousPolicyAdapter::IsUsable(FString& OutError) const
{
	if (!DdpgAgent.IsValid() && !SacAgent.IsValid())
	{
		OutError = RLAgentPolicyAdaptersPrivate::RLAdapterMissingAgent;
		return false;
	}
	return RLAgentPolicyAdaptersPrivate::RLAdapterCheckSpecs(ObservationSpec, ActionSpec, OutError);
}

FRLPolicyCapabilities FRLContinuousPolicyAdapter::GetCapabilities() const
{
	return RLAgentPolicyAdaptersPrivate::RLAdapterLearningCapabilities();
}

void FRLContinuousPolicyAdapter::ResetEpisode(int32 EpisodeIndex, int32 Seed)
{
	// Nothing to forward: these agents keep no per-episode state.
}

void FRLContinuousPolicyAdapter::SetEvaluationMode(bool bEvaluation)
{
	bRequestedEvaluation = bEvaluation;
	if (UDDPGAgent* Ddpg = DdpgAgent.Get())
	{
		Ddpg->SetEvaluationMode(bEvaluation);
	}
	else if (USACAgent* Sac = SacAgent.Get())
	{
		Sac->SetEvaluationMode(bEvaluation);
	}
}

bool FRLContinuousPolicyAdapter::Decide(const FRLDecisionRequest& In, FRLDecisionResult& Out)
{
	using namespace RLAgentPolicyAdaptersPrivate;
	const double StartSeconds = FPlatformTime::Seconds();
	RefreshSpecs();
	FString Error;
	if (!IsUsable(Error))
	{
		RLAdapterMakeFailedResult(In, Error, Out);
		return false;
	}
	if (!RLPolicyValidation::ValidateRequest(In, ObservationSpec, ActionSpec, /*bSupportsActionMask*/ false, Error))
	{
		RLPolicyValidation::MakeInvalidResult(In, Error, Out);
		return false;
	}

	// Each agent's own evaluation flag decides between exploration and its deterministic action.
	TArray<float> Action;
	if (UDDPGAgent* Ddpg = DdpgAgent.Get())
	{
		Action = Ddpg->SelectAction(In.Observation, /*bAddNoise*/ true);
	}
	else
	{
		Action = SacAgent->SelectAction(In.Observation, /*bDeterministic*/ false);
	}
	if (Action.Num() != ActionSpec.GetActionDimension())
	{
		RLAdapterMakeFailedResult(In, TEXT("the agent produced no action matching the action spec"), Out);
		return false;
	}
	Out = FRLDecisionResult();
	Out.RequestId = In.RequestId;
	Out.Status = ERLDecisionStatus::Ok;
	Out.ContinuousAction = MoveTemp(Action);
	Out.ModelGeneration = static_cast<int32>(ModelGeneration);
	Out.LatencySeconds = FPlatformTime::Seconds() - StartSeconds;
	return true;
}

bool FRLContinuousPolicyAdapter::RecordTransition(const FRLTransitionRecord& Step, FString& OutError)
{
	RefreshSpecs();
	if (!IsUsable(OutError))
	{
		return false;
	}
	if (IsAgentInEvaluation())
	{
		OutError = RLAgentPolicyAdaptersPrivate::RLAdapterEvaluationRefusal;
		return false;
	}
	if (!RLPolicyValidation::ValidateTransition(Step, ObservationSpec, ActionSpec, OutError))
	{
		return false;
	}
	// The executed action goes to the agent untouched; only termination removes the bootstrap.
	if (UDDPGAgent* Ddpg = DdpgAgent.Get())
	{
		Ddpg->StoreTransition(Step.Observation, Step.ContinuousAction, Step.Reward, Step.NextObservation, Step.bTerminated);
	}
	else
	{
		SacAgent->StoreTransition(Step.Observation, Step.ContinuousAction, Step.Reward, Step.NextObservation, Step.bTerminated);
	}
	return true;
}

bool FRLContinuousPolicyAdapter::Update(FRLUpdateReport& OutReport)
{
	OutReport = FRLUpdateReport();
	if (!IsUsable(OutReport.Error))
	{
		return false;
	}
	if (IsAgentInEvaluation())
	{
		return true;
	}
	OutReport.bUpdated = DdpgAgent.IsValid() ? DdpgAgent->TrainAgent() : SacAgent->TrainAgent();
	return true;
}

bool FRLContinuousPolicyAdapter::Save(const FString& Prefix, FString& OutError)
{
	if (!IsUsable(OutError))
	{
		return false;
	}
	const bool bSaved = DdpgAgent.IsValid() ? DdpgAgent->SaveAgent(Prefix) : SacAgent->SaveAgent(Prefix);
	if (!bSaved)
	{
		OutError = TEXT("SaveAgent failed; see the log");
	}
	return bSaved;
}

bool FRLContinuousPolicyAdapter::Load(const FString& Prefix, FString& OutError)
{
	if (!DdpgAgent.IsValid() && !SacAgent.IsValid())
	{
		OutError = RLAgentPolicyAdaptersPrivate::RLAdapterMissingAgent;
		return false;
	}
	// These loaders are not fully transactional, so any attempt may change the model.
	++ModelGeneration;
	const bool bLoaded = DdpgAgent.IsValid() ? DdpgAgent->LoadAgent(Prefix) : SacAgent->LoadAgent(Prefix);
	RefreshSpecs();
	if (!bLoaded)
	{
		OutError = TEXT("LoadAgent failed; see the log");
		return false;
	}
	// The checkpoint carries its own evaluation flag; the mode requested through the adapter wins.
	SetEvaluationMode(bRequestedEvaluation);
	return true;
}

// --- PPO ---------------------------------------------------------------------------------------

FRLPpoPolicyAdapter::FRLPpoPolicyAdapter(UPPOAgent* InAgent)
	: Agent(InAgent)
	, bRequestedEvaluation(InAgent && InAgent->bEvaluation_mode)
{
	RefreshSpecs();
}

void FRLPpoPolicyAdapter::RefreshSpecs()
{
	const UPPOAgent* Pinned = Agent.Get();
	ObservationSpec = (Pinned && Pinned->State_dim > 0) ? FRLObservationSpec::MakeVector(Pinned->State_dim) : FRLObservationSpec();
	ActionSpec = Pinned ? FRLActionSpec::MakeContinuousBox(Pinned->Action_low, Pinned->Action_high) : FRLActionSpec();
}

bool FRLPpoPolicyAdapter::IsUsable(FString& OutError) const
{
	if (!Agent.IsValid())
	{
		OutError = RLAgentPolicyAdaptersPrivate::RLAdapterMissingAgent;
		return false;
	}
	return RLAgentPolicyAdaptersPrivate::RLAdapterCheckSpecs(ObservationSpec, ActionSpec, OutError);
}

FRLPolicyCapabilities FRLPpoPolicyAdapter::GetCapabilities() const
{
	return RLAgentPolicyAdaptersPrivate::RLAdapterLearningCapabilities();
}

void FRLPpoPolicyAdapter::ResetEpisode(int32 EpisodeIndex, int32 Seed)
{
	// Episode ends reach the rollout through the recorded flags; nothing to forward.
}

void FRLPpoPolicyAdapter::SetEvaluationMode(bool bEvaluation)
{
	bRequestedEvaluation = bEvaluation;
	if (UPPOAgent* Pinned = Agent.Get())
	{
		Pinned->SetEvaluationMode(bEvaluation);
	}
}

bool FRLPpoPolicyAdapter::Decide(const FRLDecisionRequest& In, FRLDecisionResult& Out)
{
	using namespace RLAgentPolicyAdaptersPrivate;
	const double StartSeconds = FPlatformTime::Seconds();
	RefreshSpecs();
	FString Error;
	if (!IsUsable(Error))
	{
		RLAdapterMakeFailedResult(In, Error, Out);
		return false;
	}
	if (!RLPolicyValidation::ValidateRequest(In, ObservationSpec, ActionSpec, /*bSupportsActionMask*/ false, Error))
	{
		RLPolicyValidation::MakeInvalidResult(In, Error, Out);
		return false;
	}

	FRLPpoSelection Selection;
	if (!Agent->SelectAction(In.Observation, /*bDeterministic*/ false, Selection.Action, Selection.LogProbability, Selection.Value)
		|| Selection.Action.Num() != ActionSpec.GetActionDimension())
	{
		RLAdapterMakeFailedResult(In, TEXT("the agent could not select an action"), Out);
		return false;
	}

	Out = FRLDecisionResult();
	Out.RequestId = In.RequestId;
	Out.Status = ERLDecisionStatus::Ok;
	Out.ContinuousAction = Selection.Action;
	Out.ModelGeneration = static_cast<int32>(ModelGeneration);

	// The agent keeps training selections pending until they are stored; keep the same ones here so
	// the recorded step carries the log probability and value of its own selection.
	if (!Agent->bEvaluation_mode)
	{
		Selection.Observation = In.Observation;
		Selections.Add(MoveTemp(Selection));
		const int32 MaxSelections = FMath::Max(1, Agent->Rollout_capacity);
		if (Selections.Num() > MaxSelections)
		{
			Selections.RemoveAt(0, Selections.Num() - MaxSelections);
		}
	}
	Out.LatencySeconds = FPlatformTime::Seconds() - StartSeconds;
	return true;
}

bool FRLPpoPolicyAdapter::RecordTransition(const FRLTransitionRecord& Step, FString& OutError)
{
	RefreshSpecs();
	if (!IsUsable(OutError))
	{
		return false;
	}
	if (Agent->bEvaluation_mode)
	{
		OutError = RLAgentPolicyAdaptersPrivate::RLAdapterEvaluationRefusal;
		return false;
	}
	if (!RLPolicyValidation::ValidateTransition(Step, ObservationSpec, ActionSpec, OutError))
	{
		return false;
	}
	const int32 SelectionIndex = Selections.IndexOfByPredicate([&Step](const FRLPpoSelection& Selection)
	{
		return Selection.Observation == Step.Observation && Selection.Action == Step.ContinuousAction;
	});
	if (SelectionIndex == INDEX_NONE)
	{
		OutError = TEXT("the action was not selected by this policy for this observation, or was already recorded");
		return false;
	}
	const FRLPpoSelection& Selection = Selections[SelectionIndex];

	float StoredReward = Step.Reward;
	bool bStoredDone = false;
	if (Step.bTerminated)
	{
		bStoredDone = true;
	}
	else if (Step.bTruncated)
	{
		// Time limit: keep the bootstrap in the reward and close the GAE boundary, as the documented
		// adapter does. Blueprint arithmetic is double precision, hence the double evaluation.
		float FinalValue = 0.0f;
		if (!Agent->EvaluateStateValue(Step.NextObservation, FinalValue))
		{
			OutError = TEXT("the agent could not evaluate the final observation");
			return false;
		}
		StoredReward = static_cast<float>(static_cast<double>(Step.Reward)
			+ static_cast<double>(Agent->Gamma) * static_cast<double>(FinalValue));
		bStoredDone = true;
	}

	if (!Agent->StoreTransition(Step.Observation, Step.ContinuousAction, StoredReward, bStoredDone,
		Selection.LogProbability, Selection.Value))
	{
		OutError = TEXT("the agent refused the transition (full rollout or invalid values); see the log");
		return false;
	}
	Selections.RemoveAt(SelectionIndex);
	LastNextObservation = Step.NextObservation;
	bLastStoredDone = bStoredDone;
	bHasLastTransition = true;
	return true;
}

bool FRLPpoPolicyAdapter::Update(FRLUpdateReport& OutReport)
{
	OutReport = FRLUpdateReport();
	if (!IsUsable(OutReport.Error))
	{
		return false;
	}
	if (Agent->bEvaluation_mode || !Agent->IsReadyToTrain())
	{
		return true;
	}
	if (!bHasLastTransition)
	{
		OutReport.Error = TEXT("the rollout is full but no transition was recorded through this policy");
		return false;
	}
	// A rollout cut bootstraps from the actual last observation; a closed boundary needs none.
	if (!Agent->TrainAgent(LastNextObservation, bLastStoredDone))
	{
		OutReport.Error = TEXT("the PPO update failed; see the log");
		return false;
	}
	// A successful update consumes the rollout and the agent's pending selections.
	Selections.Reset();
	OutReport.bUpdated = true;
	return true;
}

bool FRLPpoPolicyAdapter::Save(const FString& Prefix, FString& OutError)
{
	if (!IsUsable(OutError))
	{
		return false;
	}
	if (!Agent->SaveAgent(Prefix))
	{
		OutError = TEXT("SaveAgent failed (it refuses pending selections); see the log");
		return false;
	}
	return true;
}

bool FRLPpoPolicyAdapter::Load(const FString& Prefix, FString& OutError)
{
	if (!Agent.IsValid())
	{
		OutError = RLAgentPolicyAdaptersPrivate::RLAdapterMissingAgent;
		return false;
	}
	// PPO loading is transactional: a failure leaves the agent and this adapter unchanged.
	if (!Agent->LoadAgent(Prefix))
	{
		OutError = TEXT("LoadAgent failed; see the log");
		return false;
	}
	++ModelGeneration;
	RefreshSpecs();
	Selections.Reset();
	LastNextObservation.Reset();
	bHasLastTransition = false;
	bLastStoredDone = false;
	Agent->SetEvaluationMode(bRequestedEvaluation);
	return true;
}

// --- Blueprint wrapper -------------------------------------------------------------------------

URLAgentPolicy* URLAgentPolicy::Wrap(UObject* Outer, TSharedPtr<IRLLearnablePolicy> InAdapter)
{
	URLAgentPolicy* Policy = NewObject<URLAgentPolicy>(Outer ? Outer : GetTransientPackage());
	Policy->Adapter = MoveTemp(InAdapter);
	return Policy;
}

URLAgentPolicy* URLAgentPolicy::CreateDqnPolicy(UDeepQLearningAgent* Agent, const FRLObservationSpec& ObservationSpec,
	int32 NumActions, FString& OutError)
{
	if (!Agent)
	{
		OutError = TEXT("the agent is null");
		return nullptr;
	}
	TSharedPtr<FRLDqnPolicyAdapter> NewAdapter = MakeShared<FRLDqnPolicyAdapter>(Agent, ObservationSpec, NumActions);
	return NewAdapter->IsUsable(OutError) ? Wrap(Agent, NewAdapter) : nullptr;
}

URLAgentPolicy* URLAgentPolicy::CreateDdpgPolicy(UDDPGAgent* Agent, FString& OutError)
{
	if (!Agent)
	{
		OutError = TEXT("the agent is null");
		return nullptr;
	}
	TSharedPtr<FRLContinuousPolicyAdapter> NewAdapter = MakeShared<FRLContinuousPolicyAdapter>(Agent);
	return NewAdapter->IsUsable(OutError) ? Wrap(Agent, NewAdapter) : nullptr;
}

URLAgentPolicy* URLAgentPolicy::CreateSacPolicy(USACAgent* Agent, FString& OutError)
{
	if (!Agent)
	{
		OutError = TEXT("the agent is null");
		return nullptr;
	}
	TSharedPtr<FRLContinuousPolicyAdapter> NewAdapter = MakeShared<FRLContinuousPolicyAdapter>(Agent);
	return NewAdapter->IsUsable(OutError) ? Wrap(Agent, NewAdapter) : nullptr;
}

URLAgentPolicy* URLAgentPolicy::CreatePpoPolicy(UPPOAgent* Agent, FString& OutError)
{
	if (!Agent)
	{
		OutError = TEXT("the agent is null");
		return nullptr;
	}
	TSharedPtr<FRLPpoPolicyAdapter> NewAdapter = MakeShared<FRLPpoPolicyAdapter>(Agent);
	return NewAdapter->IsUsable(OutError) ? Wrap(Agent, NewAdapter) : nullptr;
}

bool URLAgentPolicy::K2_RecordTransition(const FRLTransitionRecord& Step, FString& OutError)
{
	if (!Adapter)
	{
		OutError = TEXT("this policy object wraps no agent");
		return false;
	}
	return Adapter->RecordTransition(Step, OutError);
}

bool URLAgentPolicy::K2_Update(FRLUpdateReport& OutReport)
{
	if (!Adapter)
	{
		OutReport = FRLUpdateReport();
		OutReport.Error = TEXT("this policy object wraps no agent");
		return false;
	}
	return Adapter->Update(OutReport);
}

bool URLAgentPolicy::K2_Save(const FString& Prefix, FString& OutError)
{
	if (!Adapter)
	{
		OutError = TEXT("this policy object wraps no agent");
		return false;
	}
	return Adapter->Save(Prefix, OutError);
}

bool URLAgentPolicy::K2_Load(const FString& Prefix, FString& OutError)
{
	if (!Adapter)
	{
		OutError = TEXT("this policy object wraps no agent");
		return false;
	}
	return Adapter->Load(Prefix, OutError);
}

FRLPolicyCapabilities URLAgentPolicy::GetCapabilities() const
{
	return Adapter ? Adapter->GetCapabilities() : Super::GetCapabilities();
}

const FRLObservationSpec& URLAgentPolicy::GetObservationSpec() const
{
	return Adapter ? Adapter->GetObservationSpec() : Super::GetObservationSpec();
}

const FRLActionSpec& URLAgentPolicy::GetActionSpec() const
{
	return Adapter ? Adapter->GetActionSpec() : Super::GetActionSpec();
}

void URLAgentPolicy::ResetEpisode(int32 EpisodeIndex, int32 Seed)
{
	if (Adapter)
	{
		Adapter->ResetEpisode(EpisodeIndex, Seed);
	}
}

void URLAgentPolicy::SetEvaluationMode(bool bEvaluation)
{
	if (Adapter)
	{
		Adapter->SetEvaluationMode(bEvaluation);
	}
}

bool URLAgentPolicy::Decide(const FRLDecisionRequest& In, FRLDecisionResult& Out)
{
	return Adapter ? Adapter->Decide(In, Out) : Super::Decide(In, Out);
}

uint32 URLAgentPolicy::GetModelGeneration() const
{
	return Adapter ? Adapter->GetModelGeneration() : Super::GetModelGeneration();
}
