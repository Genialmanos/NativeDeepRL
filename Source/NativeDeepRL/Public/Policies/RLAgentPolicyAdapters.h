// Copyright (c) 2026 Génialmanos. See LICENSE.txt.

#pragma once

#include "CoreMinimal.h"
#include "Contracts/RLPolicy.h"
#include "UObject/WeakObjectPtrTemplates.h"
#include "RLAgentPolicyAdapters.generated.h"

class UDeepQLearningAgent;
class UDDPGAgent;
class USACAgent;
class UPPOAgent;

/**
 * Policy adapters over the existing agents (extension contract 2, Experimental tier).
 *
 * Each adapter holds its agent through a weak pointer: the caller keeps the agent alive, as the
 * Blueprint integration guide already requires. The adapters call only the agents' public
 * functions and change no agent behavior. Requests and transitions are validated first; a refused
 * one never reaches the agent. In evaluation mode RecordTransition is refused and Update does
 * nothing. Load re-applies the evaluation mode last requested through the adapter, because the
 * agents return to their own default (DQN) or to the checkpoint's flag (DDPG, TD3, SAC, PPO).
 */

/**
 * UDeepQLearningAgent. One done mask: bTerminated becomes bIsDone; a truncation that is not a
 * termination keeps the bootstrap and calls NotifyEpisodeEnd so n-step returns never cross the reset.
 * After each recorded step UpdateEpsilon is called, as the Blueprint runners do after each action.
 * Action masks that exclude actions are refused: the agent's epsilon-greedy selection has no mask.
 * LoadAgent is not transactional (see Persistence.md); neither is Load here.
 */
class NATIVEDEEPRL_API FRLDqnPolicyAdapter : public IRLLearnablePolicy
{
public:
	/**
	 * @param InObservationSpec Must describe the agent network's input (the agent does not expose it).
	 * @param InNumActions      Must equal the agent network's action count.
	 * @param bInDecayEpsilonOnRecord Calls UpdateEpsilon after each recorded step in training mode.
	 */
	FRLDqnPolicyAdapter(UDeepQLearningAgent* InAgent, const FRLObservationSpec& InObservationSpec,
		int32 InNumActions, bool bInDecayEpsilonOnRecord = true);

	/** Whether the agent is alive and the specs are valid. */
	bool IsUsable(FString& OutError) const;

	virtual FRLPolicyCapabilities GetCapabilities() const override;
	virtual const FRLObservationSpec& GetObservationSpec() const override { return ObservationSpec; }
	virtual const FRLActionSpec& GetActionSpec() const override { return ActionSpec; }
	virtual void ResetEpisode(int32 EpisodeIndex, int32 Seed) override;
	virtual void SetEvaluationMode(bool bEvaluation) override;
	virtual bool Decide(const FRLDecisionRequest& In, FRLDecisionResult& Out) override;
	virtual uint32 GetModelGeneration() const override { return ModelGeneration; }
	virtual bool RecordTransition(const FRLTransitionRecord& Step, FString& OutError) override;
	virtual bool Update(FRLUpdateReport& OutReport) override;
	virtual bool Save(const FString& Prefix, FString& OutError) override;
	virtual bool Load(const FString& Prefix, FString& OutError) override;

private:
	TWeakObjectPtr<UDeepQLearningAgent> Agent;
	FRLObservationSpec ObservationSpec;
	FRLActionSpec ActionSpec;
	bool bDecayEpsilonOnRecord = true;
	bool bRequestedEvaluation = false;
	uint32 ModelGeneration = 0;
};

/**
 * UDDPGAgent (DDPG and TD3) or USACAgent. Specs are read from the agent's public dimensions and
 * bounds. The executed action is passed to StoreTransition exactly as given; termination is the done
 * mask and a time-limit truncation keeps the bootstrap, as the integration guide documents.
 */
class NATIVEDEEPRL_API FRLContinuousPolicyAdapter : public IRLLearnablePolicy
{
public:
	explicit FRLContinuousPolicyAdapter(UDDPGAgent* InAgent);
	explicit FRLContinuousPolicyAdapter(USACAgent* InAgent);

	bool IsUsable(FString& OutError) const;

	virtual FRLPolicyCapabilities GetCapabilities() const override;
	virtual const FRLObservationSpec& GetObservationSpec() const override { return ObservationSpec; }
	virtual const FRLActionSpec& GetActionSpec() const override { return ActionSpec; }
	virtual void ResetEpisode(int32 EpisodeIndex, int32 Seed) override;
	virtual void SetEvaluationMode(bool bEvaluation) override;
	virtual bool Decide(const FRLDecisionRequest& In, FRLDecisionResult& Out) override;
	virtual uint32 GetModelGeneration() const override { return ModelGeneration; }
	virtual bool RecordTransition(const FRLTransitionRecord& Step, FString& OutError) override;
	virtual bool Update(FRLUpdateReport& OutReport) override;
	virtual bool Save(const FString& Prefix, FString& OutError) override;
	virtual bool Load(const FString& Prefix, FString& OutError) override;

private:
	void RefreshSpecs();
	bool IsAgentInEvaluation() const;

	TWeakObjectPtr<UDDPGAgent> DdpgAgent;
	TWeakObjectPtr<USACAgent> SacAgent;
	FRLObservationSpec ObservationSpec;
	FRLActionSpec ActionSpec;
	bool bRequestedEvaluation = false;
	uint32 ModelGeneration = 0;
};

/**
 * UPPOAgent. The adapter keeps every selection it made (observation, action, log probability, value)
 * and records a step only for an action it selected, passing the log probability and value of that
 * same selection. Termination stores r with a boundary; a time-limit truncation stores
 * r + Gamma * V(actual final observation) with a boundary, V coming from EvaluateStateValue; an
 * ordinary rollout cut trains with the actual last observation as bootstrap.
 */
class NATIVEDEEPRL_API FRLPpoPolicyAdapter : public IRLLearnablePolicy
{
public:
	explicit FRLPpoPolicyAdapter(UPPOAgent* InAgent);

	bool IsUsable(FString& OutError) const;

	virtual FRLPolicyCapabilities GetCapabilities() const override;
	virtual const FRLObservationSpec& GetObservationSpec() const override { return ObservationSpec; }
	virtual const FRLActionSpec& GetActionSpec() const override { return ActionSpec; }
	virtual void ResetEpisode(int32 EpisodeIndex, int32 Seed) override;
	virtual void SetEvaluationMode(bool bEvaluation) override;
	virtual bool Decide(const FRLDecisionRequest& In, FRLDecisionResult& Out) override;
	virtual uint32 GetModelGeneration() const override { return ModelGeneration; }
	virtual bool RecordTransition(const FRLTransitionRecord& Step, FString& OutError) override;
	virtual bool Update(FRLUpdateReport& OutReport) override;
	virtual bool Save(const FString& Prefix, FString& OutError) override;
	virtual bool Load(const FString& Prefix, FString& OutError) override;

private:
	struct FRLPpoSelection
	{
		TArray<float> Observation;
		TArray<float> Action;
		float LogProbability = 0.0f;
		float Value = 0.0f;
	};

	void RefreshSpecs();

	TWeakObjectPtr<UPPOAgent> Agent;
	FRLObservationSpec ObservationSpec;
	FRLActionSpec ActionSpec;
	/** Selections not yet recorded, oldest first, mirroring the agent's own pending list. */
	TArray<FRLPpoSelection> Selections;
	TArray<float> LastNextObservation;
	bool bLastStoredDone = false;
	bool bHasLastTransition = false;
	bool bRequestedEvaluation = false;
	uint32 ModelGeneration = 0;
};

/**
 * Blueprint-facing policy object wrapping one of the adapters above. Create it with a Create node
 * and keep a reference to both this object and the agent.
 */
UCLASS(BlueprintType)
class NATIVEDEEPRL_API URLAgentPolicy : public URLPolicyBase
{
	GENERATED_BODY()

public:
	/** The observation spec and action count must match the agent's Q-network. */
	UFUNCTION(BlueprintCallable, Category = "Experimental|RL|Policy|Adapters", meta = (DisplayName = "Create DQN Policy"))
	static URLAgentPolicy* CreateDqnPolicy(UDeepQLearningAgent* Agent, const FRLObservationSpec& ObservationSpec,
		int32 NumActions, FString& OutError);

	/** Works for DDPG and TD3 agents; the agent must be initialized or loaded. */
	UFUNCTION(BlueprintCallable, Category = "Experimental|RL|Policy|Adapters", meta = (DisplayName = "Create DDPG or TD3 Policy"))
	static URLAgentPolicy* CreateDdpgPolicy(UDDPGAgent* Agent, FString& OutError);

	UFUNCTION(BlueprintCallable, Category = "Experimental|RL|Policy|Adapters", meta = (DisplayName = "Create SAC Policy"))
	static URLAgentPolicy* CreateSacPolicy(USACAgent* Agent, FString& OutError);

	UFUNCTION(BlueprintCallable, Category = "Experimental|RL|Policy|Adapters", meta = (DisplayName = "Create PPO Policy"))
	static URLAgentPolicy* CreatePpoPolicy(UPPOAgent* Agent, FString& OutError);

	UFUNCTION(BlueprintCallable, Category = "Experimental|RL|Policy", meta = (DisplayName = "Record Transition"))
	bool K2_RecordTransition(const FRLTransitionRecord& Step, FString& OutError);

	UFUNCTION(BlueprintCallable, Category = "Experimental|RL|Policy", meta = (DisplayName = "Update Policy"))
	bool K2_Update(FRLUpdateReport& OutReport);

	UFUNCTION(BlueprintCallable, Category = "Experimental|RL|Policy", meta = (DisplayName = "Save Policy"))
	bool K2_Save(const FString& Prefix, FString& OutError);

	UFUNCTION(BlueprintCallable, Category = "Experimental|RL|Policy", meta = (DisplayName = "Load Policy"))
	bool K2_Load(const FString& Prefix, FString& OutError);

	/** Native access to the wrapped adapter; null for an object not made by a Create node. */
	IRLLearnablePolicy* GetLearnablePolicy() const { return Adapter.Get(); }

	virtual FRLPolicyCapabilities GetCapabilities() const override;
	virtual const FRLObservationSpec& GetObservationSpec() const override;
	virtual const FRLActionSpec& GetActionSpec() const override;
	virtual void ResetEpisode(int32 EpisodeIndex, int32 Seed) override;
	virtual void SetEvaluationMode(bool bEvaluation) override;
	virtual bool Decide(const FRLDecisionRequest& In, FRLDecisionResult& Out) override;
	virtual uint32 GetModelGeneration() const override;

private:
	static URLAgentPolicy* Wrap(UObject* Outer, TSharedPtr<IRLLearnablePolicy> InAdapter);

	TSharedPtr<IRLLearnablePolicy> Adapter;
};
