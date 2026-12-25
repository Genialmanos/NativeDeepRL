// Copyright (c) 2026 Génialmanos. See LICENSE.txt.

#pragma once

#include "CoreMinimal.h"
#include "UObject/NoExportTypes.h"
#include "UNeuralNetwork.h"
#include "Experience/RLExperienceStore.h"
#include "PPOAgent.generated.h"

/** One on-policy PPO transition. Actions are stored in normalized and pre-tanh form. */
USTRUCT(BlueprintType)
struct NATIVEDEEPRL_API FPPOTransition
{
	GENERATED_BODY()

	UPROPERTY(VisibleAnywhere, BlueprintReadOnly, Category = "PPO Transition")
	TArray<float> State;

	UPROPERTY(VisibleAnywhere, BlueprintReadOnly, Category = "PPO Transition")
	TArray<float> Normalized_action;

	UPROPERTY(VisibleAnywhere, BlueprintReadOnly, Category = "PPO Transition")
	TArray<float> Pre_tanh_action;

	UPROPERTY(VisibleAnywhere, BlueprintReadOnly, Category = "PPO Transition")
	float Reward = 0.0f;

	UPROPERTY(VisibleAnywhere, BlueprintReadOnly, Category = "PPO Transition")
	bool bIs_done = false;

	UPROPERTY(VisibleAnywhere, BlueprintReadOnly, Category = "PPO Transition")
	float Old_log_probability = 0.0f;

	UPROPERTY(VisibleAnywhere, BlueprintReadOnly, Category = "PPO Transition")
	float Old_value = 0.0f;

	UPROPERTY(VisibleAnywhere, BlueprintReadOnly, Category = "PPO Transition")
	float Advantage = 0.0f;

	UPROPERTY(VisibleAnywhere, BlueprintReadOnly, Category = "PPO Transition")
	float Return = 0.0f;
};

/** Deterministic helper result used by the PPO implementation and its native tests. */
struct NATIVEDEEPRL_API FPPOPolicySample
{
	TArray<float> Normalized_action;
	TArray<float> Physical_action;
	TArray<float> Pre_tanh_action;
	TArray<float> Log_std;
	TArray<float> Standard_deviation;
	float Log_probability = 0.0f;
};

UCLASS(Blueprintable, BlueprintType, Category = "Deep Learning | Reinforcement Learning")
class NATIVEDEEPRL_API UPPOAgent : public UObject
{
	GENERATED_BODY()

public:
	UPPOAgent();

	/**
	 * Creates independent actor and state-value networks. The actor output must be
	 * [Mu_0..Mu_A-1, RawLogStd_0..RawLogStd_A-1]; both output activations are forced to Linear.
	 */
	UFUNCTION(BlueprintCallable, Category = "PPO Agent|Setup")
	void InitializeAgent(
		const TArray<int32>& Actor_layer_sizes,
		const TArray<int32>& Value_layer_sizes,
		const TArray<ENNActivationFunction>& Actor_activations,
		const TArray<ENNActivationFunction>& Value_activations,
		const TArray<float>& In_action_low,
		const TArray<float>& In_action_high,
		ENNOptimizer In_optimizer = ENNOptimizer::Adam,
		float In_actor_learning_rate = 0.0003f,
		float In_value_learning_rate = 0.0003f,
		float In_gamma = 0.99f,
		float In_gae_lambda = 0.95f,
		float In_clip_epsilon = 0.2f,
		float In_entropy_coefficient = 0.0f,
		float In_value_loss_coefficient = 0.5f,
		int32 In_rollout_size = 2048,
		int32 In_minibatch_size = 64,
		int32 In_update_epochs = 10,
		float In_log_std_min = -20.0f,
		float In_log_std_max = 2.0f);

	/** Installs all deterministic streams. Call before InitializeAgent for deterministic weights. */
	UFUNCTION(BlueprintCallable, Category = "PPO Agent|Setup")
	void SetRandomSeed(int32 In_seed);

	/**
	 * Returns a physical action inside Action_low/Action_high, its physical-density log probability,
	 * and V(State). Evaluation mode always uses tanh(Mu), regardless of bDeterministic. Non-evaluation
	 * selections are retained until StoreTransition so saturated pre-tanh samples remain exact.
	 */
	UFUNCTION(BlueprintCallable, Category = "PPO Agent|Action")
	bool SelectAction(const TArray<float>& State, bool bDeterministic,
		TArray<float>& Out_action, float& Out_log_probability, float& Out_value);

	/** Queries V(State) without selecting an action, consuming randomness or changing the rollout. */
	UFUNCTION(BlueprintCallable, Category = "PPO Agent|Training")
	bool EvaluateStateValue(const TArray<float>& State, float& Out_value);

	/**
	 * Stores an action returned by SelectAction. Preserve call order when identical saturated tuples
	 * are in flight; Old_log_probability and Old_value must come from that same selection.
	 */
	UFUNCTION(BlueprintCallable, Category = "PPO Agent|Rollout")
	bool StoreTransition(const TArray<float>& State, const TArray<float>& Physical_action,
		float Reward, bool bIs_done, float Old_log_probability, float Old_value);

	/**
	 * Runs shuffled minibatch PPO epochs once the rollout is full. Last_state bootstraps a rollout cut;
	 * it may be empty when bLast_state_terminal is true. A successful update consumes the rollout.
	 */
	UFUNCTION(BlueprintCallable, Category = "PPO Agent|Training")
	bool TrainAgent(const TArray<float>& Last_state, bool bLast_state_terminal);

	UFUNCTION(BlueprintCallable, Category = "PPO Agent|Action")
	void SetEvaluationMode(bool bIn_evaluation_mode);

	UFUNCTION(BlueprintPure, Category = "PPO Agent|Training")
	bool IsReadyToTrain() const;

	/** Returns the number of transitions currently collected, not the configured capacity. */
	UFUNCTION(BlueprintPure, Category = "PPO Agent|Rollout")
	int32 GetRolloutSize() const;

	UFUNCTION(BlueprintCallable, Category = "PPO Agent|Rollout")
	void ClearRollout();

	/** Saves optimizer states and the rollout; returns false while an action selection is pending. */
	UFUNCTION(BlueprintCallable, Category = "PPO Agent|Persistence")
	bool SaveAgent(const FString& File_path);

	/** Loads transactionally: the current valid agent is retained if any validation fails. */
	UFUNCTION(BlueprintCallable, Category = "PPO Agent|Persistence")
	bool LoadAgent(const FString& File_path);

	UFUNCTION(BlueprintPure, Category = "PPO Agent|Setup")
	bool IsInitialized() const { return bIs_initialized; }

	UFUNCTION(BlueprintPure, Category = "PPO Agent|Setup")
	int32 GetRandomSeed() const { return Random_seed; }

	UFUNCTION(BlueprintPure, Category = "PPO Agent|Setup")
	bool IsRandomSeeded() const { return bUse_seeded_random; }

	UFUNCTION(BlueprintPure, Category = "PPO Agent|Training")
	int32 GetUpdateCounter() const { return Update_counter; }

	UFUNCTION(BlueprintPure, Category = "PPO Agent|Training")
	float GetLastApproximateKL() const { return Last_approximate_kl; }

	UNeuralNetwork* Get_actor_network() const { return Actor; }
	UNeuralNetwork* Get_value_network() const { return Value_network; }

	/**
	 * Reads one collected transition (0 = oldest) from the rollout store. Advantage and Return are 0 until
	 * TrainAgent computes them.
	 */
	bool Get_rollout_transition(int32 Index, FPPOTransition& Out_transition) const;

	/** Read-only access to the rollout store for native code and tests. */
	const FRLExperienceStore& Get_rollout_store() const { return Rollout_store; }

	/** Converts physical actions to the actor's normalized [-1, 1] convention. */
	bool Normalize_action_for_network(const TArray<float>& Physical_action,
		TArray<float>& Out_normalized_action) const;

	/** Converts normalized actions to physical environment bounds. */
	bool Scale_action_to_environment(const TArray<float>& Normalized_action,
		TArray<float>& Out_physical_action) const;

	/** Builds a fixed-epsilon squashed Gaussian sample, including the physical scaling Jacobian. */
	static bool Build_squashed_action_and_log_probability(
		const TArray<float>& Mu,
		const TArray<float>& Raw_log_std,
		const TArray<float>& Epsilon,
		const TArray<float>& Action_low,
		const TArray<float>& Action_high,
		float In_log_std_min,
		float In_log_std_max,
		float Stability_epsilon,
		FPPOPolicySample& Out_sample);

	/** Evaluates the current physical-density log probability of a stored pre-tanh action. */
	static bool Compute_action_log_probability(
		const TArray<float>& Mu,
		const TArray<float>& Raw_log_std,
		const TArray<float>& Pre_tanh_action,
		const TArray<float>& Action_low,
		const TArray<float>& Action_high,
		float In_log_std_min,
		float In_log_std_max,
		float Stability_epsilon,
		float& Out_log_probability);

	/** Computes unnormalized GAE and returns across terminal masks and rollout cuts. */
	static bool Compute_generalized_advantage_estimation(
		const TArray<float>& Rewards,
		const TArray<bool>& Is_done,
		const TArray<float>& Values,
		float Last_value,
		float In_gamma,
		float In_gae_lambda,
		TArray<float>& Out_advantages,
		TArray<float>& Out_returns);

	/** Normalizes a complete rollout; a near-constant input becomes finite zeros. */
	static bool Normalize_advantages(TArray<float>& In_out_advantages);

	/** Computes the clipped objective branch, positive ascent derivative, safe ratio and KL sample. */
	static bool Compute_clipped_objective(
		float New_log_probability,
		float Old_log_probability,
		float Advantage,
		float In_clip_epsilon,
		float& Out_ratio,
		float& Out_objective,
		float& Out_log_probability_gradient,
		float& Out_approximate_kl);

	/** Builds [dJ/dMu..., dJ/dRawLogStd...] for a fixed stored pre-tanh action. */
	static bool Compute_policy_output_gradient(
		const TArray<float>& Mu,
		const TArray<float>& Raw_log_std,
		const TArray<float>& Pre_tanh_action,
		float Log_probability_objective_gradient,
		float In_entropy_coefficient,
		float In_log_std_min,
		float In_log_std_max,
		TArray<float>& Out_actor_gradient);

	UPROPERTY(VisibleAnywhere, BlueprintReadOnly, Category = "PPO Agent|Action")
	TArray<float> Action_low;

	UPROPERTY(VisibleAnywhere, BlueprintReadOnly, Category = "PPO Agent|Action")
	TArray<float> Action_high;

	UPROPERTY(EditAnywhere, BlueprintReadOnly, Category = "PPO Agent|Action")
	bool bEvaluation_mode = false;

	UPROPERTY(VisibleAnywhere, BlueprintReadOnly, Category = "PPO Agent|Hyperparameters")
	float Actor_learning_rate = 0.0003f;

	UPROPERTY(VisibleAnywhere, BlueprintReadOnly, Category = "PPO Agent|Hyperparameters")
	float Value_learning_rate = 0.0003f;

	UPROPERTY(VisibleAnywhere, BlueprintReadOnly, Category = "PPO Agent|Hyperparameters")
	float Gamma = 0.99f;

	UPROPERTY(VisibleAnywhere, BlueprintReadOnly, Category = "PPO Agent|Hyperparameters")
	float Gae_lambda = 0.95f;

	UPROPERTY(VisibleAnywhere, BlueprintReadOnly, Category = "PPO Agent|Hyperparameters")
	float Clip_epsilon = 0.2f;

	UPROPERTY(VisibleAnywhere, BlueprintReadOnly, Category = "PPO Agent|Hyperparameters")
	float Entropy_coefficient = 0.0f;

	UPROPERTY(VisibleAnywhere, BlueprintReadOnly, Category = "PPO Agent|Hyperparameters")
	float Value_loss_coefficient = 0.5f;

	UPROPERTY(VisibleAnywhere, BlueprintReadOnly, Category = "PPO Agent|Hyperparameters")
	int32 Rollout_capacity = 2048;

	UPROPERTY(VisibleAnywhere, BlueprintReadOnly, Category = "PPO Agent|Hyperparameters")
	int32 Minibatch_size = 64;

	UPROPERTY(VisibleAnywhere, BlueprintReadOnly, Category = "PPO Agent|Hyperparameters")
	int32 Update_epochs = 10;

	UPROPERTY(VisibleAnywhere, BlueprintReadOnly, Category = "PPO Agent|Policy")
	float Log_std_min = -20.0f;

	UPROPERTY(VisibleAnywhere, BlueprintReadOnly, Category = "PPO Agent|Policy")
	float Log_std_max = 2.0f;

	UPROPERTY(VisibleAnywhere, BlueprintReadOnly, Category = "PPO Agent|Setup")
	int32 State_dim = 0;

	UPROPERTY(VisibleAnywhere, BlueprintReadOnly, Category = "PPO Agent|Setup")
	int32 Action_dim = 0;

	UPROPERTY(VisibleAnywhere, BlueprintReadOnly, Category = "PPO Agent|Setup")
	ENNOptimizer Optimizer = ENNOptimizer::Adam;

	UPROPERTY(VisibleAnywhere, BlueprintReadOnly, Category = "PPO Agent|Training")
	float Last_approximate_kl = 0.0f;

	UPROPERTY(VisibleAnywhere, BlueprintReadOnly, Category = "PPO Agent|Training")
	float Last_policy_objective = 0.0f;

protected:
	UPROPERTY(VisibleAnywhere, BlueprintReadOnly, Category = "PPO Agent|Networks")
	TObjectPtr<UNeuralNetwork> Actor;

	UPROPERTY(VisibleAnywhere, BlueprintReadOnly, Category = "PPO Agent|Networks")
	TObjectPtr<UNeuralNetwork> Value_network;

	/**
	 * The rollout: an Ordered experience store whose extra channels hold the pre-tanh action, the old log
	 * probability, the old value, the advantage and the return of every step.
	 */
	FRLExperienceStore Rollout_store;

private:
	struct FPending_policy_sample
	{
		TArray<float> State;
		TArray<float> Physical_action;
		TArray<float> Normalized_action;
		TArray<float> Pre_tanh_action;
		float Log_probability = 0.0f;
		float Value = 0.0f;
	};

	static bool Is_finite_array(const TArray<float>& Values);
	static int32 Derive_seed(int32 Base_seed, uint32 Stream_offset);
	float Rand_unit_policy();
	int32 Rand_range_shuffle(int32 Minimum, int32 Maximum);
	float Sample_standard_gaussian();
	bool Save_training_state(const FString& File_path,
		const FString& Actor_suffix, const FString& Value_suffix,
		const FString& State_suffix) const;

	FRandomStream Policy_random_stream;
	FRandomStream Shuffle_random_stream;
	TArray<FPending_policy_sample> Pending_policy_samples;
	bool bPending_policy_sample_overflowed = false;
	int32 Random_seed = 0;
	int32 Update_counter = 0;
	bool bUse_seeded_random = false;
	bool bIs_initialized = false;
	float Log_probability_epsilon = 1.e-6f;
	float Log_ratio_limit = 20.0f;
};
