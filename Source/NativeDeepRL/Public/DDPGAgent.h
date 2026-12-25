// Copyright (c) 2026 Génialmanos. See LICENSE.txt.

#pragma once

#include "CoreMinimal.h"
#include "UObject/NoExportTypes.h"
#include "UNeuralNetwork.h"
#include "Experience/RLExperienceStore.h"
#include "DDPGAgent.generated.h"

UCLASS(Blueprintable, BlueprintType, Category = "Deep Learning | Reinforcement Learning")
class NATIVEDEEPRL_API UDDPGAgent : public UObject
{
	GENERATED_BODY()

public:
	UDDPGAgent();

	UFUNCTION(BlueprintCallable, Category = "DDPG Agent|Setup")
	virtual void InitializeAgent(
		const TArray<int32>& ActorLayerSizes,
		const TArray<int32>& CriticLayerSizes,
		const TArray<ENNActivationFunction>& ActorActivations,
		const TArray<ENNActivationFunction>& CriticActivations,
		const TArray<float>& InActionLow,
		const TArray<float>& InActionHigh,
		ENNOptimizer InOptimizer = ENNOptimizer::Adam,
		float InActorLearningRate = 0.0001f,
		float InCriticLearningRate = 0.001f,
		float InGamma = 0.99f,
		float InTau = 0.005f,
		int32 InBatchSize = 64,
		int32 InReplayBufferSize = 1000000,
		int32 InMinExperienceToTrain = 1000,
		float InNoiseStdDev = 0.1f);

	/** Returns an action within the real bounds ActionLow/ActionHigh. */
	UFUNCTION(BlueprintCallable, Category = "DDPG Agent|Action")
	TArray<float> SelectAction(const TArray<float>& State, bool bAddNoise = true);

	/** Action must be the real action returned by SelectAction. */
	UFUNCTION(BlueprintCallable, Category = "DDPG Agent|Memory")
	void StoreTransition(const TArray<float>& State, const TArray<float>& Action, float Reward,
		const TArray<float>& NextState, bool bIsDone);

	UFUNCTION(BlueprintCallable, Category = "DDPG Agent|Training")
	virtual bool TrainAgent();

	UFUNCTION(BlueprintCallable, Category = "DDPG Agent|Action")
	void SetEvaluationMode(bool bInEvaluationMode);

	UFUNCTION(BlueprintCallable, Category = "DDPG Agent|Persistence")
	virtual bool SaveAgent(const FString& FilePath);

	UFUNCTION(BlueprintCallable, Category = "DDPG Agent|Persistence")
	virtual bool LoadAgent(const FString& FilePath);

	UFUNCTION(BlueprintPure, Category = "DDPG Agent|Memory")
	int32 GetReplayBufferSize() const { return ExperienceStore.GetCount(); }

	UNeuralNetwork* GetActorNetwork() const { return Actor; }
	UNeuralNetwork* GetCriticNetwork() const { return Critic; }
	UNeuralNetwork* GetTargetActorNetwork() const { return TargetActor; }
	UNeuralNetwork* GetTargetCriticNetwork() const { return TargetCritic; }
	
	/** Read-only access to the experience store for native code and tests. Actions are stored normalized to [-1, 1]. */
	const FRLExperienceStore& GetExperienceStore() const { return ExperienceStore; }

	TArray<float> NormalizeActionForNetwork(const TArray<float>& Action) const;
	TArray<float> ScaleActionToEnvironment(const TArray<float>& NormalizedAction) const;
	static float ComputeCriticTarget(float Reward, bool bIsDone, float DiscountFactor, float NextQValue);

	UPROPERTY(EditAnywhere, BlueprintReadOnly, Category = "DDPG Agent|Action")
	TArray<float> ActionLow;

	UPROPERTY(EditAnywhere, BlueprintReadOnly, Category = "DDPG Agent|Action")
	TArray<float> ActionHigh;

	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "DDPG Agent|Action")
	bool bEvaluationMode = false;

	UPROPERTY(VisibleAnywhere, BlueprintReadOnly, Category = "DDPG Agent|Hyperparameters")
	float ActorLearningRate = 0.0001f;

	UPROPERTY(VisibleAnywhere, BlueprintReadOnly, Category = "DDPG Agent|Hyperparameters")
	float CriticLearningRate = 0.001f;

	UPROPERTY(VisibleAnywhere, BlueprintReadOnly, Category = "DDPG Agent|Hyperparameters")
	float Gamma = 0.99f;

	UPROPERTY(VisibleAnywhere, BlueprintReadOnly, Category = "DDPG Agent|Hyperparameters")
	float Tau = 0.005f;

	UPROPERTY(VisibleAnywhere, BlueprintReadOnly, Category = "DDPG Agent|Hyperparameters")
	int32 BatchSize = 64;

	UPROPERTY(VisibleAnywhere, BlueprintReadOnly, Category = "DDPG Agent|Hyperparameters")
	int32 ReplayBufferSize = 1000000;

	UPROPERTY(VisibleAnywhere, BlueprintReadOnly, Category = "DDPG Agent|Hyperparameters")
	int32 MinExperienceToTrain = 1000;

	UPROPERTY(VisibleAnywhere, BlueprintReadOnly, Category = "DDPG Agent|Hyperparameters")
	float NoiseStdDev = 0.1f;

	UPROPERTY(VisibleAnywhere, BlueprintReadOnly, Category = "DDPG Agent|Setup")
	int32 StateDim = 0;

	UPROPERTY(VisibleAnywhere, BlueprintReadOnly, Category = "DDPG Agent|Setup")
	int32 ActionDim = 0;

	UPROPERTY(VisibleAnywhere, BlueprintReadOnly, Category = "DDPG Agent|Setup")
	ENNOptimizer Optimizer = ENNOptimizer::Adam;

	/**
	  * Sets the seed of all internal randomness: initial network weights, Gaussian exploration
	  * noise and replay sampling. CALL IT BEFORE InitializeAgent so that the initial weights are
	  * reproducible too.
	  * The networks receive derived seeds (Seed+1 to Seed+4) so that they do not start identical.
	  * Without this call, the agent uses the engine's global stream (historical behavior).
	 */
	UFUNCTION(BlueprintCallable, Category = "DDPG Agent|Setup")
	virtual void SetRandomSeed(int32 InSeed);

	/** Seed installed by SetRandomSeed (0 if none). */
	UFUNCTION(BlueprintPure, Category = "DDPG Agent|Setup")
	int32 GetRandomSeed() const { return RandomSeed; }

	/** True if the agent draws its randomness from a seeded stream rather than from the engine's global stream. */
	UFUNCTION(BlueprintPure, Category = "DDPG Agent|Setup")
	bool IsRandomSeeded() const { return bUseSeededRandom; }

protected:
	/** Uniform draw in [0, 1), from the seeded stream when available. */
	float RandUnit() const;

	/** The agent's own stream, used only when bUseSeededRandom is set. */
	mutable FRandomStream RandomStream;

	/** Seed installed by SetRandomSeed. */
	int32 RandomSeed = 0;

	/** True as soon as a seed has been installed. */
	bool bUseSeededRandom = false;

	UPROPERTY(VisibleAnywhere, BlueprintReadOnly, Category = "DDPG Agent|Networks")
	TObjectPtr<UNeuralNetwork> Actor;

	UPROPERTY(VisibleAnywhere, BlueprintReadOnly, Category = "DDPG Agent|Networks")
	TObjectPtr<UNeuralNetwork> Critic;

	UPROPERTY(VisibleAnywhere, BlueprintReadOnly, Category = "DDPG Agent|Networks")
	TObjectPtr<UNeuralNetwork> TargetActor;

	UPROPERTY(VisibleAnywhere, BlueprintReadOnly, Category = "DDPG Agent|Networks")
	TObjectPtr<UNeuralNetwork> TargetCritic;

	/** Replay memory. Its own seeded stream is installed with the agent seed + 7. */
	FRLExperienceStore ExperienceStore;

	UPROPERTY()
	int32 TrainingStepsCounter = 0;

	UPROPERTY()
	bool bIsInitialized = false;

private:
	static bool IsFiniteArray(const TArray<float>& Values);
	float SampleStandardGaussian() const;
	TArray<float> MakeCriticInput(const TArray<float>& State, const TArray<float>& NormalizedAction) const;
	bool SaveTrainingState(const FString& FilePath) const;
	bool LoadTrainingState(const FString& FilePath);
};
