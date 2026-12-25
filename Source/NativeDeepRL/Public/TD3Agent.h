// Copyright (c) 2026 Génialmanos. See LICENSE.txt.

#pragma once

#include "CoreMinimal.h"
#include "DDPGAgent.h"
#include "TD3Agent.generated.h"

UCLASS(Blueprintable, BlueprintType, Category = "Deep Learning | Reinforcement Learning")
class NATIVEDEEPRL_API UTD3Agent : public UDDPGAgent
{
	GENERATED_BODY()

public:
	UTD3Agent();

	UFUNCTION(BlueprintCallable, Category = "TD3 Agent|Setup")
	void InitializeTD3Agent(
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
		float InNoiseStdDev = 0.1f,
		float InTargetPolicyNoise = 0.2f,
		float InTargetNoiseClip = 0.5f,
		int32 InPolicyDelay = 2);

	virtual void InitializeAgent(
		const TArray<int32>& ActorLayerSizes,
		const TArray<int32>& CriticLayerSizes,
		const TArray<ENNActivationFunction>& ActorActivations,
		const TArray<ENNActivationFunction>& CriticActivations,
		const TArray<float>& InActionLow,
		const TArray<float>& InActionHigh,
		ENNOptimizer InOptimizer,
		float InActorLearningRate,
		float InCriticLearningRate,
		float InGamma,
		float InTau,
		int32 InBatchSize,
		int32 InReplayBufferSize,
		int32 InMinExperienceToTrain,
		float InNoiseStdDev) override;

	virtual bool TrainAgent() override;
	virtual bool SaveAgent(const FString& FilePath) override;
	virtual bool LoadAgent(const FString& FilePath) override;

	UNeuralNetwork* GetCritic2Network() const { return Critic2; }
	UNeuralNetwork* GetTargetCritic2Network() const { return TargetCritic2; }

	static float ComputeTwinCriticTarget(float Reward, bool bIsDone, float DiscountFactor,
		float NextQ1, float NextQ2);
	static TArray<float> ApplyTargetPolicySmoothing(const TArray<float>& TargetAction,
		const TArray<float>& Noise, float NoiseClip);

	/** Standard deviation of the smoothing noise, in the normalized action space [-1, 1]. */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "TD3 Agent|Hyperparameters", meta = (ClampMin = "0.0"))
	float TargetPolicyNoise = 0.2f;

	/** Absolute limit applied to the smoothing noise before the target action is clamped. */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "TD3 Agent|Hyperparameters", meta = (ClampMin = "0.0"))
	float TargetNoiseClip = 0.5f;

	/** Number of critic updates between two updates of the actor and the target networks. */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "TD3 Agent|Hyperparameters", meta = (ClampMin = "1"))
	int32 PolicyDelay = 2;

	/**
	  * Extends UDDPGAgent::SetRandomSeed to the second critic and its target (Seed+5, Seed+6).
	  * Same rules: call it BEFORE InitializeAgent for reproducible initial weights.
	 */
	virtual void SetRandomSeed(int32 InSeed) override;

protected:
	UPROPERTY(VisibleAnywhere, BlueprintReadOnly, Category = "TD3 Agent|Networks")
	TObjectPtr<UNeuralNetwork> Critic2;

	UPROPERTY(VisibleAnywhere, BlueprintReadOnly, Category = "TD3 Agent|Networks")
	TObjectPtr<UNeuralNetwork> TargetCritic2;

	UPROPERTY()
	bool bIsTD3Initialized = false;

private:
	static bool IsFiniteTD3Array(const TArray<float>& Values);
	float SampleTD3Gaussian() const;
	TArray<float> MakeTD3CriticInput(const TArray<float>& State, const TArray<float>& NormalizedAction) const;
	bool SaveTD3State(const FString& FilePath) const;
	bool LoadTD3State(const FString& FilePath);
};
