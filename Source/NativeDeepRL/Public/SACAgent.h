// Copyright (c) 2026 Génialmanos. See LICENSE.txt.

#pragma once

#include "CoreMinimal.h"
#include "UObject/NoExportTypes.h"
#include "DDPGAgent.h"
#include "Experience/RLExperienceStore.h"
#include "SACAgent.generated.h"

/** Reparameterized sample used by the C++ helpers and the analytical SAC tests. */
struct NATIVEDEEPRL_API FSACPolicySample
{
	TArray<float> Action;
	TArray<float> LogStd;
	TArray<float> StandardDeviation;
	float LogProbability = 0.0f;
};

UCLASS(Blueprintable, BlueprintType, Category = "Deep Learning | Reinforcement Learning")
class NATIVEDEEPRL_API USACAgent : public UObject
{
	GENERATED_BODY()

public:
	USACAgent();

	UFUNCTION(BlueprintCallable, Category = "SAC Agent|Setup")
	void InitializeAgent(
		const TArray<int32>& ActorLayerSizes,
		const TArray<int32>& CriticLayerSizes,
		const TArray<ENNActivationFunction>& ActorActivations,
		const TArray<ENNActivationFunction>& CriticActivations,
		const TArray<float>& InActionLow,
		const TArray<float>& InActionHigh,
		ENNOptimizer InOptimizer = ENNOptimizer::Adam,
		float InActorLearningRate = 0.0003f,
		float InCriticLearningRate = 0.0003f,
		float InAlphaLearningRate = 0.0003f,
		float InGamma = 0.99f,
		float InTau = 0.005f,
		int32 InBatchSize = 256,
		int32 InReplayBufferSize = 1000000,
		int32 InMinExperienceToTrain = 1000,
		float InInitialAlpha = 0.2f,
		bool bInAutoTuneEntropy = true,
		bool bInUseDefaultTargetEntropy = true,
		float InTargetEntropy = -1.0f,
		float InLogStdMin = -20.0f,
		float InLogStdMax = 2.0f);

	/** Returns a physical action within ActionLow/ActionHigh. The internal space and the replay stay normalized to [-1, 1]. */
	UFUNCTION(BlueprintCallable, Category = "SAC Agent|Action")
	TArray<float> SelectAction(const TArray<float>& State, bool bDeterministic = false);

	/** Action must be the physical action returned by SelectAction; it is normalized again before it is stored. */
	UFUNCTION(BlueprintCallable, Category = "SAC Agent|Memory")
	void StoreTransition(const TArray<float>& State, const TArray<float>& Action, float Reward,
		const TArray<float>& NextState, bool bIsDone);

	UFUNCTION(BlueprintCallable, Category = "SAC Agent|Training")
	bool TrainAgent();

	UFUNCTION(BlueprintCallable, Category = "SAC Agent|Action")
	void SetEvaluationMode(bool bInEvaluationMode);

	UFUNCTION(BlueprintCallable, Category = "SAC Agent|Persistence")
	bool SaveAgent(const FString& FilePath);

	UFUNCTION(BlueprintCallable, Category = "SAC Agent|Persistence")
	bool LoadAgent(const FString& FilePath);

	UFUNCTION(BlueprintPure, Category = "SAC Agent|Memory")
	int32 GetReplayBufferSize() const { return ExperienceStore.GetCount(); }

	UFUNCTION(BlueprintPure, Category = "SAC Agent|Training")
	float GetAlpha() const;

	UNeuralNetwork* GetActorNetwork() const { return Actor; }
	UNeuralNetwork* GetCritic1Network() const { return Critic1; }
	UNeuralNetwork* GetCritic2Network() const { return Critic2; }
	UNeuralNetwork* GetTargetCritic1Network() const { return TargetCritic1; }
	UNeuralNetwork* GetTargetCritic2Network() const { return TargetCritic2; }
	/** Read-only access to the experience store for native code and tests. Actions are stored normalized to [-1, 1]. */
	const FRLExperienceStore& GetExperienceStore() const { return ExperienceStore; }
	float GetLogAlpha() const { return LogAlpha; }
	float GetEffectiveTargetEntropy() const { return TargetEntropy; }
	bool IsInitialized() const { return bIsInitialized; }

	TArray<float> NormalizeActionForNetwork(const TArray<float>& Action) const;
	TArray<float> ScaleActionToEnvironment(const TArray<float>& NormalizedAction) const;

	/** Builds a=tanh(mu+sigma*epsilon) and its corrected log-probability, without changing any network. */
	static bool BuildSquashedGaussianSample(const TArray<float>& Mu, const TArray<float>& RawLogStd,
		const TArray<float>& Epsilon, float InLogStdMin, float InLogStdMax,
		float InLogProbabilityEpsilon, FSACPolicySample& OutSample);

	/** Computes only the Gaussian log-probability corrected by the Jacobian of tanh. */
	static bool ComputeSquashedLogProbability(const TArray<float>& Action, const TArray<float>& LogStd,
		const TArray<float>& Epsilon, float InLogProbabilityEpsilon, float& OutLogProbability);

	/** Modern twin-Q target, whose terminal mask removes both the critic term and the entropy term. */
	static bool ComputeCriticTarget(float Reward, bool bIsDone, float DiscountFactor,
		float TargetQ1, float TargetQ2, float Alpha, float NextLogProbability, float& OutTarget);

	/** Positive gradient of min(Q1,Q2)-alpha*log(pi) with respect to [mu, RawLogStd]. */
	static bool ComputeActorOutputGradient(const TArray<float>& Action,
		const TArray<float>& StandardDeviation, const TArray<float>& Epsilon,
		const TArray<float>& RawLogStd, const TArray<float>& ActionGradient,
		float Alpha, float InLogStdMin, float InLogStdMax, float InLogProbabilityEpsilon,
		TArray<float>& OutActorGradient);

	/** One controlled scalar Adam descent step on the temperature loss. */
	static bool ApplyTemperatureAdamStep(float MeanLogProbability, float InTargetEntropy,
		float LearningRate, float& InOutLogAlpha, float& InOutFirstMoment,
		float& InOutSecondMoment, int32& InOutOptimizerStep);

	UPROPERTY(EditAnywhere, BlueprintReadOnly, Category = "SAC Agent|Action")
	TArray<float> ActionLow;

	UPROPERTY(EditAnywhere, BlueprintReadOnly, Category = "SAC Agent|Action")
	TArray<float> ActionHigh;

	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "SAC Agent|Action")
	bool bEvaluationMode = false;

	UPROPERTY(VisibleAnywhere, BlueprintReadOnly, Category = "SAC Agent|Hyperparameters")
	float ActorLearningRate = 0.0003f;

	UPROPERTY(VisibleAnywhere, BlueprintReadOnly, Category = "SAC Agent|Hyperparameters")
	float CriticLearningRate = 0.0003f;

	UPROPERTY(VisibleAnywhere, BlueprintReadOnly, Category = "SAC Agent|Hyperparameters")
	float AlphaLearningRate = 0.0003f;

	UPROPERTY(VisibleAnywhere, BlueprintReadOnly, Category = "SAC Agent|Hyperparameters")
	float Gamma = 0.99f;

	UPROPERTY(VisibleAnywhere, BlueprintReadOnly, Category = "SAC Agent|Hyperparameters")
	float Tau = 0.005f;

	UPROPERTY(VisibleAnywhere, BlueprintReadOnly, Category = "SAC Agent|Hyperparameters")
	int32 BatchSize = 256;

	UPROPERTY(VisibleAnywhere, BlueprintReadOnly, Category = "SAC Agent|Hyperparameters")
	int32 ReplayBufferSize = 1000000;

	UPROPERTY(VisibleAnywhere, BlueprintReadOnly, Category = "SAC Agent|Hyperparameters")
	int32 MinExperienceToTrain = 1000;

	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "SAC Agent|Entropy")
	bool bAutoTuneEntropy = true;

	UPROPERTY(VisibleAnywhere, BlueprintReadOnly, Category = "SAC Agent|Entropy")
	bool bUseDefaultTargetEntropy = true;

	UPROPERTY(VisibleAnywhere, BlueprintReadOnly, Category = "SAC Agent|Entropy", meta = (ClampMin = "0.000001"))
	float InitialAlpha = 0.2f;

	UPROPERTY(VisibleAnywhere, BlueprintReadOnly, Category = "SAC Agent|Entropy")
	float TargetEntropy = -1.0f;

	UPROPERTY(VisibleAnywhere, BlueprintReadOnly, Category = "SAC Agent|Policy")
	float LogStdMin = -20.0f;

	UPROPERTY(VisibleAnywhere, BlueprintReadOnly, Category = "SAC Agent|Policy")
	float LogStdMax = 2.0f;

	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "SAC Agent|Policy", meta = (ClampMin = "0.00000001"))
	float LogProbabilityEpsilon = 0.000001f;

	UPROPERTY(VisibleAnywhere, BlueprintReadOnly, Category = "SAC Agent|Setup")
	int32 StateDim = 0;

	UPROPERTY(VisibleAnywhere, BlueprintReadOnly, Category = "SAC Agent|Setup")
	int32 ActionDim = 0;

	UPROPERTY(VisibleAnywhere, BlueprintReadOnly, Category = "SAC Agent|Setup")
	ENNOptimizer Optimizer = ENNOptimizer::Adam;

	/**
	  * Sets the seed of all internal randomness: initial weights, sampling of the policy's
	  * tanh-squashed Gaussian and replay sampling. CALL IT BEFORE InitializeAgent.
	  * The networks receive derived seeds (Seed+1 to Seed+5).
	  * Without this call, the agent uses the engine's global stream (historical behavior).
	 */
	UFUNCTION(BlueprintCallable, Category = "SAC Agent|Setup")
	void SetRandomSeed(int32 InSeed);

	/** Seed installed by SetRandomSeed (0 if none). */
	UFUNCTION(BlueprintPure, Category = "SAC Agent|Setup")
	int32 GetRandomSeed() const { return RandomSeed; }

	/** True if the agent draws its randomness from a seeded stream rather than from the engine's global stream. */
	UFUNCTION(BlueprintPure, Category = "SAC Agent|Setup")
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

	UPROPERTY(VisibleAnywhere, BlueprintReadOnly, Category = "SAC Agent|Networks")
	TObjectPtr<UNeuralNetwork> Actor;

	UPROPERTY(VisibleAnywhere, BlueprintReadOnly, Category = "SAC Agent|Networks")
	TObjectPtr<UNeuralNetwork> Critic1;

	UPROPERTY(VisibleAnywhere, BlueprintReadOnly, Category = "SAC Agent|Networks")
	TObjectPtr<UNeuralNetwork> Critic2;

	UPROPERTY(VisibleAnywhere, BlueprintReadOnly, Category = "SAC Agent|Networks")
	TObjectPtr<UNeuralNetwork> TargetCritic1;

	UPROPERTY(VisibleAnywhere, BlueprintReadOnly, Category = "SAC Agent|Networks")
	TObjectPtr<UNeuralNetwork> TargetCritic2;

	/** Replay memory. Its own seeded stream is installed with the agent seed + 6. */
	FRLExperienceStore ExperienceStore;

	UPROPERTY()
	int32 TrainingStepsCounter = 0;

	UPROPERTY()
	bool bIsInitialized = false;

private:
	float LogAlpha = FMath::Loge(0.2f);
	float AlphaFirstMoment = 0.0f;
	float AlphaSecondMoment = 0.0f;
	int32 AlphaOptimizerStep = 0;

	static bool IsFiniteArray(const TArray<float>& Values);
	float SampleStandardGaussian() const;
	bool SamplePolicy(const TArray<float>& State, FSACPolicySample& OutSample) const;
	TArray<float> MakeCriticInput(const TArray<float>& State, const TArray<float>& NormalizedAction) const;
	bool UpdateTemperature(const TArray<float>& LogProbabilities);
	bool SaveTrainingState(const FString& FilePath) const;
	bool LoadTrainingState(const FString& FilePath);
};
