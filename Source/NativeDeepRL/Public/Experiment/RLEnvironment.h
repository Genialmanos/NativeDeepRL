// Copyright (c) 2026 Génialmanos. See LICENSE.txt.

#pragma once

#include "CoreMinimal.h"
#include "Contracts/RLSpecs.h"
#include "Kismet/BlueprintFunctionLibrary.h"
#include "UObject/Interface.h"
#include "RLEnvironment.generated.h"

/**
 * Environment contract of the native experiment runner (Experimental tier).
 *
 * One interface serves discrete and continuous environments: the action kind is part of the
 * spec. A Blueprint actor or a native object implements it; the runner calls it on the game
 * thread only, never from Tick, and validates everything the environment returns.
 */

/** What an environment produces and accepts. */
USTRUCT(BlueprintType)
struct NATIVEDEEPRL_API FRLEnvironmentSpec
{
	GENERATED_BODY()

	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Experimental|RL|Environment")
	FRLObservationSpec Observation;

	/** Discrete or ContinuousBox. */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Experimental|RL|Environment")
	FRLActionSpec Action;

	/** Simulated seconds per step, used to express durations in metrics; 0 when not meaningful. */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Experimental|RL|Environment")
	float StepSeconds = 0.0f;

	/** Length of the state vector accepted by an explicit-state reset; 0 when not supported. */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Experimental|RL|Environment")
	int32 ExplicitStateSize = 0;

	/** Steps after which the environment truncates an episode; 0 when it has no limit. Informative. */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Experimental|RL|Environment")
	int32 MaxEpisodeSteps = 0;

	/** Checks both specs, the action kind and the numeric fields. */
	bool Validate(FString& OutError) const;

	/** Length of one flat observation, or INDEX_NONE for an invalid spec. */
	int32 GetObservationSize() const;
};

USTRUCT(BlueprintType)
struct NATIVEDEEPRL_API FRLEnvironmentResetRequest
{
	GENERATED_BODY()

	/** Seed of the run or of the evaluation; with EpisodeIndex it must fully determine the start. */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Experimental|RL|Environment")
	int32 Seed = 0;

	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Experimental|RL|Environment")
	int32 EpisodeIndex = 0;

	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Experimental|RL|Environment")
	bool bEvaluation = false;

	/** Start exactly from ExplicitState instead of a seeded start. */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Experimental|RL|Environment")
	bool bUseExplicitState = false;

	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Experimental|RL|Environment")
	TArray<float> ExplicitState;
};

/** The action to execute: the index for a discrete spec, the vector for a continuous box. */
USTRUCT(BlueprintType)
struct NATIVEDEEPRL_API FRLEnvironmentAction
{
	GENERATED_BODY()

	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Experimental|RL|Environment")
	int32 DiscreteAction = INDEX_NONE;

	/** In the physical bounds of the action spec. */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Experimental|RL|Environment")
	TArray<float> ContinuousAction;
};

USTRUCT(BlueprintType)
struct NATIVEDEEPRL_API FRLEnvironmentStepResult
{
	GENERATED_BODY()

	/** Actual observation after the action, before any reset. */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Experimental|RL|Environment")
	TArray<float> NextObservation;

	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Experimental|RL|Environment")
	float Reward = 0.0f;

	/** The task ended (failure or goal). */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Experimental|RL|Environment")
	bool bTerminated = false;

	/** The episode was cut by a limit while the task could continue. */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Experimental|RL|Environment")
	bool bTruncated = false;
};

UINTERFACE(BlueprintType, meta = (DisplayName = "RL Environment"))
class NATIVEDEEPRL_API URLEnvironment : public UInterface
{
	GENERATED_BODY()
};

/**
 * Every function returns false to report a failure; the runner then stops the run with a message
 * instead of using the output. A function that is not implemented returns false, so an environment
 * implements all five: SetRLExternalControl returns true once nothing else advances the simulation,
 * and ApplyRLEnvironmentParameters returns true for an empty set.
 */
class NATIVEDEEPRL_API IRLEnvironment
{
	GENERATED_BODY()

public:
	UFUNCTION(BlueprintNativeEvent, BlueprintCallable, Category = "Experimental|RL|Environment")
	bool GetRLEnvironmentSpec(FRLEnvironmentSpec& OutSpec);

	/** Acquire or release exclusive stepping: while enabled nothing else may advance the simulation. */
	UFUNCTION(BlueprintNativeEvent, BlueprintCallable, Category = "Experimental|RL|Environment")
	bool SetRLExternalControl(bool bEnabled);

	/** Named settings of the run. An unknown name must be refused, with its name in OutError. */
	UFUNCTION(BlueprintNativeEvent, BlueprintCallable, Category = "Experimental|RL|Environment")
	bool ApplyRLEnvironmentParameters(const TMap<FName, float>& Parameters, FString& OutError);

	UFUNCTION(BlueprintNativeEvent, BlueprintCallable, Category = "Experimental|RL|Environment")
	bool ResetRLEnvironment(const FRLEnvironmentResetRequest& Request, TArray<float>& OutObservation);

	UFUNCTION(BlueprintNativeEvent, BlueprintCallable, Category = "Experimental|RL|Environment")
	bool StepRLEnvironment(const FRLEnvironmentAction& Action, FRLEnvironmentStepResult& OutResult);
};

/** Checks of what an environment returns, shared by the runner and by tests. */
namespace RLEnvironmentValidation
{
	/** Size and finiteness of one observation. */
	NATIVEDEEPRL_API bool ValidateObservation(const FRLEnvironmentSpec& Spec, const TArray<float>& Observation, FString& OutError);

	/** Observation, finite reward. */
	NATIVEDEEPRL_API bool ValidateStepResult(const FRLEnvironmentSpec& Spec, const FRLEnvironmentStepResult& Result, FString& OutError);

	/** The action matches the spec's kind, range and bounds. */
	NATIVEDEEPRL_API bool ValidateAction(const FRLEnvironmentSpec& Spec, const FRLEnvironmentAction& Action, FString& OutError);

	/** The object is alive and its class implements the interface. */
	NATIVEDEEPRL_API bool ImplementsEnvironment(const UObject* Object, FString& OutError);
}

/**
 * Data-only nodes that keep a Blueprint implementation of the interface short. They convert
 * between Blueprint's double-precision values and the single-precision arrays of the contract.
 */
UCLASS()
class NATIVEDEEPRL_API URLEnvironmentLibrary : public UBlueprintFunctionLibrary
{
	GENERATED_BODY()

public:
	UFUNCTION(BlueprintPure, Category = "Experimental|RL|Environment", meta = (DisplayName = "Make Continuous Environment Spec"))
	static FRLEnvironmentSpec MakeContinuousEnvironmentSpec(int32 ObservationDim, const TArray<double>& ActionLow,
		const TArray<double>& ActionHigh, double StepSeconds = 0.0, int32 ExplicitStateSize = 0, int32 MaxEpisodeSteps = 0);

	UFUNCTION(BlueprintPure, Category = "Experimental|RL|Environment", meta = (DisplayName = "Make Discrete Environment Spec"))
	static FRLEnvironmentSpec MakeDiscreteEnvironmentSpec(int32 ObservationDim, int32 NumActions,
		double StepSeconds = 0.0, int32 ExplicitStateSize = 0, int32 MaxEpisodeSteps = 0);

	UFUNCTION(BlueprintPure, Category = "Experimental|RL|Environment", meta = (DisplayName = "Make Environment Step Result"))
	static FRLEnvironmentStepResult MakeEnvironmentStepResult(const TArray<double>& NextObservation, double Reward,
		bool bTerminated, bool bTruncated);

	/** Converts an observation built with Blueprint doubles for the Reset output. */
	UFUNCTION(BlueprintPure, Category = "Experimental|RL|Environment", meta = (DisplayName = "Make Environment Observation"))
	static TArray<float> MakeEnvironmentObservation(const TArray<double>& Observation);

	UFUNCTION(BlueprintPure, Category = "Experimental|RL|Environment", meta = (DisplayName = "Get Continuous Action"))
	static TArray<double> GetContinuousAction(const FRLEnvironmentAction& Action);

	UFUNCTION(BlueprintPure, Category = "Experimental|RL|Environment", meta = (DisplayName = "Get Explicit State"))
	static TArray<double> GetExplicitState(const FRLEnvironmentResetRequest& Request);

	/** Reads one named setting; bFound is false and DefaultValue is returned when it is absent. */
	UFUNCTION(BlueprintPure, Category = "Experimental|RL|Environment", meta = (DisplayName = "Read Environment Parameter"))
	static double ReadEnvironmentParameter(const TMap<FName, float>& Parameters, FName Name, double DefaultValue, bool& bFound);

	/** Names present in Parameters but absent from KnownNames, sorted; an implementation refuses them. */
	UFUNCTION(BlueprintPure, Category = "Experimental|RL|Environment", meta = (DisplayName = "Find Unknown Environment Parameters"))
	static TArray<FName> FindUnknownEnvironmentParameters(const TMap<FName, float>& Parameters, const TArray<FName>& KnownNames);
};
