// Copyright (c) 2026 Génialmanos. See LICENSE.txt.

#pragma once

#include "CoreMinimal.h"
#include "RLDecisionTypes.generated.h"

/**
 * Plain data exchanged with a policy (extension contract 2, Experimental tier).
 * Identifiers are int64 and generations int32 because Blueprint has no unsigned 64-bit type;
 * the native interface converts them.
 */

/** What a request asks the policy to produce. */
UENUM(BlueprintType)
enum class ERLDecisionTask : uint8
{
	/** An environment action: discrete index or continuous vector. */
	Action UMETA(DisplayName = "Action"),
	/** One index among FRLDecisionRequest::Choices. */
	Choice UMETA(DisplayName = "Choice"),
	/** A yes or no answer. */
	Boolean UMETA(DisplayName = "Boolean"),
	/** A rank on an ordered scale. */
	Ordinal UMETA(DisplayName = "Ordinal"),
};

/** How FRLDecisionResult::Confidence was computed. A value is meaningless without its kind. */
UENUM(BlueprintType)
enum class ERLConfidenceKind : uint8
{
	None UMETA(DisplayName = "None"),
	MaxProbability UMETA(DisplayName = "Maximum Probability"),
	NormalizedEntropy UMETA(DisplayName = "Normalized Entropy"),
	Calibrated UMETA(DisplayName = "Calibrated"),
};

UENUM(BlueprintType)
enum class ERLDecisionStatus : uint8
{
	Ok UMETA(DisplayName = "Ok"),
	/** The result is not available yet; poll again. */
	NotReady UMETA(DisplayName = "Not Ready"),
	/** The policy declined to answer. */
	Abstained UMETA(DisplayName = "Abstained"),
	/** The request was malformed and never reached the model. */
	Invalid UMETA(DisplayName = "Invalid"),
	/** The model could not produce an answer. */
	Failed UMETA(DisplayName = "Failed"),
	Cancelled UMETA(DisplayName = "Cancelled"),
	/** The request was issued before a model reload; drop the result. */
	Stale UMETA(DisplayName = "Stale"),
};

USTRUCT(BlueprintType)
struct NATIVEDEEPRL_API FRLDecisionRequest
{
	GENERATED_BODY()

	/** Echoed in the result. BeginDecide assigns its own monotonic identifier. */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Experimental|RL|Policy")
	int64 RequestId = 0;

	/** Flat observation matching the policy's observation spec. May be empty for text-only policies. */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Experimental|RL|Policy")
	TArray<float> Observation;

	/** Named scalar inputs, for example Utility AI considerations. */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Experimental|RL|Policy")
	TMap<FName, float> Scalars;

	/** Free text context for decision models. */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Experimental|RL|Policy")
	FString Context;

	/** Question for decision models. */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Experimental|RL|Policy")
	FString Question;

	/** Candidate answers for the Choice task. */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Experimental|RL|Policy")
	TArray<FString> Choices;

	/** Optional: one entry per discrete action, 1 = legal, 0 = illegal. Empty means all legal. */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Experimental|RL|Policy")
	TArray<uint8> LegalActionMask;

	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Experimental|RL|Policy")
	ERLDecisionTask Task = ERLDecisionTask::Action;

	/** Seconds the caller is willing to wait; 0 means no deadline. Synchronous policies ignore it. */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Experimental|RL|Policy")
	double DeadlineSeconds = 0.0;
};

USTRUCT(BlueprintType)
struct NATIVEDEEPRL_API FRLDecisionResult
{
	GENERATED_BODY()

	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Experimental|RL|Policy")
	int64 RequestId = 0;

	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Experimental|RL|Policy")
	ERLDecisionStatus Status = ERLDecisionStatus::NotReady;

	/** Chosen index for discrete actions and choices, INDEX_NONE otherwise. */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Experimental|RL|Policy")
	int32 DiscreteAction = INDEX_NONE;

	/** Chosen vector for a continuous box, in the action spec's physical bounds. */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Experimental|RL|Policy")
	TArray<float> ContinuousAction;

	/** Per action or per choice scores, for example Q-values. Not probabilities unless stated by ConfidenceKind. */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Experimental|RL|Policy")
	TArray<float> Scores;

	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Experimental|RL|Policy")
	float Confidence = 0.0f;

	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Experimental|RL|Policy")
	ERLConfidenceKind ConfidenceKind = ERLConfidenceKind::None;

	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Experimental|RL|Policy")
	double LatencySeconds = 0.0;

	/** Model generation that produced the result. */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Experimental|RL|Policy")
	int32 ModelGeneration = 0;

	/** Human-readable explanation; not a stable contract. */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Experimental|RL|Policy")
	FString Error;
};

USTRUCT(BlueprintType)
struct NATIVEDEEPRL_API FRLPolicyCapabilities
{
	GENERATED_BODY()

	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Experimental|RL|Policy")
	bool bCanLearn = false;

	/** Same request, same model, same answer (in evaluation mode for learning policies). */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Experimental|RL|Policy")
	bool bDeterministic = false;

	/** Keeps internal state across requests, such as a recurrent context. */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Experimental|RL|Policy")
	bool bStateful = false;

	/** Decide always returns NotReady; use BeginDecide and TryGetResult. */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Experimental|RL|Policy")
	bool bAsyncOnly = false;

	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Experimental|RL|Policy")
	bool bSupportsPersistence = false;

	/** Whether a LegalActionMask that excludes actions is honored. Otherwise such a request is Invalid. */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Experimental|RL|Policy")
	bool bSupportsActionMask = false;
};

/** One environment step as a learning policy records it. */
USTRUCT(BlueprintType)
struct NATIVEDEEPRL_API FRLTransitionRecord
{
	GENERATED_BODY()

	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Experimental|RL|Policy")
	TArray<float> Observation;

	/** Executed discrete action, exactly as selected. INDEX_NONE for continuous policies. */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Experimental|RL|Policy")
	int32 DiscreteAction = INDEX_NONE;

	/** Executed continuous action, exactly as selected. Empty for discrete policies. */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Experimental|RL|Policy")
	TArray<float> ContinuousAction;

	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Experimental|RL|Policy")
	float Reward = 0.0f;

	/** Actual observation after the action, captured before any reset. */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Experimental|RL|Policy")
	TArray<float> NextObservation;

	/** The task ended (failure, goal). Removes the bootstrap. */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Experimental|RL|Policy")
	bool bTerminated = false;

	/** The episode was cut (time limit) while the task could continue. Keeps the bootstrap. */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Experimental|RL|Policy")
	bool bTruncated = false;

	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Experimental|RL|Policy")
	int64 EpisodeId = 0;

	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Experimental|RL|Policy")
	int32 StepIndex = 0;
};

USTRUCT(BlueprintType)
struct NATIVEDEEPRL_API FRLUpdateReport
{
	GENERATED_BODY()

	/** True only when parameters changed. False is normal during warmup or rollout collection. */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Experimental|RL|Policy")
	bool bUpdated = false;

	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Experimental|RL|Policy")
	FString Error;
};
