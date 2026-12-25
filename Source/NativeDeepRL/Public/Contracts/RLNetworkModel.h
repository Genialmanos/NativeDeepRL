// Copyright (c) 2026 Génialmanos. See LICENSE.txt.

#pragma once

#include "CoreMinimal.h"
#include "Templates/SharedPointer.h"

/**
 * Network contract (extension contract 3). Experimental tier: these interfaces have a single
 * production implementation (UNeuralNetwork) and may change until a second, genuinely different
 * one exists (the first convolution or recurrent network).
 *
 * Agents still hold TObjectPtr<UNeuralNetwork>; nothing in the agents depends on these interfaces
 * yet. Parameters may be copied or Polyak-averaged; recurrent state and caches never are: they live
 * in a context owned by one environment or one request.
 */

/** Persisted in checkpoints. Values 3 to 127 are reserved; never renumber an existing value. */
enum class ERLNetworkKind : uint8
{
	Dense = 0,
	Conv2D = 1,
	Recurrent = 2,
};

/** Per-sequence state of a stateful network, such as a recurrent hidden state or a cache. */
class IRLNetworkContext
{
public:
	virtual ~IRLNetworkContext() = default;
};

class IRLNetworkInference
{
public:
	virtual ~IRLNetworkInference() = default;

	virtual ERLNetworkKind GetKind() const = 0;
	virtual int32 GetInputSize() const = 0;

	/** Externally visible output count (for a Q-network, the action count). */
	virtual int32 GetOutputSize() const = 0;

	virtual bool IsStateful() const = 0;

	/** A fresh context for a stateful network, null for a stateless one. */
	virtual TSharedPtr<IRLNetworkContext> CreateContext() const = 0;

	/**
	 * Forward pass. A stateless network ignores Context. Named PredictWithContext because
	 * UNeuralNetwork already has a Blueprint function called Predict.
	 * @return False, with Out empty, for an invalid input or a non-finite result.
	 */
	virtual bool PredictWithContext(IRLNetworkContext* Context, const TArray<float>& In, TArray<float>& Out) = 0;
};

/** The training entry points the agents use today, with UNeuralNetwork's signatures and semantics. */
class IRLNetworkTraining : public IRLNetworkInference
{
public:
	/** Trains the selected outputs toward scalar targets with one batch-averaged update; returns TD errors. */
	virtual TArray<float> TrainOnQBatch(const TArray<TArray<float>>& States, const TArray<int32>& Actions,
		const TArray<float>& TargetQValues, const TArray<float>& SampleWeights, float LearningRate) = 0;

	/** Mini-batch MSE regression; returns scalar raw errors when applicable. */
	virtual TArray<float> TrainRegressionBatch(const TArray<TArray<float>>& Inputs,
		const TArray<TArray<float>>& Targets, const TArray<float>& SampleWeights, float LearningRate) = 0;

	/** Input gradient for a given output gradient, without changing parameters. */
	virtual TArray<float> ComputeInputGradient(const TArray<float>& Input, const TArray<float>& OutputGradient) = 0;

	/** One batch-averaged ascent update from supplied output gradients. */
	virtual void TrainWithOutputGradientBatch(const TArray<TArray<float>>& Inputs,
		const TArray<TArray<float>>& OutputGradients, float LearningRate) = 0;
};

class IRLNetworkParameters
{
public:
	virtual ~IRLNetworkParameters() = default;

	/**
	 * Identifies the concrete implementation. Copies are only defined between parameters of the same
	 * implementation; the name lets an implementation refuse a foreign source without RTTI.
	 */
	virtual FName GetImplementationName() const = 0;

	/** Copies learnable parameters from a structurally identical source of the same implementation. */
	virtual bool CopyParametersFrom(const IRLNetworkParameters& Source) = 0;

	/** this = Tau * Source + (1 - Tau) * this, with Tau in (0, 1). */
	virtual bool SoftCopyParametersFrom(const IRLNetworkParameters& Source, float Tau) = 0;

	/** Path relative to Saved/Models/, resolved through the shared path policy. */
	virtual bool SaveCheckpoint(const FString& RelativePath, FString& OutError) = 0;

	/** Transactional: a failure leaves the parameters unchanged. */
	virtual bool LoadCheckpoint(const FString& RelativePath, FString& OutError) = 0;
};
