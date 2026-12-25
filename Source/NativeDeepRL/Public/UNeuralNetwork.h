// Copyright (c) 2026 Génialmanos. See LICENSE.txt.

#pragma once

#include "CoreMinimal.h"
#include "UObject/NoExportTypes.h"
#include "Containers/Array.h" // Needed for TArray
#include "Math/UnrealMathUtility.h" // For FMath
#include "Misc/FileHelper.h" // For FFileHelper
#include "HAL/PlatformFileManager.h" // For IPlatformFile
#include "GenericPlatform/GenericPlatformFile.h" // For IPlatformFile
#include "Contracts/RLNetworkModel.h"
#include "UNeuralNetwork.generated.h"

// Enum for Activation Functions (can be expanded later)
UENUM(BlueprintType)
enum class ENNActivationFunction : uint8
{
	Sigmoid UMETA(DisplayName = "Sigmoid"),
	ReLU UMETA(DisplayName = "ReLU"),
	Leaky_relu UMETA(DisplayName = "Leaky ReLU"),
	Tanh UMETA(DisplayName = "Tanh"),
	Linear UMETA(DisplayName = "Linear")
};

// Enum for Optimizers (can be expanded later)
UENUM(BlueprintType)
enum class ENNOptimizer : uint8
{
	SGD UMETA(DisplayName = "SGD"),
	Adam UMETA(DisplayName = "Adam"),
	Rmsprop UMETA(DisplayName = "RMSprop")
};

UENUM(BlueprintType)
enum class ENNWeightInit : uint8
{
	Uniform UMETA(DisplayName = "Uniform [-1/1]"),
	Xavier UMETA(DisplayName = "Xavier/Glorot"),
	He UMETA(DisplayName = "He")
};

// Gradient-stabilization strategy: raw MSE, per-parameter clipping, or Huber output-error clipping.
UENUM(BlueprintType)
enum class ENNLossType : uint8
{
	No_clipping UMETA(DisplayName = "No Clipping"),
	Gradient_clipping UMETA(DisplayName = "Gradient Clipping"),
	Huber_loss UMETA(DisplayName = "Huber Loss")
};


UCLASS(Blueprintable, BlueprintType) // Make it usable in Blueprints
// Implements the Experimental network contract of Contracts/RLNetworkModel.h as a stateless dense network.
class NATIVEDEEPRL_API UNeuralNetwork : public UObject, public IRLNetworkTraining, public IRLNetworkParameters
{
	GENERATED_BODY()

public:
	// --- Blueprint Callable Functions ---

	/**
	 * Builds a fully connected MLP and initializes its weights.
	 *
	 * @param NumberOfLayers      Total layer count, input and output included. Must equal LayerSizes.Num().
	 * @param LayerSizes          Neuron count per layer, from input to output. Every entry must be strictly positive.
	 * @param ActivationFunctions One activation per connection, so NumberOfLayers - 1 entries. Use Linear on the output for regression and Q-values.
	 * @param OptimizerType       Parameter update rule applied once per mini-batch.
	 * @param WeightInitType      Initial weight distribution. He suits ReLU, Xavier suits Tanh and Sigmoid.
	 * @param LossType            Gradient stabilization. Gradient Clipping bounds each parameter gradient; Huber Loss bounds the output error instead.
	 * @param ClippingValue       Bound used by LossType, and the Huber delta. Must be strictly positive unless LossType is No Clipping.
	 */
	UFUNCTION(BlueprintCallable, Category = "Neural Network")
	void CreateNeuralNetwork(int32 NumberOfLayers, const TArray<int32>& LayerSizes, const TArray<ENNActivationFunction>& ActivationFunctions, ENNOptimizer OptimizerType, ENNWeightInit WeightInitType = ENNWeightInit::He, ENNLossType LossType = ENNLossType::Gradient_clipping, float ClippingValue = 1.0f);

	/** C++ creation variant with a transparent Dueling head (Wang et al. 2016). */
	void CreateNeuralNetworkEx(int32 NumberOfLayers, const TArray<int32>& LayerSizes, const TArray<ENNActivationFunction>& ActivationFunctions, ENNOptimizer OptimizerType, ENNWeightInit WeightInitType, ENNLossType InLossType, float ClippingValue, bool bInDuelingHead);

	/** C++ creation variant composing Dueling, factorized Noisy layers, and a transparent C51 head. */
	void CreateNeuralNetworkEx(int32 NumberOfLayers, const TArray<int32>& LayerSizes, const TArray<ENNActivationFunction>& ActivationFunctions, ENNOptimizer OptimizerType, ENNWeightInit WeightInitType, ENNLossType InLossType, float ClippingValue, bool bInDuelingHead, bool bInNoisy, float InNoisySigma0 = 0.5f, bool bInDistributional = false, int32 InNumAtoms = 51, float InVMin = -10.0f, float InVMax = 10.0f);

	/** Whether the network uses a Dueling value/advantage head. */
	bool IsDuelingHead() const { return bDuelingHead; }

	/** Whether the network predicts C51 return distributions. */
	bool IsDistributional() const { return bDistributional; }

	/** Distributional atom count, or zero for a scalar network. */
	int32 GetNumAtoms() const { return bDistributional ? NumAtoms : 0; }

	/** Atom support z_i, empty for a scalar network. */
	const TArray<float>& GetAtomSupport() const { return AtomSupport; }

	/** Returns action-major C51 probabilities. */
	bool PredictDistributions(const TArray<float>& Input, TArray<float>& OutFlatProbabilities);

	/** Trains selected C51 actions with one batch-averaged update and returns per-sample KL values. */
	TArray<float> TrainOnDistributionalQBatch(const TArray<TArray<float>>& States, const TArray<int32>& Actions, const TArray<TArray<float>>& TargetDistributions, const TArray<float>& SampleWeights, float LearningRate);

	/** Whether all linear layers use NoisyNet mu/sigma parameters. */
	UFUNCTION(BlueprintPure, Category = "Neural Network|Info")
	bool IsNoisy() const { return bNoisy; }

	/** Regenerates factorized noise; Predict never does this implicitly. */
	UFUNCTION(BlueprintCallable, Category = "Neural Network|Noisy Networks")
	void ResampleNoise();

	/**
	 * Enables or disables NoisyNet exploration draws.
	 *
	 * Disabling zeroes the factorized noise vectors, so GetWeight and GetBias return the learned mu
	 * parameters. That is the deterministic evaluation form of a NoisyNet: the vectors stay
	 * allocated, which keeps the inference path in bounds and free of an extra branch.
	 *
	 * The flag is runtime state and is not serialized, so a reloaded checkpoint is always ready to
	 * explore. It has no effect on a network built without NoisyNet.
	 *
	 * @param bInNoiseEnabled False evaluates at the mean weights; true draws fresh noise at once.
	 */
	UFUNCTION(BlueprintCallable, Category = "Neural Network|Noisy Networks")
	void SetNoiseEnabled(bool bInNoiseEnabled);

	/** Whether NoisyNet draws are active. Meaningless unless IsNoisy() is true. */
	UFUNCTION(BlueprintPure, Category = "Neural Network|Noisy Networks")
	bool IsNoiseEnabled() const { return bNoiseEnabled; }

	/** Seeds network-owned weight initialization and NoisyNet randomness. */
	/**
	 * Seeds the random stream owned by this network, making weight initialization and NoisyNet draws reproducible.
	 * Call it before CreateNeuralNetwork, otherwise the initial weights have already been drawn.
	 *
	 * @param InSeed Stream seed. Without this call the engine-global stream is used.
	 */
	UFUNCTION(BlueprintCallable, Category = "Neural Network|Random")
	void SetRandomSeed(int32 InSeed);

	/** Whether SetRandomSeed installed a network-owned stream. */
	UFUNCTION(BlueprintPure, Category = "Neural Network|Random")
	bool IsRandomSeeded() const { return bUseSeededRandom; }

	// C++ access to learned parameters for inspection and numeric tests.
	float GetMeanWeight(int32 LayerIndex, int32 ToNeuron, int32 FromNeuron) const;
	float GetMeanBias(int32 LayerIndex, int32 Neuron) const;
	float GetNoisySigmaWeight(int32 LayerIndex, int32 ToNeuron, int32 FromNeuron) const;
	float GetNoisySigmaBias(int32 LayerIndex, int32 Neuron) const;
	bool SetMeanWeight(int32 LayerIndex, int32 ToNeuron, int32 FromNeuron, float Value);
	bool SetMeanBias(int32 LayerIndex, int32 Neuron, float Value);
	bool SetNoisySigmaWeight(int32 LayerIndex, int32 ToNeuron, int32 FromNeuron, float Value);
	bool SetNoisySigmaBias(int32 LayerIndex, int32 Neuron, float Value);

	/**
	 * Supervised training over a flat dataset, one sample at a time, for the requested number of epochs.
	 * This is not the reinforcement-learning path: use TrainOnQBatch for Q-learning targets.
	 *
	 * @param AllInputData      All inputs concatenated, NumberOfSamples * input size values.
	 * @param AllExpectedOutput All targets concatenated, NumberOfSamples * output size values.
	 * @param NumberOfSamples   Sample count used to slice both arrays.
	 * @param LearningRate      Optimizer step size. Must be strictly positive.
	 * @param Epochs            Full passes over the dataset. Mean squared error is logged every ten epochs.
	 */
	UFUNCTION(BlueprintCallable, Category = "Neural Network", meta=(DisplayName="Train Model (Full Dataset)")) // Updated function signature and display name
	void TrainModelFullDataset(const TArray<float>& AllInputData, const TArray<float>& AllExpectedOutput, int32 NumberOfSamples, float LearningRate, int32 Epochs);

	/**
	 * Runs a forward pass and returns the network output.
	 * Dueling and distributional heads stay transparent: the result always holds one value per action.
	 *
	 * @param InputData Observation vector. Its length must equal the input layer size.
	 * @return          Output values, or an empty array when the input is invalid or the pass produced NaN or Inf.
	 */
	UFUNCTION(BlueprintCallable, Category = "Neural Network", meta = (DisplayName = "Predict"))
	TArray<float> Predict(const TArray<float>& InputData);

	/**
	 * Writes architecture, weights, optimizer state and head parameters to a binary file in checkpoint
	 * format 7 (a chunked container with per-chunk CRC, see IO/RLCheckpointFormat.h). The same network
	 * always gives the same bytes. The data is written to "<file>.tmp" first and replaces the target only
	 * once complete, so a failed save leaves the previous file in place.
	 *
	 * @param FilePath Path relative to Saved/Models/. Missing directories are created. Absolute paths,
	 *                 drive letters, '..' segments and reserved device names are rejected.
	 * @return         True when the file was written.
	 */
	UFUNCTION(BlueprintCallable, Category = "Neural Network")
	bool SaveModel(const FString& FilePath);

	/**
	 * Restores a network saved by SaveModel, including its Dueling, Noisy and distributional configuration.
	 * Format versions 1 to 7 are accepted. The file is parsed and validated completely before any member
	 * changes, so every failure (rejected path, missing, truncated or corrupted file) leaves the current
	 * network unchanged.
	 *
	 * @param FilePath Path relative to Saved/Models/, under the same rules as SaveModel.
	 * @return         True when the file was read and validated.
	 */
	UFUNCTION(BlueprintCallable, Category = "Neural Network")
	bool LoadModel(const FString& FilePath);

    // --- Network information ---------------------------------------------------------------
    /**
     * Output size as seen from outside: the number of actions.
     * Internal head units stay hidden, so a Dueling or distributional network still reports the action count.
     */
    UFUNCTION(BlueprintPure, Category = "Neural Network|Info")
    int32 GetOutputLayerSize() const;

    /**
     * Input layer size. Compare it with the observation length before the first Predict call.
     */
    UFUNCTION(BlueprintPure, Category = "Neural Network|Info")
    int32 GetInputLayerSize() const;

    // --- Primarily C++ utilities -----------------------------------------------------------
    
    /** Copies parameters from a structurally compatible network. */
    bool CopyWeightsFrom(const UNeuralNetwork* SourceNetwork);
    
    /** Applies Polyak averaging: this = Tau * source + (1 - Tau) * this. */
    bool SoftCopyWeightsFrom(const UNeuralNetwork* SourceNetwork, float Tau); 

	// Public backpropagation entry point.
	void Backpropagate(const TArray<float>& Input, const TArray<float>& ExpectedOutput, float LearningRate);

	/** Trains selected DQL actions with one submitted-batch-averaged update and returns TD errors. */
	virtual TArray<float> TrainOnQBatch(const TArray<TArray<float>>& States, const TArray<int32>& Actions, const TArray<float>& TargetQValues, const TArray<float>& SampleWeights, float LearningRate) override;

	/** Computes the input gradient without modifying parameters. */
	virtual TArray<float> ComputeInputGradient(const TArray<float>& Input, const TArray<float>& OutputGradient) override;

	/** Performs one batch-averaged ascent update from supplied output gradients. */
	virtual void TrainWithOutputGradientBatch(const TArray<TArray<float>>& Inputs,
		const TArray<TArray<float>>& OutputGradients, float LearningRate) override;

	/** Performs mini-batch MSE regression and returns scalar raw errors when applicable. */
	virtual TArray<float> TrainRegressionBatch(const TArray<TArray<float>>& Inputs,
		const TArray<TArray<float>>& Targets, const TArray<float>& SampleWeights, float LearningRate) override;

	// --- Network contract (Experimental, Contracts/RLNetworkModel.h) -------------------------
	// Native only. A dense network keeps no per-sequence state: IsStateful is false and
	// CreateContext returns null. Parameter copies delegate to CopyWeightsFrom/SoftCopyWeightsFrom
	// and checkpoints to SaveModel/LoadModel, with their validation.

	virtual ERLNetworkKind GetKind() const override { return ERLNetworkKind::Dense; }
	virtual int32 GetInputSize() const override { return GetInputLayerSize(); }
	virtual int32 GetOutputSize() const override;
	virtual bool IsStateful() const override { return false; }
	virtual TSharedPtr<IRLNetworkContext> CreateContext() const override { return nullptr; }
	virtual bool PredictWithContext(IRLNetworkContext* Context, const TArray<float>& In, TArray<float>& Out) override;

	/** Implementation name reported through IRLNetworkParameters. */
	static FName GetDenseImplementationName();
	virtual FName GetImplementationName() const override { return GetDenseImplementationName(); }
	virtual bool CopyParametersFrom(const IRLNetworkParameters& Source) override;
	virtual bool SoftCopyParametersFrom(const IRLNetworkParameters& Source, float Tau) override;
	virtual bool SaveCheckpoint(const FString& RelativePath, FString& OutError) override;
	virtual bool LoadCheckpoint(const FString& RelativePath, FString& OutError) override;

private:
	// --- Internal Network Structure ---
	int32 NumLayers;
	TArray<int32> Sizes;
	TArray<ENNActivationFunction> Activations;
	ENNOptimizer Optimizer;
	ENNWeightInit WeightInitialization;
	ENNLossType LossType;
	float GradientClippingValue;

	// Dueling stores V plus N advantages internally and exposes N combined Q-values.
	bool bDuelingHead = false;

	// Factorized NoisyNet stores mu in flat parameters and sigma in the arrays below.
	bool bNoisy = false;
	// Runtime evaluation switch, deliberately not serialized. False zeroes the noise vectors so the
	// network answers with its mu parameters.
	bool bNoiseEnabled = true;
	float NoisySigma0 = 0.5f;
	TArray<float> NoisySigmaWeights;
	TArray<float> NoisySigmaBiases;
	TArray<float> MomentumNoisySigmaWeights;
	TArray<float> MomentumNoisySigmaBiases;
	TArray<float> VelocityNoisySigmaWeights;
	TArray<float> VelocityNoisySigmaBiases;
	TArray<TArray<float>> NoiseInputPerLayer;
	TArray<TArray<float>> NoiseOutputPerLayer;

	/** Combines raw value and advantages into centered Q-values. */
	TArray<float> CombineDuelingHead(const TArray<float>& RawOutputs) const;

	// --- Distributional C51 head (Bellemare et al. 2017) ------------------------------------
	// Sizes stores internal N*K logits, or (N+1)*K for Dueling.
	bool bDistributional = false;
	int32 NumAtoms = 51;
	float DistVMin = -10.0f;
	float DistVMax = 10.0f;
	TArray<float> AtomSupport; // z_i = VMin + i * (VMax - VMin) / (K - 1), rebuilt by BuildAtomSupport().

	/** Rebuilds AtomSupport from bounds and atom count. */
	void BuildAtomSupport();

	/** Extracts action logits and applies per-atom Dueling combination when enabled. */
	void ComputeActionLogits(const TArray<float>& RawOutputs, int32 Action, TArray<float>& OutLogits) const;

	/** Numerically stable softmax. */
	static void StableSoftmax(const TArray<float>& Logits, TArray<float>& OutProbabilities);

	/** Converts each return distribution to its expected Q-value. */
	TArray<float> CombineDistributionalHead(const TArray<float>& RawOutputs) const;

	// --- Shared batch-training helpers -------------------------------------------------------

	/** Runs forward propagation into preallocated caches; the caller validates inputs. */
	void ForwardIntoCaches(const TArray<float>& Input);

	/** Backpropagates cached output errors through hidden layers. */
	void BackpropagateHiddenErrorsFromOutput();

	/** Clears mu and noisy-sigma gradient accumulators. */
	void ResetGradientAccumulators();

	/** Accumulates gradients for the current cached sample. */
	void AccumulateGradientsFromCaches();

	/** Applies one optimizer update divided by the submitted batch size; skipped samples contribute zero. */
	void ApplyAveragedGradients(int32 BatchCount, float LearningRate);

	// Flattened Weights: Stored layer by layer (connection i to i+1)
	// Access using helper functions or calculated indices
	TArray<float> FlatWeights;
	TArray<int32> WeightOffsetsPerLayer; // Stores the starting index in FlatWeights for each layer connection (NumLayers-1 elements)

	// Flattened Biases: Stored layer by layer (for layer i+1)
	// Access using helper functions or calculated indices
	TArray<float> FlatBiases;
	TArray<int32> BiasOffsetsPerLayer;
	
	// Optimizer state for Adam and RMSprop.
	TArray<float> MomentumWeights;
	TArray<float> MomentumBiases;
	TArray<float> VelocityWeights;
	TArray<float> VelocityBiases;
	int32 OptimizerStep;
	
	// Preallocated forward/backpropagation caches.
	TArray<TArray<float>> CachedLayerOutputs;
	TArray<TArray<float>> CachedLayerInputs;
	TArray<TArray<float>> CachedErrors;
	TArray<float> CachedCurrentActivations;
	bool bCacheInitialized = false;

	// Gradient accumulators used for one optimizer update per batch.
	TArray<float> GradAccumWeights;
	TArray<float> GradAccumBiases;
	TArray<float> GradAccumNoisySigmaWeights;
	TArray<float> GradAccumNoisySigmaBiases;
	
	void InitializeCache();


	// --- Helper Functions (Implementation in .cpp) ---

	// Helper to get the index for a specific weight
	FORCEINLINE int32 GetWeightIndex(int32 LayerIndex, int32 ToNeuron, int32 FromNeuron) const;
	// Helper to get the index for a specific bias
	FORCEINLINE int32 GetBiasIndex(int32 LayerIndex, int32 Neuron) const;

	// Getters and Setters for weights/biases using the flattened arrays
	// Note: Direct access via GetWeightIndex/GetBiasIndex might be slightly faster if bounds checking isn't needed internally
	float GetWeight(int32 LayerIndex, int32 ToNeuron, int32 FromNeuron) const;
	void SetWeight(int32 LayerIndex, int32 ToNeuron, int32 FromNeuron, float Value);
	float GetBias(int32 LayerIndex, int32 Neuron) const;
	void SetBias(int32 LayerIndex, int32 Neuron, float Value);


	// Feedforward calculation for a single input
	TArray<float> FeedForward(const TArray<float>& Input);

	// Activation function implementations
	float Activate(float Value, ENNActivationFunction Func); // Updated enum type
	float ActivateDerivative(float Value, ENNActivationFunction Func); // Value here is the *pre-activation* input (z), not the activated output

	// Sigmoid
	float Sigmoid(float x);
	float SigmoidDerivative(float SigmoidOutput);

	// ReLU
	float ReLU(float x);
	float ReLUDerivative(float ReLUOutput);

	// Leaky ReLU
	float Leaky_relu(float x);
	float Leaky_relu_derivative(float Leaky_relu_output);

	// Tanh
	float Tanh(float x);
	float TanhDerivative(float TanhOutput);

	// Linear
	float Linear(float x);
	float LinearDerivative(float LinearOutput);

	// Helper to initialize weights and biases
	void InitializeNetwork();

	// Helper for random weight initialization
	float RandomWeight(int32 FanIn, int32 FanOut);

	// --- Random source -----------------------------------------------------------------------
	// Without SetRandomSeed these helpers preserve engine-global FMath behavior.

	/** Uniform draw in [Min, Max]. */
	float RandFloatRange(float Min, float Max);

	/** Box-Muller normal draw with network-owned spare state. */
	float RandGaussian(float Mean, float StdDev);

	/** Network-owned random stream. */
	FRandomStream RandomStream;

	/** True after SetRandomSeed installs a seed. */
	bool bUseSeededRandom = false;

	/** Box-Muller spare-sample state. */
	bool bHasGaussianSpare = false;
	float GaussianSpare = 0.0f;

	friend class FDeepRLPredictMatchesFeedForwardTest;
	
	// Clip gradient value
	float ClipGradient(float Gradient) const;
	
	// Optimizer update functions
	void ApplySGDUpdate(TArray<float>& Params, int32 ParamIdx, float Gradient, float LearningRate);
	void ApplyAdamUpdate(TArray<float>& Params, TArray<float>& Momentum, TArray<float>& Velocity, int32 ParamIdx, float Gradient, float LearningRate);
	void ApplyRMSpropUpdate(TArray<float>& Params, TArray<float>& Velocity, int32 ParamIdx, float Gradient, float LearningRate);
	void ApplyOptimizerUpdate(TArray<float>& Params, TArray<float>& Momentum, TArray<float>& Velocity, int32 ParamIdx, float Gradient, float LearningRate);

};
