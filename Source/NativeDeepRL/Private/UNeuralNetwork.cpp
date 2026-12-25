// Copyright (c) 2026 Génialmanos. See LICENSE.txt.

#include "UNeuralNetwork.h"
#include "RLTrainingDiagnostics.h"
#include "NativeDeepRL.h"
#include "Misc/Paths.h" // For FPaths
#include "Serialization/Archive.h" // For FArchive
#include "Serialization/BufferArchive.h"
#include "Serialization/MemoryReader.h"
#include "HAL/FileManager.h"
#include "IO/RLCheckpointFormat.h"
#include "IO/RLPathPolicy.h"


// --- Helper Functions ---

void UNeuralNetwork::SetRandomSeed(int32 InSeed)
{
	RandomStream.Initialize(InSeed);
	bUseSeededRandom = true;

	// Reset the previous stream's Box-Muller spare before the next Gaussian draw.
	bHasGaussianSpare = false;
	GaussianSpare = 0.0f;
}

float UNeuralNetwork::RandFloatRange(float Min, float Max)
{
	return bUseSeededRandom ? RandomStream.FRandRange(Min, Max) : FMath::FRandRange(Min, Max);
}

// Box-Muller transform from uniform draws to a normal distribution.
float UNeuralNetwork::RandGaussian(float Mean, float StdDev)
{
	if (bHasGaussianSpare)
	{
		bHasGaussianSpare = false;
		return Mean + StdDev * GaussianSpare;
	}

	float U, V, S;
	do
	{
		U = RandFloatRange(-1.0f, 1.0f);
		V = RandFloatRange(-1.0f, 1.0f);
		S = U * U + V * V;
	} while (S >= 1.0f || S == 0.0f);

	S = FMath::Sqrt(-2.0f * FMath::Loge(S) / S);
	GaussianSpare = V * S;
	bHasGaussianSpare = true;

	return Mean + StdDev * U * S;
}

static float TransformFactorizedNoise(float Value)
{
	return (Value < 0.0f ? -1.0f : 1.0f) * FMath::Sqrt(FMath::Abs(Value));
}

float UNeuralNetwork::RandomWeight(int32 FanIn, int32 FanOut)
{
	switch (WeightInitialization)
	{
	case ENNWeightInit::Uniform:
		return RandFloatRange(-1.0f, 1.0f);
		
	case ENNWeightInit::Xavier:
		{
			// Xavier uses a normal distribution with variance 2/(fan_in + fan_out).
			float StdDev = FMath::Sqrt(2.0f / (FanIn + FanOut));
			return RandGaussian(0.0f, StdDev);
		}
		
	case ENNWeightInit::He:
		{
			// He uses a normal distribution with variance 2/fan_in.
			float StdDev = FMath::Sqrt(2.0f / FanIn);
			return RandGaussian(0.0f, StdDev);
		}
		
	default:
		return RandFloatRange(-0.5f, 0.5f);
	}
}

float UNeuralNetwork::ClipGradient(float Gradient) const
{
	if (LossType == ENNLossType::Gradient_clipping)
	{
		return FMath::Clamp(Gradient, -GradientClippingValue, GradientClippingValue);
	}
	return Gradient;
}

void UNeuralNetwork::ApplySGDUpdate(TArray<float>& Params, int32 ParamIdx, float Gradient, float LearningRate)
{
	Params[ParamIdx] += LearningRate * Gradient;
}

void UNeuralNetwork::ApplyAdamUpdate(TArray<float>& Params, TArray<float>& Momentum, TArray<float>& Velocity, int32 ParamIdx, float Gradient, float LearningRate)
{
	const float Beta1 = 0.9f;
	const float Beta2 = 0.999f;
	const float Epsilon = 1e-8f;

	Momentum[ParamIdx] = Beta1 * Momentum[ParamIdx] + (1.0f - Beta1) * Gradient;
	Velocity[ParamIdx] = Beta2 * Velocity[ParamIdx] + (1.0f - Beta2) * Gradient * Gradient;

	const float MomentumCorrected = Momentum[ParamIdx] / (1.0f - FMath::Pow(Beta1, OptimizerStep + 1));
	const float VelocityCorrected = Velocity[ParamIdx] / (1.0f - FMath::Pow(Beta2, OptimizerStep + 1));

	Params[ParamIdx] += LearningRate * MomentumCorrected / (FMath::Sqrt(VelocityCorrected) + Epsilon);
}

void UNeuralNetwork::ApplyRMSpropUpdate(TArray<float>& Params, TArray<float>& Velocity, int32 ParamIdx, float Gradient, float LearningRate)
{
	const float Decay = 0.9f;
	const float Epsilon = 1e-8f;

	Velocity[ParamIdx] = Decay * Velocity[ParamIdx] + (1.0f - Decay) * Gradient * Gradient;

	Params[ParamIdx] += LearningRate * Gradient / (FMath::Sqrt(Velocity[ParamIdx]) + Epsilon);
}

void UNeuralNetwork::ApplyOptimizerUpdate(TArray<float>& Params, TArray<float>& Momentum, TArray<float>& Velocity, int32 ParamIdx, float Gradient, float LearningRate)
{
	switch (Optimizer)
	{
	case ENNOptimizer::SGD:
		ApplySGDUpdate(Params, ParamIdx, Gradient, LearningRate);
		break;
	case ENNOptimizer::Adam:
		ApplyAdamUpdate(Params, Momentum, Velocity, ParamIdx, Gradient, LearningRate);
		break;
	case ENNOptimizer::Rmsprop:
		ApplyRMSpropUpdate(Params, Velocity, ParamIdx, Gradient, LearningRate);
		break;
	}
}

void UNeuralNetwork::InitializeNetwork()
{
	FlatWeights.Empty();
	FlatBiases.Empty();
	WeightOffsetsPerLayer.Empty();
	BiasOffsetsPerLayer.Empty();
	
	MomentumWeights.Empty();
	MomentumBiases.Empty();
	VelocityWeights.Empty();
	VelocityBiases.Empty();
	NoisySigmaWeights.Empty();
	NoisySigmaBiases.Empty();
	MomentumNoisySigmaWeights.Empty();
	MomentumNoisySigmaBiases.Empty();
	VelocityNoisySigmaWeights.Empty();
	VelocityNoisySigmaBiases.Empty();
	NoiseInputPerLayer.Empty();
	NoiseOutputPerLayer.Empty();
	OptimizerStep = 0;

	int64 CurrentWeightOffset64 = 0;
	int32 CurrentBiasOffset = 0;

	WeightOffsetsPerLayer.SetNum(NumLayers - 1);
	BiasOffsetsPerLayer.SetNum(NumLayers - 1);

	// Calculate total sizes and offsets
	for (int32 i = 0; i < NumLayers - 1; ++i)
	{
		int32 FromLayerSize = Sizes[i];
		int32 ToLayerSize = Sizes[i + 1];

		WeightOffsetsPerLayer[i] = static_cast<int32>(CurrentWeightOffset64);
		BiasOffsetsPerLayer[i] = CurrentBiasOffset;

		CurrentWeightOffset64 += static_cast<int64>(ToLayerSize) * static_cast<int64>(FromLayerSize);
		if (CurrentWeightOffset64 > MAX_int32)
		{
			UE_LOG(LogDeepRL, Error,
				TEXT("InitializeNetwork: Parameter count exceeds the int32 limit (%lld weights requested). Network initialization aborted."),
				CurrentWeightOffset64);
			NumLayers = 0;
			Sizes.Empty();
			Activations.Empty();
			WeightOffsetsPerLayer.Empty();
			BiasOffsetsPerLayer.Empty();
			return;
		}
		CurrentBiasOffset += ToLayerSize;
	}

	const int32 CurrentWeightOffset = static_cast<int32>(CurrentWeightOffset64);
	FlatWeights.SetNumUninitialized(CurrentWeightOffset);
	FlatBiases.SetNumUninitialized(CurrentBiasOffset);
	if (bNoisy)
	{
		NoisySigmaWeights.SetNumUninitialized(CurrentWeightOffset);
		NoisySigmaBiases.SetNumUninitialized(CurrentBiasOffset);
	}
	
	if (Optimizer == ENNOptimizer::Adam || Optimizer == ENNOptimizer::Rmsprop)
	{
		MomentumWeights.SetNumZeroed(CurrentWeightOffset);
		MomentumBiases.SetNumZeroed(CurrentBiasOffset);
		VelocityWeights.SetNumZeroed(CurrentWeightOffset);
		VelocityBiases.SetNumZeroed(CurrentBiasOffset);
		if (bNoisy)
		{
			MomentumNoisySigmaWeights.SetNumZeroed(CurrentWeightOffset);
			MomentumNoisySigmaBiases.SetNumZeroed(CurrentBiasOffset);
			VelocityNoisySigmaWeights.SetNumZeroed(CurrentWeightOffset);
			VelocityNoisySigmaBiases.SetNumZeroed(CurrentBiasOffset);
		}
	}

	// Initialize weights and biases in the flattened arrays
	for (int32 i = 0; i < NumLayers - 1; ++i)
	{
		int32 FromLayerSize = Sizes[i];
		int32 ToLayerSize = Sizes[i + 1];
		const float MuBound = 1.0f / FMath::Sqrt(static_cast<float>(FromLayerSize));
		const float InitialSigma = NoisySigma0 / FMath::Sqrt(static_cast<float>(FromLayerSize));

		// Initialize weights for the connection between layer i and i+1
		for (int32 toNode = 0; toNode < ToLayerSize; ++toNode)
		{
			for (int32 fromNode = 0; fromNode < FromLayerSize; ++fromNode)
			{
				const int32 WeightIdx = GetWeightIndex(i, toNode, fromNode);
				SetWeight(i, toNode, fromNode, bNoisy
					? RandFloatRange(-MuBound, MuBound)
					: RandomWeight(FromLayerSize, ToLayerSize));
				if (bNoisy)
				{
					NoisySigmaWeights[WeightIdx] = InitialSigma;
				}
			}
		}

		// Initialize biases for layer i+1
		for (int32 node = 0; node < ToLayerSize; ++node)
		{
			const int32 BiasIdx = GetBiasIndex(i, node);
			SetBias(i, node, bNoisy ? RandFloatRange(-MuBound, MuBound) : 0.0f);
			if (bNoisy)
			{
				NoisySigmaBiases[BiasIdx] = InitialSigma;
			}
		}
	}

	if (bNoisy)
	{
		ResampleNoise();
	}
}

void UNeuralNetwork::ResampleNoise()
{
	if (!bNoisy || NumLayers < 2)
	{
		return;
	}

	// Evaluation zeroes the vectors instead of skipping them: GetWeight and GetBias index the noise
	// unconditionally, so they must stay allocated and correctly sized. Zero noise makes both return
	// the mu parameters without adding a branch to the inference loop.
	const bool bDrawNoise = bNoiseEnabled;
	NoiseInputPerLayer.SetNum(NumLayers - 1);
	NoiseOutputPerLayer.SetNum(NumLayers - 1);
	for (int32 LayerIndex = 0; LayerIndex < NumLayers - 1; ++LayerIndex)
	{
		TArray<float>& InputNoise = NoiseInputPerLayer[LayerIndex];
		TArray<float>& OutputNoise = NoiseOutputPerLayer[LayerIndex];
		InputNoise.SetNumUninitialized(Sizes[LayerIndex]);
		OutputNoise.SetNumUninitialized(Sizes[LayerIndex + 1]);

		for (float& Value : InputNoise)
		{
			Value = bDrawNoise ? TransformFactorizedNoise(RandGaussian(0.0f, 1.0f)) : 0.0f;
		}
		for (float& Value : OutputNoise)
		{
			Value = bDrawNoise ? TransformFactorizedNoise(RandGaussian(0.0f, 1.0f)) : 0.0f;
		}
	}
}

void UNeuralNetwork::SetNoiseEnabled(bool bInNoiseEnabled)
{
	if (bNoiseEnabled == bInNoiseEnabled)
	{
		return;
	}
	bNoiseEnabled = bInNoiseEnabled;

	// Apply immediately so the next Predict already reflects the change. Disabling consumes no draw,
	// which keeps an evaluation phase from advancing the network random stream.
	ResampleNoise();
}

// --- Activation Functions ---

float UNeuralNetwork::Sigmoid(float x)
{
	return 1.0f / (1.0f + FMath::Exp(-x));
}

float UNeuralNetwork::SigmoidDerivative(float PreActivation)
{
	// d/dx sigmoid(x) = sigmoid(x) * (1 - sigmoid(x))
	float SigmoidVal = Sigmoid(PreActivation);
	return SigmoidVal * (1.0f - SigmoidVal);
}

float UNeuralNetwork::ReLU(float x)
{
	return FMath::Max(0.0f, x);
}

float UNeuralNetwork::ReLUDerivative(float PreActivation)
{
	// d/dx ReLU(x) = 1 when x > 0, otherwise 0.
	return (PreActivation > 0.0f) ? 1.0f : 0.0f;
}

float UNeuralNetwork::Leaky_relu(float x)
{
	return (x > 0.0f) ? x : 0.01f * x;
}

float UNeuralNetwork::Leaky_relu_derivative(float PreActivation)
{
	// d/dx LeakyReLU(x) = 1 when x > 0, otherwise alpha (0.01).
	return (PreActivation > 0.0f) ? 1.0f : 0.01f;
}

float UNeuralNetwork::Tanh(float x)
{
	return FMath::Tanh(x);
}

float UNeuralNetwork::TanhDerivative(float PreActivation)
{
	// d/dx tanh(x) = 1 - tanh(x)^2
	float TanhVal = FMath::Tanh(PreActivation);
	return 1.0f - (TanhVal * TanhVal);
}

float UNeuralNetwork::Linear(float x)
{
    return x;
}

float UNeuralNetwork::LinearDerivative(float LinearOutput)
{
    return 1.0f; // Derivative is always 1
}


float UNeuralNetwork::Activate(float Value, ENNActivationFunction Func)
{
	switch (Func)
	{
	case ENNActivationFunction::Sigmoid:
		return Sigmoid(Value);
	case ENNActivationFunction::ReLU:
		return ReLU(Value);
	case ENNActivationFunction::Leaky_relu:
		return Leaky_relu(Value);
	case ENNActivationFunction::Tanh:
		return Tanh(Value);
	case ENNActivationFunction::Linear:
	    return Linear(Value);
	default:
		UE_LOG(LogDeepRL, Warning, TEXT("Unknown activation function, defaulting to Sigmoid"));
		return Sigmoid(Value);
	}
}

float UNeuralNetwork::ActivateDerivative(float Value, ENNActivationFunction Func)
{
	switch (Func)
	{
	case ENNActivationFunction::Sigmoid:
		return SigmoidDerivative(Value);
	case ENNActivationFunction::ReLU:
		return ReLUDerivative(Value);
	case ENNActivationFunction::Leaky_relu:
		return Leaky_relu_derivative(Value);
	case ENNActivationFunction::Tanh:
		return TanhDerivative(Value);
	case ENNActivationFunction::Linear:
	    return LinearDerivative(Value);
	default:
		UE_LOG(LogDeepRL, Warning, TEXT("Unknown activation function derivative, defaulting to Sigmoid"));
		return SigmoidDerivative(Value);
	}
}


// --- Core Network Logic ---

// Helper to get the index for a specific weight
FORCEINLINE int32 UNeuralNetwork::GetWeightIndex(int32 LayerIndex, int32 ToNeuron, int32 FromNeuron) const
{
	// Assumes LayerIndex is valid (0 to NumLayers-2)
	// Assumes ToNeuron is valid (0 to Sizes[LayerIndex+1]-1)
	// Assumes FromNeuron is valid (0 to Sizes[LayerIndex]-1)
	check(LayerIndex >= 0 && LayerIndex < WeightOffsetsPerLayer.Num());
    check(ToNeuron >= 0 && ToNeuron < Sizes[LayerIndex + 1]);
    check(FromNeuron >= 0 && FromNeuron < Sizes[LayerIndex]);
	int32 FromLayerSize = Sizes[LayerIndex];
	return WeightOffsetsPerLayer[LayerIndex] + ToNeuron * FromLayerSize + FromNeuron;
}

// Helper to get the index for a specific bias
FORCEINLINE int32 UNeuralNetwork::GetBiasIndex(int32 LayerIndex, int32 Neuron) const
{
	// Assumes LayerIndex is valid (0 to NumLayers-2)
	// Assumes Neuron is valid (0 to Sizes[LayerIndex+1]-1)
	check(LayerIndex >= 0 && LayerIndex < BiasOffsetsPerLayer.Num());
    check(Neuron >= 0 && Neuron < Sizes[LayerIndex + 1]);
	return BiasOffsetsPerLayer[LayerIndex] + Neuron;
}

float UNeuralNetwork::GetWeight(int32 LayerIndex, int32 ToNeuron, int32 FromNeuron) const
{
    int32 Index = GetWeightIndex(LayerIndex, ToNeuron, FromNeuron);
    check(FlatWeights.IsValidIndex(Index));
	if (bNoisy)
	{
		check(NoisySigmaWeights.IsValidIndex(Index));
		check(NoiseInputPerLayer.IsValidIndex(LayerIndex) && NoiseInputPerLayer[LayerIndex].IsValidIndex(FromNeuron));
		check(NoiseOutputPerLayer.IsValidIndex(LayerIndex) && NoiseOutputPerLayer[LayerIndex].IsValidIndex(ToNeuron));
		return FlatWeights[Index]
			+ NoisySigmaWeights[Index] * NoiseInputPerLayer[LayerIndex][FromNeuron] * NoiseOutputPerLayer[LayerIndex][ToNeuron];
	}
    return FlatWeights[Index];
}

void UNeuralNetwork::SetWeight(int32 LayerIndex, int32 ToNeuron, int32 FromNeuron, float Value)
{
    int32 Index = GetWeightIndex(LayerIndex, ToNeuron, FromNeuron);
    check(FlatWeights.IsValidIndex(Index));
    FlatWeights[Index] = Value;
}

float UNeuralNetwork::GetBias(int32 LayerIndex, int32 Neuron) const
{
    int32 Index = GetBiasIndex(LayerIndex, Neuron);
    check(FlatBiases.IsValidIndex(Index));
	if (bNoisy)
	{
		check(NoisySigmaBiases.IsValidIndex(Index));
		check(NoiseOutputPerLayer.IsValidIndex(LayerIndex) && NoiseOutputPerLayer[LayerIndex].IsValidIndex(Neuron));
		return FlatBiases[Index] + NoisySigmaBiases[Index] * NoiseOutputPerLayer[LayerIndex][Neuron];
	}
    return FlatBiases[Index];
}

void UNeuralNetwork::SetBias(int32 LayerIndex, int32 Neuron, float Value)
{
    int32 Index = GetBiasIndex(LayerIndex, Neuron);
    check(FlatBiases.IsValidIndex(Index));
    FlatBiases[Index] = Value;
}

float UNeuralNetwork::GetMeanWeight(int32 LayerIndex, int32 ToNeuron, int32 FromNeuron) const
{
	const int32 Index = GetWeightIndex(LayerIndex, ToNeuron, FromNeuron);
	return FlatWeights.IsValidIndex(Index) ? FlatWeights[Index] : 0.0f;
}

float UNeuralNetwork::GetMeanBias(int32 LayerIndex, int32 Neuron) const
{
	const int32 Index = GetBiasIndex(LayerIndex, Neuron);
	return FlatBiases.IsValidIndex(Index) ? FlatBiases[Index] : 0.0f;
}

float UNeuralNetwork::GetNoisySigmaWeight(int32 LayerIndex, int32 ToNeuron, int32 FromNeuron) const
{
	if (!bNoisy)
	{
		return 0.0f;
	}
	const int32 Index = GetWeightIndex(LayerIndex, ToNeuron, FromNeuron);
	return NoisySigmaWeights.IsValidIndex(Index) ? NoisySigmaWeights[Index] : 0.0f;
}

float UNeuralNetwork::GetNoisySigmaBias(int32 LayerIndex, int32 Neuron) const
{
	if (!bNoisy)
	{
		return 0.0f;
	}
	const int32 Index = GetBiasIndex(LayerIndex, Neuron);
	return NoisySigmaBiases.IsValidIndex(Index) ? NoisySigmaBiases[Index] : 0.0f;
}

bool UNeuralNetwork::SetMeanWeight(int32 LayerIndex, int32 ToNeuron, int32 FromNeuron, float Value)
{
	if (!FMath::IsFinite(Value))
	{
		return false;
	}
	SetWeight(LayerIndex, ToNeuron, FromNeuron, Value);
	return true;
}

bool UNeuralNetwork::SetMeanBias(int32 LayerIndex, int32 Neuron, float Value)
{
	if (!FMath::IsFinite(Value))
	{
		return false;
	}
	SetBias(LayerIndex, Neuron, Value);
	return true;
}

bool UNeuralNetwork::SetNoisySigmaWeight(int32 LayerIndex, int32 ToNeuron, int32 FromNeuron, float Value)
{
	if (!bNoisy || !FMath::IsFinite(Value))
	{
		return false;
	}
	const int32 Index = GetWeightIndex(LayerIndex, ToNeuron, FromNeuron);
	if (!NoisySigmaWeights.IsValidIndex(Index))
	{
		return false;
	}
	NoisySigmaWeights[Index] = Value;
	return true;
}

bool UNeuralNetwork::SetNoisySigmaBias(int32 LayerIndex, int32 Neuron, float Value)
{
	if (!bNoisy || !FMath::IsFinite(Value))
	{
		return false;
	}
	const int32 Index = GetBiasIndex(LayerIndex, Neuron);
	if (!NoisySigmaBiases.IsValidIndex(Index))
	{
		return false;
	}
	NoisySigmaBiases[Index] = Value;
	return true;
}


TArray<float> UNeuralNetwork::FeedForward(const TArray<float>& Input)
{
	if (Sizes.Num() == 0)
	{
		UE_LOG(LogDeepRL, Error, TEXT("FeedForward: Network structure (Sizes) is empty. Call CreateNeuralNetwork first."));
		return TArray<float>();
	}
	if (Input.Num() != Sizes[0])
	{
		UE_LOG(LogDeepRL, Error, TEXT("FeedForward: Input size mismatch. Expected %d, Got %d"), Sizes[0], Input.Num());
		return TArray<float>();
	}
    if (FlatWeights.IsEmpty() || FlatBiases.IsEmpty())
    {
        UE_LOG(LogDeepRL, Error, TEXT("FeedForward: Network weights/biases not initialized. Call CreateNeuralNetwork first."));
        return TArray<float>();
    }
	
	for (const float& Val : Input)
	{
		if (!FMath::IsFinite(Val))
		{
			UE_LOG(LogDeepRL, Error, TEXT("FeedForward: Input contains NaN or Inf value!"));
			return TArray<float>();
		}
	}


	TArray<float> CurrentActivations = Input;

	for (int32 i = 0; i < NumLayers - 1; ++i)
	{
		TArray<float> NextActivations;
		int32 ToLayerSize = Sizes[i + 1];
		int32 FromLayerSize = Sizes[i];
		ENNActivationFunction CurrentActivationFunc = Activations[i]; // Activation for the *current* layer being calculated (i+1)

		NextActivations.SetNum(ToLayerSize);

		for (int32 toNode = 0; toNode < ToLayerSize; ++toNode)
		{
			float WeightedSum = 0.0f;
			for (int32 fromNode = 0; fromNode < FromLayerSize; ++fromNode)
			{
				// WeightedSum += CurrentActivations[fromNode] * Weights[i][toNode][fromNode];
				WeightedSum += CurrentActivations[fromNode] * GetWeight(i, toNode, fromNode);
			}
			// WeightedSum += Biases[i][toNode]; // Add bias for the neuron in the next layer
			WeightedSum += GetBias(i, toNode);
			float ActivatedValue = Activate(WeightedSum, CurrentActivationFunc);
			
			if (!FMath::IsFinite(ActivatedValue))
			{
				UE_LOG(LogDeepRL, Error, TEXT("FeedForward: NaN/Inf detected at layer %d, node %d"), i + 1, toNode);
				return TArray<float>();
			}
			
			NextActivations[toNode] = ActivatedValue;
		}
		CurrentActivations = NextActivations;
	}

	if (bDistributional)
	{
		return CombineDistributionalHead(CurrentActivations);
	}
	if (bDuelingHead)
	{
		return CombineDuelingHead(CurrentActivations);
	}
	return CurrentActivations; // Final output
}

void UNeuralNetwork::Backpropagate(const TArray<float>& Input, const TArray<float>& ExpectedOutput, float LearningRate)
{
	if (Sizes.Num() == 0)
	{
		UE_LOG(LogDeepRL, Error, TEXT("Backpropagate: Network structure (Sizes) is empty. Call CreateNeuralNetwork first."));
		return;
	}
	if (bDistributional)
	{
		// C51 trains distribution targets with cross-entropy, not scalar targets.
		UE_LOG(LogDeepRL, Error, TEXT("Backpropagate: Distributional (C51) networks cannot be trained with scalar targets. Use TrainOnDistributionalQBatch."));
		return;
	}
	if (ExpectedOutput.Num() != GetOutputLayerSize())
	{
		UE_LOG(LogDeepRL, Error, TEXT("Backpropagate: Expected output size mismatch. Expected %d, Got %d"), GetOutputLayerSize(), ExpectedOutput.Num());
		return;
	}
	if (Input.Num() != Sizes[0])
	{
		// Prevent an oversized input from overflowing the cache memcpy.
		UE_LOG(LogDeepRL, Error, TEXT("Backpropagate: Input size mismatch. Expected %d, Got %d"), Sizes[0], Input.Num());
		return;
	}
    if (FlatWeights.IsEmpty() || FlatBiases.IsEmpty())
    {
        UE_LOG(LogDeepRL, Error, TEXT("Backpropagate: Network weights/biases not initialized. Call CreateNeuralNetwork first."));
        return;
    }

	// Reject non-finite samples before they can permanently corrupt parameters.
	for (const float& Val : Input)
	{
		if (!FMath::IsFinite(Val))
		{
			UE_LOG(LogDeepRL, Error, TEXT("Backpropagate: Input contains NaN or Inf value!"));
			return;
		}
	}
	for (const float& Val : ExpectedOutput)
	{
		if (!FMath::IsFinite(Val))
		{
			UE_LOG(LogDeepRL, Error, TEXT("Backpropagate: ExpectedOutput contains NaN or Inf value!"));
			return;
		}
	}

	// Initialize caches when needed.
	if (!bCacheInitialized) InitializeCache();

	// --- Step 1: Forward propagation with preallocated caches -------------------------------
	// Copy input into the layer-zero cache.
	FMemory::Memcpy(CachedLayerOutputs[0].GetData(), Input.GetData(), Input.Num() * sizeof(float));

	for (int32 i = 0; i < NumLayers - 1; ++i)
	{
		const int32 ToLayerSize = Sizes[i + 1];
		const int32 FromLayerSize = Sizes[i];
		const ENNActivationFunction CurrentActivationFunc = Activations[i];
		const TArray<float>& PrevOutput = CachedLayerOutputs[i];

		for (int32 toNode = 0; toNode < ToLayerSize; ++toNode)
		{
			float WeightedSum = 0.0f;
			for (int32 fromNode = 0; fromNode < FromLayerSize; ++fromNode)
			{
				WeightedSum += PrevOutput[fromNode] * GetWeight(i, toNode, fromNode);
			}
			WeightedSum += GetBias(i, toNode);

			CachedLayerInputs[i + 1][toNode] = WeightedSum;
			CachedLayerOutputs[i + 1][toNode] = Activate(WeightedSum, CurrentActivationFunc);
		}
	}

	// --- Step 2: Calculate output layer error ---
	const int32 OutputLayerIndex = NumLayers - 1;
	const ENNActivationFunction OutputActivation = Activations[OutputLayerIndex - 1];

	if (bDuelingHead)
	{
		// Compute errors in Q-space, then project them onto raw value/advantage units.
		// through the combination Jacobian: dQ_a/dV = 1; dQ_a/dA_j = delta_aj - 1/N.
		const TArray<float> QValues = CombineDuelingHead(CachedLayerOutputs[OutputLayerIndex]);
		const int32 NumActions = QValues.Num();
		TArray<float> QErrors;
		QErrors.SetNumUninitialized(NumActions);
		float ErrorSum = 0.0f;
		for (int32 a = 0; a < NumActions; ++a)
		{
			float Error = ExpectedOutput[a] - QValues[a];
			if (LossType == ENNLossType::Huber_loss)
			{
				Error = FMath::Clamp(Error, -GradientClippingValue, GradientClippingValue);
			}
			QErrors[a] = Error;
			ErrorSum += Error;
		}
		const float MeanError = ErrorSum / static_cast<float>(NumActions);

		CachedErrors[OutputLayerIndex][0] = ErrorSum * ActivateDerivative(CachedLayerInputs[OutputLayerIndex][0], OutputActivation);
		for (int32 a = 0; a < NumActions; ++a)
		{
			CachedErrors[OutputLayerIndex][a + 1] = (QErrors[a] - MeanError) * ActivateDerivative(CachedLayerInputs[OutputLayerIndex][a + 1], OutputActivation);
		}
	}
	else
	{
		for (int32 node = 0; node < Sizes[OutputLayerIndex]; ++node)
		{
			float Error = ExpectedOutput[node] - CachedLayerOutputs[OutputLayerIndex][node];
			if (LossType == ENNLossType::Huber_loss)
			{
				// Huber output gradient clamps target minus prediction to the configured delta.
				Error = FMath::Clamp(Error, -GradientClippingValue, GradientClippingValue);
			}
			const float Derivative = ActivateDerivative(CachedLayerInputs[OutputLayerIndex][node], OutputActivation);
			CachedErrors[OutputLayerIndex][node] = Error * Derivative;
		}
	}

	// --- Step 3: Backpropagate errors ---
	for (int32 i = NumLayers - 2; i >= 0; --i)
	{
		const int32 CurrentLayerSize = Sizes[i];
		const int32 NextLayerSize = Sizes[i + 1];
		const TArray<float>& NextErrors = CachedErrors[i + 1];

		for (int32 node = 0; node < CurrentLayerSize; ++node)
		{
			float ErrorSum = 0.0f;
			for (int32 nextNode = 0; nextNode < NextLayerSize; ++nextNode)
			{
				ErrorSum += NextErrors[nextNode] * GetWeight(i, nextNode, node);
			}

			if (i > 0)
			{
				const float Derivative = ActivateDerivative(CachedLayerInputs[i][node], Activations[i - 1]);
				CachedErrors[i][node] = ErrorSum * Derivative;
			}
			else
			{
				CachedErrors[i][node] = ErrorSum;
			}
		}
	}

	// --- Step 4: Update weights and biases ---
	for (int32 i = 0; i < NumLayers - 1; ++i)
	{
		const int32 FromLayerSize = Sizes[i];
		const int32 ToLayerSize = Sizes[i + 1];
		const TArray<float>& LayerError = CachedErrors[i + 1];
		const TArray<float>& PrevLayerOutput = CachedLayerOutputs[i];

		// Update weights
		for (int32 toNode = 0; toNode < ToLayerSize; ++toNode)
		{
			for (int32 fromNode = 0; fromNode < FromLayerSize; ++fromNode)
			{
				const float EffectiveGradient = LayerError[toNode] * PrevLayerOutput[fromNode];
				const int32 WeightIdx = GetWeightIndex(i, toNode, fromNode);
				ApplyOptimizerUpdate(FlatWeights, MomentumWeights, VelocityWeights, WeightIdx,
					ClipGradient(EffectiveGradient), LearningRate);

				if (bNoisy)
				{
					// The sigma gradient reuses epsilon_w from the current forward pass.
					const float SigmaGradient = EffectiveGradient
						* NoiseInputPerLayer[i][fromNode] * NoiseOutputPerLayer[i][toNode];
					ApplyOptimizerUpdate(NoisySigmaWeights, MomentumNoisySigmaWeights, VelocityNoisySigmaWeights,
						WeightIdx, ClipGradient(SigmaGradient), LearningRate);
				}
			}
		}

		// Update biases
		for (int32 node = 0; node < ToLayerSize; ++node)
		{
			const float EffectiveGradient = LayerError[node];
			const int32 BiasIdx = GetBiasIndex(i, node);
			ApplyOptimizerUpdate(FlatBiases, MomentumBiases, VelocityBiases, BiasIdx,
				ClipGradient(EffectiveGradient), LearningRate);

			if (bNoisy)
			{
				const float SigmaGradient = EffectiveGradient * NoiseOutputPerLayer[i][node];
				ApplyOptimizerUpdate(NoisySigmaBiases, MomentumNoisySigmaBiases, VelocityNoisySigmaBiases,
					BiasIdx, ClipGradient(SigmaGradient), LearningRate);
			}
		}
	}
	
	OptimizerStep++;
}


TArray<float> UNeuralNetwork::TrainOnQBatch(const TArray<TArray<float>>& States, const TArray<int32>& Actions, const TArray<float>& TargetQValues, const TArray<float>& SampleWeights, float LearningRate)
{
	TArray<float> TDErrors;

	if (Sizes.Num() == 0 || FlatWeights.IsEmpty() || FlatBiases.IsEmpty())
	{
		UE_LOG(LogDeepRL, Error, TEXT("TrainOnQBatch: Network not initialized. Call CreateNeuralNetwork first."));
		return TDErrors;
	}
	if (bDistributional)
	{
		UE_LOG(LogDeepRL, Error, TEXT("TrainOnQBatch: Distributional (C51) network; use TrainOnDistributionalQBatch instead."));
		return TDErrors;
	}
	const int32 BatchCount = States.Num();
	if (BatchCount == 0 || Actions.Num() != BatchCount || TargetQValues.Num() != BatchCount)
	{
		UE_LOG(LogDeepRL, Error, TEXT("TrainOnQBatch: Batch arrays size mismatch (States=%d, Actions=%d, Targets=%d)."),
			States.Num(), Actions.Num(), TargetQValues.Num());
		return TDErrors;
	}
	const bool bHasWeights = SampleWeights.Num() > 0;
	if (bHasWeights && SampleWeights.Num() != BatchCount)
	{
		UE_LOG(LogDeepRL, Error, TEXT("TrainOnQBatch: SampleWeights size mismatch (%d vs %d)."), SampleWeights.Num(), BatchCount);
		return TDErrors;
	}
	if (LearningRate <= 0.0f)
	{
		UE_LOG(LogDeepRL, Error, TEXT("TrainOnQBatch: Learning rate must be positive."));
		return TDErrors;
	}

	if (bNoisy)
	{
		// Share one draw across every forward and backward pass in the mini-batch.
		ResampleNoise();
	}

	if (!bCacheInitialized) InitializeCache();
	ResetGradientAccumulators();

	TDErrors.SetNumZeroed(BatchCount);
	const int32 OutputLayerIndex = NumLayers - 1;
	const int32 RawOutputSize = Sizes[OutputLayerIndex];      // Internal size, N+1 for Dueling.
	const int32 NumActionOutputs = GetOutputLayerSize();      // Number of exposed Q-values (N)
	const int32 InputSize = Sizes[0];
	int32 NumSkipped = 0;

	for (int32 SampleIdx = 0; SampleIdx < BatchCount; ++SampleIdx)
	{
		const TArray<float>& Input = States[SampleIdx];
		const int32 Action = Actions[SampleIdx];
		const float TargetQ = TargetQValues[SampleIdx];

		bool bValid = Input.Num() == InputSize && Action >= 0 && Action < NumActionOutputs && FMath::IsFinite(TargetQ);
		if (bValid)
		{
			for (const float& Val : Input)
			{
				if (!FMath::IsFinite(Val))
				{
					bValid = false;
					break;
				}
			}
		}
		if (!bValid)
		{
			NumSkipped++;
			continue;
		}

		// Forward pass uses the same caches as Backpropagate.
		ForwardIntoCaches(Input);

		// Only the selected action receives an error; other outputs remain exactly zero.
		const float Prediction = bDuelingHead
			? CombineDuelingHead(CachedLayerOutputs[OutputLayerIndex])[Action]
			: CachedLayerOutputs[OutputLayerIndex][Action];
		const float TDError = TargetQ - Prediction;
		TDErrors[SampleIdx] = TDError;
		if (FRLTrainingDiagnosticsScope* Trace = FRLTrainingDiagnosticsScope::Current())
		{
			Trace->ObserveScalar(SampleIdx, Prediction, TargetQ, bHasWeights ? SampleWeights[SampleIdx] : 1.0f);
		}

		float OutputError = TDError;
		if (LossType == ENNLossType::Huber_loss)
		{
			// Clamp the Huber output error to the configured delta.
			OutputError = FMath::Clamp(OutputError, -GradientClippingValue, GradientClippingValue);
		}
		if (bHasWeights)
		{
			OutputError *= SampleWeights[SampleIdx];
		}
		if (OutputError == 0.0f)
		{
			continue; // Zero IS weight or error contributes no gradient; TD error remains recorded.
		}

		FMemory::Memzero(CachedErrors[OutputLayerIndex].GetData(), RawOutputSize * sizeof(float));
		const ENNActivationFunction OutputActivation = Activations[OutputLayerIndex - 1];
		if (bDuelingHead)
		{
			// Dueling-head Jacobian for an error carried only by Q[Action].
			// dL/dV = e ; dL/dA_j = e * (delta_{j,Action} - 1/N).
			const float InvActions = 1.0f / static_cast<float>(NumActionOutputs);
			CachedErrors[OutputLayerIndex][0] = OutputError * ActivateDerivative(CachedLayerInputs[OutputLayerIndex][0], OutputActivation);
			for (int32 a = 0; a < NumActionOutputs; ++a)
			{
				const float RawError = OutputError * (((a == Action) ? 1.0f : 0.0f) - InvActions);
				CachedErrors[OutputLayerIndex][a + 1] = RawError * ActivateDerivative(CachedLayerInputs[OutputLayerIndex][a + 1], OutputActivation);
			}
		}
		else
		{
			CachedErrors[OutputLayerIndex][Action] = OutputError * ActivateDerivative(CachedLayerInputs[OutputLayerIndex][Action], OutputActivation);
		}

		BackpropagateHiddenErrorsFromOutput();
		AccumulateGradientsFromCaches();
	}

	if (NumSkipped > 0)
	{
		UE_LOG(LogDeepRL, Warning, TEXT("TrainOnQBatch: %d/%d samples skipped (invalid state size, action index or non-finite values)."), NumSkipped, BatchCount);
	}
	if (NumSkipped == BatchCount)
	{
		return TDErrors; // No valid sample means no optimizer update.
	}

	ApplyAveragedGradients(BatchCount, LearningRate);

	return TDErrors;
}

TArray<float> UNeuralNetwork::ComputeInputGradient(const TArray<float>& Input, const TArray<float>& OutputGradient)
{
	TArray<float> InputGradient;
	if (Sizes.Num() < 2 || FlatWeights.IsEmpty() || FlatBiases.IsEmpty())
	{
		UE_LOG(LogDeepRL, Error, TEXT("ComputeInputGradient: Network not initialized."));
		return InputGradient;
	}
	if (bDuelingHead || bDistributional)
	{
		UE_LOG(LogDeepRL, Error, TEXT("ComputeInputGradient: Dueling and distributional heads are not supported."));
		return InputGradient;
	}
	if (Input.Num() != Sizes[0] || OutputGradient.Num() != Sizes.Last())
	{
		UE_LOG(LogDeepRL, Error, TEXT("ComputeInputGradient: Input or output-gradient size mismatch."));
		return InputGradient;
	}
	for (const float Value : Input)
	{
		if (!FMath::IsFinite(Value))
		{
			UE_LOG(LogDeepRL, Error, TEXT("ComputeInputGradient: Input contains NaN or Inf."));
			return InputGradient;
		}
	}
	for (const float Value : OutputGradient)
	{
		if (!FMath::IsFinite(Value))
		{
			UE_LOG(LogDeepRL, Error, TEXT("ComputeInputGradient: OutputGradient contains NaN or Inf."));
			return InputGradient;
		}
	}

	if (!bCacheInitialized)
	{
		InitializeCache();
	}
	ForwardIntoCaches(Input);

	const int32 OutputLayerIndex = NumLayers - 1;
	const ENNActivationFunction OutputActivation = Activations[OutputLayerIndex - 1];
	for (int32 Node = 0; Node < Sizes[OutputLayerIndex]; ++Node)
	{
		if (!FMath::IsFinite(CachedLayerOutputs[OutputLayerIndex][Node]))
		{
			UE_LOG(LogDeepRL, Error, TEXT("ComputeInputGradient: Forward pass produced NaN or Inf."));
			return TArray<float>();
		}
		CachedErrors[OutputLayerIndex][Node] = OutputGradient[Node]
			* ActivateDerivative(CachedLayerInputs[OutputLayerIndex][Node], OutputActivation);
	}

	BackpropagateHiddenErrorsFromOutput();
	InputGradient.SetNumUninitialized(Sizes[0]);
	for (int32 InputNode = 0; InputNode < Sizes[0]; ++InputNode)
	{
		float Gradient = 0.0f;
		for (int32 NextNode = 0; NextNode < Sizes[1]; ++NextNode)
		{
			Gradient += CachedErrors[1][NextNode] * GetWeight(0, NextNode, InputNode);
		}
		CachedErrors[0][InputNode] = Gradient;
		InputGradient[InputNode] = Gradient;
	}
	return InputGradient;
}

void UNeuralNetwork::TrainWithOutputGradientBatch(const TArray<TArray<float>>& Inputs,
	const TArray<TArray<float>>& OutputGradients, float LearningRate)
{
	if (Sizes.Num() < 2 || FlatWeights.IsEmpty() || FlatBiases.IsEmpty())
	{
		UE_LOG(LogDeepRL, Error, TEXT("TrainWithOutputGradientBatch: Network not initialized."));
		return;
	}
	if (bDuelingHead || bDistributional)
	{
		UE_LOG(LogDeepRL, Error, TEXT("TrainWithOutputGradientBatch: Dueling and distributional heads are not supported."));
		return;
	}
	if (Inputs.IsEmpty() || Inputs.Num() != OutputGradients.Num())
	{
		UE_LOG(LogDeepRL, Error, TEXT("TrainWithOutputGradientBatch: Batch arrays size mismatch."));
		return;
	}
	if (!FMath::IsFinite(LearningRate) || LearningRate <= 0.0f)
	{
		UE_LOG(LogDeepRL, Error, TEXT("TrainWithOutputGradientBatch: Learning rate must be finite and positive."));
		return;
	}

	if (bNoisy)
	{
		ResampleNoise();
	}
	if (!bCacheInitialized)
	{
		InitializeCache();
	}
	ResetGradientAccumulators();

	const int32 OutputLayerIndex = NumLayers - 1;
	const ENNActivationFunction OutputActivation = Activations[OutputLayerIndex - 1];
	int32 ValidCount = 0;
	for (int32 SampleIndex = 0; SampleIndex < Inputs.Num(); ++SampleIndex)
	{
		const TArray<float>& Input = Inputs[SampleIndex];
		const TArray<float>& Gradient = OutputGradients[SampleIndex];
		bool bValid = Input.Num() == Sizes[0] && Gradient.Num() == Sizes.Last();
		for (const float Value : Input)
		{
			bValid = bValid && FMath::IsFinite(Value);
		}
		for (const float Value : Gradient)
		{
			bValid = bValid && FMath::IsFinite(Value);
		}
		if (!bValid)
		{
			continue;
		}

		ForwardIntoCaches(Input);
		for (int32 Node = 0; Node < Sizes[OutputLayerIndex]; ++Node)
		{
			bValid = bValid && FMath::IsFinite(CachedLayerOutputs[OutputLayerIndex][Node]);
			// The supplied objective gradient applies theta += LR * gradient for ascent.
			CachedErrors[OutputLayerIndex][Node] = Gradient[Node]
				* ActivateDerivative(CachedLayerInputs[OutputLayerIndex][Node], OutputActivation);
		}
		if (!bValid)
		{
			continue;
		}
		BackpropagateHiddenErrorsFromOutput();
		AccumulateGradientsFromCaches();
		++ValidCount;
	}

	if (ValidCount == 0)
	{
		UE_LOG(LogDeepRL, Warning, TEXT("TrainWithOutputGradientBatch: No valid sample in batch."));
		return;
	}
	ApplyAveragedGradients(Inputs.Num(), LearningRate);
}

TArray<float> UNeuralNetwork::TrainRegressionBatch(const TArray<TArray<float>>& Inputs,
	const TArray<TArray<float>>& Targets, const TArray<float>& SampleWeights, float LearningRate)
{
	TArray<float> SampleErrors;
	if (Sizes.Num() < 2 || FlatWeights.IsEmpty() || FlatBiases.IsEmpty())
	{
		UE_LOG(LogDeepRL, Error, TEXT("TrainRegressionBatch: Network not initialized."));
		return SampleErrors;
	}
	if (bDuelingHead || bDistributional)
	{
		UE_LOG(LogDeepRL, Error, TEXT("TrainRegressionBatch: Dueling and distributional heads are not supported."));
		return SampleErrors;
	}
	if (Inputs.IsEmpty() || Inputs.Num() != Targets.Num()
		|| (!SampleWeights.IsEmpty() && SampleWeights.Num() != Inputs.Num()))
	{
		UE_LOG(LogDeepRL, Error, TEXT("TrainRegressionBatch: Batch arrays size mismatch."));
		return SampleErrors;
	}
	if (!FMath::IsFinite(LearningRate) || LearningRate <= 0.0f)
	{
		UE_LOG(LogDeepRL, Error, TEXT("TrainRegressionBatch: Learning rate must be finite and positive."));
		return SampleErrors;
	}

	if (bNoisy)
	{
		ResampleNoise();
	}
	if (!bCacheInitialized)
	{
		InitializeCache();
	}
	ResetGradientAccumulators();
	SampleErrors.SetNumZeroed(Inputs.Num());

	const int32 OutputLayerIndex = NumLayers - 1;
	const ENNActivationFunction OutputActivation = Activations[OutputLayerIndex - 1];
	int32 ValidCount = 0;
	for (int32 SampleIndex = 0; SampleIndex < Inputs.Num(); ++SampleIndex)
	{
		const TArray<float>& Input = Inputs[SampleIndex];
		const TArray<float>& Target = Targets[SampleIndex];
		const float Weight = SampleWeights.IsEmpty() ? 1.0f : SampleWeights[SampleIndex];
		bool bValid = Input.Num() == Sizes[0] && Target.Num() == Sizes.Last()
			&& FMath::IsFinite(Weight) && Weight >= 0.0f;
		for (const float Value : Input)
		{
			bValid = bValid && FMath::IsFinite(Value);
		}
		for (const float Value : Target)
		{
			bValid = bValid && FMath::IsFinite(Value);
		}
		if (!bValid)
		{
			continue;
		}

		ForwardIntoCaches(Input);
		for (int32 Node = 0; Node < Sizes[OutputLayerIndex]; ++Node)
		{
			const float Prediction = CachedLayerOutputs[OutputLayerIndex][Node];
			bValid = bValid && FMath::IsFinite(Prediction);
			const float Error = Target[Node] - Prediction;
			if (Node == 0)
			{
				SampleErrors[SampleIndex] = Error;
			}
			CachedErrors[OutputLayerIndex][Node] = Error * Weight
				* ActivateDerivative(CachedLayerInputs[OutputLayerIndex][Node], OutputActivation);
		}
		if (!bValid)
		{
			SampleErrors[SampleIndex] = 0.0f;
			continue;
		}
		BackpropagateHiddenErrorsFromOutput();
		AccumulateGradientsFromCaches();
		++ValidCount;
	}

	if (ValidCount == 0)
	{
		UE_LOG(LogDeepRL, Warning, TEXT("TrainRegressionBatch: No valid sample in batch."));
		return SampleErrors;
	}
	ApplyAveragedGradients(Inputs.Num(), LearningRate);
	return SampleErrors;
}

void UNeuralNetwork::ForwardIntoCaches(const TArray<float>& Input)
{
	FMemory::Memcpy(CachedLayerOutputs[0].GetData(), Input.GetData(), Input.Num() * sizeof(float));
	for (int32 i = 0; i < NumLayers - 1; ++i)
	{
		const int32 ToLayerSize = Sizes[i + 1];
		const int32 FromLayerSize = Sizes[i];
		const ENNActivationFunction CurrentActivationFunc = Activations[i];
		const TArray<float>& PrevOutput = CachedLayerOutputs[i];

		for (int32 toNode = 0; toNode < ToLayerSize; ++toNode)
		{
			float WeightedSum = 0.0f;
			for (int32 fromNode = 0; fromNode < FromLayerSize; ++fromNode)
			{
				WeightedSum += PrevOutput[fromNode] * GetWeight(i, toNode, fromNode);
			}
			WeightedSum += GetBias(i, toNode);
			CachedLayerInputs[i + 1][toNode] = WeightedSum;
			CachedLayerOutputs[i + 1][toNode] = Activate(WeightedSum, CurrentActivationFunc);
		}
	}
}

void UNeuralNetwork::BackpropagateHiddenErrorsFromOutput()
{
	for (int32 i = NumLayers - 2; i >= 1; --i)
	{
		const int32 CurrentLayerSize = Sizes[i];
		const int32 NextLayerSize = Sizes[i + 1];
		const TArray<float>& NextErrors = CachedErrors[i + 1];

		for (int32 node = 0; node < CurrentLayerSize; ++node)
		{
			float ErrorSum = 0.0f;
			for (int32 nextNode = 0; nextNode < NextLayerSize; ++nextNode)
			{
				ErrorSum += NextErrors[nextNode] * GetWeight(i, nextNode, node);
			}
			const float Derivative = ActivateDerivative(CachedLayerInputs[i][node], Activations[i - 1]);
			CachedErrors[i][node] = ErrorSum * Derivative;
		}
	}
}

void UNeuralNetwork::ResetGradientAccumulators()
{
	// Reset gradient buffers because SetNumZeroed does not clear already-sized arrays.
	if (GradAccumWeights.Num() != FlatWeights.Num())
	{
		GradAccumWeights.SetNumZeroed(FlatWeights.Num());
	}
	else
	{
		FMemory::Memzero(GradAccumWeights.GetData(), GradAccumWeights.Num() * sizeof(float));
	}
	if (GradAccumBiases.Num() != FlatBiases.Num())
	{
		GradAccumBiases.SetNumZeroed(FlatBiases.Num());
	}
	else
	{
		FMemory::Memzero(GradAccumBiases.GetData(), GradAccumBiases.Num() * sizeof(float));
	}
	if (bNoisy)
	{
		if (GradAccumNoisySigmaWeights.Num() != NoisySigmaWeights.Num())
		{
			GradAccumNoisySigmaWeights.SetNumZeroed(NoisySigmaWeights.Num());
		}
		else
		{
			FMemory::Memzero(GradAccumNoisySigmaWeights.GetData(), GradAccumNoisySigmaWeights.Num() * sizeof(float));
		}
		if (GradAccumNoisySigmaBiases.Num() != NoisySigmaBiases.Num())
		{
			GradAccumNoisySigmaBiases.SetNumZeroed(NoisySigmaBiases.Num());
		}
		else
		{
			FMemory::Memzero(GradAccumNoisySigmaBiases.GetData(), GradAccumNoisySigmaBiases.Num() * sizeof(float));
		}
	}
}

void UNeuralNetwork::AccumulateGradientsFromCaches()
{
	for (int32 i = 0; i < NumLayers - 1; ++i)
	{
		const int32 FromLayerSize = Sizes[i];
		const int32 ToLayerSize = Sizes[i + 1];
		const TArray<float>& LayerError = CachedErrors[i + 1];
		const TArray<float>& PrevLayerOutput = CachedLayerOutputs[i];

		for (int32 toNode = 0; toNode < ToLayerSize; ++toNode)
		{
			const float NodeError = LayerError[toNode];
			if (NodeError == 0.0f)
			{
				continue; // Skip zero-error output rows.
			}
			const int32 RowBase = GetWeightIndex(i, toNode, 0);
			for (int32 fromNode = 0; fromNode < FromLayerSize; ++fromNode)
			{
				const float EffectiveGradient = NodeError * PrevLayerOutput[fromNode];
				GradAccumWeights[RowBase + fromNode] += EffectiveGradient;
				if (bNoisy)
				{
					// Sigma gradients reuse the exact noise from the current forward pass.
					GradAccumNoisySigmaWeights[RowBase + fromNode] += EffectiveGradient
						* NoiseInputPerLayer[i][fromNode] * NoiseOutputPerLayer[i][toNode];
				}
			}
			const int32 BiasIdx = GetBiasIndex(i, toNode);
			GradAccumBiases[BiasIdx] += NodeError;
			if (bNoisy)
			{
				GradAccumNoisySigmaBiases[BiasIdx] += NodeError * NoiseOutputPerLayer[i][toNode];
			}
		}
	}
}

void UNeuralNetwork::ApplyAveragedGradients(int32 BatchCount, float LearningRate)
{
	// Apply one optimizer update divided by the submitted batch size. Invalid samples contribute
	// zero gradients but remain in the denominator, preserving DQN/PER mini-batch semantics.
	const float InvBatch = 1.0f / static_cast<float>(BatchCount);
	for (int32 WeightIdx = 0; WeightIdx < FlatWeights.Num(); ++WeightIdx)
	{
		const float Gradient = ClipGradient(GradAccumWeights[WeightIdx] * InvBatch);
		ApplyOptimizerUpdate(FlatWeights, MomentumWeights, VelocityWeights, WeightIdx, Gradient, LearningRate);
		if (bNoisy)
		{
			const float SigmaGradient = ClipGradient(GradAccumNoisySigmaWeights[WeightIdx] * InvBatch);
			ApplyOptimizerUpdate(NoisySigmaWeights, MomentumNoisySigmaWeights, VelocityNoisySigmaWeights,
				WeightIdx, SigmaGradient, LearningRate);
		}
	}
	for (int32 BiasIdx = 0; BiasIdx < FlatBiases.Num(); ++BiasIdx)
	{
		const float Gradient = ClipGradient(GradAccumBiases[BiasIdx] * InvBatch);
		ApplyOptimizerUpdate(FlatBiases, MomentumBiases, VelocityBiases, BiasIdx, Gradient, LearningRate);
		if (bNoisy)
		{
			const float SigmaGradient = ClipGradient(GradAccumNoisySigmaBiases[BiasIdx] * InvBatch);
			ApplyOptimizerUpdate(NoisySigmaBiases, MomentumNoisySigmaBiases, VelocityNoisySigmaBiases,
				BiasIdx, SigmaGradient, LearningRate);
		}
	}
	OptimizerStep++;
}

bool UNeuralNetwork::PredictDistributions(const TArray<float>& Input, TArray<float>& OutFlatProbabilities)
{
	OutFlatProbabilities.Empty();
	if (!bDistributional)
	{
		UE_LOG(LogDeepRL, Error, TEXT("PredictDistributions: Network is not distributional."));
		return false;
	}
	if (Sizes.Num() == 0 || FlatWeights.IsEmpty() || FlatBiases.IsEmpty())
	{
		UE_LOG(LogDeepRL, Error, TEXT("PredictDistributions: Network not initialized. Call CreateNeuralNetwork first."));
		return false;
	}
	if (Input.Num() != Sizes[0])
	{
		UE_LOG(LogDeepRL, Error, TEXT("PredictDistributions: Input size mismatch. Expected %d, Got %d"), Sizes[0], Input.Num());
		return false;
	}
	for (const float& Val : Input)
	{
		if (!FMath::IsFinite(Val))
		{
			UE_LOG(LogDeepRL, Error, TEXT("PredictDistributions: Input contains NaN or Inf value!"));
			return false;
		}
	}

	if (!bCacheInitialized) InitializeCache();
	ForwardIntoCaches(Input);

	const TArray<float>& RawOutputs = CachedLayerOutputs[NumLayers - 1];
	for (const float& Val : RawOutputs)
	{
		if (!FMath::IsFinite(Val))
		{
			UE_LOG(LogDeepRL, Error, TEXT("PredictDistributions: Non-finite network output."));
			return false;
		}
	}

	const int32 NumActions = GetOutputLayerSize();
	OutFlatProbabilities.SetNumUninitialized(NumActions * NumAtoms);
	TArray<float> Logits;
	TArray<float> Probabilities;
	for (int32 a = 0; a < NumActions; ++a)
	{
		ComputeActionLogits(RawOutputs, a, Logits);
		StableSoftmax(Logits, Probabilities);
		FMemory::Memcpy(OutFlatProbabilities.GetData() + a * NumAtoms, Probabilities.GetData(), NumAtoms * sizeof(float));
	}
	return true;
}

TArray<float> UNeuralNetwork::TrainOnDistributionalQBatch(const TArray<TArray<float>>& States, const TArray<int32>& Actions, const TArray<TArray<float>>& TargetDistributions, const TArray<float>& SampleWeights, float LearningRate)
{
	TArray<float> KLDivergences;

	if (!bDistributional)
	{
		UE_LOG(LogDeepRL, Error, TEXT("TrainOnDistributionalQBatch: Network is not distributional. Use TrainOnQBatch instead."));
		return KLDivergences;
	}
	if (Sizes.Num() == 0 || FlatWeights.IsEmpty() || FlatBiases.IsEmpty())
	{
		UE_LOG(LogDeepRL, Error, TEXT("TrainOnDistributionalQBatch: Network not initialized. Call CreateNeuralNetwork first."));
		return KLDivergences;
	}
	const int32 BatchCount = States.Num();
	if (BatchCount == 0 || Actions.Num() != BatchCount || TargetDistributions.Num() != BatchCount)
	{
		UE_LOG(LogDeepRL, Error, TEXT("TrainOnDistributionalQBatch: Batch arrays size mismatch (States=%d, Actions=%d, Targets=%d)."),
			States.Num(), Actions.Num(), TargetDistributions.Num());
		return KLDivergences;
	}
	const bool bHasWeights = SampleWeights.Num() > 0;
	if (bHasWeights && SampleWeights.Num() != BatchCount)
	{
		UE_LOG(LogDeepRL, Error, TEXT("TrainOnDistributionalQBatch: SampleWeights size mismatch (%d vs %d)."), SampleWeights.Num(), BatchCount);
		return KLDivergences;
	}
	if (LearningRate <= 0.0f)
	{
		UE_LOG(LogDeepRL, Error, TEXT("TrainOnDistributionalQBatch: Learning rate must be positive."));
		return KLDivergences;
	}

	if (bNoisy)
	{
		// Share one noise draw across all forward/backward passes in the mini-batch.
		ResampleNoise();
	}

	if (!bCacheInitialized) InitializeCache();
	ResetGradientAccumulators();

	KLDivergences.SetNumZeroed(BatchCount);
	const int32 OutputLayerIndex = NumLayers - 1;
	const int32 RawOutputSize = Sizes[OutputLayerIndex];
	const int32 NumActionOutputs = GetOutputLayerSize();
	const int32 InputSize = Sizes[0];
	int32 NumSkipped = 0;

	TArray<float> Logits;
	TArray<float> Probabilities;

	for (int32 SampleIdx = 0; SampleIdx < BatchCount; ++SampleIdx)
	{
		const TArray<float>& Input = States[SampleIdx];
		const int32 Action = Actions[SampleIdx];
		const TArray<float>& TargetDistribution = TargetDistributions[SampleIdx];

		bool bValid = Input.Num() == InputSize && Action >= 0 && Action < NumActionOutputs && TargetDistribution.Num() == NumAtoms;
		if (bValid)
		{
			for (const float& Val : Input)
			{
				if (!FMath::IsFinite(Val))
				{
					bValid = false;
					break;
				}
			}
		}
		if (bValid)
		{
			for (const float& Probability : TargetDistribution)
			{
				if (!FMath::IsFinite(Probability) || Probability < 0.0f)
				{
					bValid = false;
					break;
				}
			}
		}
		if (!bValid)
		{
			NumSkipped++;
			continue;
		}

		ForwardIntoCaches(Input);

		// Predict only the selected action distribution; other actions receive no gradient.
		ComputeActionLogits(CachedLayerOutputs[OutputLayerIndex], Action, Logits);
		StableSoftmax(Logits, Probabilities);

		// Report unweighted KL(m||p) as the Rainbow-style PER priority proxy.
		float KLDivergence = 0.0f;
		for (int32 i = 0; i < NumAtoms; ++i)
		{
			if (TargetDistribution[i] > 0.0f)
			{
				KLDivergence += TargetDistribution[i] * (FMath::Loge(TargetDistribution[i]) - FMath::Loge(FMath::Max(Probabilities[i], 1.e-8f)));
			}
		}
		KLDivergences[SampleIdx] = FMath::Max(KLDivergence, 0.0f);
		if (FRLTrainingDiagnosticsScope* Trace = FRLTrainingDiagnosticsScope::Current())
		{
			Trace->ObserveDistribution(SampleIdx, Probabilities, TargetDistribution, AtomSupport,
				KLDivergences[SampleIdx], bHasWeights ? SampleWeights[SampleIdx] : 1.0f);
		}

		const float Weight = bHasWeights ? SampleWeights[SampleIdx] : 1.0f;
		if (Weight == 0.0f)
		{
			continue; // A neutralized sample reports KL but accumulates no gradient.
		}

		// Softmax cross-entropy gradient in the codebase's target-minus-output convention.
		// CachedErrors = -dL/dlogit = m - p; the softmax Jacobian is already included.
		FMemory::Memzero(CachedErrors[OutputLayerIndex].GetData(), RawOutputSize * sizeof(float));
		const ENNActivationFunction OutputActivation = Activations[OutputLayerIndex - 1];
		if (bDuelingHead)
		{
			// Apply the Dueling Jacobian independently for each atom.
			const float InvActions = 1.0f / static_cast<float>(NumActionOutputs);
			for (int32 i = 0; i < NumAtoms; ++i)
			{
				const float LogitError = Weight * (TargetDistribution[i] - Probabilities[i]);
				CachedErrors[OutputLayerIndex][i] = LogitError * ActivateDerivative(CachedLayerInputs[OutputLayerIndex][i], OutputActivation);
				for (int32 a = 0; a < NumActionOutputs; ++a)
				{
					const float RawError = LogitError * (((a == Action) ? 1.0f : 0.0f) - InvActions);
					const int32 RawIdx = NumAtoms + a * NumAtoms + i;
					CachedErrors[OutputLayerIndex][RawIdx] = RawError * ActivateDerivative(CachedLayerInputs[OutputLayerIndex][RawIdx], OutputActivation);
				}
			}
		}
		else
		{
			const int32 Base = Action * NumAtoms;
			for (int32 i = 0; i < NumAtoms; ++i)
			{
				const float LogitError = Weight * (TargetDistribution[i] - Probabilities[i]);
				CachedErrors[OutputLayerIndex][Base + i] = LogitError * ActivateDerivative(CachedLayerInputs[OutputLayerIndex][Base + i], OutputActivation);
			}
		}

		BackpropagateHiddenErrorsFromOutput();
		AccumulateGradientsFromCaches();
	}

	if (NumSkipped > 0)
	{
		UE_LOG(LogDeepRL, Warning, TEXT("TrainOnDistributionalQBatch: %d/%d samples skipped (invalid state, action or target distribution)."), NumSkipped, BatchCount);
	}
	if (NumSkipped == BatchCount)
	{
		return KLDivergences; // No valid sample means no optimizer update.
	}

	ApplyAveragedGradients(BatchCount, LearningRate);

	return KLDivergences;
}

// --- Blueprint Callable Implementations ---

void UNeuralNetwork::CreateNeuralNetwork(int32 NumberOfLayers, const TArray<int32>& LayerSizes, const TArray<ENNActivationFunction>& ActivationFunctions, ENNOptimizer OptimizerType, ENNWeightInit WeightInitType, ENNLossType InLossType, float ClippingValue)
{
	CreateNeuralNetworkEx(NumberOfLayers, LayerSizes, ActivationFunctions, OptimizerType, WeightInitType, InLossType, ClippingValue, /*bInDuelingHead*/ false);
}

void UNeuralNetwork::CreateNeuralNetworkEx(int32 NumberOfLayers, const TArray<int32>& LayerSizes, const TArray<ENNActivationFunction>& ActivationFunctions, ENNOptimizer OptimizerType, ENNWeightInit WeightInitType, ENNLossType InLossType, float ClippingValue, bool bInDuelingHead)
{
	CreateNeuralNetworkEx(NumberOfLayers, LayerSizes, ActivationFunctions, OptimizerType, WeightInitType,
		InLossType, ClippingValue, bInDuelingHead, /*bInNoisy*/ false, /*InNoisySigma0*/ 0.5f);
}

void UNeuralNetwork::CreateNeuralNetworkEx(int32 NumberOfLayers, const TArray<int32>& LayerSizes, const TArray<ENNActivationFunction>& ActivationFunctions, ENNOptimizer OptimizerType, ENNWeightInit WeightInitType, ENNLossType InLossType, float ClippingValue, bool bInDuelingHead, bool bInNoisy, float InNoisySigma0, bool bInDistributional, int32 InNumAtoms, float InVMin, float InVMax)
{
	if (NumberOfLayers < 2)
	{
		UE_LOG(LogDeepRL, Error, TEXT("CreateNeuralNetwork: Must have at least 2 layers (input and output)."));
		return;
	}
	if (LayerSizes.Num() != NumberOfLayers)
	{
		UE_LOG(LogDeepRL, Error, TEXT("CreateNeuralNetwork: LayerSizes array length (%d) does not match NumberOfLayers (%d)."), LayerSizes.Num(), NumberOfLayers);
		return;
	}
	if (ActivationFunctions.Num() != NumberOfLayers - 1)
	{
		UE_LOG(LogDeepRL, Error, TEXT("CreateNeuralNetwork: ActivationFunctions array length (%d) must be NumberOfLayers - 1 (%d)."), ActivationFunctions.Num(), NumberOfLayers - 1);
		return;
	}
	for (const int32 LayerSize : LayerSizes)
	{
		if (LayerSize <= 0)
		{
			UE_LOG(LogDeepRL, Error, TEXT("CreateNeuralNetwork: Every layer size must be positive."));
			return;
		}
	}

	if (InLossType != ENNLossType::No_clipping && (!FMath::IsFinite(ClippingValue) || ClippingValue <= 0.0f))
	{
		// Non-positive clipping would cancel every gradient.
		UE_LOG(LogDeepRL, Warning, TEXT("CreateNeuralNetwork: ClippingValue must be positive when clipping or Huber loss is enabled. Got %f, falling back to 1.0."), ClippingValue);
		ClippingValue = 1.0f;
	}
	if (bInNoisy && (!FMath::IsFinite(InNoisySigma0) || InNoisySigma0 < 0.0f))
	{
		UE_LOG(LogDeepRL, Warning, TEXT("CreateNeuralNetworkEx: NoisySigma0 must be finite and non-negative. Got %f, falling back to 0.5."), InNoisySigma0);
		InNoisySigma0 = 0.5f;
	}
	if (bInDistributional)
	{
		if (InNumAtoms < 2 || InNumAtoms > 501)
		{
			UE_LOG(LogDeepRL, Warning, TEXT("CreateNeuralNetworkEx: NumAtoms must be in [2, 501]. Got %d, clamping."), InNumAtoms);
			InNumAtoms = FMath::Clamp(InNumAtoms, 2, 501);
		}
		if (!FMath::IsFinite(InVMin) || !FMath::IsFinite(InVMax) || InVMax <= InVMin)
		{
			UE_LOG(LogDeepRL, Warning, TEXT("CreateNeuralNetworkEx: Invalid distributional support [%f, %f]. Falling back to [-10, 10]."), InVMin, InVMax);
			InVMin = -10.0f;
			InVMax = 10.0f;
		}
	}

	NumLayers = NumberOfLayers;
	Sizes = LayerSizes;
	Activations = ActivationFunctions;
	Optimizer = OptimizerType;
	WeightInitialization = WeightInitType;
	LossType = InLossType;
	GradientClippingValue = ClippingValue;
	bDuelingHead = bInDuelingHead;
	bNoisy = bInNoisy;
	NoisySigma0 = bNoisy ? InNoisySigma0 : 0.5f;
	bDistributional = bInDistributional;
	NumAtoms = bDistributional ? InNumAtoms : 51;
	DistVMin = bDistributional ? InVMin : -10.0f;
	DistVMax = bDistributional ? InVMax : 10.0f;
	AtomSupport.Empty();

	if (bDistributional)
	{
		// The internal output layer stores NumAtoms logits per action.
		// Dueling adds one NumAtoms value block combined per atom.
		const int32 NumActions = Sizes.Last();
		Sizes.Last() = (NumActions + (bDuelingHead ? 1 : 0)) * NumAtoms;
		BuildAtomSupport();

		// Logits remain unbounded because softmax belongs to the head, not the activation.
		if (Activations.Last() != ENNActivationFunction::Linear)
		{
			UE_LOG(LogDeepRL, Warning, TEXT("CreateNeuralNetworkEx: Distributional head requires a Linear output activation (logits). Overriding the provided output activation."));
			Activations.Last() = ENNActivationFunction::Linear;
		}
	}
	else if (bDuelingHead)
	{
		// The internal output layer stores V plus one advantage per action.
		Sizes.Last() += 1;

		// Value and advantages must be linear because combined Q-targets are unbounded.
		if (Activations.Last() != ENNActivationFunction::Linear)
		{
			UE_LOG(LogDeepRL, Warning, TEXT("CreateNeuralNetworkEx: Dueling head requires a Linear output activation. Overriding the provided output activation."));
			Activations.Last() = ENNActivationFunction::Linear;
		}
	}

	InitializeNetwork();
	if (NumLayers == 0)
	{
		return;
	}

	UE_LOG(LogDeepRL, Log, TEXT("Neural Network Created: %d layers, Sizes: %s%s%s%s"), NumLayers,
		*FString::JoinBy(Sizes, TEXT(", "), [](int32 Size){ return FString::FromInt(Size); }),
		bDuelingHead ? TEXT(" (dueling head)") : TEXT(""),
		bNoisy ? *FString::Printf(TEXT(" (factorized noisy, sigma0=%.3f)"), NoisySigma0) : TEXT(""),
		bDistributional ? *FString::Printf(TEXT(" (distributional C51: %d atoms on [%.2f, %.2f])"), NumAtoms, DistVMin, DistVMax) : TEXT(""));

	// Preallocate caches to avoid repeated training allocations.
	InitializeCache();
}

TArray<float> UNeuralNetwork::CombineDuelingHead(const TArray<float>& RawOutputs) const
{
	// RawOutputs = [V, A_1, ..., A_N] -> Q(a) = V + A(a) - mean(A).
	// Mean centering makes the decomposition identifiable.
	const int32 NumActions = RawOutputs.Num() - 1;
	TArray<float> QValues;
	if (NumActions <= 0)
	{
		return QValues;
	}

	float MeanAdvantage = 0.0f;
	for (int32 a = 0; a < NumActions; ++a)
	{
		MeanAdvantage += RawOutputs[a + 1];
	}
	MeanAdvantage /= static_cast<float>(NumActions);

	QValues.SetNumUninitialized(NumActions);
	for (int32 a = 0; a < NumActions; ++a)
	{
		QValues[a] = RawOutputs[0] + RawOutputs[a + 1] - MeanAdvantage;
	}
	return QValues;
}

void UNeuralNetwork::BuildAtomSupport()
{
	AtomSupport.Empty();
	if (!bDistributional || NumAtoms < 2)
	{
		return;
	}
	const float DeltaZ = (DistVMax - DistVMin) / static_cast<float>(NumAtoms - 1);
	AtomSupport.SetNumUninitialized(NumAtoms);
	for (int32 i = 0; i < NumAtoms; ++i)
	{
		AtomSupport[i] = DistVMin + DeltaZ * static_cast<float>(i);
	}
}

void UNeuralNetwork::ComputeActionLogits(const TArray<float>& RawOutputs, int32 Action, TArray<float>& OutLogits) const
{
	// Without Dueling: logit(a,i) = raw[a*K + i].
	// Dueling combines value and mean-centered advantages independently per atom.
	OutLogits.SetNumUninitialized(NumAtoms);
	if (!bDuelingHead)
	{
		const int32 Base = Action * NumAtoms;
		for (int32 i = 0; i < NumAtoms; ++i)
		{
			OutLogits[i] = RawOutputs[Base + i];
		}
		return;
	}

	const int32 NumActions = (RawOutputs.Num() / NumAtoms) - 1;
	for (int32 i = 0; i < NumAtoms; ++i)
	{
		float MeanAdvantage = 0.0f;
		for (int32 a = 0; a < NumActions; ++a)
		{
			MeanAdvantage += RawOutputs[NumAtoms + a * NumAtoms + i];
		}
		MeanAdvantage /= static_cast<float>(NumActions);
		OutLogits[i] = RawOutputs[i] + RawOutputs[NumAtoms + Action * NumAtoms + i] - MeanAdvantage;
	}
}

void UNeuralNetwork::StableSoftmax(const TArray<float>& Logits, TArray<float>& OutProbabilities)
{
	OutProbabilities.SetNumUninitialized(Logits.Num());
	if (Logits.IsEmpty())
	{
		return;
	}

	// Subtract the maximum before exponentiation to prevent overflow.
	float MaxLogit = Logits[0];
	for (int32 i = 1; i < Logits.Num(); ++i)
	{
		MaxLogit = FMath::Max(MaxLogit, Logits[i]);
	}
	float Sum = 0.0f;
	for (int32 i = 0; i < Logits.Num(); ++i)
	{
		const float Exponential = FMath::Exp(Logits[i] - MaxLogit);
		OutProbabilities[i] = Exponential;
		Sum += Exponential;
	}
	const float InvSum = (Sum > 0.0f) ? 1.0f / Sum : 0.0f;
	for (float& Probability : OutProbabilities)
	{
		Probability *= InvSum;
	}
}

TArray<float> UNeuralNetwork::CombineDistributionalHead(const TArray<float>& RawOutputs) const
{
	// Q(a) is the expected value of the categorical return distribution.
	TArray<float> QValues;
	const int32 NumActions = GetOutputLayerSize();
	if (NumActions <= 0 || AtomSupport.Num() != NumAtoms)
	{
		return QValues;
	}

	QValues.SetNumUninitialized(NumActions);
	TArray<float> Logits;
	TArray<float> Probabilities;
	for (int32 a = 0; a < NumActions; ++a)
	{
		ComputeActionLogits(RawOutputs, a, Logits);
		StableSoftmax(Logits, Probabilities);
		float ExpectedReturn = 0.0f;
		for (int32 i = 0; i < NumAtoms; ++i)
		{
			ExpectedReturn += AtomSupport[i] * Probabilities[i];
		}
		QValues[a] = ExpectedReturn;
	}
	return QValues;
}

void UNeuralNetwork::TrainModelFullDataset(const TArray<float>& AllInputData, const TArray<float>& AllExpectedOutput, int32 NumberOfSamples, float LearningRate, int32 Epochs)
{
    if (NumLayers == 0)
    {
        UE_LOG(LogDeepRL, Error, TEXT("TrainModelFullDataset: Network not created. Call CreateNeuralNetwork first."));
        return;
    }
	if (bDistributional)
	{
		UE_LOG(LogDeepRL, Error, TEXT("TrainModelFullDataset: Distributional (C51) networks cannot be trained with scalar targets."));
		return;
	}

	int32 InputSize = Sizes[0];
	int32 OutputSize = GetOutputLayerSize(); // Output size as seen from outside (the Dueling head is transparent)

	if (AllInputData.Num() != NumberOfSamples * InputSize)
	{
		UE_LOG(LogDeepRL, Error, TEXT("TrainModelFullDataset: Input data size mismatch. Expected %d * %d = %d, Got %d"),
			NumberOfSamples, InputSize, NumberOfSamples * InputSize, AllInputData.Num());
		return;
	}
	if (AllExpectedOutput.Num() != NumberOfSamples * OutputSize)
	{
		UE_LOG(LogDeepRL, Error, TEXT("TrainModelFullDataset: Output data size mismatch. Expected %d * %d = %d, Got %d"),
			NumberOfSamples, OutputSize, NumberOfSamples * OutputSize, AllExpectedOutput.Num());
		return;
	}
	if (Epochs <= 0)
    {
        UE_LOG(LogDeepRL, Warning, TEXT("TrainModelFullDataset: Number of epochs must be positive."));
        return;
    }
    if (LearningRate <= 0.0f)
    {
         UE_LOG(LogDeepRL, Warning, TEXT("TrainModelFullDataset: Learning rate must be positive."));
        return;
    }

	UE_LOG(LogDeepRL, Log, TEXT("Starting Training: %d Samples, %d Epochs, LR=%.4f"), NumberOfSamples, Epochs, LearningRate);

	for (int32 Epoch = 0; Epoch < Epochs; ++Epoch)
	{
		// In full dataset SGD (Batch Gradient Descent technically if not shuffling),
        // we process all samples before updating.
        // However, the current Backpropagate updates weights immediately.
        // To do true BGD, we'd need to accumulate gradients.
        // For now, this acts like online SGD across the whole dataset per epoch.

        // Consider adding shuffling for true SGD if needed.
        // TArray<int32> SampleIndices;
        // SampleIndices.Reserve(NumberOfSamples);
        // for(int32 i = 0; i < NumberOfSamples; ++i) SampleIndices.Add(i);
        // SampleIndices.Sort([](const int32& A, const int32& B){ return FMath::FRand() < 0.5f; });

		for (int32 i = 0; i < NumberOfSamples; ++i)
		{
            // int32 SampleIndex = SampleIndices[i]; // Use if shuffling
            int32 SampleIndex = i;

			// Extract the input and output for the current sample
			TArray<float> CurrentInput;
			TArray<float> CurrentOutput;
			CurrentInput.Append(AllInputData.GetData() + SampleIndex * InputSize, InputSize);
			CurrentOutput.Append(AllExpectedOutput.GetData() + SampleIndex * OutputSize, OutputSize);

			// Perform backpropagation for this sample
			Backpropagate(CurrentInput, CurrentOutput, LearningRate);
		}

		// Optional: Calculate and log loss for the epoch
		if ((Epoch + 1) % 10 == 0 || Epoch == Epochs - 1) // Log every 10 epochs and the last one
        {
            float TotalLoss = 0.0f;
            for (int32 i = 0; i < NumberOfSamples; ++i)
            {
                TArray<float> InputSample;
                TArray<float> TargetSample;
                InputSample.Append(AllInputData.GetData() + i * InputSize, InputSize);
                TargetSample.Append(AllExpectedOutput.GetData() + i * OutputSize, OutputSize);

                TArray<float> Prediction = FeedForward(InputSample);
                if(Prediction.Num() == TargetSample.Num())
                {
                    for(int j=0; j<Prediction.Num(); ++j)
                    {
                        TotalLoss += FMath::Pow(TargetSample[j] - Prediction[j], 2.0f);
                    }
                }
            }
            float MeanSquaredError = (NumberOfSamples > 0) ? TotalLoss / (NumberOfSamples * OutputSize) : 0.0f;
            UE_LOG(LogDeepRL, Log, TEXT("Epoch %d/%d - MSE: %.6f"), Epoch + 1, Epochs, MeanSquaredError);
        }
	}

	UE_LOG(LogDeepRL, Log, TEXT("Training Finished."));
}

TArray<float> UNeuralNetwork::Predict(const TArray<float>& InputData)
{
	if (Sizes.Num() == 0)
	{
		UE_LOG(LogDeepRL, Error, TEXT("FeedForward: Network structure (Sizes) is empty. Call CreateNeuralNetwork first."));
		return TArray<float>();
	}
	if (InputData.Num() != Sizes[0])
	{
		UE_LOG(LogDeepRL, Error, TEXT("FeedForward: Input size mismatch. Expected %d, Got %d"), Sizes[0], InputData.Num());
		return TArray<float>();
	}
	if (FlatWeights.IsEmpty() || FlatBiases.IsEmpty())
	{
		UE_LOG(LogDeepRL, Error, TEXT("FeedForward: Network weights/biases not initialized. Call CreateNeuralNetwork first."));
		return TArray<float>();
	}
	for (const float Value : InputData)
	{
		if (!FMath::IsFinite(Value))
		{
			UE_LOG(LogDeepRL, Error, TEXT("FeedForward: Input contains NaN or Inf value!"));
			return TArray<float>();
		}
	}

	if (!bCacheInitialized)
	{
		InitializeCache();
	}
	ForwardIntoCaches(InputData);
	for (int32 LayerIndex = 1; LayerIndex < NumLayers; ++LayerIndex)
	{
		for (int32 NodeIndex = 0; NodeIndex < CachedLayerOutputs[LayerIndex].Num(); ++NodeIndex)
		{
			if (!FMath::IsFinite(CachedLayerOutputs[LayerIndex][NodeIndex]))
			{
				UE_LOG(LogDeepRL, Error, TEXT("FeedForward: NaN/Inf detected at layer %d, node %d"),
					LayerIndex, NodeIndex);
				return TArray<float>();
			}
		}
	}

	const TArray<float>& RawOutputs = CachedLayerOutputs[NumLayers - 1];
	if (bDistributional)
	{
		return CombineDistributionalHead(RawOutputs);
	}
	if (bDuelingHead)
	{
		return CombineDuelingHead(RawOutputs);
	}
	return RawOutputs;
}

// --- Persistence -----------------------------------------------------------------------------

// Unity builds merge anonymous namespaces across translation units, so the persistence helper
// lives in a uniquely named namespace with a prefixed name. Parsing, validation and the container
// writer live in IO/RLCheckpointFormat.cpp.
namespace RLNeuralNetworkPersistencePrivate
{
	/**
	 * Writes Bytes to "<FullPath>.tmp", checks the written size, then replaces FullPath.
	 * The temporary file is deleted on every failure, and FullPath is untouched unless the final
	 * replace step runs.
	 */
	bool RLWriteFileAtomically(const TArray<uint8>& Bytes, const FString& FullPath, FString& OutError)
	{
		IFileManager& FileManager = IFileManager::Get();
		const FString TemporaryPath = FullPath + TEXT(".tmp");
		if (!FFileHelper::SaveArrayToFile(Bytes, *TemporaryPath))
		{
			FileManager.Delete(*TemporaryPath, false, true, true);
			OutError = FString::Printf(TEXT("cannot write temporary file %s"), *TemporaryPath);
			return false;
		}
		if (FileManager.FileSize(*TemporaryPath) != static_cast<int64>(Bytes.Num()))
		{
			FileManager.Delete(*TemporaryPath, false, true, true);
			OutError = FString::Printf(TEXT("temporary file %s has an unexpected size"), *TemporaryPath);
			return false;
		}
		if (!FileManager.Move(*FullPath, *TemporaryPath, /*Replace*/ true, /*EvenIfReadOnly*/ false,
			/*Attributes*/ false, /*bDoNotRetryOrError*/ true))
		{
			FileManager.Delete(*TemporaryPath, false, true, true);
			OutError = FString::Printf(TEXT("cannot replace the target with %s"), *TemporaryPath);
			return false;
		}
		return true;
	}
}

bool UNeuralNetwork::SaveModel(const FString& FilePath)
{
	if (NumLayers == 0)
	{
		UE_LOG(LogDeepRL, Error, TEXT("SaveModel: Cannot save an uninitialized network."));
		return false;
	}

	FString FullPath;
	FString PathError;
	if (!RLPathPolicy::ResolveUnderRoot(RLPathPolicy::ERoot::SavedModels, FilePath, FullPath, PathError))
	{
		UE_LOG(LogDeepRL, Error, TEXT("SaveModel: Rejected path '%s' (%s)."), *FilePath, *PathError);
		return false;
	}

	// Ensure the directory exists
	FString Directory = FPaths::GetPath(FullPath);
	IPlatformFile& PlatformFile = FPlatformFileManager::Get().GetPlatformFile();
	if (!PlatformFile.DirectoryExists(*Directory))
	{
		if (!PlatformFile.CreateDirectoryTree(*Directory))
		{
			UE_LOG(LogDeepRL, Error, TEXT("SaveModel: Failed to create directory: %s"), *Directory);
			return false;
		}
	}

	// Format 7: a chunked container (see IO/RLCheckpointFormat.h). Runtime noise is never serialized.
	FRLNetworkCheckpointData Data;
	Data.FormatVersion = RLCheckpointFormat::CurrentVersion;
	Data.NumLayers = NumLayers;
	Data.Sizes = Sizes;
	Data.Activations = Activations;
	Data.Optimizer = Optimizer;
	Data.WeightInitialization = WeightInitialization;
	Data.LossType = LossType;
	Data.GradientClippingValue = GradientClippingValue;
	Data.bDuelingHead = bDuelingHead;
	Data.bNoisy = bNoisy;
	Data.NoisySigma0 = NoisySigma0;
	Data.bDistributional = bDistributional;
	Data.NumAtoms = NumAtoms;
	Data.DistVMin = DistVMin;
	Data.DistVMax = DistVMax;
	Data.FlatWeights = FlatWeights;
	Data.WeightOffsetsPerLayer = WeightOffsetsPerLayer;
	Data.FlatBiases = FlatBiases;
	Data.BiasOffsetsPerLayer = BiasOffsetsPerLayer;
	Data.MomentumWeights = MomentumWeights;
	Data.MomentumBiases = MomentumBiases;
	Data.VelocityWeights = VelocityWeights;
	Data.VelocityBiases = VelocityBiases;
	Data.OptimizerStep = OptimizerStep;
	Data.NoisySigmaWeights = NoisySigmaWeights;
	Data.NoisySigmaBiases = NoisySigmaBiases;
	Data.MomentumNoisySigmaWeights = MomentumNoisySigmaWeights;
	Data.MomentumNoisySigmaBiases = MomentumNoisySigmaBiases;
	Data.VelocityNoisySigmaWeights = VelocityNoisySigmaWeights;
	Data.VelocityNoisySigmaBiases = VelocityNoisySigmaBiases;

	TArray<uint8> Bytes;
	FString WriteError;
	if (!RLCheckpointFormat::WriteContainer(Data, ERLNetworkKind::Dense, Bytes, WriteError))
	{
		UE_LOG(LogDeepRL, Error, TEXT("SaveModel: Cannot serialize the network (%s)."), *WriteError);
		return false;
	}

	// Write "<target>.tmp" first and replace the target only once that file is complete, so a
	// failed or interrupted save never truncates the previous checkpoint.
	if (!RLNeuralNetworkPersistencePrivate::RLWriteFileAtomically(Bytes, FullPath, WriteError))
	{
		UE_LOG(LogDeepRL, Error, TEXT("SaveModel: Failed to save file to: %s (%s)"), *FullPath, *WriteError);
		return false;
	}
	UE_LOG(LogDeepRL, Log, TEXT("Model saved successfully to: %s"), *FullPath);
	return true;
}

bool UNeuralNetwork::LoadModel(const FString& FilePath)
{
	// Every check below runs on local data. The network members change only in the final commit
	// block, so any failure leaves this object exactly as it was before the call.
	FString FullPath;
	FString PathError;
	if (!RLPathPolicy::ResolveUnderRoot(RLPathPolicy::ERoot::SavedModels, FilePath, FullPath, PathError))
	{
		UE_LOG(LogDeepRL, Error, TEXT("LoadModel: Rejected path '%s' (%s)."), *FilePath, *PathError);
		return false;
	}

	// A crash during the final replace step of SaveModel can leave only the complete temporary
	// file. Use it only when the target itself is missing; it goes through the same validation
	// and is neither renamed nor deleted.
	if (!IFileManager::Get().FileExists(*FullPath) && IFileManager::Get().FileExists(*(FullPath + TEXT(".tmp"))))
	{
		UE_LOG(LogDeepRL, Warning, TEXT("LoadModel: %s is missing; trying the temporary file left by an interrupted save."), *FullPath);
		FullPath += TEXT(".tmp");
	}

	TArray<uint8> BinaryData;
	if (!FFileHelper::LoadFileToArray(BinaryData, *FullPath))
	{
		UE_LOG(LogDeepRL, Error, TEXT("LoadModel: Failed to load file: %s"), *FullPath);
		return false;
	}

	if (BinaryData.Num() == 0)
	{
		UE_LOG(LogDeepRL, Error, TEXT("LoadModel: File is empty: %s"), *FullPath);
		return false;
	}

	// Formats 1 to 7 share the validation and the commit below.
	FRLNetworkCheckpointData Candidate;
	FString Error;
	if (!RLCheckpointFormat::Parse(BinaryData, Candidate, Error))
	{
		UE_LOG(LogDeepRL, Error, TEXT("LoadModel: %s File: %s"), *Error, *FullPath);
		return false;
	}

	// --- Commit: nothing below can fail ---------------------------------------------------------
	NumLayers = Candidate.NumLayers;
	Sizes = MoveTemp(Candidate.Sizes);
	Activations = MoveTemp(Candidate.Activations);
	Optimizer = Candidate.Optimizer;
	WeightInitialization = Candidate.WeightInitialization;
	LossType = Candidate.LossType;
	GradientClippingValue = Candidate.GradientClippingValue;
	bDuelingHead = Candidate.bDuelingHead;
	bNoisy = Candidate.bNoisy;
	NoisySigma0 = Candidate.NoisySigma0;
	bDistributional = Candidate.bDistributional;
	NumAtoms = Candidate.NumAtoms;
	DistVMin = Candidate.DistVMin;
	DistVMax = Candidate.DistVMax;
	FlatWeights = MoveTemp(Candidate.FlatWeights);
	WeightOffsetsPerLayer = MoveTemp(Candidate.WeightOffsetsPerLayer);
	FlatBiases = MoveTemp(Candidate.FlatBiases);
	BiasOffsetsPerLayer = MoveTemp(Candidate.BiasOffsetsPerLayer);
	MomentumWeights = MoveTemp(Candidate.MomentumWeights);
	MomentumBiases = MoveTemp(Candidate.MomentumBiases);
	VelocityWeights = MoveTemp(Candidate.VelocityWeights);
	VelocityBiases = MoveTemp(Candidate.VelocityBiases);
	OptimizerStep = Candidate.OptimizerStep;
	NoisySigmaWeights = MoveTemp(Candidate.NoisySigmaWeights);
	NoisySigmaBiases = MoveTemp(Candidate.NoisySigmaBiases);
	MomentumNoisySigmaWeights = MoveTemp(Candidate.MomentumNoisySigmaWeights);
	MomentumNoisySigmaBiases = MoveTemp(Candidate.MomentumNoisySigmaBiases);
	VelocityNoisySigmaWeights = MoveTemp(Candidate.VelocityNoisySigmaWeights);
	VelocityNoisySigmaBiases = MoveTemp(Candidate.VelocityNoisySigmaBiases);

	NoiseInputPerLayer.Empty();
	NoiseOutputPerLayer.Empty();
	if (bNoisy)
	{
		ResampleNoise();
	}

	AtomSupport.Empty();
	if (bDistributional)
	{
		BuildAtomSupport();
	}

	bCacheInitialized = false;
	InitializeCache();

	UE_LOG(LogDeepRL, Log, TEXT("Loaded Network: %d layers, Sizes: %s%s%s%s"), NumLayers,
		*FString::JoinBy(Sizes, TEXT(", "), [](int32 Size){ return FString::FromInt(Size); }),
		bDuelingHead ? TEXT(" (dueling)") : TEXT(""), bNoisy ? TEXT(" (noisy)") : TEXT(""),
		bDistributional ? TEXT(" (distributional)") : TEXT(""));
	return true;
}


void UNeuralNetwork::InitializeCache()
{
	if (NumLayers == 0) return;
	
	// Preallocate arrays to avoid Backpropagate allocations.
	CachedLayerOutputs.SetNum(NumLayers);
	CachedLayerInputs.SetNum(NumLayers);
	CachedErrors.SetNum(NumLayers);
	
	for (int32 i = 0; i < NumLayers; ++i)
	{
		CachedLayerOutputs[i].SetNum(Sizes[i]);
		CachedLayerInputs[i].SetNum(Sizes[i]);
		CachedErrors[i].SetNum(Sizes[i]);
	}
	
	CachedCurrentActivations.SetNum(Sizes[0]);
	bCacheInitialized = true;
}

// --- Network information and copy helpers --------------------------------------------------

int32 UNeuralNetwork::GetOutputLayerSize() const
{
    // Return the externally visible number of Q-values.
    if (Sizes.IsEmpty())
    {
        UE_LOG(LogDeepRL, Warning, TEXT("GetOutputLayerSize: Network structure (Sizes) is empty."));
        return 0;
    }
    if (bDistributional)
    {
        const int32 Blocks = (NumAtoms >= 2) ? Sizes.Last() / NumAtoms : 0;
        return bDuelingHead ? Blocks - 1 : Blocks;
    }
    return bDuelingHead ? Sizes.Last() - 1 : Sizes.Last();
}

int32 UNeuralNetwork::GetInputLayerSize() const
{
    // Return the input-layer size.
    if (Sizes.IsEmpty())
    {
        return 0;
    }
    return Sizes[0];
}

bool UNeuralNetwork::CopyWeightsFrom(const UNeuralNetwork* SourceNetwork)
{
    if (!SourceNetwork)
    {
        UE_LOG(LogDeepRL, Warning, TEXT("CopyWeightsFrom: Source network is null."));
        return false;
    }
    if (SourceNetwork == this)
    {
         UE_LOG(LogDeepRL, Warning, TEXT("CopyWeightsFrom: Cannot copy weights from self."));
        return false; // Self-copy is rejected explicitly.
    }

    // Require matching initialized structures and heads.
    if (this->NumLayers != SourceNetwork->NumLayers ||
        this->Sizes != SourceNetwork->Sizes ||
        this->bDuelingHead != SourceNetwork->bDuelingHead ||
        this->bDistributional != SourceNetwork->bDistributional ||
        (this->bDistributional && (this->NumAtoms != SourceNetwork->NumAtoms
            || this->DistVMin != SourceNetwork->DistVMin
            || this->DistVMax != SourceNetwork->DistVMax)) ||
		this->bNoisy != SourceNetwork->bNoisy ||
        this->FlatWeights.IsEmpty() || // Current network must be initialized.
        SourceNetwork->FlatWeights.IsEmpty()) // Source network must be initialized.
    {
        UE_LOG(LogDeepRL, Error, TEXT("CopyWeightsFrom: Network structure mismatch or networks not initialized. Cannot copy weights. Target: %d layers, Source: %d layers. Target Sizes: [%s], Source Sizes: [%s]"),
            this->NumLayers, SourceNetwork->NumLayers, 
            *FString::JoinBy(this->Sizes, TEXT(","), [](int32 Size){ return FString::FromInt(Size); }),
            *FString::JoinBy(SourceNetwork->Sizes, TEXT(","), [](int32 Size){ return FString::FromInt(Size); })
            );
        return false;
    }

    // Copy flattened weight and bias arrays.
    // TArray assignment performs a deep element copy.
	if (bNoisy && (this->NoisySigmaWeights.Num() != SourceNetwork->NoisySigmaWeights.Num()
		|| this->NoisySigmaBiases.Num() != SourceNetwork->NoisySigmaBiases.Num()))
	{
		UE_LOG(LogDeepRL, Error, TEXT("CopyWeightsFrom: Noisy parameter layout mismatch."));
		return false;
	}

    this->FlatWeights = SourceNetwork->FlatWeights;
    this->FlatBiases = SourceNetwork->FlatBiases;
	if (bNoisy)
	{
		this->NoisySigmaWeights = SourceNetwork->NoisySigmaWeights;
		this->NoisySigmaBiases = SourceNetwork->NoisySigmaBiases;
	}

    // Copy offsets defensively even though matching structures should share them.
    this->WeightOffsetsPerLayer = SourceNetwork->WeightOffsetsPerLayer;
    this->BiasOffsetsPerLayer = SourceNetwork->BiasOffsetsPerLayer;

    // Copy only learnable parameters, not activations or optimizer configuration.

    UE_LOG(LogDeepRL, Verbose, TEXT("Weights copied successfully from another network."));
    return true;
}

bool UNeuralNetwork::SoftCopyWeightsFrom(const UNeuralNetwork* SourceNetwork, float Tau)
{
    if (!SourceNetwork)
    {
        UE_LOG(LogDeepRL, Warning, TEXT("SoftCopyWeightsFrom: Source network is null."));
        return false;
    }
    if (SourceNetwork == this)
    {
         UE_LOG(LogDeepRL, Warning, TEXT("SoftCopyWeightsFrom: Cannot copy weights from self."));
        return false;
    }
    if (Tau <= 0.0f || Tau >= 1.0f)
    {
        UE_LOG(LogDeepRL, Warning, TEXT("SoftCopyWeightsFrom: Tau must be in range (0, 1). Got %.4f"), Tau);
        return false;
    }

    if (this->NumLayers != SourceNetwork->NumLayers ||
        this->Sizes != SourceNetwork->Sizes ||
        this->bDuelingHead != SourceNetwork->bDuelingHead ||
        this->bDistributional != SourceNetwork->bDistributional ||
        (this->bDistributional && (this->NumAtoms != SourceNetwork->NumAtoms
            || this->DistVMin != SourceNetwork->DistVMin
            || this->DistVMax != SourceNetwork->DistVMax)) ||
		this->bNoisy != SourceNetwork->bNoisy ||
        this->FlatWeights.IsEmpty() ||
        SourceNetwork->FlatWeights.IsEmpty())
    {
        UE_LOG(LogDeepRL, Error, TEXT("SoftCopyWeightsFrom: Network structure mismatch or networks not initialized."));
        return false;
    }

    // target = Tau * source + (1 - Tau) * target.
	if (bNoisy && (this->NoisySigmaWeights.Num() != SourceNetwork->NoisySigmaWeights.Num()
		|| this->NoisySigmaBiases.Num() != SourceNetwork->NoisySigmaBiases.Num()))
	{
		UE_LOG(LogDeepRL, Error, TEXT("SoftCopyWeightsFrom: Noisy parameter layout mismatch."));
		return false;
	}

    for (int32 i = 0; i < this->FlatWeights.Num(); ++i)
    {
        this->FlatWeights[i] = Tau * SourceNetwork->FlatWeights[i] + (1.0f - Tau) * this->FlatWeights[i];
    }
    
    for (int32 i = 0; i < this->FlatBiases.Num(); ++i)
    {
        this->FlatBiases[i] = Tau * SourceNetwork->FlatBiases[i] + (1.0f - Tau) * this->FlatBiases[i];
    }

	if (bNoisy)
	{
		for (int32 i = 0; i < this->NoisySigmaWeights.Num(); ++i)
		{
			this->NoisySigmaWeights[i] = Tau * SourceNetwork->NoisySigmaWeights[i] + (1.0f - Tau) * this->NoisySigmaWeights[i];
		}
		for (int32 i = 0; i < this->NoisySigmaBiases.Num(); ++i)
		{
			this->NoisySigmaBiases[i] = Tau * SourceNetwork->NoisySigmaBiases[i] + (1.0f - Tau) * this->NoisySigmaBiases[i];
		}
	}

    return true;
}

// --- Network contract (Experimental) ---------------------------------------------------------

int32 UNeuralNetwork::GetOutputSize() const
{
	// GetOutputLayerSize warns on an empty network; the interface reports zero quietly.
	return Sizes.IsEmpty() ? 0 : GetOutputLayerSize();
}

bool UNeuralNetwork::PredictWithContext(IRLNetworkContext* Context, const TArray<float>& In, TArray<float>& Out)
{
	// A dense network is stateless, so a context has nothing to carry.
	Out = Predict(In);
	return !Out.IsEmpty();
}

FName UNeuralNetwork::GetDenseImplementationName()
{
	static const FName ImplementationName(TEXT("UNeuralNetwork"));
	return ImplementationName;
}

bool UNeuralNetwork::CopyParametersFrom(const IRLNetworkParameters& Source)
{
	if (Source.GetImplementationName() != GetDenseImplementationName())
	{
		UE_LOG(LogDeepRL, Error, TEXT("CopyParametersFrom: Source implementation %s is not a UNeuralNetwork."),
			*Source.GetImplementationName().ToString());
		return false;
	}
	return CopyWeightsFrom(static_cast<const UNeuralNetwork*>(&Source));
}

bool UNeuralNetwork::SoftCopyParametersFrom(const IRLNetworkParameters& Source, float Tau)
{
	if (Source.GetImplementationName() != GetDenseImplementationName())
	{
		UE_LOG(LogDeepRL, Error, TEXT("SoftCopyParametersFrom: Source implementation %s is not a UNeuralNetwork."),
			*Source.GetImplementationName().ToString());
		return false;
	}
	return SoftCopyWeightsFrom(static_cast<const UNeuralNetwork*>(&Source), Tau);
}

bool UNeuralNetwork::SaveCheckpoint(const FString& RelativePath, FString& OutError)
{
	if (!SaveModel(RelativePath))
	{
		OutError = TEXT("SaveModel failed; see the log");
		return false;
	}
	return true;
}

bool UNeuralNetwork::LoadCheckpoint(const FString& RelativePath, FString& OutError)
{
	if (!LoadModel(RelativePath))
	{
		OutError = TEXT("LoadModel failed; see the log");
		return false;
	}
	return true;
}
