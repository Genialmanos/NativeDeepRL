// Copyright (c) 2026 Génialmanos. See LICENSE.txt.

#pragma once

#include "CoreMinimal.h"
#include "Contracts/RLNetworkModel.h"
#include "UNeuralNetwork.h"

/**
 * UNeuralNetwork checkpoint formats (extension contract 4).
 *
 * Writers emit format 7, a chunked container. Readers accept formats 1 to 7: a file that starts
 * with the "DRLN" magic is a container, anything else goes to the legacy parser (formats 1 to 6
 * start with a little-endian int32 version, so their first byte is 0x01 to 0x06, never 'D').
 *
 * Format 7 layout, all integers little-endian:
 *   Header  "DRLN" | int32 FormatVersion = 7 | uint32 Flags = 0 | uint8 NetworkKind | uint32 ChunkCount
 *   Chunk   char[4] FourCC | uint32 ChunkFlags (bit 0 = Required) | uint64 Length | uint32 Crc32 | Payload
 * The CRC is FCrc::MemCrc32 of the payload. A Required chunk the reader does not know rejects the
 * file; an unknown Optional chunk is skipped. The writer marks every chunk it emits Required.
 * Known chunks, in the order the writer emits them:
 *   META  Required  int32 LayerCount, int32 Sizes[LayerCount], uint8 Activations[LayerCount - 1],
 *                   uint8 Optimizer, uint8 Loss, float Clipping, uint8 WeightInit, uint8 HeadFlags
 *                   (bit 0 Dueling, bit 1 Noisy, bit 2 Distributional)
 *   HEAD  Required  int32 NumAtoms, float VMin, float VMax, float NoisySigma0
 *   WGHT  Required  float Weights[]      BIAS  Required  float Biases[]
 *   OPTM  Required  int32 OptimizerStep, then MomentumWeights, MomentumBiases, VelocityWeights,
 *                   VelocityBiases as (int32 Count, float Values[Count]); a file without it loads
 *                   with zero optimizer state
 *   NOIS  Required  sigma weights, sigma biases and their four moment arrays, same array encoding;
 *                   present exactly when HeadFlags has Noisy
 *   LAYR  reserved for ordered layer descriptors of non-dense kinds; refused in a Dense file
 */

/** Plain copy of every persisted UNeuralNetwork field: what a parser fills and a writer reads. */
struct FRLNetworkCheckpointData
{
	int32 FormatVersion = 0;
	int32 NumLayers = 0;
	TArray<int32> Sizes;
	TArray<ENNActivationFunction> Activations;
	ENNOptimizer Optimizer = ENNOptimizer::SGD;
	ENNWeightInit WeightInitialization = ENNWeightInit::He;
	ENNLossType LossType = ENNLossType::Gradient_clipping;
	float GradientClippingValue = 1.0f;
	bool bDuelingHead = false;
	bool bNoisy = false;
	float NoisySigma0 = 0.5f;
	bool bDistributional = false;
	int32 NumAtoms = 51;
	float DistVMin = -10.0f;
	float DistVMax = 10.0f;
	TArray<float> FlatWeights;
	TArray<int32> WeightOffsetsPerLayer;
	TArray<float> FlatBiases;
	TArray<int32> BiasOffsetsPerLayer;
	TArray<float> MomentumWeights;
	TArray<float> MomentumBiases;
	TArray<float> VelocityWeights;
	TArray<float> VelocityBiases;
	int32 OptimizerStep = 0;
	TArray<float> NoisySigmaWeights;
	TArray<float> NoisySigmaBiases;
	TArray<float> MomentumNoisySigmaWeights;
	TArray<float> MomentumNoisySigmaBiases;
	TArray<float> VelocityNoisySigmaWeights;
	TArray<float> VelocityNoisySigmaBiases;
};

namespace RLCheckpointFormat
{
	/** Format written by SaveModel. */
	constexpr int32 CurrentVersion = 7;

	/** Bounds checked before any allocation, in addition to the bytes that remain. */
	constexpr uint32 MaxChunkCount = 64;
	constexpr int32 MaxLayerCount = 1024;
	constexpr int32 MaxAtomCount = 501;

	constexpr uint32 ChunkFlagRequired = 1u;

	/** Whether Bytes start with the container magic. */
	NATIVEDEEPRL_API bool HasContainerMagic(const TArray<uint8>& Bytes);

	/** Serializes Data as a format-7 container. Same data, same bytes. */
	NATIVEDEEPRL_API bool WriteContainer(const FRLNetworkCheckpointData& Data,
		ERLNetworkKind Kind, TArray<uint8>& OutBytes, FString& OutError);

	/** Parses a format-7 container. Does not run Validate. */
	NATIVEDEEPRL_API bool ParseContainer(const TArray<uint8>& Bytes,
		FRLNetworkCheckpointData& OutData, FString& OutError);

	/** Parses formats 1 to 6 field by field. Does not run Validate. */
	NATIVEDEEPRL_API bool ParseLegacy(const TArray<uint8>& Bytes,
		FRLNetworkCheckpointData& OutData, FString& OutError);

	/** Structural and numerical validation shared by every format. */
	NATIVEDEEPRL_API bool Validate(const FRLNetworkCheckpointData& Data, FString& OutError);

	/** Detects the format, parses and validates. OutData is only meaningful on success. */
	NATIVEDEEPRL_API bool Parse(const TArray<uint8>& Bytes,
		FRLNetworkCheckpointData& OutData, FString& OutError);
}
