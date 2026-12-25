// Copyright (c) 2026 Génialmanos. See LICENSE.txt.

// Test-only writer for the legacy UNeuralNetwork checkpoint layout (format versions 1 to 6).
// It copies the field order of the v6 SaveModel writer, so tests can build valid legacy files and
// corrupt any field without depending on what the current SaveModel emits.

#pragma once

#include "CoreMinimal.h"
#include "HAL/FileManager.h"
#include "Math/RandomStream.h"
#include "Misc/FileHelper.h"
#include "Misc/Paths.h"
#include "Serialization/BufferArchive.h"
#include "UNeuralNetwork.h"

namespace RLLegacyCheckpointTestUtils
{
	/** Every field of a legacy file. Enumerations are raw bytes so tests can store invalid values. */
	struct FLegacyNetworkFields
	{
		int32 Version = 6;
		int32 NumLayers = 0;
		TArray<int32> Sizes;
		TArray<uint8> Activations;
		uint8 Optimizer = static_cast<uint8>(ENNOptimizer::SGD);
		uint8 Loss = static_cast<uint8>(ENNLossType::Huber_loss);
		float Clipping = 1.0f;
		uint8 WeightInit = static_cast<uint8>(ENNWeightInit::He);
		uint8 Dueling = 0;
		uint8 Noisy = 0;
		float Sigma0 = 0.5f;
		uint8 Distributional = 0;
		int32 NumAtoms = 51;
		float VMin = -10.0f;
		float VMax = 10.0f;
		TArray<float> Weights;
		TArray<int32> WeightOffsets;
		TArray<float> Biases;
		TArray<int32> BiasOffsets;
		TArray<float> MomentumWeights;
		TArray<float> MomentumBiases;
		TArray<float> VelocityWeights;
		TArray<float> VelocityBiases;
		int32 OptimizerStep = 0;
		TArray<float> SigmaWeights;
		TArray<float> SigmaBiases;
		TArray<float> MomentumSigmaWeights;
		TArray<float> MomentumSigmaBiases;
		TArray<float> VelocitySigmaWeights;
		TArray<float> VelocitySigmaBiases;
	};

	/** Byte offsets of the fields that tests corrupt. INDEX_NONE when the version does not store the field. */
	struct FLegacyFieldOffsets
	{
		int32 Version = INDEX_NONE;
		int32 NumLayers = INDEX_NONE;
		int32 SizesCount = INDEX_NONE;
		int32 Activations = INDEX_NONE;
		int32 Optimizer = INDEX_NONE;
		int32 Loss = INDEX_NONE;
		int32 Clipping = INDEX_NONE;
		int32 WeightInit = INDEX_NONE;
		int32 Dueling = INDEX_NONE;
		int32 Noisy = INDEX_NONE;
		int32 Distributional = INDEX_NONE;
		int32 NumAtoms = INDEX_NONE;
		int32 WeightsCount = INDEX_NONE;
		int32 WeightOffsets = INDEX_NONE;
		int32 MomentumWeightsCount = INDEX_NONE;
		int32 OptimizerStep = INDEX_NONE;
		int32 SigmaWeightsCount = INDEX_NONE;
	};

	/**
	 * Builds a structurally valid field set.
	 *
	 * @param ExternalSizes Layer sizes as CreateNeuralNetwork receives them (last entry = action count).
	 * @param Atoms         C51 atom count, or 0 for a scalar head.
	 */
	inline FLegacyNetworkFields MakeConsistentFields(const TArray<int32>& ExternalSizes, ENNOptimizer Optimizer,
		bool bDueling, bool bNoisy, int32 Atoms, int32 Seed)
	{
		FLegacyNetworkFields F;
		F.NumLayers = ExternalSizes.Num();
		F.Sizes = ExternalSizes;
		const int32 Actions = ExternalSizes.Last();
		if (Atoms > 0)
		{
			F.Sizes.Last() = (Actions + (bDueling ? 1 : 0)) * Atoms;
			F.Distributional = 1;
			F.NumAtoms = Atoms;
			F.VMin = -5.0f;
			F.VMax = 5.0f;
		}
		else if (bDueling)
		{
			F.Sizes.Last() = Actions + 1;
		}
		F.Dueling = bDueling ? 1 : 0;
		F.Noisy = bNoisy ? 1 : 0;
		F.Sigma0 = 0.4f;
		F.Optimizer = static_cast<uint8>(Optimizer);
		for (int32 Index = 0; Index < F.NumLayers - 1; ++Index)
		{
			F.Activations.Add(static_cast<uint8>(Index + 2 < F.NumLayers
				? ENNActivationFunction::Leaky_relu
				: ENNActivationFunction::Linear));
		}

		FRandomStream Stream(Seed);
		int32 WeightOffset = 0;
		int32 BiasOffset = 0;
		for (int32 Index = 0; Index < F.NumLayers - 1; ++Index)
		{
			F.WeightOffsets.Add(WeightOffset);
			F.BiasOffsets.Add(BiasOffset);
			WeightOffset += F.Sizes[Index] * F.Sizes[Index + 1];
			BiasOffset += F.Sizes[Index + 1];
		}
		for (int32 Index = 0; Index < WeightOffset; ++Index)
		{
			F.Weights.Add(Stream.FRandRange(-0.5f, 0.5f));
		}
		for (int32 Index = 0; Index < BiasOffset; ++Index)
		{
			F.Biases.Add(Stream.FRandRange(-0.1f, 0.1f));
		}

		const bool bHasMoments = Optimizer != ENNOptimizer::SGD;
		const auto Fill = [&Stream](TArray<float>& Out, int32 Count, float Min, float Max)
		{
			for (int32 Index = 0; Index < Count; ++Index)
			{
				Out.Add(Stream.FRandRange(Min, Max));
			}
		};
		if (bHasMoments)
		{
			Fill(F.MomentumWeights, WeightOffset, -0.01f, 0.01f);
			Fill(F.MomentumBiases, BiasOffset, -0.01f, 0.01f);
			Fill(F.VelocityWeights, WeightOffset, 0.0f, 0.001f);
			Fill(F.VelocityBiases, BiasOffset, 0.0f, 0.001f);
			F.OptimizerStep = 3;
		}
		if (bNoisy)
		{
			Fill(F.SigmaWeights, WeightOffset, 0.01f, 0.1f);
			Fill(F.SigmaBiases, BiasOffset, 0.01f, 0.1f);
			if (bHasMoments)
			{
				Fill(F.MomentumSigmaWeights, WeightOffset, -0.01f, 0.01f);
				Fill(F.MomentumSigmaBiases, BiasOffset, -0.01f, 0.01f);
				Fill(F.VelocitySigmaWeights, WeightOffset, 0.0f, 0.001f);
				Fill(F.VelocitySigmaBiases, BiasOffset, 0.0f, 0.001f);
			}
		}
		return F;
	}

	/** Serializes the fields stored by F.Version, in the legacy order. */
	inline TArray<uint8> WriteLegacy(const FLegacyNetworkFields& Fields, FLegacyFieldOffsets* OutOffsets = nullptr)
	{
		FLegacyNetworkFields F = Fields;
		FLegacyFieldOffsets Offsets;
		FBufferArchive Ar;
		Offsets.Version = Ar.Num();
		Ar << F.Version;
		Offsets.NumLayers = Ar.Num();
		Ar << F.NumLayers;
		Offsets.SizesCount = Ar.Num();
		Ar << F.Sizes;
		Offsets.Activations = Ar.Num() + static_cast<int32>(sizeof(int32));
		Ar << F.Activations;
		Offsets.Optimizer = Ar.Num();
		Ar << F.Optimizer;
		if (F.Version >= 2)
		{
			Offsets.Loss = Ar.Num();
			Ar << F.Loss;
			Offsets.Clipping = Ar.Num();
			Ar << F.Clipping;
		}
		if (F.Version >= 6)
		{
			Offsets.WeightInit = Ar.Num();
			Ar << F.WeightInit;
		}
		if (F.Version >= 3)
		{
			Offsets.Dueling = Ar.Num();
			Ar << F.Dueling;
		}
		if (F.Version >= 4)
		{
			Offsets.Noisy = Ar.Num();
			Ar << F.Noisy;
			Ar << F.Sigma0;
		}
		if (F.Version >= 5)
		{
			Offsets.Distributional = Ar.Num();
			Ar << F.Distributional;
			Offsets.NumAtoms = Ar.Num();
			Ar << F.NumAtoms;
			Ar << F.VMin;
			Ar << F.VMax;
		}
		Offsets.WeightsCount = Ar.Num();
		Ar << F.Weights;
		Offsets.WeightOffsets = Ar.Num() + static_cast<int32>(sizeof(int32));
		Ar << F.WeightOffsets;
		Ar << F.Biases;
		Ar << F.BiasOffsets;
		if (F.Version >= 2)
		{
			Offsets.MomentumWeightsCount = Ar.Num();
			Ar << F.MomentumWeights;
			Ar << F.MomentumBiases;
			Ar << F.VelocityWeights;
			Ar << F.VelocityBiases;
			Offsets.OptimizerStep = Ar.Num();
			Ar << F.OptimizerStep;
		}
		if (F.Version >= 4)
		{
			Offsets.SigmaWeightsCount = Ar.Num();
			Ar << F.SigmaWeights;
			Ar << F.SigmaBiases;
			Ar << F.MomentumSigmaWeights;
			Ar << F.MomentumSigmaBiases;
			Ar << F.VelocitySigmaWeights;
			Ar << F.VelocitySigmaBiases;
		}
		if (OutOffsets)
		{
			*OutOffsets = Offsets;
		}
		TArray<uint8> Bytes(Ar.GetData(), Ar.Num());
		return Bytes;
	}

	inline void PatchInt32(TArray<uint8>& Bytes, int32 Offset, int32 Value)
	{
		check(Offset >= 0 && Offset + 4 <= Bytes.Num());
		FMemory::Memcpy(Bytes.GetData() + Offset, &Value, sizeof(int32));
	}

	inline void PatchFloatBits(TArray<uint8>& Bytes, int32 Offset, uint32 Bits)
	{
		check(Offset >= 0 && Offset + 4 <= Bytes.Num());
		FMemory::Memcpy(Bytes.GetData() + Offset, &Bits, sizeof(uint32));
	}

	inline int32 ReadInt32(const TArray<uint8>& Bytes, int32 Offset)
	{
		int32 Value = 0;
		check(Offset >= 0 && Offset + 4 <= Bytes.Num());
		FMemory::Memcpy(&Value, Bytes.GetData() + Offset, sizeof(int32));
		return Value;
	}

	/** Absolute path of a file in a test folder under Saved/Models/. */
	inline FString ModelFullPath(const FString& Folder, const FString& Name)
	{
		return FPaths::ConvertRelativePathToFull(FPaths::ProjectSavedDir() / TEXT("Models") / Folder / Name);
	}

	inline bool WriteModelFile(const FString& Folder, const FString& Name, const TArray<uint8>& Bytes)
	{
		const FString FullPath = ModelFullPath(Folder, Name);
		IFileManager::Get().MakeDirectory(*FPaths::GetPath(FullPath), /*Tree*/ true);
		return FFileHelper::SaveArrayToFile(Bytes, *FullPath);
	}

	inline void DeleteModelFolder(const FString& Folder)
	{
		IFileManager::Get().DeleteDirectory(
			*FPaths::ConvertRelativePathToFull(FPaths::ProjectSavedDir() / TEXT("Models") / Folder),
			/*RequireExists*/ false, /*Tree*/ true);
	}
}
