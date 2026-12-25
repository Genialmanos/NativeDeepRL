// Copyright (c) 2026 Génialmanos. See LICENSE.txt.

#pragma once

#include "CoreMinimal.h"
#include "Config/RLConfigTypes.h"

/**
 * Validation of the native configuration structs (extension contract 7, Experimental tier).
 *
 * Every function appends one readable message per problem to OutErrors, each starting with the
 * path of the field (for example "Sac.Tau"), and returns true when it appended nothing. Nothing is
 * ever corrected: an invalid value stays as it is and is reported. The ranges are those the native
 * agents enforce, plus the ranges the agents would otherwise clamp silently.
 */
namespace RLConfigValidation
{
	/** Largest hidden layer count and layer width accepted. */
	constexpr int32 MaxHiddenLayers = 32;
	constexpr int32 MaxHiddenLayerSize = 65536;

	NATIVEDEEPRL_API bool ValidateNetworkSpec(const FRLNetworkSpec& Spec, const FString& Path, TArray<FString>& OutErrors);
	NATIVEDEEPRL_API bool ValidateCommon(const FRLCommonConfig& Config, const FString& Path, TArray<FString>& OutErrors);
	NATIVEDEEPRL_API bool ValidateStop(const FRLStopConditions& Config, const FString& Path, TArray<FString>& OutErrors);
	NATIVEDEEPRL_API bool ValidateEvaluation(const FRLEvaluationConfig& Config, const FString& Path, TArray<FString>& OutErrors);
	NATIVEDEEPRL_API bool ValidateEnvironment(const FRLEnvironmentConfig& Config, const FString& Path, TArray<FString>& OutErrors);
	NATIVEDEEPRL_API bool ValidateDQN(const FRLDQNConfig& Config, const FString& Path, TArray<FString>& OutErrors);
	NATIVEDEEPRL_API bool ValidateDDPG(const FRLDDPGConfig& Config, const FString& Path, TArray<FString>& OutErrors);
	NATIVEDEEPRL_API bool ValidateTD3(const FRLTD3Config& Config, const FString& Path, TArray<FString>& OutErrors);
	NATIVEDEEPRL_API bool ValidateSAC(const FRLSACConfig& Config, const FString& Path, TArray<FString>& OutErrors);
	NATIVEDEEPRL_API bool ValidatePPO(const FRLPPOConfig& Config, const FString& Path, TArray<FString>& OutErrors);

	/**
	 * Validates the common, stop, evaluation and environment parts, the settings of the selected
	 * algorithm only, and the rules that span several parts (evaluation checkpoints against the
	 * step budget).
	 */
	NATIVEDEEPRL_API bool ValidateExperiment(const FRLExperimentConfig& Config, TArray<FString>& OutErrors);

	/** Joins messages with "; " for a single-line error. */
	NATIVEDEEPRL_API FString JoinErrors(const TArray<FString>& Errors);
}
