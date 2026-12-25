// Copyright (c) 2026 Génialmanos. See LICENSE.txt.

#pragma once

#include "CoreMinimal.h"
#include "Kismet/BlueprintFunctionLibrary.h"
#include "UNeuralNetwork.h" // ENNActivationFunction, ENNOptimizer, ENNWeightInit, ENNLossType
#include "RLConfigFunctionLibrary.generated.h"

/**
 * Helpers used by the experiment menu (Widget_menu) to build configuration values from
 * string-only widgets. Parsing uses the native enum name and display name and reports failure
 * explicitly. Populate combo boxes with Get*OptionNames() to guarantee round-trip parsing.
 */
UCLASS()
class NATIVEDEEPRL_API URLConfigFunctionLibrary : public UBlueprintFunctionLibrary
{
	GENERATED_BODY()

public:
	// --- String -> enum ---------------------------------------------------------------------

	/** Parses "ReLU", "Leaky ReLU", "Sigmoid", "Tanh", or "Linear". @return false when unknown. */
	/**
	 * Converts a combo-box label into an activation enum value.
	 *
	 * @param OptionText Label such as ReLU, Leaky ReLU, Sigmoid, Tanh or Linear.
	 * @param OutValue   Parsed value, left at Linear when parsing fails.
	 * @return           False when the label matches no enum entry. Branch on it instead of trusting OutValue.
	 */
	UFUNCTION(BlueprintPure, Category = "RL Config|Parsing", meta = (DisplayName = "Parse Activation Function"))
	static bool ParseActivationFunction(const FString& OptionText, ENNActivationFunction& OutValue);

	/** Parses "SGD", "Adam", or "RMSprop". @return false when unknown. */
	/**
	 * Converts a combo-box label into an optimizer enum value.
	 *
	 * @param OptionText Label such as SGD, Adam or RMSprop.
	 * @param OutValue   Parsed value, left at Adam when parsing fails.
	 * @return           False when the label matches no enum entry.
	 */
	UFUNCTION(BlueprintPure, Category = "RL Config|Parsing", meta = (DisplayName = "Parse Optimizer"))
	static bool ParseOptimizer(const FString& OptionText, ENNOptimizer& OutValue);

	/** Parses supported weight-initialization labels. @return false when unknown. */
	/**
	 * Converts a combo-box label into a weight-initialization enum value.
	 *
	 * @param OptionText Label such as He, Xavier, Xavier/Glorot, Uniform or Uniform [-1/1].
	 * @param OutValue   Parsed value, left at He when parsing fails.
	 * @return           False when the label matches no enum entry.
	 */
	UFUNCTION(BlueprintPure, Category = "RL Config|Parsing", meta = (DisplayName = "Parse Weight Init"))
	static bool ParseWeightInit(const FString& OptionText, ENNWeightInit& OutValue);

	/** Parses supported loss labels. @return false when unknown. */
	/**
	 * Converts a combo-box label into a loss enum value.
	 *
	 * @param OptionText Label such as No Clipping, Gradient Clipping or Huber Loss.
	 * @param OutValue   Parsed value, left at Gradient Clipping when parsing fails.
	 * @return           False when the label matches no enum entry.
	 */
	UFUNCTION(BlueprintPure, Category = "RL Config|Parsing", meta = (DisplayName = "Parse Loss Type"))
	static bool ParseLossType(const FString& OptionText, ENNLossType& OutValue);

	// --- Combo-box population ----------------------------------------------------------------

	/** Activation labels in enum order, guaranteed to parse through ParseActivationFunction. */
	UFUNCTION(BlueprintPure, Category = "RL Config|Parsing")
	static TArray<FString> GetActivationOptionNames();

	/** Optimizer labels in enum order. */
	UFUNCTION(BlueprintPure, Category = "RL Config|Parsing")
	static TArray<FString> GetOptimizerOptionNames();

	/** Weight-initialization labels in enum order. */
	UFUNCTION(BlueprintPure, Category = "RL Config|Parsing")
	static TArray<FString> GetWeightInitOptionNames();

	/** Loss labels in enum order. */
	UFUNCTION(BlueprintPure, Category = "RL Config|Parsing")
	static TArray<FString> GetLossTypeOptionNames();

	// --- Run naming --------------------------------------------------------------------------

	/**
	 * Builds a file-safe run identifier shared by the CSV, the model and the replay sidecar.
	 * The root is shortened first, so the optional suffixes always survive the 80-character limit.
	 *
	 * @param ExperimentName   Free-form name. Spaces and invalid file-name characters become underscores.
	 * @param Seed             Seed written into the name when bAppendSeed is set, so a run stays identifiable afterwards.
	 * @param bAppendSeed      Appends _seed<N>.
	 * @param bAppendTimestamp Appends _YYYY.MM.DD-HH.MM.SS. Pass the result to SetExperimentName with its own timestamp flag off.
	 * @return                 A sanitized name, or DQL_Experiment when ExperimentName holds no usable character.
	 */
	UFUNCTION(BlueprintPure, Category = "RL Config|Run")
	static FString MakeSafeRunName(const FString& ExperimentName, int32 Seed, bool bAppendSeed = true, bool bAppendTimestamp = true);
};
