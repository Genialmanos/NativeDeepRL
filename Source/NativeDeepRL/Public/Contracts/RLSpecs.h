// Copyright (c) 2026 Génialmanos. See LICENSE.txt.

#pragma once

#include "CoreMinimal.h"
#include "RLSpecs.generated.h"

/**
 * Shapes of observations and actions (extension contract 1, Experimental tier).
 *
 * Observations stay flat TArray<float> at runtime. A spec declares how a producer laid them out, so
 * that a later layer (a convolution, a recurrent cell) can reinterpret the flat values without
 * guessing. Nothing in the existing agents reads these specs yet.
 */

/** Element type a producer encodes in its float values. */
UENUM(BlueprintType)
enum class ERLDType : uint8
{
	Float32 UMETA(DisplayName = "Float32"),
	/** Integer-valued features carried as exact float values. */
	Int32 UMETA(DisplayName = "Int32"),
	/** Reserved for compact image storage; refused by validation until a store supports it. */
	UInt8 UMETA(DisplayName = "UInt8 (reserved)"),
};

/** Meaning of the dimensions of FRLTensorSpec::Shape. */
UENUM(BlueprintType)
enum class ERLTensorLayout : uint8
{
	/** [Features] */
	Vector UMETA(DisplayName = "Vector [Features]"),
	/** [Channels, Height, Width] */
	ChannelsHeightWidth UMETA(DisplayName = "Image [C, H, W]"),
	/** [Time, Features] */
	TimeFeatures UMETA(DisplayName = "Sequence [T, Features]"),
};

/** One named block of a flat observation. */
USTRUCT(BlueprintType)
struct NATIVEDEEPRL_API FRLTensorSpec
{
	GENERATED_BODY()

	/** Optional label; must be unique inside one observation spec when set. */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Experimental|RL|Specs")
	FName Name;

	/** Dimensions in row-major order; the count must match Layout. */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Experimental|RL|Specs")
	TArray<int32> Shape;

	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Experimental|RL|Specs")
	ERLDType DType = ERLDType::Float32;

	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Experimental|RL|Specs")
	ERLTensorLayout Layout = ERLTensorLayout::Vector;

	/**
	 * Product of the dimensions with checked int64 arithmetic.
	 * @return INDEX_NONE for an empty shape, a non-positive dimension or an overflow.
	 */
	int64 NumElements() const;

	/** Checks the shape, its agreement with Layout, the element type and the MaxElements bound. */
	bool Validate(FString& OutError) const;
};

/** A flat observation: its segments concatenated in order. */
USTRUCT(BlueprintType)
struct NATIVEDEEPRL_API FRLObservationSpec
{
	GENERATED_BODY()

	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Experimental|RL|Specs")
	TArray<FRLTensorSpec> Segments;

	/**
	 * Length of the flat observation, with checked int64 arithmetic.
	 * @return INDEX_NONE when there is no segment, a segment is invalid, or the sum exceeds MaxElements.
	 */
	int64 TotalElements() const;

	/** Validates every segment, the total length and the uniqueness of segment names. */
	bool Validate(FString& OutError) const;

	/** Convenience constructor for a single Float32 vector segment. */
	static FRLObservationSpec MakeVector(int32 NumFeatures, FName Name = NAME_None);
};

UENUM(BlueprintType)
enum class ERLActionKind : uint8
{
	/** One index in [0, NumActions). */
	Discrete UMETA(DisplayName = "Discrete"),
	/** One value per dimension in [Low[i], High[i]]. */
	ContinuousBox UMETA(DisplayName = "Continuous Box"),
	/** One index among at most NumActions choices supplied with each request. */
	ChoiceSet UMETA(DisplayName = "Choice Set"),
};

USTRUCT(BlueprintType)
struct NATIVEDEEPRL_API FRLActionSpec
{
	GENERATED_BODY()

	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Experimental|RL|Specs")
	ERLActionKind Kind = ERLActionKind::Discrete;

	/** Action count for Discrete, upper bound for ChoiceSet. Must be 0 for ContinuousBox. */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Experimental|RL|Specs")
	int32 NumActions = 0;

	/** ContinuousBox lower bounds; empty for the other kinds. */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Experimental|RL|Specs")
	TArray<float> Low;

	/** ContinuousBox upper bounds, same length as Low, Low[i] < High[i]. */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Experimental|RL|Specs")
	TArray<float> High;

	/** Number of values one action carries: 1 for Discrete and ChoiceSet, Low.Num() for ContinuousBox. */
	int32 GetActionDimension() const;

	bool Validate(FString& OutError) const;

	static FRLActionSpec MakeDiscrete(int32 InNumActions);
	static FRLActionSpec MakeContinuousBox(const TArray<float>& InLow, const TArray<float>& InHigh);
};

namespace RLSpecs
{
	/** Largest flat observation a spec may describe: runtime arrays index with int32. */
	constexpr int64 MaxElements = MAX_int32;
}
