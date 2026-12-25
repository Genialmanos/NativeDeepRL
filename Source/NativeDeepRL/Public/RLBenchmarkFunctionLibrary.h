// Copyright (c) 2026 Génialmanos. See LICENSE.txt.

#pragma once

#include "CoreMinimal.h"
#include "Kismet/BlueprintFunctionLibrary.h"
#include "RLBenchmarkFunctionLibrary.generated.h"

class UDataTable;

/** Explicit tile data. This does not replace the project's user-defined table row structure. */
USTRUCT(BlueprintType)
struct FRLBenchmarkTile
{
	GENERATED_BODY()
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category="RL Benchmark") FString MapId;
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category="RL Benchmark") int32 MapNumber = 0;
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category="RL Benchmark") int32 TileIndex = 0;
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category="RL Benchmark") int32 X = 0;
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category="RL Benchmark") int32 Y = 0;
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category="RL Benchmark") int32 TileType = 0;
};

/** Owned immutable-by-convention snapshot, including invalid groups so they remain in the denominator. */
USTRUCT(BlueprintType)
struct FRLBenchmarkLayout
{
	GENERATED_BODY()
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category="RL Benchmark") FString MapId;
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category="RL Benchmark") int32 MapNumber = 0;
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category="RL Benchmark") int32 Width = 0;
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category="RL Benchmark") int32 Height = 0;
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category="RL Benchmark") TArray<uint8> Tiles;
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category="RL Benchmark") int32 SpawnIndex = INDEX_NONE;
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category="RL Benchmark") int32 BonusIndex = INDEX_NONE;
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category="RL Benchmark") FString Fingerprint;
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category="RL Benchmark") FString Error;
};

/** The caller supplies checkpoint identity and metrics; no actor or agent is discovered by this library. */
USTRUCT(BlueprintType)
struct FRLBenchmarkContext
{
	GENERATED_BODY()
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category="RL Benchmark") FString RunIdentity;
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category="RL Benchmark") FString CampaignId;
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category="RL Benchmark") FString RunName;
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category="RL Benchmark") FString ModelPath;
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category="RL Benchmark") int32 AgentSeed = 0;
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category="RL Benchmark") int32 CheckpointIndex = 0;
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category="RL Benchmark") bool FinalEvaluation = false;
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category="RL Benchmark") int32 TrainingSteps = 0;
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category="RL Benchmark") int32 TrainingEpisodes = 0;
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category="RL Benchmark") int32 ViewRadius = 2;
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category="RL Benchmark") int32 StepLimit = 0;
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category="RL Benchmark") FString TableFingerprint;
};

/** Native data validation, geometry calculations and checked benchmark persistence only. */
UCLASS()
class NATIVEDEEPRL_API URLBenchmarkFunctionLibrary : public UBlueprintFunctionLibrary
{
	GENERATED_BODY()
public:
	UFUNCTION(BlueprintCallable, Category="RL Benchmark")
	static FString NewBenchmarkRunIdentity(const FString& RunName);

	/** Reads only the explicitly supplied table. Copies every tile before returning. */
	UFUNCTION(BlueprintCallable, Category="RL Benchmark")
	static bool SnapshotHardMaps(const UDataTable* Table, TArray<FRLBenchmarkLayout>& Layouts,
		FString& TableFingerprint, FString& Error);

	/** Pure-data variant used by fixtures and other callers. Invalid map groups are retained. */
	UFUNCTION(BlueprintCallable, Category="RL Benchmark")
	static bool ValidateHardMapTiles(const TArray<FRLBenchmarkTile>& Rows,
		TArray<FRLBenchmarkLayout>& Layouts, FString& TableFingerprint, FString& Error);

	/** Validates a supplied row-major layout; exactly one Spawn and one primary Bonus are supported. */
	UFUNCTION(BlueprintCallable, Category="RL Benchmark")
	static bool ValidateGridLayout(int32 Width, int32 Height, const TArray<uint8>& Tiles,
		int32& SpawnIndex, int32& BonusIndex, FString& Error);

	/** Empty rectangular fixed layout with opposite-corner Spawn and Bonus. */
	UFUNCTION(BlueprintCallable, Category="RL Benchmark")
	static bool BuildSimpleGridLayout(int32 Width, int32 Height, TArray<uint8>& Tiles, FString& Error);

	/** 100-unit tiles and cube bounds [-50,50]. Borders leave the full inter-tile gap, are 100 units thick/high, centered at Z=30. */
	UFUNCTION(BlueprintCallable, Category="RL Benchmark")
	static bool CalculateGridGeometry(int32 Width, int32 Height, float Spacing, float AspectRatio,
		TArray<FTransform>& Borders, FVector& CameraLocation, float& MaxDistance, FString& Error);

	/** Creates an exclusive snapshot file, or verifies an identical existing snapshot on retry. */
	UFUNCTION(BlueprintCallable, Category="RL Benchmark")
	static bool BeginHardMapBenchmark(const FRLBenchmarkContext& Context,
		const TArray<FRLBenchmarkLayout>& Layouts, FString& CsvPath, FString& Error);

	/** Idempotent for an identical completed row. Conflicting repeats and malformed files fail. */
	UFUNCTION(BlueprintCallable, Category="RL Benchmark")
	static bool WriteHardMapResult(const FRLBenchmarkContext& Context, const FRLBenchmarkLayout& Layout,
		const FString& TerminalCause, int32 Steps, double TotalReward, const FString& CompletionError,
		FString& Error);

	/** Summary is separate from the per-map CSV. A failed/incomplete suite never reports success. */
	UFUNCTION(BlueprintCallable, Category="RL Benchmark")
	static bool FinishHardMapBenchmark(const FRLBenchmarkContext& Context, int32 ExpectedMaps,
		int32 CompletedMaps, int32 Wins, const FString& CompletionError, FString& Error);
};
