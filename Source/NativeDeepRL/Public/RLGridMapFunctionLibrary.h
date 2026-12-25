// Copyright (c) 2026 Génialmanos. See LICENSE.txt.

#pragma once

#include "CoreMinimal.h"
#include "Kismet/BlueprintFunctionLibrary.h"
#include "RLGridMapFunctionLibrary.generated.h"

/** Data-only deterministic grid-map generation exposed to Blueprint. */
UCLASS()
class NATIVEDEEPRL_API URLGridMapFunctionLibrary : public UBlueprintFunctionLibrary
{
	GENERATED_BODY()

public:
	/**
	 * Builds one solvable rectangular-grid layout without reading or modifying any UObject.
	 *
	 * Spawn and the primary Bonus sit in opposite protected 2x2 corner zones, and every returned
	 * layout passes a four-direction BFS in which Wall and Lava block the path. Rejected candidates
	 * are discarded before anything is applied, so a failed call never yields an unsolvable map.
	 *
	 * The egocentric observation contract is unaffected by the dimensions: a window of radius R
	 * always yields (2R + 1)^2 * 4 + 2 values.
	 *
	 * @param MapWidth         Column count. At least 3, so the corner zones fit.
	 * @param MapHeight        Row count. Independent from MapWidth, and also at least 3.
	 * @param LavaCount        Lava tiles placed outside the two protected zones.
	 * @param WallCount        Wall tiles placed outside the two protected zones.
	 * @param BonusCount       Total Bonus tiles, at least one. The first goes in the protected corner; the rest are scattered.
	 * @param Seed             Complete random-stream state for this call. The same seed always rebuilds the same map.
	 * @param OutTileTypeCodes Row-major tile codes, Index = Y * MapWidth + X. 0 Empty, 1 Lava, 2 Bonus, 3 Wall, 4 Spawn.
	 * @param OutNextSeed      Stream state after the accepted layout. Feed it back as Seed to continue the sequence. Unchanged on failure.
	 * @param OutAttemptsUsed  Candidates evaluated, up to 1000. A high value means the tile counts are near the solvable limit.
	 * @param OutError         Reason for failure. Surface it: narrow grids with many Lava or Wall tiles can exhaust the retries.
	 * @return                 True only when a solvable layout was produced.
	 */
	/**
	 * Checks a grid configuration without generating anything, so an impossible one never reaches
	 * runtime. Call it from the experiment form: the rules are the ones the generator itself uses.
	 *
	 * Two failures are possible at generation time and they are not equivalent. A configuration
	 * rejected here is permanently impossible and no seed will ever satisfy it. A configuration
	 * accepted here can still exhaust the deterministic retries on a particular seed, which is
	 * transient: perturb the seed and try again. Note that Build Seeded Opposite Corner Map Data
	 * returns Out Next Seed unchanged on failure, so a retry that reuses it loops forever.
	 *
	 * @param MapWidth   Column count. At least 3, so the two protected 2x2 corner zones fit.
	 * @param MapHeight  Row count. Independent from MapWidth, and also at least 3.
	 * @param LavaCount  Lava tiles to place outside the protected zones.
	 * @param WallCount  Wall tiles to place outside the protected zones.
	 * @param BonusCount Total Bonus tiles, at least one. Only the extra ones consume the budget.
	 * @param OutError   Human-readable reason, empty on success. Show it in the form.
	 * @return           True when the configuration can be generated.
	 */
	UFUNCTION(BlueprintPure, Category = "RL Environment|Grid Map",
		meta = (DisplayName = "Validate Grid Map Configuration"))
	static bool ValidateGridMapConfiguration(
		int32 MapWidth,
		int32 MapHeight,
		int32 LavaCount,
		int32 WallCount,
		int32 BonusCount,
		FString& OutError);

	UFUNCTION(BlueprintCallable, Category = "RL Environment|Grid Map",
		meta = (DisplayName = "Build Seeded Opposite Corner Map Data"))
	static bool BuildSeededOppositeCornerMapData(
		int32 MapWidth,
		int32 MapHeight,
		int32 LavaCount,
		int32 WallCount,
		int32 BonusCount,
		int32 Seed,
		TArray<uint8>& OutTileTypeCodes,
		int32& OutNextSeed,
		int32& OutAttemptsUsed,
		FString& OutError);
};
