// Copyright (c) 2026 Génialmanos. See LICENSE.txt.

#pragma once

#include "CoreMinimal.h"

namespace DeepRLGridMap
{
	inline constexpr int32 MaxSolvableLayoutAttempts = 1000;

	enum class ETileKind : uint8
	{
		Empty,
		Lava,
		Bonus,
		Wall,
		Spawn
	};

	struct FCornerMapLayout
	{
		TArray<ETileKind> Tiles;
		TArray<int32> SpawnCornerIndices;
		TArray<int32> BonusCornerIndices;
		int32 SpawnIndex = INDEX_NONE;
		int32 PrimaryBonusIndex = INDEX_NONE;
		int32 SpawnCorner = INDEX_NONE;
		int32 BonusCorner = INDEX_NONE;
		int32 GenerationAttemptCount = 0;
	};

	/** Four-direction BFS. Lava and Wall are treated as non-traversable. */
	bool HasSafePathToPrimaryBonus(
		const FCornerMapLayout& Layout,
		int32 Width,
		int32 Height);

	/**
	 * Checks the dimensions and the tile budget without generating anything.
	 * A configuration rejected here can never succeed, whatever the seed.
	 */
	bool ValidateLayoutBudget(
		int32 Width,
		int32 Height,
		int32 LavaCount,
		int32 WallCount,
		int32 BonusCount,
		FString& OutError);

	/**
	 * Builds deterministic candidates until a solvable layout is found.
	 * Width and Height are independent; both must be at least 3 so that the two protected 2x2
	 * corner zones fit. Tiles are row-major: Index = Y * Width + X.
	 */
	bool BuildOppositeCornerLayout(
		int32 Width,
		int32 Height,
		int32 LavaCount,
		int32 WallCount,
		int32 BonusCount,
		FRandomStream& RandomStream,
		FCornerMapLayout& OutLayout,
		FString& OutError);
}
