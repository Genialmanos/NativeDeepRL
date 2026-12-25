// Copyright (c) 2026 Génialmanos. See LICENSE.txt.

#include "RLGridMapFunctionLibrary.h"

#include "RLGridMapGenerationInternal.h"

namespace DeepRLGridMap
{
	namespace
	{
		TArray<int32> MakeCornerIndices(int32 Width, int32 Height, int32 Corner)
		{
			const int32 MinX = (Corner == 1 || Corner == 3) ? Width - 2 : 0;
			const int32 MinY = (Corner >= 2) ? Height - 2 : 0;
			return {
				MinY * Width + MinX,
				MinY * Width + (MinX + 1),
				(MinY + 1) * Width + MinX,
				(MinY + 1) * Width + (MinX + 1)
			};
		}

		void ShuffleIndices(TArray<int32>& Indices, FRandomStream& RandomStream)
		{
			for (int32 Index = Indices.Num() - 1; Index > 0; --Index)
			{
				const int32 SwapWith = RandomStream.RandRange(0, Index);
				Indices.Swap(Index, SwapWith);
			}
		}

		bool IsBlocked(ETileKind Kind)
		{
			return Kind == ETileKind::Lava || Kind == ETileKind::Wall;
		}

		/** @return false when the reserved zones leave too few tiles; the layout is then unusable. */
		bool BuildCandidateLayout(
			int32 Width,
			int32 Height,
			int32 LavaCount,
			int32 WallCount,
			int32 BonusCount,
			FRandomStream& RandomStream,
			FCornerMapLayout& OutLayout)
		{
			const int32 TileCount = Width * Height;
			OutLayout = FCornerMapLayout();
			OutLayout.Tiles.Init(ETileKind::Empty, TileCount);
			OutLayout.SpawnCorner = RandomStream.RandRange(0, 3);
			OutLayout.BonusCorner = 3 - OutLayout.SpawnCorner;
			OutLayout.SpawnCornerIndices = MakeCornerIndices(Width, Height, OutLayout.SpawnCorner);
			OutLayout.BonusCornerIndices = MakeCornerIndices(Width, Height, OutLayout.BonusCorner);

			OutLayout.SpawnIndex = OutLayout.SpawnCornerIndices[
				RandomStream.RandRange(0, OutLayout.SpawnCornerIndices.Num() - 1)];

			TArray<int32> BonusCandidates = OutLayout.BonusCornerIndices;
			// Opposite corner zones overlap only when one dimension is exactly three tiles.
			BonusCandidates.Remove(OutLayout.SpawnIndex);
			OutLayout.PrimaryBonusIndex = BonusCandidates[
				RandomStream.RandRange(0, BonusCandidates.Num() - 1)];

			TSet<int32> ReservedIndices;
			for (const int32 Index : OutLayout.SpawnCornerIndices)
			{
				ReservedIndices.Add(Index);
			}
			for (const int32 Index : OutLayout.BonusCornerIndices)
			{
				ReservedIndices.Add(Index);
			}

			TArray<int32> AvailableIndices;
			AvailableIndices.Reserve(TileCount - ReservedIndices.Num());
			for (int32 TileIndex = 0; TileIndex < TileCount; ++TileIndex)
			{
				if (!ReservedIndices.Contains(TileIndex))
				{
					AvailableIndices.Add(TileIndex);
				}
			}

			// The caller sizes the tile budget against the corner pair 0/3, while the candidate picks
			// a pair at random. Both pairs reserve the same number of tiles, on rectangles as on
			// squares, but no signature enforces that: without this guard a wrong count would read
			// past the end of AvailableIndices instead of failing.
			const int32 RequiredOutsideCorners = LavaCount + WallCount + FMath::Max(0, BonusCount - 1);
			if (RequiredOutsideCorners > AvailableIndices.Num())
			{
				return false;
			}

			ShuffleIndices(AvailableIndices, RandomStream);
			int32 Cursor = 0;
			for (int32 Count = 0; Count < LavaCount; ++Count)
			{
				OutLayout.Tiles[AvailableIndices[Cursor++]] = ETileKind::Lava;
			}
			for (int32 Count = 0; Count < WallCount; ++Count)
			{
				OutLayout.Tiles[AvailableIndices[Cursor++]] = ETileKind::Wall;
			}
			for (int32 Count = 1; Count < BonusCount; ++Count)
			{
				OutLayout.Tiles[AvailableIndices[Cursor++]] = ETileKind::Bonus;
			}

			OutLayout.Tiles[OutLayout.SpawnIndex] = ETileKind::Spawn;
			OutLayout.Tiles[OutLayout.PrimaryBonusIndex] = ETileKind::Bonus;
			return true;
		}
	}

	bool HasSafePathToPrimaryBonus(
		const FCornerMapLayout& Layout,
		int32 Width,
		int32 Height)
	{
		const int32 TileCount = Width * Height;
		if (Width <= 0 || Height <= 0 || Layout.Tiles.Num() != TileCount
			|| !Layout.Tiles.IsValidIndex(Layout.SpawnIndex)
			|| !Layout.Tiles.IsValidIndex(Layout.PrimaryBonusIndex)
			|| IsBlocked(Layout.Tiles[Layout.SpawnIndex])
			|| IsBlocked(Layout.Tiles[Layout.PrimaryBonusIndex]))
		{
			return false;
		}

		TBitArray<> Visited(false, TileCount);
		TArray<int32> Queue;
		Queue.Reserve(TileCount);
		Queue.Add(Layout.SpawnIndex);
		Visited[Layout.SpawnIndex] = true;

		for (int32 QueueHead = 0; QueueHead < Queue.Num(); ++QueueHead)
		{
			const int32 Current = Queue[QueueHead];
			if (Current == Layout.PrimaryBonusIndex)
			{
				return true;
			}

			const int32 X = Current % Width;
			const int32 Y = Current / Width;
			const int32 Neighbours[4] = {
				X > 0 ? Current - 1 : INDEX_NONE,
				X + 1 < Width ? Current + 1 : INDEX_NONE,
				Y > 0 ? Current - Width : INDEX_NONE,
				Y + 1 < Height ? Current + Width : INDEX_NONE
			};

			for (const int32 Neighbour : Neighbours)
			{
				if (Neighbour != INDEX_NONE && !Visited[Neighbour]
					&& !IsBlocked(Layout.Tiles[Neighbour]))
				{
					Visited[Neighbour] = true;
					Queue.Add(Neighbour);
				}
			}
		}
		return false;
	}

	bool ValidateLayoutBudget(
		int32 Width,
		int32 Height,
		int32 LavaCount,
		int32 WallCount,
		int32 BonusCount,
		FString& OutError)
	{
		OutError.Empty();

		if (Width < 3 || Height < 3)
		{
			OutError = FString::Printf(
				TEXT("Map Width and Map Height must both be at least 3 for opposite 2x2 corner zones. Received %d x %d."),
				Width, Height);
			return false;
		}
		if (LavaCount < 0 || WallCount < 0 || BonusCount < 1)
		{
			OutError = TEXT("Lava and Wall counts must be non-negative, and Bonus count must be at least 1.");
			return false;
		}

		TSet<int32> ReservedIndices;
		for (const int32 Index : MakeCornerIndices(Width, Height, 0))
		{
			ReservedIndices.Add(Index);
		}
		for (const int32 Index : MakeCornerIndices(Width, Height, 3))
		{
			ReservedIndices.Add(Index);
		}
		const int32 AvailableTileCount = (Width * Height) - ReservedIndices.Num();
		const int32 RequiredOutsideCorners = LavaCount + WallCount + (BonusCount - 1);
		if (RequiredOutsideCorners > AvailableTileCount)
		{
			OutError = FString::Printf(
				TEXT("A %d x %d grid leaves %d tiles outside the two protected corner zones, but %d are required. Reduce the Lava, Wall or Bonus counts, or enlarge the grid."),
				Width, Height, AvailableTileCount, RequiredOutsideCorners);
			return false;
		}
		return true;
	}

	bool BuildOppositeCornerLayout(
		int32 Width,
		int32 Height,
		int32 LavaCount,
		int32 WallCount,
		int32 BonusCount,
		FRandomStream& RandomStream,
		FCornerMapLayout& OutLayout,
		FString& OutError)
	{
		OutLayout = FCornerMapLayout();

		// Same budget rules as the pure validation node, so a configuration accepted by the form
		// can never be rejected here, and vice versa.
		if (!ValidateLayoutBudget(Width, Height, LavaCount, WallCount, BonusCount, OutError))
		{
			OutError = TEXT("BuildSeededOppositeCornerMapData: ") + OutError;
			return false;
		}

		for (int32 Attempt = 1; Attempt <= MaxSolvableLayoutAttempts; ++Attempt)
		{
			FCornerMapLayout Candidate;
			if (!BuildCandidateLayout(
				Width, Height, LavaCount, WallCount, BonusCount, RandomStream, Candidate))
			{
				OutError = FString::Printf(
					TEXT("BuildSeededOppositeCornerMapData: internal tile budget was exceeded on a %d x %d grid."),
					Width, Height);
				return false;
			}
			if (HasSafePathToPrimaryBonus(Candidate, Width, Height))
			{
				Candidate.GenerationAttemptCount = Attempt;
				OutLayout = MoveTemp(Candidate);
				return true;
			}
		}

		OutError = FString::Printf(
			TEXT("BuildSeededOppositeCornerMapData: no safe Spawn-to-Bonus path found after %d deterministic attempts. Reduce Lava/Wall counts."),
			MaxSolvableLayoutAttempts);
		return false;
	}
}

bool URLGridMapFunctionLibrary::ValidateGridMapConfiguration(
	int32 MapWidth,
	int32 MapHeight,
	int32 LavaCount,
	int32 WallCount,
	int32 BonusCount,
	FString& OutError)
{
	return DeepRLGridMap::ValidateLayoutBudget(
		MapWidth, MapHeight, LavaCount, WallCount, BonusCount, OutError);
}

bool URLGridMapFunctionLibrary::BuildSeededOppositeCornerMapData(
	int32 MapWidth,
	int32 MapHeight,
	int32 LavaCount,
	int32 WallCount,
	int32 BonusCount,
	int32 Seed,
	TArray<uint8>& OutTileTypeCodes,
	int32& OutNextSeed,
	int32& OutAttemptsUsed,
	FString& OutError)
{
	OutTileTypeCodes.Reset();
	OutNextSeed = Seed;
	OutAttemptsUsed = 0;
	OutError.Reset();

	FRandomStream RandomStream(Seed);
	DeepRLGridMap::FCornerMapLayout Layout;
	if (!DeepRLGridMap::BuildOppositeCornerLayout(
		MapWidth,
		MapHeight,
		LavaCount,
		WallCount,
		BonusCount,
		RandomStream,
		Layout,
		OutError))
	{
		return false;
	}

	OutTileTypeCodes.Reserve(Layout.Tiles.Num());
	for (const DeepRLGridMap::ETileKind Tile : Layout.Tiles)
	{
		OutTileTypeCodes.Add(static_cast<uint8>(Tile));
	}
	OutNextSeed = RandomStream.GetCurrentSeed();
	OutAttemptsUsed = Layout.GenerationAttemptCount;
	return true;
}
