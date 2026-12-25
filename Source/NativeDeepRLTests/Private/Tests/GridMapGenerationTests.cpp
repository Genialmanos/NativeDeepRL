// Copyright (c) 2026 Génialmanos. See LICENSE.txt.

#include "Misc/AutomationTest.h"

#if WITH_DEV_AUTOMATION_TESTS

#include "RLGridMapFunctionLibrary.h"

#if WITH_EDITOR
#include "EdGraph/EdGraph.h"
#include "EdGraphSchema_K2.h"
#include "Engine/Blueprint.h"
#include "K2Node_CallFunction.h"
#include "K2Node_SwitchInteger.h"
#endif

namespace
{
	constexpr uint8 LavaTileCode = 1;
	constexpr uint8 BonusTileCode = 2;
	constexpr uint8 WallTileCode = 3;
	constexpr uint8 SpawnTileCode = 4;

	int32 CountTileCode(const TArray<uint8>& Tiles, uint8 TileCode)
	{
		int32 Count = 0;
		for (const uint8 Tile : Tiles)
		{
			Count += Tile == TileCode ? 1 : 0;
		}
		return Count;
	}

	TArray<int32> MakeCornerIndices(int32 Width, int32 Height, int32 Corner)
	{
		const int32 MinX = (Corner == 1 || Corner == 3) ? Width - 2 : 0;
		const int32 MinY = Corner >= 2 ? Height - 2 : 0;
		return {
			MinY * Width + MinX,
			MinY * Width + MinX + 1,
			(MinY + 1) * Width + MinX,
			(MinY + 1) * Width + MinX + 1,
		};
	}

	bool IsBlocked(uint8 TileCode)
	{
		return TileCode == LavaTileCode || TileCode == WallTileCode;
	}

	bool HasSafePathToBonus(const TArray<uint8>& Tiles, int32 Width, int32 Height)
	{
		const int32 SpawnIndex = Tiles.IndexOfByKey(SpawnTileCode);
		if (SpawnIndex == INDEX_NONE || Tiles.Num() != Width * Height)
		{
			return false;
		}

		TBitArray<> Visited(false, Tiles.Num());
		TArray<int32> Queue;
		Queue.Reserve(Tiles.Num());
		Queue.Add(SpawnIndex);
		Visited[SpawnIndex] = true;

		for (int32 QueueHead = 0; QueueHead < Queue.Num(); ++QueueHead)
		{
			const int32 Current = Queue[QueueHead];
			if (Tiles[Current] == BonusTileCode)
			{
				return true;
			}

			const int32 X = Current % Width;
			const int32 Y = Current / Width;
			const int32 Neighbours[4] = {
				X > 0 ? Current - 1 : INDEX_NONE,
				X + 1 < Width ? Current + 1 : INDEX_NONE,
				Y > 0 ? Current - Width : INDEX_NONE,
				Y + 1 < Height ? Current + Width : INDEX_NONE,
			};
			for (const int32 Neighbour : Neighbours)
			{
				if (Neighbour != INDEX_NONE && !Visited[Neighbour] && !IsBlocked(Tiles[Neighbour]))
				{
					Visited[Neighbour] = true;
					Queue.Add(Neighbour);
				}
			}
		}
		return false;
	}

	bool OccupiesOppositeProtectedCorners(const TArray<uint8>& Tiles, int32 Width, int32 Height)
	{
		const int32 SpawnIndex = Tiles.IndexOfByKey(SpawnTileCode);
		for (int32 SpawnCorner = 0; SpawnCorner < 4; ++SpawnCorner)
		{
			const TArray<int32> SpawnCornerIndices = MakeCornerIndices(Width, Height, SpawnCorner);
			const TArray<int32> BonusCornerIndices = MakeCornerIndices(Width, Height, 3 - SpawnCorner);
			if (!SpawnCornerIndices.Contains(SpawnIndex))
			{
				continue;
			}

			bool bBonusIsOpposite = false;
			TSet<int32> ReservedIndices;
			for (const int32 Index : SpawnCornerIndices)
			{
				ReservedIndices.Add(Index);
			}
			for (const int32 Index : BonusCornerIndices)
			{
				ReservedIndices.Add(Index);
				bBonusIsOpposite |= Tiles.IsValidIndex(Index) && Tiles[Index] == BonusTileCode;
			}

			if (bBonusIsOpposite)
			{
				bool bCandidateZonesAreProtected = true;
				for (const int32 Index : ReservedIndices)
				{
					if (!Tiles.IsValidIndex(Index) || IsBlocked(Tiles[Index]))
					{
						bCandidateZonesAreProtected = false;
						break;
					}
				}

				// On a three-tile-wide or three-tile-high grid, multiple corner pairs can contain
				// the same Spawn and Bonus. Reject only this candidate pair and keep looking for
				// the actual protected pair selected by the generator.
				if (bCandidateZonesAreProtected)
				{
					return true;
				}
			}
		}
		return false;
	}
}

IMPLEMENT_SIMPLE_AUTOMATION_TEST(
	FDeepRLGridMapOppositeCornersTest,
	"DeepRL.GridMap.OppositeCornerZonesAreProtected",
	EAutomationTestFlags::EditorContext | EAutomationTestFlags::EngineFilter)

bool FDeepRLGridMapOppositeCornersTest::RunTest(const FString& Parameters)
{
	int32 Seed = 12345;
	for (int32 Generation = 0; Generation < 256; ++Generation)
	{
		TArray<uint8> Tiles;
		int32 NextSeed = Seed;
		int32 AttemptsUsed = 0;
		FString Error;
		if (!TestTrue(TEXT("Layout generation succeeds"),
			URLGridMapFunctionLibrary::BuildSeededOppositeCornerMapData(
				5, 5, 3, 3, 1, Seed, Tiles, NextSeed, AttemptsUsed, Error)))
		{
			AddError(Error);
			return false;
		}

		TestTrue(TEXT("Spawn and Bonus occupy opposite protected 2x2 corners"),
			OccupiesOppositeProtectedCorners(Tiles, 5, 5));
		TestTrue(TEXT("Spawn has a safe path to the primary Bonus"), HasSafePathToBonus(Tiles, 5, 5));
		TestTrue(TEXT("At least one candidate was evaluated"), AttemptsUsed >= 1);
		TestEqual(TEXT("Exactly one Spawn"), CountTileCode(Tiles, SpawnTileCode), 1);
		TestEqual(TEXT("Configured Bonus count"), CountTileCode(Tiles, BonusTileCode), 1);
		TestEqual(TEXT("Configured Lava count"), CountTileCode(Tiles, LavaTileCode), 3);
		TestEqual(TEXT("Configured Wall count"), CountTileCode(Tiles, WallTileCode), 3);
		Seed = NextSeed;
	}
	return true;
}

IMPLEMENT_SIMPLE_AUTOMATION_TEST(
	FDeepRLGridMapSolvabilityStressTest,
	"DeepRL.GridMap.EveryReturnedMapHasSafePath",
	EAutomationTestFlags::EditorContext | EAutomationTestFlags::EngineFilter)

bool FDeepRLGridMapSolvabilityStressTest::RunTest(const FString& Parameters)
{
	bool bObservedRejectedCandidate = false;
	for (int32 Seed = 0; Seed < 64; ++Seed)
	{
		int32 CurrentSeed = Seed;
		for (int32 Generation = 0; Generation < 16; ++Generation)
		{
			TArray<uint8> Tiles;
			int32 NextSeed = CurrentSeed;
			int32 AttemptsUsed = 0;
			FString Error;
			if (!URLGridMapFunctionLibrary::BuildSeededOppositeCornerMapData(
				5, 5, 3, 3, 1, CurrentSeed, Tiles, NextSeed, AttemptsUsed, Error))
			{
				AddError(Error);
				return false;
			}
			if (!TestTrue(TEXT("Every returned layout has a safe path"), HasSafePathToBonus(Tiles, 5, 5)))
			{
				return false;
			}
			bObservedRejectedCandidate |= AttemptsUsed > 1;
			CurrentSeed = NextSeed;
		}
	}
	TestTrue(TEXT("The deterministic retry path is exercised"), bObservedRejectedCandidate);

	// On a 5x5 grid, the two reserved zones occupy eight tiles. If all seventeen
	// remaining tiles are Lava, no path between opposite corners can exist.
	TArray<uint8> ImpossibleTiles;
	int32 ImpossibleNextSeed = 0;
	int32 ImpossibleAttempts = 0;
	FString ImpossibleError;
	TestFalse(TEXT("An impossible configuration is rejected instead of being applied"),
		URLGridMapFunctionLibrary::BuildSeededOppositeCornerMapData(
			5, 5, 17, 0, 1, 12345,
			ImpossibleTiles, ImpossibleNextSeed, ImpossibleAttempts, ImpossibleError));
	TestTrue(TEXT("The failure explains that no safe path was found"),
		ImpossibleError.Contains(TEXT("no safe Spawn-to-Bonus path")));
	TestTrue(TEXT("No unsolvable layout is returned on failure"), ImpossibleTiles.IsEmpty());
	TestEqual(TEXT("A failed call leaves the continuation seed unchanged"), ImpossibleNextSeed, 12345);
	return true;
}

IMPLEMENT_SIMPLE_AUTOMATION_TEST(
	FDeepRLGridMapValidationTest,
	"DeepRL.GridMap.ValidationMatchesTheGenerator",
	EAutomationTestFlags::EditorContext | EAutomationTestFlags::EngineFilter)

bool FDeepRLGridMapValidationTest::RunTest(const FString& Parameters)
{
	// The pure validation node exists so the experiment form can reject an impossible grid before
	// runtime. It is only useful if it agrees with the generator on every case, in both directions.
	struct FCase { int32 Width; int32 Height; int32 Lava; int32 Wall; int32 Bonus; bool bValid; };
	const FCase Cases[] = {
		{ 5, 5, 3, 3, 1, true },
		{ 4, 7, 2, 2, 1, true },
		{ 3, 3, 1, 1, 1, true },   // exactly the two tiles left outside the corner zones
		{ 3, 3, 2, 1, 1, false },  // one tile too many
		{ 2, 8, 0, 0, 1, false },  // too narrow for the corner zones
		{ 8, 2, 0, 0, 1, false },  // too short
		{ 5, 5, 3, 3, 0, false },  // a grid without a Bonus has no goal
		{ 5, 5, -1, 0, 1, false }, // negative counts
		{ 5, 5, 17, 0, 1, true },  // budget fits, but no safe path exists: the generator must decide
	};

	for (const FCase& Case : Cases)
	{
		FString ValidationError;
		const bool bAccepted = URLGridMapFunctionLibrary::ValidateGridMapConfiguration(
			Case.Width, Case.Height, Case.Lava, Case.Wall, Case.Bonus, ValidationError);
		const FString Label = FString::Printf(TEXT("%dx%d lava=%d wall=%d bonus=%d"),
			Case.Width, Case.Height, Case.Lava, Case.Wall, Case.Bonus);

		TestEqual(*FString::Printf(TEXT("Validation verdict for %s"), *Label), bAccepted, Case.bValid);
		TestEqual(*FString::Printf(TEXT("An error message accompanies every rejection for %s"), *Label),
			ValidationError.IsEmpty(), bAccepted);

		// A configuration the validator rejects must never be generated, whatever the seed.
		if (!bAccepted)
		{
			TArray<uint8> Tiles;
			int32 NextSeed = 0;
			int32 AttemptsUsed = 0;
			FString GeneratorError;
			TestFalse(*FString::Printf(TEXT("The generator also refuses %s"), *Label),
				URLGridMapFunctionLibrary::BuildSeededOppositeCornerMapData(
					Case.Width, Case.Height, Case.Lava, Case.Wall, Case.Bonus,
					99, Tiles, NextSeed, AttemptsUsed, GeneratorError));
		}
	}
	return true;
}

IMPLEMENT_SIMPLE_AUTOMATION_TEST(
	FDeepRLGridMapRectangularTest,
	"DeepRL.GridMap.RectangularGridsAreSupported",
	EAutomationTestFlags::EditorContext | EAutomationTestFlags::EngineFilter)

bool FDeepRLGridMapRectangularTest::RunTest(const FString& Parameters)
{
	// Width and height are independent. The reserved corner zones, the tile budget and the BFS all
	// have to follow, including on grids narrow enough that the two 2x2 zones dominate the surface.
	struct FCase { int32 Width; int32 Height; int32 Lava; int32 Wall; };
	const FCase Cases[] = {
		{ 4, 7, 2, 2 },
		{ 7, 4, 2, 2 },
		{ 3, 9, 2, 2 },
		{ 9, 3, 2, 2 },
		{ 12, 5, 6, 6 },
		// 3x3 is the tightest legal grid: the two zones reserve seven of the nine tiles, so the two
		// remaining ones are exactly the Lava and Wall budget.
		{ 3, 3, 1, 1 },
	};

	for (const FCase& Case : Cases)
	{
		int32 Seed = 4242;
		const FString Label = FString::Printf(TEXT("%dx%d"), Case.Width, Case.Height);

		for (int32 Generation = 0; Generation < 32; ++Generation)
		{
			TArray<uint8> Tiles;
			int32 NextSeed = Seed;
			int32 AttemptsUsed = 0;
			FString Error;
			if (!TestTrue(*FString::Printf(TEXT("A %s layout is generated"), *Label),
				URLGridMapFunctionLibrary::BuildSeededOppositeCornerMapData(
					Case.Width, Case.Height, Case.Lava, Case.Wall, 1, Seed,
					Tiles, NextSeed, AttemptsUsed, Error)))
			{
				AddError(Error);
				return false;
			}

			TestEqual(*FString::Printf(TEXT("A %s layout returns Width * Height tiles"), *Label),
				Tiles.Num(), Case.Width * Case.Height);
			TestTrue(*FString::Printf(TEXT("%s keeps opposite protected corners"), *Label),
				OccupiesOppositeProtectedCorners(Tiles, Case.Width, Case.Height));
			TestTrue(*FString::Printf(TEXT("%s has a safe Spawn-to-Bonus path"), *Label),
				HasSafePathToBonus(Tiles, Case.Width, Case.Height));
			TestEqual(*FString::Printf(TEXT("%s has exactly one Spawn"), *Label),
				CountTileCode(Tiles, SpawnTileCode), 1);
			TestEqual(*FString::Printf(TEXT("%s honours the Lava count"), *Label),
				CountTileCode(Tiles, LavaTileCode), Case.Lava);
			TestEqual(*FString::Printf(TEXT("%s honours the Wall count"), *Label),
				CountTileCode(Tiles, WallTileCode), Case.Wall);
			Seed = NextSeed;
		}
	}

	// A grid narrower than three tiles cannot host the corner zones, whichever dimension is short.
	TArray<uint8> Rejected;
	int32 RejectedNextSeed = 0;
	int32 RejectedAttempts = 0;
	FString NarrowError;
	TestFalse(TEXT("A 2-tile-wide grid is rejected"),
		URLGridMapFunctionLibrary::BuildSeededOppositeCornerMapData(
			2, 8, 0, 0, 1, 1, Rejected, RejectedNextSeed, RejectedAttempts, NarrowError));
	TestTrue(TEXT("The failure names both dimensions"), NarrowError.Contains(TEXT("2 x 8")));
	TestFalse(TEXT("A 2-tile-high grid is rejected"),
		URLGridMapFunctionLibrary::BuildSeededOppositeCornerMapData(
			8, 2, 0, 0, 1, 1, Rejected, RejectedNextSeed, RejectedAttempts, NarrowError));

	// The tile budget must be measured against the actual rectangle, not against Width squared.
	FString BudgetError;
	TArray<uint8> Impossible;
	int32 ImpossibleNextSeed = 0;
	int32 ImpossibleAttempts = 0;
	TestFalse(TEXT("An impossible budget on a rectangle is rejected"),
		URLGridMapFunctionLibrary::BuildSeededOppositeCornerMapData(
			3, 4, 6, 0, 1, 7, Impossible, ImpossibleNextSeed, ImpossibleAttempts, BudgetError));
	TestTrue(TEXT("The failure reports the rectangle"), BudgetError.Contains(TEXT("3 x 4")));

	// Public data-only API: independent pins, row-major output of Width * Height codes.
	TArray<uint8> Codes;
	int32 NextSeed = 0;
	int32 Attempts = 0;
	FString ApiError;
	TestTrue(TEXT("The data-only node accepts independent width and height"),
		URLGridMapFunctionLibrary::BuildSeededOppositeCornerMapData(
			6, 4, 3, 3, 1, 20260802, Codes, NextSeed, Attempts, ApiError));
	TestEqual(TEXT("A 6x4 grid returns 24 tile codes"), Codes.Num(), 24);
	TestTrue(TEXT("The data-only node reports at least one attempt"), Attempts >= 1);
	return true;
}

IMPLEMENT_SIMPLE_AUTOMATION_TEST(
	FDeepRLGridMapDataOnlyApiTest,
	"DeepRL.GridMap.DataOnlyApiContinuesFromReturnedSeed",
	EAutomationTestFlags::EditorContext | EAutomationTestFlags::EngineFilter)

bool FDeepRLGridMapDataOnlyApiTest::RunTest(const FString& Parameters)
{
	TArray<uint8> FirstCodes;
	TArray<uint8> RepeatedCodes;
	TArray<uint8> SecondCodes;
	int32 FirstNextSeed = 0;
	int32 RepeatedNextSeed = 0;
	int32 SecondNextSeed = 0;
	int32 FirstAttempts = 0;
	int32 RepeatedAttempts = 0;
	int32 SecondAttempts = 0;
	FString FirstError;
	FString RepeatedError;
	FString SecondError;

	TestTrue(TEXT("The first data-only call succeeds"),
		URLGridMapFunctionLibrary::BuildSeededOppositeCornerMapData(
			5, 5, 3, 3, 1, 8675309,
			FirstCodes, FirstNextSeed, FirstAttempts, FirstError));
	TestTrue(TEXT("Repeating the same input seed succeeds"),
		URLGridMapFunctionLibrary::BuildSeededOppositeCornerMapData(
			5, 5, 3, 3, 1, 8675309,
			RepeatedCodes, RepeatedNextSeed, RepeatedAttempts, RepeatedError));
	TestTrue(TEXT("The returned seed builds the next map"),
		URLGridMapFunctionLibrary::BuildSeededOppositeCornerMapData(
			5, 5, 3, 3, 1, FirstNextSeed,
			SecondCodes, SecondNextSeed, SecondAttempts, SecondError));

	TestEqual(TEXT("A 5x5 layout returns 25 tile codes"), FirstCodes.Num(), 25);
	TestTrue(TEXT("Identical input seeds reproduce identical tile codes"), FirstCodes == RepeatedCodes);
	TestEqual(TEXT("Identical input seeds reproduce the same next seed"), FirstNextSeed, RepeatedNextSeed);
	TestEqual(TEXT("Identical input seeds reproduce the same attempt count"), FirstAttempts, RepeatedAttempts);
	TestTrue(TEXT("The next seed advances to another deterministic layout"), FirstCodes != SecondCodes);
	TestTrue(TEXT("Each successful call reports at least one attempt"), FirstAttempts >= 1 && SecondAttempts >= 1);
	return true;
}

IMPLEMENT_SIMPLE_AUTOMATION_TEST(
	FDeepRLGridMapSeedSequenceTest,
	"DeepRL.GridMap.SeedReproducesCompleteSequence",
	EAutomationTestFlags::EditorContext | EAutomationTestFlags::EngineFilter)

bool FDeepRLGridMapSeedSequenceTest::RunTest(const FString& Parameters)
{
	int32 FirstSeed = 8675309;
	int32 SecondSeed = 8675309;
	bool bSequenceChanges = false;
	TArray<uint8> PreviousTiles;

	for (int32 Generation = 0; Generation < 64; ++Generation)
	{
		TArray<uint8> FirstTiles;
		TArray<uint8> SecondTiles;
		int32 FirstNextSeed = FirstSeed;
		int32 SecondNextSeed = SecondSeed;
		int32 FirstAttempts = 0;
		int32 SecondAttempts = 0;
		FString FirstError;
		FString SecondError;
		if (!URLGridMapFunctionLibrary::BuildSeededOppositeCornerMapData(
				5, 5, 3, 3, 1, FirstSeed,
				FirstTiles, FirstNextSeed, FirstAttempts, FirstError)
			|| !URLGridMapFunctionLibrary::BuildSeededOppositeCornerMapData(
				5, 5, 3, 3, 1, SecondSeed,
				SecondTiles, SecondNextSeed, SecondAttempts, SecondError))
		{
			AddError(FirstError + TEXT(" ") + SecondError);
			return false;
		}

		TestTrue(TEXT("Same initial seed reproduces every map in the sequence"), FirstTiles == SecondTiles);
		TestEqual(TEXT("Same seed reproduces the continuation seed"), FirstNextSeed, SecondNextSeed);
		TestEqual(TEXT("Same seed reproduces the attempt count"), FirstAttempts, SecondAttempts);
		if (!PreviousTiles.IsEmpty() && PreviousTiles != FirstTiles)
		{
			bSequenceChanges = true;
		}
		PreviousTiles = FirstTiles;
		FirstSeed = FirstNextSeed;
		SecondSeed = SecondNextSeed;
	}

	TestTrue(TEXT("The stream is consumed across episodes instead of repeating one map"), bSequenceChanges);
	return true;
}

#if WITH_EDITOR
IMPLEMENT_SIMPLE_AUTOMATION_TEST(
	FDeepRLGridMapBlueprintRouteTest,
	"DeepRL.GridMap.BlueprintRoutesDynamicModeToSeededGenerator",
	EAutomationTestFlags::EditorContext | EAutomationTestFlags::EngineFilter)

bool FDeepRLGridMapBlueprintRouteTest::RunTest(const FString& Parameters)
{
	UBlueprint* Blueprint = LoadObject<UBlueprint>(nullptr, TEXT("/Deep_Learning_and_Reinforcement_Learning/Demo_Plugin/Map_Manager.Map_Manager"));
	if (!TestNotNull(TEXT("Map_Manager Blueprint loads"), Blueprint))
	{
		return false;
	}

	UEdGraph* TargetGraph = nullptr;
	for (UEdGraph* Graph : Blueprint->FunctionGraphs)
	{
		if (Graph != nullptr && Graph->GetFName() == TEXT("Type_and_color_tiles"))
		{
			TargetGraph = Graph;
			break;
		}
	}
	if (!TestNotNull(TEXT("Type_and_color_tiles graph exists"), TargetGraph))
	{
		return false;
	}

	UK2Node_SwitchInteger* MapTypeSwitch = nullptr;
	UK2Node_CallFunction* GeneratorCall = nullptr;
	const FName GeneratorName = GET_FUNCTION_NAME_CHECKED(
		URLGridMapFunctionLibrary, BuildSeededOppositeCornerMapData);
	for (UEdGraphNode* Node : TargetGraph->Nodes)
	{
		if (UK2Node_SwitchInteger* CandidateSwitch = Cast<UK2Node_SwitchInteger>(Node))
		{
			if (CandidateSwitch->FindPin(TEXT("0")) && CandidateSwitch->FindPin(TEXT("1"))
				&& CandidateSwitch->FindPin(TEXT("2")))
			{
				MapTypeSwitch = CandidateSwitch;
			}
		}
		if (UK2Node_CallFunction* CandidateCall = Cast<UK2Node_CallFunction>(Node))
		{
			if (CandidateCall->FunctionReference.GetMemberName() == GeneratorName)
			{
				GeneratorCall = CandidateCall;
			}
		}
	}

	if (!TestNotNull(TEXT("Type_of_map switch exists"), MapTypeSwitch)
		|| !TestNotNull(TEXT("Seeded generator node exists"), GeneratorCall))
	{
		return false;
	}

	UEdGraphPin* DynamicPin = MapTypeSwitch->FindPin(TEXT("1"), EGPD_Output);
	UEdGraphPin* GeneratorExecute = GeneratorCall->FindPin(UEdGraphSchema_K2::PN_Execute, EGPD_Input);
	if (!TestNotNull(TEXT("Dynamic map execution pin exists"), DynamicPin)
		|| !TestNotNull(TEXT("Generator execution pin exists"), GeneratorExecute))
	{
		return false;
	}

	TestEqual(TEXT("Dynamic mode has one execution destination"), DynamicPin->LinkedTo.Num(), 1);
	TestTrue(TEXT("Dynamic mode is connected directly to the seeded generator"),
		DynamicPin->LinkedTo.Num() == 1 && DynamicPin->LinkedTo[0] == GeneratorExecute);
	TestTrue(TEXT("Saved Blueprint is not in compile-error state"), Blueprint->Status != BS_Error);
	return true;
}
#endif

#endif
