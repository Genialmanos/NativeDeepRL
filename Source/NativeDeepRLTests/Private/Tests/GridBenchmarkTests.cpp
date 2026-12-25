// Copyright (c) 2026 Génialmanos. See LICENSE.txt.

#include "Misc/AutomationTest.h"

#if WITH_DEV_AUTOMATION_TESTS
#include "RLBenchmarkFunctionLibrary.h"
#include "Engine/DataTable.h"
#include "HAL/FileManager.h"
#include "Misc/FileHelper.h"
#include "Misc/Paths.h"
#include "Internationalization/Internationalization.h"
#include "Internationalization/Culture.h"

namespace
{
	TArray<FRLBenchmarkTile> Rectangle(int32 Number, int32 W = 3, int32 H = 7)
	{
		TArray<FRLBenchmarkTile> Rows;
		for (int32 Y = 0; Y < H; ++Y) for (int32 X = 0; X < W; ++X)
		{
			FRLBenchmarkTile R; R.MapId = FString::Printf(TEXT("Map_%d"),Number); R.MapNumber = Number;
			R.X=X; R.Y=Y; R.TileIndex=Y*W+X; R.TileType=R.TileIndex==0?4:(R.TileIndex==W*H-1?2:0); Rows.Add(R);
		}
		return Rows;
	}
	void RemoveCreated(const FString& Base)
	{
		// The caller owns this fresh GUID identity. Never clean shared/historical test filenames.
		TArray<FString> Files;
		IFileManager::Get().FindFiles(Files,*(Base+TEXT("*")),true,false);
		for (const FString& File : Files) IFileManager::Get().Delete(*(FPaths::GetPath(Base)/File));
	}
}

IMPLEMENT_SIMPLE_AUTOMATION_TEST(FGridBenchmarkLayoutsTest,"DeepRL.GridBenchmark.LayoutValidation",
	EAutomationTestFlags::EditorContext|EAutomationTestFlags::EngineFilter)
bool FGridBenchmarkLayoutsTest::RunTest(const FString&)
{
	TArray<FRLBenchmarkLayout> Layouts; FString Fingerprint, Error;
	TArray<FRLBenchmarkTile> Rows=Rectangle(42); Rows.Append(Rectangle(3,7,3));
	TestTrue(TEXT("Noncontiguous rectangular maps validate"),URLBenchmarkFunctionLibrary::ValidateHardMapTiles(Rows,Layouts,Fingerprint,Error));
	TestEqual(TEXT("Two distinct maps"),Layouts.Num(),2);
	TestEqual(TEXT("Stable numeric order"),Layouts[0].MapNumber,3);
	TestEqual(TEXT("Independent height"),Layouts[1].Height,7);
	const FString Before=Fingerprint;
	for (int32 I=0; I<Rows.Num()/2; ++I) Rows.Swap(I,Rows.Num()-1-I);
	TestTrue(TEXT("Shuffled rows validate"),URLBenchmarkFunctionLibrary::ValidateHardMapTiles(Rows,Layouts,Fingerprint,Error));
	TestEqual(TEXT("Fingerprint ignores table row order"),Fingerprint,Before);
	for (int32 Case=0; Case<9; ++Case)
	{
		Rows=Rectangle(5);
		switch(Case)
		{
		case 0: Rows.RemoveAt(4); break;
		case 1: Rows[4]=Rows[3]; break;
		case 2: Rows[4].TileIndex=7; break;
		case 3: Rows[4].X=-1; break;
		case 4: Rows[4].TileType=99; break;
		case 5: Rows[4].TileType=4; break;
		case 6: Rows.Last().TileType=0; break;
		case 7: Rows[4].MapId=TEXT("ConflictingIdentity"); break;
		case 8: Rows[4].X=MAX_int32; break;
		}
		TestFalse(TEXT("Malformed layout rejected"),URLBenchmarkFunctionLibrary::ValidateHardMapTiles(Rows,Layouts,Fingerprint,Error));
		TestFalse(TEXT("Explicit diagnostic"),Error.IsEmpty());
		TestEqual(TEXT("Invalid map retained in denominator"),Layouts.Num(),1);
		TestTrue(TEXT("No stale playable tiles"),Layouts[0].Tiles.IsEmpty());
	}
	Rows.Reset();
	TestFalse(TEXT("Empty table rejected"),URLBenchmarkFunctionLibrary::ValidateHardMapTiles(Rows,Layouts,Fingerprint,Error));
	TestTrue(TEXT("Empty table clears previous results"),Layouts.IsEmpty());
	for(int32 I=0;I<13;++I) Rows.Append(Rectangle(I*3,3,3));
	TestTrue(TEXT("More than ten maps"),URLBenchmarkFunctionLibrary::ValidateHardMapTiles(Rows,Layouts,Fingerprint,Error));
	TestEqual(TEXT("All thirteen maps retained"),Layouts.Num(),13);
	TestFalse(TEXT("Null table rejected"),URLBenchmarkFunctionLibrary::SnapshotHardMaps(nullptr,Layouts,Fingerprint,Error));
	UDataTable* Current=LoadObject<UDataTable>(nullptr,TEXT("/Deep_Learning_and_Reinforcement_Learning/Demo_Plugin/Table/DT_HardMaps.DT_HardMaps"));
	if(TestNotNull(TEXT("Production table can be read without edits"),Current))
	{
		TestTrue(TEXT("Current user-defined row schema is supported"),URLBenchmarkFunctionLibrary::SnapshotHardMaps(Current,Layouts,Fingerprint,Error));
		if(!Error.IsEmpty()) AddError(Error);
		TestEqual(TEXT("Current 10x10 table contains twenty maps"),Layouts.Num(),20);
	}
	return true;
}

IMPLEMENT_SIMPLE_AUTOMATION_TEST(FGridBenchmarkGeometryTest,"DeepRL.GridBenchmark.PerimeterGeometry",
	EAutomationTestFlags::EditorContext|EAutomationTestFlags::EngineFilter)
bool FGridBenchmarkGeometryTest::RunTest(const FString&)
{
	for(const FIntPoint Size : {FIntPoint(5,5),FIntPoint(3,7),FIntPoint(7,3),FIntPoint(9,9),FIntPoint(7,9)})
	{
		TArray<FTransform> Walls; FVector Camera; float Distance; FString Error;
		TestTrue(TEXT("Geometry succeeds"),URLBenchmarkFunctionLibrary::CalculateGridGeometry(Size.X,Size.Y,120,16.0f/9,Walls,Camera,Distance,Error));
		TestEqual(TEXT("Four borders only"),Walls.Num(),4);
		const FBox Cube(FVector(-50),FVector(50));
		TArray<FBox> Bounds; for(const FTransform& T:Walls) Bounds.Add(Cube.TransformBy(T));
		TestEqual(TEXT("Bottom visible gap equals inter-tile gap"),-50.0-Bounds[0].Max.Y,20.0);
		TestEqual(TEXT("Top visible gap equals inter-tile gap"),Bounds[1].Min.Y-((Size.Y-1)*120+50.0),20.0);
		TestEqual(TEXT("Left visible gap equals inter-tile gap"),-50.0-Bounds[2].Max.X,20.0);
		TestEqual(TEXT("Right visible gap equals inter-tile gap"),Bounds[3].Min.X-((Size.X-1)*120+50.0),20.0);
		TestEqual(TEXT("Corner segments meet"),Bounds[0].Max.Y,Bounds[2].Min.Y);
		TestTrue(TEXT("Horizontal wall covers corners within transform precision"),Bounds[0].Min.X<=Bounds[2].Min.X+0.001 && Bounds[0].Max.X>=Bounds[3].Max.X-0.001);
		TestEqual(TEXT("Manhattan normalization"),Distance,static_cast<float>(Size.X+Size.Y-2));
		TestTrue(TEXT("Camera is above wall tops"),Camera.Z>Bounds[0].Max.Z);
		TArray<uint8> Tiles; TestTrue(TEXT("Rectangular fixed layout"),URLBenchmarkFunctionLibrary::BuildSimpleGridLayout(Size.X,Size.Y,Tiles,Error));
		TestEqual(TEXT("Exactly W*H tiles"),Tiles.Num(),Size.X*Size.Y);
		int32 Spawn,Bonus; TestTrue(TEXT("Fixed layout contract"),URLBenchmarkFunctionLibrary::ValidateGridLayout(Size.X,Size.Y,Tiles,Spawn,Bonus,Error));
	}
	return true;
}

IMPLEMENT_SIMPLE_AUTOMATION_TEST(FGridBenchmarkLoggingTest,"DeepRL.GridBenchmark.CsvPersistence",
	EAutomationTestFlags::EditorContext|EAutomationTestFlags::EngineFilter)
bool FGridBenchmarkLoggingTest::RunTest(const FString&)
{
	FRLBenchmarkContext C; C.RunIdentity=URLBenchmarkFunctionLibrary::NewBenchmarkRunIdentity(TEXT("Tests_GridBenchmark"));
	C.RunName=TEXT("Quoted, \"name\"\nwith newline"); C.StepLimit=7; C.TrainingSteps=123; C.ModelPath=TEXT("Missing_GridBenchmark_Model");
	TArray<FRLBenchmarkLayout> Layouts; FString Error,Path;
	URLBenchmarkFunctionLibrary::ValidateHardMapTiles(Rectangle(42),Layouts,C.TableFingerprint,Error);
	const FString Base=FPaths::ConvertRelativePathToFull(FPaths::ProjectSavedDir()/TEXT("Logs/HardMapEvaluation")/C.RunIdentity);
	TestTrue(TEXT("Exclusive run snapshot"),URLBenchmarkFunctionLibrary::BeginHardMapBenchmark(C,Layouts,Path,Error));
	TestTrue(TEXT("Identical snapshot retry"),URLBenchmarkFunctionLibrary::BeginHardMapBenchmark(C,Layouts,Path,Error));
	FRLBenchmarkLayout Changed = Layouts[0]; Changed.Tiles[1] = 3;
	TestFalse(TEXT("Changed layout cannot enter snapshot results"),URLBenchmarkFunctionLibrary::WriteHardMapResult(C,Changed,TEXT("Bonus"),3,1,TEXT(""),Error));
	++C.AgentSeed;
	TestFalse(TEXT("Changed agent context cannot enter snapshot results"),URLBenchmarkFunctionLibrary::WriteHardMapResult(C,Layouts[0],TEXT("Bonus"),3,1,TEXT(""),Error));
	--C.AgentSeed;
	TestFalse(TEXT("Unwritten results cannot produce a successful summary"),URLBenchmarkFunctionLibrary::FinishHardMapBenchmark(C,1,1,1,TEXT(""),Error));
	const FString Culture=FInternationalization::Get().GetCurrentCulture()->GetName();
	FInternationalization::Get().SetCurrentCulture(TEXT("fr-FR"));
	TestTrue(TEXT("Negative shaped return can still win"),URLBenchmarkFunctionLibrary::WriteHardMapResult(C,Layouts[0],TEXT("Bonus"),3,-1.25,TEXT(""),Error));
	FInternationalization::Get().SetCurrentCulture(Culture);
	FString Before,After; FFileHelper::LoadFileToString(Before,*Path);
	TestTrue(TEXT("CSV escapes quotes and multiline fields"),Before.Contains(TEXT("\"Quoted, \"\"name\"\"\nwith newline\"")));
	TestTrue(TEXT("Invariant decimal formatting"),Before.Contains(TEXT("\"-1.25\"")));
	TestTrue(TEXT("Terminal outcome determines win"),Before.Contains(TEXT("\"Win\",\"Bonus\"")));
	TestTrue(TEXT("Missing model file explicitly identified"),Before.Contains(TEXT("\"Missing_GridBenchmark_Model\",\"false\"")));
	TestTrue(TEXT("Identical retry is idempotent"),URLBenchmarkFunctionLibrary::WriteHardMapResult(C,Layouts[0],TEXT("Bonus"),3,-1.25,TEXT(""),Error));
	FFileHelper::LoadFileToString(After,*Path); TestEqual(TEXT("No duplicate row"),After,Before);
	TestFalse(TEXT("Conflicting repeat rejected"),URLBenchmarkFunctionLibrary::WriteHardMapResult(C,Layouts[0],TEXT("LAVA"),3,-1.25,TEXT(""),Error));
	TestTrue(TEXT("Summary succeeds"),URLBenchmarkFunctionLibrary::FinishHardMapBenchmark(C,1,1,1,TEXT(""),Error));
	C.CheckpointIndex=1;
	TestFalse(TEXT("Results require a prior snapshot"),URLBenchmarkFunctionLibrary::WriteHardMapResult(C,Layouts[0],TEXT("Bonus"),1,1,TEXT(""),Error));
	TestTrue(TEXT("Second checkpoint snapshot"),URLBenchmarkFunctionLibrary::BeginHardMapBenchmark(C,Layouts,Path,Error));
	TestFalse(TEXT("Timeout must use exact configured limit"),URLBenchmarkFunctionLibrary::WriteHardMapResult(C,Layouts[0],TEXT("Frames"),6,0,TEXT(""),Error));
	TestTrue(TEXT("Timeout at configured limit"),URLBenchmarkFunctionLibrary::WriteHardMapResult(C,Layouts[0],TEXT("Frames"),7,0,TEXT(""),Error));
	C.CheckpointIndex=2; C.FinalEvaluation=true;
	TestTrue(TEXT("Final checkpoint snapshot"),URLBenchmarkFunctionLibrary::BeginHardMapBenchmark(C,Layouts,Path,Error));
	TestTrue(TEXT("Final evaluation is a distinct identity"),URLBenchmarkFunctionLibrary::WriteHardMapResult(C,Layouts[0],TEXT("Repeat"),2,1.0000000000000002,TEXT(""),Error));
	FFileHelper::LoadFileToString(After,*Path);
	TestTrue(TEXT("Reward preserves adjacent double precision"),After.Contains(TEXT("\"1.0000000000000002\"")));
	TestTrue(TEXT("Incomplete suite writes explicit summary"),URLBenchmarkFunctionLibrary::FinishHardMapBenchmark(C,2,1,0,TEXT("Invalid map"),Error));
	C.StepLimit=0;
	TestFalse(TEXT("Nonpositive limit rejected before episodes"),URLBenchmarkFunctionLibrary::BeginHardMapBenchmark(C,Layouts,Path,Error));
	C.StepLimit=7;
	const FString ValidIdentity=C.RunIdentity; C.RunIdentity=TEXT("../outside");
	TestFalse(TEXT("Unsafe path rejected"),URLBenchmarkFunctionLibrary::BeginHardMapBenchmark(C,Layouts,Path,Error));
	C.RunIdentity=ValidIdentity;
	// A deliberately incomplete final record must never be extended or silently ignored.
	FFileHelper::SaveStringToFile(TEXT("\"partial"),*(Base+TEXT(".csv")),FFileHelper::EEncodingOptions::ForceUTF8WithoutBOM,&IFileManager::Get(),FILEWRITE_Append);
	C.CheckpointIndex=3;
	TestTrue(TEXT("Crash fixture snapshot"),URLBenchmarkFunctionLibrary::BeginHardMapBenchmark(C,Layouts,Path,Error));
	TestFalse(TEXT("Partial CSV write detected"),URLBenchmarkFunctionLibrary::WriteHardMapResult(C,Layouts[0],TEXT("Bonus"),1,1,TEXT(""),Error));
	RemoveCreated(Base);
	// Deterministic write-failure fixture: a directory occupies the required CSV filename.
	C.RunIdentity=URLBenchmarkFunctionLibrary::NewBenchmarkRunIdentity(TEXT("Tests_GridBenchmark_WriteFailure"));
	const FString FailureBase=FPaths::ConvertRelativePathToFull(FPaths::ProjectSavedDir()/TEXT("Logs/HardMapEvaluation")/C.RunIdentity);
	IFileManager::Get().MakeDirectory(*(FailureBase+TEXT(".csv")),true);
	TestFalse(TEXT("Write failure propagates"),URLBenchmarkFunctionLibrary::BeginHardMapBenchmark(C,Layouts,Path,Error));
	TestFalse(TEXT("Write failure has diagnostic"),Error.IsEmpty());
	IFileManager::Get().DeleteDirectory(*(FailureBase+TEXT(".csv")),false,false); RemoveCreated(FailureBase);
	return true;
}
#endif
