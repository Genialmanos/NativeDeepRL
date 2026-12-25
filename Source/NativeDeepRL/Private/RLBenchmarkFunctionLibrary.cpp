// Copyright (c) 2026 Génialmanos. See LICENSE.txt.

#include "RLBenchmarkFunctionLibrary.h"

#include "Engine/DataTable.h"
#include "HAL/FileManager.h"
#include "Misc/FileHelper.h"
#include "Misc/Guid.h"
#include "Misc/Paths.h"
#include "Misc/SecureHash.h"
#include "UObject/UnrealType.h"
#include <charconv>
#include <limits>

namespace
{
	constexpr int32 SchemaVersion = 1;
	constexpr int64 MaxCells = 1024 * 1024;
	const FString ResultHeader = TEXT("SchemaVersion,RunIdentity,CampaignId,RunName,ModelPath,ModelFileExists,InMemoryCheckpoint,AgentSeed,CheckpointIndex,EvaluationKind,TrainingSteps,TrainingEpisodes,MapNumber,MapId,LayoutFingerprint,TableFingerprint,Width,Height,ViewRadius,StepLimit,Result,TerminalCause,Steps,TotalReward,Status,Error");
	const FString SummaryHeader = TEXT("SchemaVersion,RunIdentity,CheckpointIndex,EvaluationKind,ExpectedMaps,CompletedMaps,Wins,SuccessRate,Status,Error");
	const FString SnapshotHeader = TEXT("SchemaVersion,Checkpoint,TableFingerprint,MapNumber,MapId,Width,Height,LayoutFingerprint,Tiles,Error,ContextFingerprint");

	// Prefixed name rather than 'Hash': in a unity build this file is concatenated with
	// RLCampaignDefinitionFunctionLibrary.cpp, whose anonymous namespace defines
	// the same function. The two anonymous namespaces then become one.
	FString Sha1Lower(const FString& Text)
	{
		FTCHARToUTF8 Bytes(*Text);
		FSHAHash Digest;
		FSHA1::HashBuffer(Bytes.Get(), Bytes.Length(), Digest.Hash);
		return Digest.ToString().ToLower();
	}

	bool Dimensions(int32 W, int32 H)
	{
		return W > 0 && H > 0 && static_cast<int64>(W) * H <= MaxCells;
	}

	FString Escape(const FString& Value)
	{
		FString S = Value;
		S.ReplaceInline(TEXT("\""), TEXT("\"\""));
		return TEXT("\"") + S + TEXT("\"");
	}

	FString Csv(const TArray<FString>& Fields)
	{
		TArray<FString> Quoted;
		for (const FString& Field : Fields) Quoted.Add(Escape(Field));
		return FString::Join(Quoted, TEXT(",")) + TEXT("\n");
	}

	// Locale-independent round-trip precision, including when the editor culture is French.
	FString Number(double Value)
	{
		char Buffer[128];
		const auto Result = std::to_chars(Buffer, Buffer + sizeof(Buffer) - 1, Value,
			std::chars_format::general, std::numeric_limits<double>::max_digits10);
		check(Result.ec == std::errc());
		*Result.ptr = '\0';
		return UTF8_TO_TCHAR(Buffer);
	}

	bool ParseCsv(const FString& Text, TArray<TArray<FString>>& Records)
	{
		Records.Reset();
		TArray<FString> Row;
		FString Field;
		bool Quoted = false, Closed = false;
		for (int32 I = 0; I < Text.Len(); ++I)
		{
			const TCHAR C = Text[I];
			if (Quoted)
			{
				if (C == '"')
				{
					if (I + 1 < Text.Len() && Text[I + 1] == '"') { Field += '"'; ++I; }
					else { Quoted = false; Closed = true; }
				}
				else Field += C;
			}
			else if (C == ',' || C == '\n' || C == '\r')
			{
				Row.Add(Field); Field.Reset(); Closed = false;
				if (C != ',')
				{
					if (C == '\r' && I + 1 < Text.Len() && Text[I + 1] == '\n') ++I;
					Records.Add(MoveTemp(Row)); Row.Reset();
				}
			}
			else if (C == '"' && Field.IsEmpty() && !Closed) Quoted = true;
			else if (Closed || C == '"') return false;
			else Field += C;
		}
		// A complete newline is the commit marker. Never append after a partial/crashed row.
		return !Quoted && !Closed && Field.IsEmpty() && Row.IsEmpty();
	}

	bool Paths(const FRLBenchmarkContext& C, FString& Base, FString& Error)
	{
		Error.Reset();
		if (C.RunIdentity.IsEmpty() || C.RunIdentity.Len() > 140
			|| C.RunIdentity.Contains(TEXT("..")))
		{
			Error = TEXT("Invalid benchmark run identity."); return false;
		}
		for (TCHAR Ch : C.RunIdentity)
		{
			if (!((Ch >= 'a' && Ch <= 'z') || (Ch >= 'A' && Ch <= 'Z')
				|| (Ch >= '0' && Ch <= '9') || Ch == '_' || Ch == '-'))
			{
				Error = TEXT("Benchmark identity must contain only ASCII letters, digits, underscore or hyphen."); return false;
			}
		}
		Base = FPaths::ConvertRelativePathToFull(FPaths::ProjectSavedDir() / TEXT("Logs/HardMapEvaluation") / C.RunIdentity);
		return true;
	}

	FString Kind(const FRLBenchmarkContext& C) { return C.FinalEvaluation ? TEXT("Final") : TEXT("Intermediate"); }
	FString Checkpoint(const FRLBenchmarkContext& C)
	{
		return C.RunIdentity + TEXT(":") + Kind(C) + TEXT(":") + FString::FromInt(C.CheckpointIndex)
			+ TEXT(":steps=") + FString::FromInt(C.TrainingSteps) + TEXT(":episodes=") + FString::FromInt(C.TrainingEpisodes);
	}

	FString SnapshotPath(const FString& Base, const FRLBenchmarkContext& C)
	{
		return Base + TEXT("_") + Kind(C) + TEXT("_") + FString::FromInt(C.CheckpointIndex) + TEXT(".snapshot.csv");
	}

	TArray<FString> SnapshotFields(const FRLBenchmarkContext& C, const FRLBenchmarkLayout& L)
	{
		FString Codes; for (uint8 T : L.Tiles) Codes += FString::FromInt(T);
		const FString ContextHash = Sha1Lower(Csv({Checkpoint(C), C.CampaignId, C.RunName, C.ModelPath,
			FString::FromInt(C.AgentSeed), FString::FromInt(C.ViewRadius), FString::FromInt(C.StepLimit), C.TableFingerprint}));
		return {FString::FromInt(SchemaVersion),Checkpoint(C),C.TableFingerprint,FString::FromInt(L.MapNumber),L.MapId,
			FString::FromInt(L.Width),FString::FromInt(L.Height),L.Fingerprint,Codes,L.Error,ContextHash};
	}

	bool ReadRecords(const FString& Path, const FString& Header, TArray<TArray<FString>>& Rows, FString& Error)
	{
		FString Text; TArray<FString> Fields; Header.ParseIntoArray(Fields,TEXT(","),false);
		if (!FFileHelper::LoadFileToString(Text,*Path) || !ParseCsv(Text,Rows) || Rows.IsEmpty() || Rows[0] != Fields)
		{
			Error = TEXT("Missing or malformed benchmark file: ") + Path; return false;
		}
		for (const auto& Row : Rows) if (Row.Num() != Fields.Num())
		{
			Error = TEXT("Malformed benchmark field count: ") + Path; return false;
		}
		Rows.RemoveAt(0); return true;
	}

	bool SaveExclusive(const FString& Path, const FString& Content, FString& Error)
	{
		IFileManager& Files = IFileManager::Get();
		if (!Files.MakeDirectory(*FPaths::GetPath(Path), true))
		{
			Error = TEXT("Cannot create benchmark directory: ") + FPaths::GetPath(Path); return false;
		}
		TUniquePtr<FArchive> Writer(Files.CreateFileWriter(*Path, FILEWRITE_NoReplaceExisting));
		if (!Writer) { Error = TEXT("Cannot exclusively create benchmark file: ") + Path; return false; }
		FTCHARToUTF8 Bytes(*Content);
		Writer->Serialize(const_cast<ANSICHAR*>(Bytes.Get()), Bytes.Length());
		const bool Ok = Writer->Close() && !Writer->IsError();
		if (!Ok) Error = TEXT("Benchmark write failed: ") + Path;
		return Ok;
	}

	bool AppendUnique(const FString& Path, const FString& Header, const TArray<FString>& Fields,
		const TArray<int32>& Key, FString& Error)
	{
		FString Existing;
		if (!FPaths::FileExists(Path))
		{
			if (!SaveExclusive(Path, Header + TEXT("\n"), Error)) return false;
		}
		if (!FFileHelper::LoadFileToString(Existing, *Path)) { Error = TEXT("Cannot read benchmark file: ") + Path; return false; }
		TArray<TArray<FString>> Rows;
		TArray<FString> HeaderFields;
		Header.ParseIntoArray(HeaderFields, TEXT(","), false);
		if (!ParseCsv(Existing, Rows) || Rows.IsEmpty() || Rows[0] != HeaderFields)
		{
			Error = TEXT("Invalid or incomplete benchmark CSV: ") + Path; return false;
		}
		for (int32 I = 1; I < Rows.Num(); ++I)
		{
			if (Rows[I].Num() != Fields.Num()) { Error = TEXT("Benchmark CSV column count mismatch."); return false; }
			bool SameKey = true;
			for (int32 Column : Key) SameKey &= Rows[I][Column] == Fields[Column];
			if (SameKey)
			{
				if (Rows[I] == Fields) return true;
				Error = TEXT("Conflicting result already exists for this benchmark identity."); return false;
			}
		}
		if (!FFileHelper::SaveStringToFile(Csv(Fields), *Path, FFileHelper::EEncodingOptions::ForceUTF8WithoutBOM,
			&IFileManager::Get(), FILEWRITE_Append))
		{
			Error = TEXT("Cannot append benchmark result: ") + Path; return false;
		}
		return true;
	}
}

FString URLBenchmarkFunctionLibrary::NewBenchmarkRunIdentity(const FString& RunName)
{
	FString Safe;
	for (TCHAR C : RunName.Left(80))
		Safe.AppendChar(((C >= 'a' && C <= 'z') || (C >= 'A' && C <= 'Z') || (C >= '0' && C <= '9') || C == '-') ? C : TCHAR('_'));
	if (Safe.IsEmpty()) Safe = TEXT("GridBenchmark");
	return Safe + TEXT("_") + FGuid::NewGuid().ToString(EGuidFormats::Digits);
}

bool URLBenchmarkFunctionLibrary::ValidateGridLayout(int32 W, int32 H, const TArray<uint8>& Tiles,
	int32& Spawn, int32& Bonus, FString& Error)
{
	Spawn = Bonus = INDEX_NONE; Error.Reset();
	if (!Dimensions(W, H) || Tiles.Num() != static_cast<int64>(W) * H)
	{
		Error = TEXT("Layout dimensions and tile count do not describe a complete rectangle."); return false;
	}
	int32 Spawns = 0, Bonuses = 0;
	for (int32 I = 0; I < Tiles.Num(); ++I)
	{
		if (Tiles[I] > 4) { Error = TEXT("Unsupported tile type."); return false; }
		if (Tiles[I] == 4) { Spawn = I; ++Spawns; }
		if (Tiles[I] == 2) { Bonus = I; ++Bonuses; }
	}
	if (Spawns != 1 || Bonuses != 1)
	{
		Spawn = Bonus = INDEX_NONE;
		Error = TEXT("Curated layouts require exactly one Spawn and one primary Bonus; multiple bonuses are not supported."); return false;
	}
	return true;
}

bool URLBenchmarkFunctionLibrary::ValidateHardMapTiles(const TArray<FRLBenchmarkTile>& Rows,
	TArray<FRLBenchmarkLayout>& Layouts, FString& Fingerprint, FString& Error)
{
	Layouts.Reset(); Fingerprint.Reset(); Error.Reset();
	if (Rows.IsEmpty()) { Error = TEXT("Hard-map table is empty."); return false; }
	TMap<int32, TArray<FRLBenchmarkTile>> Groups;
	TMap<FString, TSet<int32>> Ids;
	for (const FRLBenchmarkTile& R : Rows) { Groups.FindOrAdd(R.MapNumber).Add(R); Ids.FindOrAdd(R.MapId).Add(R.MapNumber); }
	TArray<int32> Numbers; Groups.GetKeys(Numbers); Numbers.Sort();
	FString Canonical;
	for (int32 N : Numbers)
	{
		TArray<FRLBenchmarkTile>& Group = Groups[N];
		Group.Sort([](const FRLBenchmarkTile& A, const FRLBenchmarkTile& B)
		{
			if (A.TileIndex != B.TileIndex) return A.TileIndex < B.TileIndex;
			if (A.X != B.X) return A.X < B.X;
			if (A.Y != B.Y) return A.Y < B.Y;
			if (A.MapId != B.MapId) return A.MapId < B.MapId;
			return A.TileType < B.TileType;
		});
		FRLBenchmarkLayout L; L.MapNumber = N; L.MapId = Group[0].MapId;
		FString Serialized;
		int64 MaxX = -1, MaxY = -1;
		for (const FRLBenchmarkTile& R : Group)
		{
			Serialized += Csv({R.MapId, FString::FromInt(N), FString::FromInt(R.TileIndex), FString::FromInt(R.X), FString::FromInt(R.Y), FString::FromInt(R.TileType)});
			MaxX = FMath::Max(MaxX, static_cast<int64>(R.X)); MaxY = FMath::Max(MaxY, static_cast<int64>(R.Y));
			if (R.MapId.IsEmpty() || R.MapId != L.MapId || Ids[R.MapId].Num() != 1) L.Error = TEXT("Inconsistent or empty MapId/MapNumber identity.");
			if (R.X < 0 || R.Y < 0 || R.TileIndex < 0) L.Error = TEXT("Coordinates and TileIndex must be zero-based and non-negative.");
			if (R.TileType < 0 || R.TileType > 4) L.Error = TEXT("Unsupported tile type.");
		}
		L.Fingerprint = Sha1Lower(Serialized); Canonical += L.Fingerprint + TEXT("\n");
		if (MaxX >= MAX_int32 || MaxY >= MAX_int32 || !Dimensions(static_cast<int32>(MaxX + 1), static_cast<int32>(MaxY + 1)))
			L.Error = TEXT("Invalid or excessive hard-map dimensions.");
		else { L.Width = static_cast<int32>(MaxX + 1); L.Height = static_cast<int32>(MaxY + 1); }
		if (L.Error.IsEmpty())
		{
			if (Group.Num() != static_cast<int64>(L.Width) * L.Height) L.Error = TEXT("Missing or duplicate cells in hard-map rectangle.");
			else
			{
				TSet<int32> Seen;
				L.Tiles.Init(0, Group.Num());
				for (const FRLBenchmarkTile& R : Group)
				{
					const int64 Expected = static_cast<int64>(R.Y) * L.Width + R.X;
					if (R.TileIndex != Expected || !L.Tiles.IsValidIndex(R.TileIndex) || Seen.Contains(R.TileIndex))
					{
						L.Error = TEXT("Duplicate coordinate/index or TileIndex != Y * Width + X."); break;
					}
					Seen.Add(R.TileIndex); L.Tiles[R.TileIndex] = static_cast<uint8>(R.TileType);
				}
				if (L.Error.IsEmpty()) ValidateGridLayout(L.Width, L.Height, L.Tiles, L.SpawnIndex, L.BonusIndex, L.Error);
			}
		}
		if (!L.Error.IsEmpty()) { L.Tiles.Reset(); Error += FString::Printf(TEXT("Map %d (%s): %s\n"), N, *L.MapId, *L.Error); }
		Layouts.Add(MoveTemp(L));
	}
	Fingerprint = Sha1Lower(Canonical);
	return Error.IsEmpty();
}

bool URLBenchmarkFunctionLibrary::SnapshotHardMaps(const UDataTable* Table,
	TArray<FRLBenchmarkLayout>& Layouts, FString& Fingerprint, FString& Error)
{
	Layouts.Reset(); Fingerprint.Reset(); Error.Reset();
	if (!Table || !Table->GetRowStruct()) { Error = TEXT("Hard-map table is missing or has no row structure."); return false; }
	// Only authored fields of the explicitly supplied table are inspected. No Blueprint or actor state is mutated.
	TMap<FString, FProperty*> Fields;
	for (TFieldIterator<FProperty> P(Table->GetRowStruct()); P; ++P) Fields.Add(P->GetAuthoredName().ToLower(), *P);
	const TCHAR* Required[] = { TEXT("mapid"), TEXT("mapnumber"), TEXT("tileindex"), TEXT("x"), TEXT("y"), TEXT("tiletype") };
	for (const TCHAR* Key : Required)
		if (!Fields.Contains(Key)) { Error = FString::Printf(TEXT("Hard-map table lacks field '%s'."), Key); return false; }
	TArray<FRLBenchmarkTile> Rows;
	for (const auto& Pair : Table->GetRowMap())
	{
		const uint8* Data = Pair.Value;
		FRLBenchmarkTile R;
		FProperty* Id = Fields[TEXT("mapid")];
		if (const FStrProperty* S = CastField<FStrProperty>(Id)) R.MapId = S->GetPropertyValue_InContainer(Data);
		else if (const FNameProperty* Name = CastField<FNameProperty>(Id)) R.MapId = Name->GetPropertyValue_InContainer(Data).ToString();
		else { Error = TEXT("MapId must be a string or name."); return false; }
		int32* Values[] = { &R.MapNumber, &R.TileIndex, &R.X, &R.Y, &R.TileType };
		for (int32 I = 1; I < 6; ++I)
		{
			FProperty* P = Fields[Required[I]];
			const FNumericProperty* Numeric = CastField<FNumericProperty>(P);
			const void* Address = P->ContainerPtrToValuePtr<void>(Data);
			if (const FEnumProperty* Enum = CastField<FEnumProperty>(P)) Numeric = Enum->GetUnderlyingProperty();
			if (!Numeric || !Numeric->IsInteger()) { Error = TEXT("Hard-map coordinates, index, number and tile type must be integers/enums."); return false; }
			const int64 Value = Numeric->GetSignedIntPropertyValue(Address);
			if (Value < MIN_int32 || Value > MAX_int32) { Error = TEXT("Hard-map integer is out of range."); return false; }
			*Values[I - 1] = static_cast<int32>(Value);
		}
		Rows.Add(MoveTemp(R));
	}
	return ValidateHardMapTiles(Rows, Layouts, Fingerprint, Error);
}

bool URLBenchmarkFunctionLibrary::BuildSimpleGridLayout(int32 W, int32 H, TArray<uint8>& Tiles, FString& Error)
{
	Tiles.Reset(); Error.Reset();
	if (!Dimensions(W,H) || static_cast<int64>(W)*H < 2) { Error = TEXT("Fixed layout requires at least two cells and valid dimensions."); return false; }
	Tiles.Init(0, W*H); Tiles[0] = 4; Tiles.Last() = 2; return true;
}

bool URLBenchmarkFunctionLibrary::CalculateGridGeometry(int32 W, int32 H, float S, float Aspect,
	TArray<FTransform>& Borders, FVector& Camera, float& Distance, FString& Error)
{
	Borders.Reset(); Camera = FVector::ZeroVector; Distance = 0; Error.Reset();
	if (!Dimensions(W,H) || !FMath::IsFinite(S) || S <= 0 || !FMath::IsFinite(Aspect) || Aspect <= 0)
	{
		Error = TEXT("Invalid grid geometry dimensions, spacing or viewport aspect ratio."); return false;
	}
	const double X = (W-1)*S*0.5, Y = (H-1)*S*0.5;
	// Tiles use the 100-unit plane. Match the full visible inter-tile gap at the perimeter.
	const double Gap = FMath::Max(0.0, static_cast<double>(S)-100.0);
	const double InnerWidth = (W-1)*S+100.0+2*Gap;
	const double InnerHeight = (H-1)*S+100.0+2*Gap;
	const double Left = X-InnerWidth*0.5-50, Right = X+InnerWidth*0.5+50;
	const double Bottom = Y-InnerHeight*0.5-50, Top = Y+InnerHeight*0.5+50;
	Borders.Add(FTransform(FRotator::ZeroRotator, FVector(X,Bottom,30), FVector((InnerWidth+200)/100,1,1)));
	Borders.Add(FTransform(FRotator::ZeroRotator, FVector(X,Top,30), FVector((InnerWidth+200)/100,1,1)));
	Borders.Add(FTransform(FRotator::ZeroRotator, FVector(Left,Y,30), FVector(1,InnerHeight/100,1)));
	Borders.Add(FTransform(FRotator::ZeroRotator, FVector(Right,Y,30), FVector(1,InnerHeight/100,1)));
	// Top-down yaw=0 maps world Y to horizontal and world X to vertical; horizontal FOV is 90 degrees.
	Camera = FVector(X,Y,100 + 0.60 * FMath::Max(InnerHeight+200.0, (InnerWidth+200.0)*Aspect));
	Distance = FMath::Max(1,W+H-2);
	return true;
}

bool URLBenchmarkFunctionLibrary::BeginHardMapBenchmark(const FRLBenchmarkContext& C,
	const TArray<FRLBenchmarkLayout>& Layouts, FString& CsvPath, FString& Error)
{
	FString Base; CsvPath.Reset(); if (!Paths(C,Base,Error)) return false;
	if (C.StepLimit <= 0 || C.ViewRadius < 0 || C.CheckpointIndex < 0 || C.TrainingSteps < 0 || C.TrainingEpisodes < 0)
	{
		Error = TEXT("Invalid benchmark configuration: positive episode step limit and non-negative checkpoint data required."); return false;
	}
	CsvPath = Base + TEXT(".csv");
	FString Snapshot = SnapshotHeader + TEXT("\n");
	for (const FRLBenchmarkLayout& L : Layouts)
	{
		Snapshot += Csv(SnapshotFields(C,L));
	}
	const FString Path = SnapshotPath(Base,C);
	if (FPaths::FileExists(Path))
	{
		FString Existing;
		if (!FFileHelper::LoadFileToString(Existing,*Path) || Existing != Snapshot)
		{
			Error = TEXT("Benchmark identity already has a different immutable layout snapshot."); return false;
		}
	}
	else if (!SaveExclusive(Path,Snapshot,Error)) return false;
	if (!FPaths::FileExists(CsvPath) && !SaveExclusive(CsvPath,ResultHeader+TEXT("\n"),Error)) return false;
	return true;
}

bool URLBenchmarkFunctionLibrary::WriteHardMapResult(const FRLBenchmarkContext& C, const FRLBenchmarkLayout& L,
	const FString& Cause, int32 Steps, double Reward, const FString& CompletionError, FString& Error)
{
	FString Base; if (!Paths(C,Base,Error)) return false;
	TArray<TArray<FString>> Snapshot;
	if (!ReadRecords(SnapshotPath(Base,C),SnapshotHeader,Snapshot,Error)) return false;
	const TArray<FString> Expected = SnapshotFields(C,L);
	int32 Matches = 0;
	for (const auto& Row : Snapshot) if (Row[3] == FString::FromInt(L.MapNumber))
	{
		if (Row != Expected) { Error = TEXT("Result layout or configuration differs from its immutable snapshot."); return false; }
		++Matches;
	}
	if (Matches != 1) { Error = TEXT("Result map must occur exactly once in the evaluation snapshot."); return false; }
	FString Problem = CompletionError.IsEmpty() ? L.Error : CompletionError;
	const bool Terminal = Cause == TEXT("Bonus") || Cause == TEXT("LAVA") || Cause == TEXT("Repeat") || Cause == TEXT("Frames");
	if (Problem.IsEmpty() && (!Terminal || Steps <= 0 || Steps > C.StepLimit || C.StepLimit <= 0
		|| (Cause == TEXT("Frames") && Steps != C.StepLimit) || !FMath::IsFinite(Reward)))
	{
		Error = TEXT("Invalid terminal result, step count, reward or timeout boundary."); return false;
	}
	if (!FMath::IsFinite(Reward)) { Error = TEXT("Non-finite benchmark reward."); return false; }
	FString Model = C.ModelPath;
	if (!Model.EndsWith(TEXT(".bin"))) Model += TEXT(".bin");
	const bool Exists = !C.ModelPath.IsEmpty() && FPaths::FileExists(FPaths::ProjectSavedDir()/TEXT("Models")/Model);
	const FString Status = Problem.IsEmpty() ? TEXT("Completed") : TEXT("Failed");
	const FString Result = Problem.IsEmpty() ? (Cause == TEXT("Bonus") ? TEXT("Win") : TEXT("Loss")) : TEXT("Unavailable");
	return AppendUnique(Base+TEXT(".csv"),ResultHeader,
		{FString::FromInt(SchemaVersion),C.RunIdentity,C.CampaignId,C.RunName,C.ModelPath,Exists?TEXT("true"):TEXT("false"),Checkpoint(C),
		FString::FromInt(C.AgentSeed),FString::FromInt(C.CheckpointIndex),Kind(C),FString::FromInt(C.TrainingSteps),FString::FromInt(C.TrainingEpisodes),
		FString::FromInt(L.MapNumber),L.MapId,L.Fingerprint,C.TableFingerprint,FString::FromInt(L.Width),FString::FromInt(L.Height),
		FString::FromInt(C.ViewRadius),FString::FromInt(C.StepLimit),Result,Cause,FString::FromInt(Steps),Number(Reward),Status,Problem},
		{1,8,9,12},Error);
}

bool URLBenchmarkFunctionLibrary::FinishHardMapBenchmark(const FRLBenchmarkContext& C, int32 Expected,
	int32 Completed, int32 Wins, const FString& CompletionError, FString& Error)
{
	FString Base; if (!Paths(C,Base,Error)) return false;
	if (Expected < 0 || Completed < 0 || Completed > Expected || Wins < 0 || Wins > Completed)
	{
		Error = TEXT("Invalid benchmark summary counts."); return false;
	}
	const bool Complete = Expected > 0 && Completed == Expected && CompletionError.IsEmpty();
	TArray<TArray<FString>> Results;
	int32 RecordedCompleted = 0, RecordedWins = 0;
	TSet<FString> MapNumbers;
	if (FPaths::FileExists(Base+TEXT(".csv")))
	{
		if (!ReadRecords(Base+TEXT(".csv"),ResultHeader,Results,Error)) return false;
		for (const auto& Row : Results)
		{
			if (Row[1] != C.RunIdentity || Row[8] != FString::FromInt(C.CheckpointIndex) || Row[9] != Kind(C)) continue;
			if (MapNumbers.Contains(Row[12])) { Error = TEXT("Duplicate map in persisted benchmark results."); return false; }
			MapNumbers.Add(Row[12]);
			if (Row[24] == TEXT("Completed")) { ++RecordedCompleted; if (Row[20] == TEXT("Win")) ++RecordedWins; }
		}
	}
	if (RecordedCompleted != Completed || RecordedWins != Wins)
	{
		Error = TEXT("Benchmark summary counts do not match successfully persisted map results."); return false;
	}
	if (Complete)
	{
		TArray<TArray<FString>> Snapshot;
		if (!ReadRecords(SnapshotPath(Base,C),SnapshotHeader,Snapshot,Error)) return false;
		if (Snapshot.Num() != Expected || MapNumbers.Num() != Expected)
		{
			Error = TEXT("A completed benchmark must cover every map in its immutable snapshot."); return false;
		}
		for (const auto& Row : Snapshot) if (!MapNumbers.Contains(Row[3]))
		{
			Error = TEXT("A snapshot map is missing from persisted results."); return false;
		}
	}
	FString Problem = CompletionError;
	if (!Complete && Problem.IsEmpty()) Problem = TEXT("Benchmark is empty or incomplete.");
	return AppendUnique(Base+TEXT(".suites.csv"),SummaryHeader,
		{FString::FromInt(SchemaVersion),C.RunIdentity,FString::FromInt(C.CheckpointIndex),Kind(C),FString::FromInt(Expected),
		FString::FromInt(Completed),FString::FromInt(Wins),Expected>0?Number(static_cast<double>(Wins)/Expected):TEXT(""),
		Complete?TEXT("Completed"):TEXT("Failed"),Problem}, {1,2,3},Error);
}
