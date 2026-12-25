// Copyright (c) 2026 Génialmanos. See LICENSE.txt.

#include "RLCampaignFunctionLibrary.h"

#include "HAL/FileManager.h"
#include "HAL/PlatformFileManager.h"
#include "Misc/DateTime.h"
#include "Misc/FileHelper.h"
#include "Misc/Paths.h"

namespace
{
	/** Number of columns in a log line. A line with fewer columns is rejected. */
	constexpr int32 CampaignProgressColumnCount = 12;

	const TCHAR* CampaignProgressHeader = TEXT("RowName,RepeatIndex,Seed,RunName,Status,Episodes,TotalSteps,Wins,Losses,StopReason,StartedAt,EndedAt");

	/**
	 * RFC 4180 CSV escaping: a field is quoted as soon as it contains a comma, a quote or a line
	 * break, and its inner quotes are doubled.
	 *
	 * Needed even here, where fields are scalars or file names: StopReason and RunName partly come
	 * from text typed by the user. A home-made dialect (unusual delimiter, replaced commas) would make
	 * the file unreadable by standard tools and by the Unreal DataTable importer, which only knows
	 * this format.
	 */
	FString EscapeCsvField(const FString& In)
	{
		const bool bNeedsQuotes = In.Contains(TEXT(",")) || In.Contains(TEXT("\"")) || In.Contains(TEXT("\n")) || In.Contains(TEXT("\r"));
		if (!bNeedsQuotes)
		{
			return In;
		}

		FString Out = In;
		Out.ReplaceInline(TEXT("\""), TEXT("\"\""));
		return FString::Printf(TEXT("\"%s\""), *Out);
	}

	/**
	 * Splits a CSV line while honouring quotes. ParseIntoArray on the comma is not enough: it would
	 * cut inside an escaped field and the line would be wrongly rejected.
	 */
	TArray<FString> SplitCsvLine(const FString& Line)
	{
		TArray<FString> Fields;
		FString Current;
		bool bInQuotes = false;

		const int32 Len = Line.Len();
		for (int32 Index = 0; Index < Len; ++Index)
		{
			const TCHAR C = Line[Index];

			if (bInQuotes)
			{
				if (C == TEXT('"'))
				{
					// A doubled quote inside a field stands for a literal quote.
					if (Index + 1 < Len && Line[Index + 1] == TEXT('"'))
					{
						Current.AppendChar(TEXT('"'));
						++Index;
					}
					else
					{
						bInQuotes = false;
					}
				}
				else
				{
					Current.AppendChar(C);
				}
			}
			else if (C == TEXT('"'))
			{
				bInQuotes = true;
			}
			else if (C == TEXT(','))
			{
				Fields.Add(Current);
				Current.Reset();
			}
			else
			{
				Current.AppendChar(C);
			}
		}

		Fields.Add(Current);
		return Fields;
	}

	/** Serializes an entry as one CSV line, without a final line break. */
	FString EntryToCsvLine(const FRLCampaignProgressEntry& Entry)
	{
		TArray<FString> Fields;
		Fields.Reserve(CampaignProgressColumnCount);

		Fields.Add(EscapeCsvField(Entry.RowName.ToString()));
		Fields.Add(FString::FromInt(Entry.RepeatIndex));
		Fields.Add(FString::FromInt(Entry.Seed));
		Fields.Add(EscapeCsvField(Entry.RunName));
		Fields.Add(EscapeCsvField(Entry.Status));
		Fields.Add(FString::FromInt(Entry.Episodes));
		Fields.Add(FString::FromInt(Entry.TotalSteps));
		Fields.Add(FString::FromInt(Entry.Wins));
		Fields.Add(FString::FromInt(Entry.Losses));
		Fields.Add(EscapeCsvField(Entry.StopReason));
		Fields.Add(EscapeCsvField(Entry.StartedAt));
		Fields.Add(EscapeCsvField(Entry.EndedAt));

		return FString::Join(Fields, TEXT(","));
	}

	/** @return false if the line does not have the right number of columns; the entry must then be ignored. */
	bool CsvLineToEntry(const FString& Line, FRLCampaignProgressEntry& OutEntry)
	{
		const TArray<FString> Fields = SplitCsvLine(Line);
		if (Fields.Num() != CampaignProgressColumnCount)
		{
			return false;
		}

		OutEntry.RowName = FName(*Fields[0]);
		OutEntry.RepeatIndex = FCString::Atoi(*Fields[1]);
		OutEntry.Seed = FCString::Atoi(*Fields[2]);
		OutEntry.RunName = Fields[3];
		OutEntry.Status = Fields[4];
		OutEntry.Episodes = FCString::Atoi(*Fields[5]);
		OutEntry.TotalSteps = FCString::Atoi(*Fields[6]);
		OutEntry.Wins = FCString::Atoi(*Fields[7]);
		OutEntry.Losses = FCString::Atoi(*Fields[8]);
		OutEntry.StopReason = Fields[9];
		OutEntry.StartedAt = Fields[10];
		OutEntry.EndedAt = Fields[11];

		return true;
	}

	/** Repeat_count <= 1 means one execution. The rule lives here so that it is not duplicated. */
	int32 EffectiveRepeatCount(int32 RawCount)
	{
		return FMath::Max(1, RawCount);
	}

	/** Normalization shared with URLConfigFunctionLibrary::MakeSafeRunName. */
	FString SanitizeFileStem(const FString& In, const FString& Fallback)
	{
		FString Out = In.TrimStartAndEnd();
		Out.ReplaceInline(TEXT(" "), TEXT("_"));
		Out = FPaths::MakeValidFileName(Out, TEXT('_'));
		Out = Out.Left(80);
		return Out.IsEmpty() ? Fallback : Out;
	}
}

int32 URLCampaignFunctionLibrary::DeriveCampaignSeed(int32 SeedStart, int32 SeedStep, int32 RepeatIndex)
{
	// 64-bit arithmetic, then clamping: otherwise a large step over many repetitions would overflow
	// silently and two distinct repetitions could receive the same seed.
	const int64 Derived = static_cast<int64>(SeedStart) + static_cast<int64>(SeedStep) * static_cast<int64>(FMath::Max(0, RepeatIndex));

	return static_cast<int32>(FMath::Clamp<int64>(Derived, MIN_int32, MAX_int32));
}

bool URLCampaignFunctionLibrary::EvaluateStopConditions(
	int32 Episodes,
	int32 TotalSteps,
	int32 Wins,
	int32 Losses,
	float ElapsedSeconds,
	int32 MaxEpisodes,
	int32 MaxTotalSteps,
	int32 MaxWin,
	int32 MaxLose,
	float MaxWallClockSeconds,
	FString& OutStopReason)
{
	OutStopReason.Reset();

	// Fixed order, so that a given run always reports the same reason when two criteria trigger on
	// the same step.
	if (MaxEpisodes > 0 && Episodes >= MaxEpisodes)
	{
		OutStopReason = TEXT("MaxEpisodes");
		return true;
	}

	if (MaxTotalSteps > 0 && TotalSteps >= MaxTotalSteps)
	{
		OutStopReason = TEXT("MaxTotalSteps");
		return true;
	}

	if (MaxWin > 0 && Wins >= MaxWin)
	{
		OutStopReason = TEXT("MaxWin");
		return true;
	}

	if (MaxLose > 0 && Losses >= MaxLose)
	{
		OutStopReason = TEXT("MaxLose");
		return true;
	}

	if (MaxWallClockSeconds > 0.0f && ElapsedSeconds >= MaxWallClockSeconds)
	{
		OutStopReason = TEXT("MaxWallClock");
		return true;
	}

	return false;
}

bool URLCampaignFunctionLibrary::HasAnyStopCondition(int32 MaxEpisodes, int32 MaxTotalSteps, int32 MaxWin, int32 MaxLose, float MaxWallClockSeconds)
{
	return MaxEpisodes > 0 || MaxTotalSteps > 0 || MaxWin > 0 || MaxLose > 0 || MaxWallClockSeconds > 0.0f;
}

FString URLCampaignFunctionLibrary::GetCampaignDirectory()
{
	return FPaths::Combine(FPaths::ProjectSavedDir(), TEXT("Campaigns"));
}

FString URLCampaignFunctionLibrary::GetCampaignProgressPath(const FString& CampaignId)
{
	const FString Stem = SanitizeFileStem(CampaignId, TEXT("campaign"));
	return FPaths::Combine(GetCampaignDirectory(), Stem + TEXT(".progress.csv"));
}

FString URLCampaignFunctionLibrary::GetCampaignDonePath(const FString& CampaignId)
{
	const FString Stem = SanitizeFileStem(CampaignId, TEXT("campaign"));
	return FPaths::Combine(GetCampaignDirectory(), Stem + TEXT(".done.csv"));
}

bool URLCampaignFunctionLibrary::HasCampaignInProgress(const FString& CampaignId)
{
	return FPlatformFileManager::Get().GetPlatformFile().FileExists(*GetCampaignProgressPath(CampaignId));
}

TArray<FString> URLCampaignFunctionLibrary::ListCampaignsInProgress()
{
	TArray<FString> Ids;

	TArray<FString> FileNames;
	IFileManager::Get().FindFiles(FileNames, *FPaths::Combine(GetCampaignDirectory(), TEXT("*.progress.csv")), true, false);

	Ids.Reserve(FileNames.Num());
	for (const FString& FileName : FileNames)
	{
		// FindFiles returns only the file name; GetBaseFilename would only strip ".csv".
		FString Id = FileName;
		Id.RemoveFromEnd(TEXT(".progress.csv"));
		Ids.Add(Id);
	}

	// FindFiles guarantees no order. Identifiers end with a YYYY.MM.DD-HH.MM.SS timestamp, so for
	// equal labels the alphabetical order is the chronological order: the last entry is the most
	// recent campaign, which a "Resume" button needs.
	Ids.Sort();

	return Ids;
}

bool URLCampaignFunctionLibrary::BeginCampaignProgress(const FString& CampaignId, const FString& TablePath)
{
	const FString Path = GetCampaignProgressPath(CampaignId);

	IPlatformFile& PlatformFile = FPlatformFileManager::Get().GetPlatformFile();
	if (PlatformFile.FileExists(*Path))
	{
		// Resume: the existing log is the progress to keep.
		return true;
	}

	if (!PlatformFile.CreateDirectoryTree(*GetCampaignDirectory()))
	{
		return false;
	}

	// The commented header carries the campaign metadata. Reading skips '#' lines, so more keys can be
	// added later without breaking logs that were already written.
	const FString Header = FString::Printf(
		TEXT("#campaign_id=%s;table=%s;created=%s\n%s\n"),
		*SanitizeFileStem(CampaignId, TEXT("campaign")),
		*TablePath,
		*FDateTime::UtcNow().ToIso8601(),
		CampaignProgressHeader);

	return FFileHelper::SaveStringToFile(Header, *Path, FFileHelper::EEncodingOptions::ForceUTF8WithoutBOM);
}

bool URLCampaignFunctionLibrary::AppendCampaignProgress(const FString& CampaignId, const FRLCampaignProgressEntry& Entry)
{
	const FString Path = GetCampaignProgressPath(CampaignId);
	const FString Line = EntryToCsvLine(Entry) + TEXT("\n");

	return FFileHelper::SaveStringToFile(
		Line,
		*Path,
		FFileHelper::EEncodingOptions::ForceUTF8WithoutBOM,
		&IFileManager::Get(),
		FILEWRITE_Append);
}

bool URLCampaignFunctionLibrary::ReadCampaignProgress(const FString& CampaignId, TArray<FRLCampaignProgressEntry>& OutEntries, FString& OutTablePath, int32& OutDiscardedLines)
{
	OutEntries.Reset();
	OutTablePath.Reset();
	OutDiscardedLines = 0;

	TArray<FString> Lines;
	if (!FFileHelper::LoadFileToStringArray(Lines, *GetCampaignProgressPath(CampaignId)))
	{
		return false;
	}

	for (const FString& RawLine : Lines)
	{
		const FString Line = RawLine.TrimStartAndEnd();
		if (Line.IsEmpty())
		{
			continue;
		}

		if (Line.StartsWith(TEXT("#")))
		{
			// Metadata: only the table path is extracted; the other keys are informative.
			const int32 TableKeyIndex = Line.Find(TEXT("table="));
			if (TableKeyIndex != INDEX_NONE)
			{
				FString Remainder = Line.Mid(TableKeyIndex + 6);
				int32 SeparatorIndex = INDEX_NONE;
				if (Remainder.FindChar(TEXT(';'), SeparatorIndex))
				{
					Remainder = Remainder.Left(SeparatorIndex);
				}
				OutTablePath = Remainder;
			}
			continue;
		}

		if (Line.StartsWith(TEXT("RowName,")))
		{
			continue;
		}

		FRLCampaignProgressEntry Entry;
		if (CsvLineToEntry(Line, Entry))
		{
			OutEntries.Add(Entry);
		}
		else
		{
			// Normal case after a crash during an append: the last line is truncated. The affected run
			// will be replayed, since its (row, repetition) pair is absent again.
			++OutDiscardedLines;
		}
	}

	return true;
}

bool URLCampaignFunctionLibrary::FinalizeCampaignProgress(const FString& CampaignId)
{
	const FString ProgressPath = GetCampaignProgressPath(CampaignId);
	const FString DonePath = GetCampaignDonePath(CampaignId);

	IPlatformFile& PlatformFile = FPlatformFileManager::Get().GetPlatformFile();
	if (!PlatformFile.FileExists(*ProgressPath))
	{
		return false;
	}

	// An existing .done.csv would come from an earlier campaign with the same name. It is not
	// overwritten: that would destroy the index of a finished campaign, which no other file rebuilds.
	if (PlatformFile.FileExists(*DonePath))
	{
		return false;
	}

	return IFileManager::Get().Move(*DonePath, *ProgressPath);
}

bool URLCampaignFunctionLibrary::ComputeCampaignResumePoint(
	const TArray<FName>& RowNames,
	const TArray<int32>& RepeatCounts,
	const TArray<FRLCampaignProgressEntry>& Entries,
	int32& OutRowIndex,
	int32& OutRepeatIndex,
	int32& OutRemaining)
{
	OutRowIndex = INDEX_NONE;
	OutRepeatIndex = INDEX_NONE;
	OutRemaining = 0;

	if (RowNames.Num() != RepeatCounts.Num())
	{
		// Misaligned arrays: resuming would target the wrong row. Better to return nothing.
		return false;
	}

	// A (row, repetition) pair already logged is done, whatever its status: replaying a "Failed"
	// run loops forever if its configuration is invalid.
	TSet<TPair<FName, int32>> Done;
	Done.Reserve(Entries.Num());
	for (const FRLCampaignProgressEntry& Entry : Entries)
	{
		Done.Add(TPair<FName, int32>(Entry.RowName, Entry.RepeatIndex));
	}

	for (int32 RowIndex = 0; RowIndex < RowNames.Num(); ++RowIndex)
	{
		const int32 Repeats = EffectiveRepeatCount(RepeatCounts[RowIndex]);

		for (int32 RepeatIndex = 0; RepeatIndex < Repeats; ++RepeatIndex)
		{
			if (Done.Contains(TPair<FName, int32>(RowNames[RowIndex], RepeatIndex)))
			{
				continue;
			}

			if (OutRowIndex == INDEX_NONE)
			{
				OutRowIndex = RowIndex;
				OutRepeatIndex = RepeatIndex;
			}

			++OutRemaining;
		}
	}

	return OutRowIndex != INDEX_NONE;
}

int32 URLCampaignFunctionLibrary::CountCampaignRuns(const TArray<int32>& RepeatCounts)
{
	int32 Total = 0;
	for (const int32 Count : RepeatCounts)
	{
		Total += EffectiveRepeatCount(Count);
	}
	return Total;
}

FString URLCampaignFunctionLibrary::MakeCampaignId(const FString& Label, bool bAppendTimestamp)
{
	FString Id = SanitizeFileStem(Label, TEXT("campaign"));

	if (bAppendTimestamp)
	{
		Id += TEXT("_") + FDateTime::UtcNow().ToString(TEXT("%Y.%m.%d-%H.%M.%S"));
	}

	return Id;
}

FString URLCampaignFunctionLibrary::NowTimestamp()
{
	// UTC rather than local time: otherwise a campaign that crosses a daylight-saving change would
	// produce two runs with timestamps that go backwards.
	return FDateTime::UtcNow().ToIso8601();
}
