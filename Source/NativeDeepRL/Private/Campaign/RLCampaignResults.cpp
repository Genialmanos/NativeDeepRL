// Copyright (c) 2026 Génialmanos. See LICENSE.txt.

#include "Campaign/RLCampaignResults.h"

#include "Dom/JsonObject.h"
#include "HAL/FileManager.h"
#include "IO/RLPathPolicy.h"
#include "JsonObjectConverter.h"
#include "Misc/FileHelper.h"
#include "Misc/Guid.h"
#include "Misc/Paths.h"
#include "Serialization/JsonSerializer.h"
#include "Serialization/JsonWriter.h"

namespace RLCampaignResultsPrivate
{
	const TCHAR* const RLResultsSummaryHeader =
		TEXT("RowName,RepeatIndex,Seed,RunName,Status,StopReason,TotalSteps,Episodes,Updates,WallSeconds,")
		TEXT("TrainingMeanReturn,TrainingLastEpisodesMeanReturn,FinalEvaluationStep,FinalEvaluationEpisodes,FinalMeanReturn,")
		TEXT("FinalMeanSteps,FinalTerminated,FinalTruncated,FinalTaskMetricSums,ModelPrefix,Error");

	/** RFC 4180: quote a field that holds a comma, a quote or a line break, and double its quotes. */
	FString RLResultsCsv(const FString& Field)
	{
		if (!Field.Contains(TEXT(",")) && !Field.Contains(TEXT("\"")) && !Field.Contains(TEXT("\n")) && !Field.Contains(TEXT("\r")))
		{
			return Field;
		}
		return TEXT("\"") + Field.Replace(TEXT("\""), TEXT("\"\"")) + TEXT("\"");
	}

	FString RLResultsNumber(double Value)
	{
		return FString::Printf(TEXT("%.9g"), Value);
	}
}

FString RLCampaignResults::GetCampaignFolder(const FString& CampaignId)
{
	return TEXT("Campaigns/") + CampaignId;
}

FString RLCampaignResults::GetRunResultPath(const FString& CampaignId, const FString& RunName)
{
	return GetCampaignFolder(CampaignId) + TEXT("/runs/") + RunName + TEXT(".result.json");
}

FString RLCampaignResults::GetOutcomePath(const FString& CampaignId)
{
	return GetCampaignFolder(CampaignId) + TEXT("/outcome.json");
}

FString RLCampaignResults::GetSummaryPath(const FString& CampaignId)
{
	return GetCampaignFolder(CampaignId) + TEXT("/summary.csv");
}

FString RLCampaignResults::GetModelPrefix(const FString& CampaignId, const FString& RunName)
{
	return GetCampaignFolder(CampaignId) + TEXT("/") + RunName + TEXT("/Agent");
}

FRLTrainingSummary RLCampaignResults::MakeTrainingSummary(const TArray<float>& EpisodeReturns, const TArray<int32>& EpisodeSteps)
{
	FRLTrainingSummary Summary;
	Summary.Episodes = EpisodeReturns.Num();
	if (Summary.Episodes == 0)
	{
		return Summary;
	}
	double ReturnSum = 0.0;
	for (const float Return : EpisodeReturns)
	{
		ReturnSum += Return;
	}
	double StepSum = 0.0;
	for (const int32 Steps : EpisodeSteps)
	{
		StepSum += Steps;
	}
	Summary.MeanReturn = ReturnSum / Summary.Episodes;
	Summary.MeanSteps = EpisodeSteps.IsEmpty() ? 0.0 : StepSum / EpisodeSteps.Num();
	Summary.LastEpisodesCount = FMath::Min(100, Summary.Episodes);
	double LastSum = 0.0;
	for (int32 Index = Summary.Episodes - Summary.LastEpisodesCount; Index < Summary.Episodes; ++Index)
	{
		LastSum += EpisodeReturns[Index];
	}
	Summary.LastEpisodesMeanReturn = LastSum / Summary.LastEpisodesCount;
	return Summary;
}

bool RLCampaignResults::WriteTextFile(const FString& RelativePath, const FString& Text, bool bMustBeNew, FString& OutError)
{
	FString AbsolutePath;
	if (!RLPathPolicy::ResolveUnderRoot(RLPathPolicy::ERoot::Saved, RelativePath, AbsolutePath, OutError))
	{
		return false;
	}
	IFileManager& FileManager = IFileManager::Get();
	if (bMustBeNew && FileManager.FileExists(*AbsolutePath))
	{
		OutError = TEXT("the file already exists: ") + AbsolutePath;
		return false;
	}
	FileManager.MakeDirectory(*FPaths::GetPath(AbsolutePath), true);
	const FString TemporaryPath = AbsolutePath + TEXT(".") + FGuid::NewGuid().ToString(EGuidFormats::Digits) + TEXT(".tmp");
	if (!FFileHelper::SaveStringToFile(Text, *TemporaryPath, FFileHelper::EEncodingOptions::ForceUTF8WithoutBOM)
		|| !FileManager.Move(*AbsolutePath, *TemporaryPath, /*bReplace*/ !bMustBeNew, /*bEvenIfReadOnly*/ true))
	{
		FileManager.Delete(*TemporaryPath, false, true, true);
		OutError = TEXT("could not write ") + AbsolutePath;
		return false;
	}
	return true;
}

bool RLCampaignResults::WriteRunResult(const FRLCampaignRunResult& Result, FString& OutError)
{
	const TSharedRef<FJsonObject> Object = MakeShared<FJsonObject>();
	FString Json;
	if (!FJsonObjectConverter::UStructToJsonObject(FRLCampaignRunResult::StaticStruct(), &Result, Object, 0, 0)
		|| !FJsonSerializer::Serialize(Object, TJsonWriterFactory<>::Create(&Json)))
	{
		OutError = TEXT("the run result could not be serialized");
		return false;
	}
	return WriteTextFile(GetRunResultPath(Result.CampaignId, Result.RunName), Json, /*bMustBeNew*/ false, OutError);
}

bool RLCampaignResults::AppendSummary(const FRLCampaignRunResult& Result, FString& OutError)
{
	using namespace RLCampaignResultsPrivate;
	FString AbsolutePath;
	if (!RLPathPolicy::ResolveUnderRoot(RLPathPolicy::ERoot::Saved, GetSummaryPath(Result.CampaignId), AbsolutePath, OutError))
	{
		return false;
	}
	IFileManager& FileManager = IFileManager::Get();
	FString Text;
	if (!FileManager.FileExists(*AbsolutePath))
	{
		FileManager.MakeDirectory(*FPaths::GetPath(AbsolutePath), true);
		Text = FString(RLResultsSummaryHeader) + TEXT("\n");
	}

	const FRLEvaluationBlock* Final = Result.EvaluationBlocks.IsEmpty() ? nullptr : &Result.EvaluationBlocks.Last();
	FString TaskMetrics;
	if (Final)
	{
		TArray<FName> Names;
		Final->TaskMetricSums.GetKeys(Names);
		Names.Sort(FNameLexicalLess());
		for (const FName Name : Names)
		{
			TaskMetrics += FString::Printf(TEXT("%s%s=%s/%d"), TaskMetrics.IsEmpty() ? TEXT("") : TEXT(";"), *Name.ToString(),
				*RLResultsNumber(Final->TaskMetricSums[Name]), Final->TaskMetricCounts.FindRef(Name));
		}
	}
	const TArray<FString> Fields = {
		RLResultsCsv(Result.RowName),
		FString::FromInt(Result.RepeatIndex),
		FString::FromInt(Result.Seed),
		RLResultsCsv(Result.RunName),
		RLResultsCsv(Result.Status),
		RLResultsCsv(Result.StopReason),
		FString::FromInt(Result.Counters.TotalSteps),
		FString::FromInt(Result.Counters.Episodes),
		FString::FromInt(Result.Counters.Updates),
		RLResultsNumber(Result.Counters.ElapsedSeconds),
		RLResultsNumber(Result.Training.MeanReturn),
		RLResultsNumber(Result.Training.LastEpisodesMeanReturn),
		Final ? FString::FromInt(Final->AtStep) : FString(),
		Final ? FString::FromInt(Final->Episodes.Num()) : FString(),
		Final ? RLResultsNumber(Final->MeanReturn) : FString(),
		Final ? RLResultsNumber(Final->MeanSteps) : FString(),
		Final ? FString::FromInt(Final->TerminatedCount) : FString(),
		Final ? FString::FromInt(Final->TruncatedCount) : FString(),
		RLResultsCsv(TaskMetrics),
		RLResultsCsv(Result.ModelPrefix),
		RLResultsCsv(Result.Error),
	};
	Text += FString::Join(Fields, TEXT(",")) + TEXT("\n");
	if (!FFileHelper::SaveStringToFile(Text, *AbsolutePath, FFileHelper::EEncodingOptions::ForceUTF8WithoutBOM, &FileManager, FILEWRITE_Append))
	{
		OutError = TEXT("could not append to ") + AbsolutePath;
		return false;
	}
	return true;
}
