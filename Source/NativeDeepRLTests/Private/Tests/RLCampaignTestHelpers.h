// Copyright (c) 2026 Génialmanos. See LICENSE.txt.

#pragma once

// Shared helpers of the native campaign tests: small definitions on the reference environments,
// and access to the files a campaign writes under Saved.

#include "CoreMinimal.h"
#include "Campaign/RLCampaignEngine.h"
#include "Campaign/RLCampaignResults.h"
#include "HAL/FileManager.h"
#include "IO/RLPathPolicy.h"
#include "Misc/FileHelper.h"
#include "RLCampaignFunctionLibrary.h"
#include "RLExperimentTestHelpers.h"
#include "RLTestEnvironments.h"

namespace RLCampaignTestHelpers
{
	inline const TCHAR* ScriptedClassPath()
	{
		return TEXT("/Script/NativeDeepRLTests.RLScriptedTestEnvironment");
	}

	/** A small experiment with a final evaluation block of two short episodes. */
	inline FRLExperimentConfig MakeRowConfig(ERLAlgorithm Algorithm, int32 Budget)
	{
		FRLExperimentConfig Config = RLExperimentTestHelpers::MakeSmallConfig(Algorithm, Budget);
		Config.Evaluation.bEvaluateAtEnd = true;
		return Config;
	}

	inline FRLCampaignRow MakeRow(const TCHAR* Name, const FRLExperimentConfig& Config, int32 RepeatCount = 1, int32 SeedStart = 100, int32 SeedStep = 10)
	{
		FRLCampaignRow Row;
		Row.Name = Name;
		Row.RepeatCount = RepeatCount;
		Row.SeedStart = SeedStart;
		Row.SeedStep = SeedStep;
		Row.Experiment.Name = Name;
		Row.Experiment.Config = Config;
		return Row;
	}

	/** Two continuous rows on the reference cart-pole: SAC twice (seeds 100 and 110), then PPO once. */
	inline FRLCampaignDefinition MakeContinuousDefinition()
	{
		FRLCampaignDefinition Definition;
		Definition.Name = TEXT("automation continuous");
		Definition.Rows.Add(MakeRow(TEXT("sac"), MakeRowConfig(ERLAlgorithm::SAC, 150), 2));
		Definition.Rows.Add(MakeRow(TEXT("ppo"), MakeRowConfig(ERLAlgorithm::PPO, 150), 1, 7));
		return Definition;
	}

	/** DDPG on the scripted double with a fault given through the environment parameters. */
	inline FRLExperimentConfig MakeScriptedRowConfig(ERLTestEnvironmentFault Fault, int32 FaultAtStep)
	{
		FRLExperimentConfig Config = MakeRowConfig(ERLAlgorithm::DDPG, 30);
		Config.Environment.ClassPath = ScriptedClassPath();
		Config.Environment.Parameters.Add(TEXT("Fault"), static_cast<float>(Fault));
		Config.Environment.Parameters.Add(TEXT("FaultAtStep"), static_cast<float>(FaultAtStep));
		Config.Ddpg.BatchSize = 4;
		Config.Ddpg.WarmupSteps = 8;
		Config.Ddpg.ReplayBufferSize = 256;
		Config.Evaluation.bEvaluateAtEnd = false;
		return Config;
	}

	inline FString SavedPath(const FString& Relative)
	{
		FString Absolute;
		FString Error;
		RLPathPolicy::ResolveUnderRoot(RLPathPolicy::ERoot::Saved, Relative, Absolute, Error);
		return Absolute;
	}

	inline FString SnapshotPath(const FString& CampaignId)
	{
		return SavedPath(TEXT("Campaigns/") + CampaignId + TEXT(".definition.json"));
	}

	/** Removes everything a test campaign wrote. */
	inline void DeleteCampaignFiles(const FString& CampaignId)
	{
		if (CampaignId.IsEmpty())
		{
			return;
		}
		IFileManager& FileManager = IFileManager::Get();
		FileManager.Delete(*URLCampaignFunctionLibrary::GetCampaignProgressPath(CampaignId), false, true, true);
		FileManager.Delete(*URLCampaignFunctionLibrary::GetCampaignDonePath(CampaignId), false, true, true);
		FileManager.Delete(*SnapshotPath(CampaignId), false, true, true);
		FileManager.DeleteDirectory(*SavedPath(RLCampaignResults::GetCampaignFolder(CampaignId)), false, true);
		FileManager.DeleteDirectory(*SavedPath(TEXT("Models/") + RLCampaignResults::GetCampaignFolder(CampaignId)), false, true);
	}

	/** Deletes the files of the campaigns it is given when it goes out of scope. */
	struct FScopedCampaignCleanup
	{
		TArray<FString> CampaignIds;
		~FScopedCampaignCleanup()
		{
			for (const FString& CampaignId : CampaignIds)
			{
				DeleteCampaignFiles(CampaignId);
			}
		}
	};

	/** Advances until the campaign leaves the Running state. Returns false if it never does. */
	inline bool RunCampaignToEnd(FRLCampaignEngine& Engine)
	{
		for (int32 Guard = 0; Guard < 200000 && Engine.IsRunning(); ++Guard)
		{
			Engine.Advance(0.05);
		}
		return !Engine.IsRunning();
	}

	/** Data lines of a journal file (progress or done): everything but comments and the header. */
	inline TArray<FString> JournalLines(const FString& AbsolutePath)
	{
		TArray<FString> Lines;
		TArray<FString> Data;
		FFileHelper::LoadFileToStringArray(Lines, *AbsolutePath);
		for (const FString& Line : Lines)
		{
			if (!Line.IsEmpty() && !Line.StartsWith(TEXT("#")) && !Line.StartsWith(TEXT("RowName,")))
			{
				Data.Add(Line);
			}
		}
		return Data;
	}

	/** Text of the campaign's outcome file, or an empty string when there is none. */
	inline FString ReadOutcome(const FString& CampaignId)
	{
		FString Text;
		FFileHelper::LoadFileToString(Text, *SavedPath(RLCampaignResults::GetOutcomePath(CampaignId)));
		return Text;
	}

	inline bool FileExists(const FString& AbsolutePath)
	{
		return IFileManager::Get().FileExists(*AbsolutePath);
	}

	/** What two runs of the same row, repeat and seed must share. */
	inline FString RunSummary(const FRLCampaignRunResult& Result)
	{
		FString Text = FString::Printf(TEXT("%s r%d s%d %s %s steps=%d episodes=%d updates=%d warmup=%d training=%.17g"), *Result.RowName,
			Result.RepeatIndex, Result.Seed, *Result.Status, *Result.StopReason, Result.Counters.TotalSteps, Result.Counters.Episodes,
			Result.Counters.Updates, Result.Counters.WarmupActions, Result.Training.MeanReturn);
		for (const FRLEvaluationBlock& Block : Result.EvaluationBlocks)
		{
			Text += FString::Printf(TEXT(" block@%d=%.17g/%.17g"), Block.AtStep, Block.MeanReturn, Block.MeanSteps);
		}
		return Text;
	}
}
