// Copyright (c) 2026 Génialmanos. See LICENSE.txt.

#include "RLTestEnvironments.h"

#include <limits>

bool URLScriptedTestEnvironment::GetRLEnvironmentSpec_Implementation(FRLEnvironmentSpec& OutSpec)
{
	if (Fault == ERLTestEnvironmentFault::RefuseSpec)
	{
		return false;
	}
	OutSpec = FRLEnvironmentSpec();
	if (Fault != ERLTestEnvironmentFault::InvalidSpec)
	{
		OutSpec.Observation = FRLObservationSpec::MakeVector(2);
	}
	OutSpec.Action = FRLActionSpec::MakeContinuousBox({ -1.0f }, { 1.0f });
	OutSpec.ExplicitStateSize = ExplicitStateSize;
	OutSpec.MaxEpisodeSteps = EpisodeLength;
	return true;
}

bool URLScriptedTestEnvironment::SetRLExternalControl_Implementation(bool bEnabled)
{
	ControlCalls.Add(bEnabled);
	return Fault != ERLTestEnvironmentFault::RefuseControl || !bEnabled;
}

bool URLScriptedTestEnvironment::ApplyRLEnvironmentParameters_Implementation(const TMap<FName, float>& Parameters, FString& OutError)
{
	// The script can also be set through parameters, so that a campaign row can describe a faulty
	// environment that a provider then creates from its class path.
	for (const TPair<FName, float>& Parameter : Parameters)
	{
		const int32 Integer = FMath::RoundToInt32(Parameter.Value);
		if (Parameter.Key == FName(TEXT("Fault")))
		{
			Fault = static_cast<ERLTestEnvironmentFault>(Integer);
		}
		else if (Parameter.Key == FName(TEXT("FaultAtStep")))
		{
			FaultAtStep = Integer;
		}
		else if (Parameter.Key == FName(TEXT("TerminateAtStep")))
		{
			TerminateAtStep = Integer;
		}
		else if (Parameter.Key != FName(TEXT("Gain")))
		{
			OutError = FString::Printf(TEXT("unknown parameter \"%s\""), *Parameter.Key.ToString());
			return false;
		}
	}
	AppliedParameters = Parameters;
	return true;
}

bool URLScriptedTestEnvironment::ResetRLEnvironment_Implementation(const FRLEnvironmentResetRequest& Request, TArray<float>& OutObservation)
{
	Resets.Add(Request);
	if (Fault == ERLTestEnvironmentFault::RefuseReset)
	{
		return false;
	}
	EpisodeIndex = Request.EpisodeIndex;
	StepInEpisode = 0;
	bActive = true;
	OutObservation = { static_cast<float>(EpisodeIndex), 0.0f };
	if (Fault == ERLTestEnvironmentFault::WrongSizeOnReset)
	{
		OutObservation.Add(0.0f);
	}
	return true;
}

bool URLScriptedTestEnvironment::StepRLEnvironment_Implementation(const FRLEnvironmentAction& Action, FRLEnvironmentStepResult& OutResult)
{
	if (!bActive || Action.ContinuousAction.Num() != 1)
	{
		return false;
	}
	const bool bFaultNow = TotalSteps == FaultAtStep;
	if (bFaultNow && Fault == ERLTestEnvironmentFault::RefuseStep)
	{
		return false;
	}
	Actions.Add(Action.ContinuousAction[0]);
	++TotalSteps;
	++StepInEpisode;

	OutResult = FRLEnvironmentStepResult();
	OutResult.NextObservation = { static_cast<float>(EpisodeIndex), static_cast<float>(StepInEpisode) };
	OutResult.Reward = Action.ContinuousAction[0];
	OutResult.bTerminated = TerminateAtStep > 0 && StepInEpisode == TerminateAtStep;
	OutResult.bTruncated = StepInEpisode >= EpisodeLength;
	if (bFaultNow)
	{
		switch (Fault)
		{
		case ERLTestEnvironmentFault::NaNObservation:
			OutResult.NextObservation[1] = std::numeric_limits<float>::quiet_NaN();
			break;
		case ERLTestEnvironmentFault::WrongSizeObservation:
			OutResult.NextObservation.Add(0.0f);
			break;
		case ERLTestEnvironmentFault::NaNReward:
			OutResult.Reward = std::numeric_limits<float>::infinity();
			break;
		default:
			break;
		}
	}
	bActive = !(OutResult.bTerminated || OutResult.bTruncated);
	return true;
}
