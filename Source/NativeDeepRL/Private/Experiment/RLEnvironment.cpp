// Copyright (c) 2026 Génialmanos. See LICENSE.txt.

#include "Experiment/RLEnvironment.h"

namespace RLEnvironmentPrivate
{
	TArray<float> RLEnvironmentToFloats(const TArray<double>& Values)
	{
		TArray<float> Out;
		Out.Reserve(Values.Num());
		for (const double Value : Values)
		{
			Out.Add(static_cast<float>(Value));
		}
		return Out;
	}

	TArray<double> RLEnvironmentToDoubles(const TArray<float>& Values)
	{
		TArray<double> Out;
		Out.Reserve(Values.Num());
		for (const float Value : Values)
		{
			Out.Add(static_cast<double>(Value));
		}
		return Out;
	}

	FRLEnvironmentSpec RLEnvironmentMakeSpec(int32 ObservationDim, const FRLActionSpec& Action, double StepSeconds,
		int32 ExplicitStateSize, int32 MaxEpisodeSteps)
	{
		FRLEnvironmentSpec Spec;
		Spec.Observation = ObservationDim > 0 ? FRLObservationSpec::MakeVector(ObservationDim) : FRLObservationSpec();
		Spec.Action = Action;
		Spec.StepSeconds = static_cast<float>(StepSeconds);
		Spec.ExplicitStateSize = ExplicitStateSize;
		Spec.MaxEpisodeSteps = MaxEpisodeSteps;
		return Spec;
	}
}

bool FRLEnvironmentSpec::Validate(FString& OutError) const
{
	FString PartError;
	if (!Observation.Validate(PartError))
	{
		OutError = TEXT("observation spec is invalid: ") + PartError;
		return false;
	}
	if (!Action.Validate(PartError))
	{
		OutError = TEXT("action spec is invalid: ") + PartError;
		return false;
	}
	if (Action.Kind != ERLActionKind::Discrete && Action.Kind != ERLActionKind::ContinuousBox)
	{
		OutError = TEXT("the action kind must be Discrete or ContinuousBox");
		return false;
	}
	if (!FMath::IsFinite(StepSeconds) || StepSeconds < 0.0f)
	{
		OutError = TEXT("StepSeconds must be finite and not negative");
		return false;
	}
	if (ExplicitStateSize < 0 || MaxEpisodeSteps < 0)
	{
		OutError = TEXT("ExplicitStateSize and MaxEpisodeSteps must not be negative");
		return false;
	}
	return true;
}

int32 FRLEnvironmentSpec::GetObservationSize() const
{
	const int64 Total = Observation.TotalElements();
	return (Total > 0 && Total <= MAX_int32) ? static_cast<int32>(Total) : INDEX_NONE;
}

bool RLEnvironmentValidation::ValidateObservation(const FRLEnvironmentSpec& Spec, const TArray<float>& Observation, FString& OutError)
{
	const int32 ExpectedSize = Spec.GetObservationSize();
	if (Observation.Num() != ExpectedSize)
	{
		OutError = FString::Printf(TEXT("the observation has %d values but the spec declares %d"), Observation.Num(), ExpectedSize);
		return false;
	}
	for (int32 Index = 0; Index < Observation.Num(); ++Index)
	{
		if (!FMath::IsFinite(Observation[Index]))
		{
			OutError = FString::Printf(TEXT("observation value %d is not finite"), Index);
			return false;
		}
	}
	return true;
}

bool RLEnvironmentValidation::ValidateStepResult(const FRLEnvironmentSpec& Spec, const FRLEnvironmentStepResult& Result, FString& OutError)
{
	if (!ValidateObservation(Spec, Result.NextObservation, OutError))
	{
		return false;
	}
	if (!FMath::IsFinite(Result.Reward))
	{
		OutError = TEXT("the reward is not finite");
		return false;
	}
	return true;
}

bool RLEnvironmentValidation::ValidateAction(const FRLEnvironmentSpec& Spec, const FRLEnvironmentAction& Action, FString& OutError)
{
	if (Spec.Action.Kind == ERLActionKind::Discrete)
	{
		if (Action.DiscreteAction < 0 || Action.DiscreteAction >= Spec.Action.NumActions)
		{
			OutError = FString::Printf(TEXT("discrete action %d is outside [0, %d)"), Action.DiscreteAction, Spec.Action.NumActions);
			return false;
		}
		return true;
	}
	if (Action.ContinuousAction.Num() != Spec.Action.Low.Num())
	{
		OutError = FString::Printf(TEXT("the action has %d values but the spec declares %d"),
			Action.ContinuousAction.Num(), Spec.Action.Low.Num());
		return false;
	}
	for (int32 Index = 0; Index < Action.ContinuousAction.Num(); ++Index)
	{
		const float Value = Action.ContinuousAction[Index];
		if (!FMath::IsFinite(Value) || Value < Spec.Action.Low[Index] || Value > Spec.Action.High[Index])
		{
			OutError = FString::Printf(TEXT("action value %d (%g) is outside [%g, %g]"), Index, Value,
				Spec.Action.Low[Index], Spec.Action.High[Index]);
			return false;
		}
	}
	return true;
}

bool RLEnvironmentValidation::ImplementsEnvironment(const UObject* Object, FString& OutError)
{
	if (!IsValid(Object))
	{
		OutError = TEXT("the environment object is null or being destroyed");
		return false;
	}
	if (!Object->GetClass()->ImplementsInterface(URLEnvironment::StaticClass()))
	{
		OutError = FString::Printf(TEXT("class %s does not implement the RL Environment interface"), *Object->GetClass()->GetPathName());
		return false;
	}
	return true;
}

FRLEnvironmentSpec URLEnvironmentLibrary::MakeContinuousEnvironmentSpec(int32 ObservationDim, const TArray<double>& ActionLow,
	const TArray<double>& ActionHigh, double StepSeconds, int32 ExplicitStateSize, int32 MaxEpisodeSteps)
{
	using namespace RLEnvironmentPrivate;
	return RLEnvironmentMakeSpec(ObservationDim,
		FRLActionSpec::MakeContinuousBox(RLEnvironmentToFloats(ActionLow), RLEnvironmentToFloats(ActionHigh)),
		StepSeconds, ExplicitStateSize, MaxEpisodeSteps);
}

FRLEnvironmentSpec URLEnvironmentLibrary::MakeDiscreteEnvironmentSpec(int32 ObservationDim, int32 NumActions,
	double StepSeconds, int32 ExplicitStateSize, int32 MaxEpisodeSteps)
{
	return RLEnvironmentPrivate::RLEnvironmentMakeSpec(ObservationDim, FRLActionSpec::MakeDiscrete(NumActions),
		StepSeconds, ExplicitStateSize, MaxEpisodeSteps);
}

FRLEnvironmentStepResult URLEnvironmentLibrary::MakeEnvironmentStepResult(const TArray<double>& NextObservation, double Reward,
	bool bTerminated, bool bTruncated)
{
	FRLEnvironmentStepResult Result;
	Result.NextObservation = RLEnvironmentPrivate::RLEnvironmentToFloats(NextObservation);
	Result.Reward = static_cast<float>(Reward);
	Result.bTerminated = bTerminated;
	Result.bTruncated = bTruncated;
	return Result;
}

TArray<float> URLEnvironmentLibrary::MakeEnvironmentObservation(const TArray<double>& Observation)
{
	return RLEnvironmentPrivate::RLEnvironmentToFloats(Observation);
}

TArray<double> URLEnvironmentLibrary::GetContinuousAction(const FRLEnvironmentAction& Action)
{
	return RLEnvironmentPrivate::RLEnvironmentToDoubles(Action.ContinuousAction);
}

TArray<double> URLEnvironmentLibrary::GetExplicitState(const FRLEnvironmentResetRequest& Request)
{
	return RLEnvironmentPrivate::RLEnvironmentToDoubles(Request.ExplicitState);
}

double URLEnvironmentLibrary::ReadEnvironmentParameter(const TMap<FName, float>& Parameters, FName Name, double DefaultValue, bool& bFound)
{
	const float* Value = Parameters.Find(Name);
	bFound = Value != nullptr;
	return bFound ? static_cast<double>(*Value) : DefaultValue;
}

TArray<FName> URLEnvironmentLibrary::FindUnknownEnvironmentParameters(const TMap<FName, float>& Parameters, const TArray<FName>& KnownNames)
{
	TArray<FName> Unknown;
	for (const TPair<FName, float>& Parameter : Parameters)
	{
		if (!KnownNames.Contains(Parameter.Key))
		{
			Unknown.Add(Parameter.Key);
		}
	}
	Unknown.Sort(FNameLexicalLess());
	return Unknown;
}
