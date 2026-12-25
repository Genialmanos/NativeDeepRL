// Copyright (c) 2026 Génialmanos. See LICENSE.txt.

#include "Experiment/RLReferenceEnvironments.h"

#include "CartPoleSwingUpDynamics.h"
#include "Math/RandomStream.h"

namespace RLReferenceEnvironmentsPrivate
{
	const FName RLRefRewardProfileName(TEXT("RewardProfile"));
	const FName RLRefTrackLengthName(TEXT("TrackLengthMeters"));
	const FName RLRefPoleLengthName(TEXT("PoleLengthMeters"));
	const FName RLRefMaxForceName(TEXT("MaxForceNewtons"));
	const FName RLRefLengthName(TEXT("Length"));
	const FName RLRefMaxEpisodeStepsName(TEXT("MaxEpisodeSteps"));

	/** Seed of one episode's start, with the wrap-around of 32-bit integer arithmetic. */
	int32 RLRefEpisodeSeed(int32 Seed, int32 EpisodeIndex)
	{
		return static_cast<int32>(static_cast<uint32>(Seed) + static_cast<uint32>(EpisodeIndex) * 7919u);
	}

	/** exp(-ln(10) * (Value / Margin)^2): 1 at zero, 0.1 at the margin. */
	double RLRefTolerance(double Value, double Margin)
	{
		const double Ratio = Value / Margin;
		return FMath::Exp(-2.302585092994046 * Ratio * Ratio);
	}

	/** True when Value is an integer inside [Low, High]; parameters travel as floats. */
	bool RLRefReadInteger(float Value, int32 Low, int32 High, int32& OutValue)
	{
		const float Rounded = FMath::RoundToFloat(Value);
		if (!FMath::IsFinite(Value) || Rounded != Value || Rounded < static_cast<float>(Low) || Rounded > static_cast<float>(High))
		{
			return false;
		}
		OutValue = static_cast<int32>(Rounded);
		return true;
	}
}

// --- Cart-pole swing-up ---------------------------------------------------------------------------

bool URLCartPoleSwingUpReferenceEnvironment::GetRLEnvironmentSpec_Implementation(FRLEnvironmentSpec& OutSpec)
{
	OutSpec = FRLEnvironmentSpec();
	OutSpec.Observation = FRLObservationSpec::MakeVector(ObservationSize);
	OutSpec.Action = FRLActionSpec::MakeContinuousBox({ -1.0f }, { 1.0f });
	OutSpec.StepSeconds = StepSeconds;
	OutSpec.ExplicitStateSize = StateSize;
	OutSpec.MaxEpisodeSteps = EpisodeStepLimit;
	return true;
}

bool URLCartPoleSwingUpReferenceEnvironment::ApplyRLEnvironmentParameters_Implementation(const TMap<FName, float>& InParameters, FString& OutError)
{
	using namespace RLReferenceEnvironmentsPrivate;
	// Build candidates first: a refused set changes nothing.
	FCartPoleParameters NewParameters = Parameters;
	int32 NewRewardProfile = RewardProfile;
	for (const TPair<FName, float>& Parameter : InParameters)
	{
		if (Parameter.Key == RLRefRewardProfileName)
		{
			if (!RLRefReadInteger(Parameter.Value, 0, 1, NewRewardProfile))
			{
				OutError = FString::Printf(TEXT("RewardProfile must be 0 or 1 (got %g)"), Parameter.Value);
				return false;
			}
		}
		else if (Parameter.Key == RLRefTrackLengthName)
		{
			NewParameters.TrackLengthMeters = Parameter.Value;
		}
		else if (Parameter.Key == RLRefPoleLengthName)
		{
			NewParameters.PoleLengthMeters = Parameter.Value;
		}
		else if (Parameter.Key == RLRefMaxForceName)
		{
			NewParameters.MaxForceNewtons = Parameter.Value;
		}
		else
		{
			OutError = FString::Printf(TEXT("unknown parameter \"%s\""), *Parameter.Key.ToString());
			return false;
		}
	}
	if (!UCartPoleDynamics::IsValidCartPoleParameters(NewParameters))
	{
		OutError = TEXT("the track length (2 to 10 m), pole length (0.5 to 1.2 m) or maximum force (5 to 20 N) is out of range");
		return false;
	}
	Parameters = NewParameters;
	RewardProfile = NewRewardProfile;
	bEpisodeActive = false;
	return true;
}

bool URLCartPoleSwingUpReferenceEnvironment::ResetRLEnvironment_Implementation(const FRLEnvironmentResetRequest& Request, TArray<float>& OutObservation)
{
	using namespace RLReferenceEnvironmentsPrivate;
	FCartPoleState NewState;
	if (Request.bUseExplicitState)
	{
		if (Request.ExplicitState.Num() != StateSize)
		{
			return false;
		}
		for (const float Value : Request.ExplicitState)
		{
			if (!FMath::IsFinite(Value))
			{
				return false;
			}
		}
		NewState.Position = Request.ExplicitState[0];
		NewState.Velocity = Request.ExplicitState[1];
		NewState.Angle = Request.ExplicitState[2];
		NewState.AngularVelocity = Request.ExplicitState[3];
		if (FMath::Abs(NewState.Position) > Parameters.TrackLengthMeters * 0.5)
		{
			return false;
		}
	}
	else
	{
		FRandomStream Stream(RLRefEpisodeSeed(Request.Seed, Request.EpisodeIndex));
		NewState.Position = Stream.FRandRange(-0.05f, 0.05f);
		NewState.Velocity = Stream.FRandRange(-0.05f, 0.05f);
		NewState.Angle = UE_DOUBLE_PI + Stream.FRandRange(-0.05f, 0.05f);
		NewState.AngularVelocity = Stream.FRandRange(-0.05f, 0.05f);
	}
	State = NewState;
	ElapsedSteps = 0;
	bEpisodeActive = true;
	OutObservation = MakeObservation(State, Parameters);
	return true;
}

bool URLCartPoleSwingUpReferenceEnvironment::StepRLEnvironment_Implementation(const FRLEnvironmentAction& Action, FRLEnvironmentStepResult& OutResult)
{
	if (!bEpisodeActive || Action.ContinuousAction.Num() != 1 || !FMath::IsFinite(Action.ContinuousAction[0]))
	{
		return false;
	}
	const float NormalizedAction = FMath::Clamp(Action.ContinuousAction[0], -1.0f, 1.0f);
	const FCartPoleStepResult Step = UCartPoleSwingUpDynamics::StepCartPoleSwingUpConfigured(State, NormalizedAction, ElapsedSteps, Parameters);
	if (!Step.bValid)
	{
		bEpisodeActive = false;
		return false;
	}
	State = Step.State;
	ElapsedSteps = Step.ElapsedSteps;

	OutResult = FRLEnvironmentStepResult();
	OutResult.NextObservation = MakeObservation(State, Parameters);
	OutResult.bTerminated = Step.bTerminated;
	OutResult.bTruncated = Step.bTruncated && !Step.bTerminated;
	OutResult.Reward = Step.bTerminated ? -1.0f : static_cast<float>(ComputeReward(RewardProfile, State, NormalizedAction));
	bEpisodeActive = !(OutResult.bTerminated || OutResult.bTruncated);
	return true;
}

double URLCartPoleSwingUpReferenceEnvironment::ComputeReward(int32 Profile, const FCartPoleState& InState, double NormalizedAction)
{
	using namespace RLReferenceEnvironmentsPrivate;
	const double Sine = FMath::Sin(InState.Angle);
	const double Cosine = FMath::Cos(InState.Angle);
	const double Height = (1.0 + Cosine) / 2.0;
	const double Centered = (1.0 + RLRefTolerance(InState.Position, 2.0)) / 2.0;
	const double ActionSquared = NormalizedAction * NormalizedAction;
	if (Profile == 0)
	{
		const double Damped = (1.0 + RLRefTolerance(InState.AngularVelocity, 5.0)) / 2.0;
		return Height * Centered * Damped * (1.0 - 0.2 * ActionSquared);
	}
	const double Error = FMath::Atan2(Sine, Cosine);
	const double AngleCost = FMath::Square(Error / (UE_DOUBLE_PI / 9.0));
	const double PositionCost = FMath::Square(InState.Position / 0.6);
	const double VelocityCost = 0.1 * FMath::Square(InState.Velocity);
	const double OmegaCost = 0.1 * FMath::Square(InState.AngularVelocity / 2.0);
	const double Capture = FMath::Exp(-(AngleCost + PositionCost + VelocityCost + OmegaCost));
	return Height * Centered * (0.6 + 0.4 * Capture) * (1.0 - 0.01 * ActionSquared);
}

TArray<float> URLCartPoleSwingUpReferenceEnvironment::MakeObservation(const FCartPoleState& InState, const FCartPoleParameters& InParameters)
{
	return {
		static_cast<float>(InState.Position / (InParameters.TrackLengthMeters * 0.5)),
		static_cast<float>(InState.Velocity / 3.0),
		static_cast<float>(FMath::Sin(InState.Angle)),
		static_cast<float>(FMath::Cos(InState.Angle)),
		static_cast<float>(InState.AngularVelocity / 6.0),
	};
}

// --- Chain ----------------------------------------------------------------------------------------

bool URLChainReferenceEnvironment::GetRLEnvironmentSpec_Implementation(FRLEnvironmentSpec& OutSpec)
{
	OutSpec = FRLEnvironmentSpec();
	OutSpec.Observation = FRLObservationSpec::MakeVector(Length);
	OutSpec.Action = FRLActionSpec::MakeDiscrete(2);
	OutSpec.StepSeconds = 0.0f;
	OutSpec.ExplicitStateSize = 1;
	OutSpec.MaxEpisodeSteps = MaxEpisodeSteps;
	return true;
}

bool URLChainReferenceEnvironment::ApplyRLEnvironmentParameters_Implementation(const TMap<FName, float>& InParameters, FString& OutError)
{
	using namespace RLReferenceEnvironmentsPrivate;
	int32 NewLength = Length;
	int32 NewMaxEpisodeSteps = MaxEpisodeSteps;
	for (const TPair<FName, float>& Parameter : InParameters)
	{
		if (Parameter.Key == RLRefLengthName)
		{
			if (!RLRefReadInteger(Parameter.Value, 3, 64, NewLength))
			{
				OutError = FString::Printf(TEXT("Length must be an integer in [3, 64] (got %g)"), Parameter.Value);
				return false;
			}
		}
		else if (Parameter.Key == RLRefMaxEpisodeStepsName)
		{
			if (!RLRefReadInteger(Parameter.Value, 1, 10000, NewMaxEpisodeSteps))
			{
				OutError = FString::Printf(TEXT("MaxEpisodeSteps must be an integer in [1, 10000] (got %g)"), Parameter.Value);
				return false;
			}
		}
		else
		{
			OutError = FString::Printf(TEXT("unknown parameter \"%s\""), *Parameter.Key.ToString());
			return false;
		}
	}
	Length = NewLength;
	MaxEpisodeSteps = NewMaxEpisodeSteps;
	bEpisodeActive = false;
	return true;
}

bool URLChainReferenceEnvironment::ResetRLEnvironment_Implementation(const FRLEnvironmentResetRequest& Request, TArray<float>& OutObservation)
{
	using namespace RLReferenceEnvironmentsPrivate;
	int32 NewCell = 0;
	if (Request.bUseExplicitState)
	{
		// The goal cell itself is not a valid start.
		if (Request.ExplicitState.Num() != 1 || !RLRefReadInteger(Request.ExplicitState[0], 0, Length - 2, NewCell))
		{
			return false;
		}
	}
	else
	{
		FRandomStream Stream(RLRefEpisodeSeed(Request.Seed, Request.EpisodeIndex));
		NewCell = Stream.RandRange(0, FMath::Max(0, Length / 2 - 1));
	}
	Cell = NewCell;
	ElapsedSteps = 0;
	bEpisodeActive = true;
	OutObservation = MakeObservation();
	return true;
}

bool URLChainReferenceEnvironment::StepRLEnvironment_Implementation(const FRLEnvironmentAction& Action, FRLEnvironmentStepResult& OutResult)
{
	if (!bEpisodeActive || Action.DiscreteAction < 0 || Action.DiscreteAction > 1)
	{
		return false;
	}
	Cell = Action.DiscreteAction == 1 ? Cell + 1 : FMath::Max(0, Cell - 1);
	++ElapsedSteps;

	OutResult = FRLEnvironmentStepResult();
	OutResult.NextObservation = MakeObservation();
	OutResult.bTerminated = Cell >= Length - 1;
	OutResult.bTruncated = !OutResult.bTerminated && ElapsedSteps >= MaxEpisodeSteps;
	OutResult.Reward = OutResult.bTerminated ? 1.0f : -0.01f;
	bEpisodeActive = !(OutResult.bTerminated || OutResult.bTruncated);
	return true;
}

TArray<float> URLChainReferenceEnvironment::MakeObservation() const
{
	TArray<float> Observation;
	Observation.SetNumZeroed(Length);
	Observation[FMath::Clamp(Cell, 0, Length - 1)] = 1.0f;
	return Observation;
}
