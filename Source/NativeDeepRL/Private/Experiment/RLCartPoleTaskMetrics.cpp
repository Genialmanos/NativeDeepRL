// Copyright (c) 2026 Génialmanos. See LICENSE.txt.

#include "Experiment/RLCartPoleTaskMetrics.h"

namespace RLCartPoleTaskMetricsPrivate
{
	const FName RLCartPoleTrackLengthName(TEXT("TrackLengthMeters"));
	const FName RLCartPoleMaxForceName(TEXT("MaxForceNewtons"));

	constexpr double RLCartPoleStableAngle = UE_DOUBLE_PI / 18.0; // 10 degrees
	constexpr double RLCartPoleStablePosition = 0.5;
	constexpr double RLCartPoleStableVelocity = 0.5;
	constexpr double RLCartPoleStableAngularVelocity = 0.5;
	constexpr double RLCartPoleCaptureSeconds = 1.0;
	constexpr double RLCartPoleFinalSeconds = 5.0;

	struct FRLCartPoleSample
	{
		double Position = 0.0;
		double Velocity = 0.0;
		double AngleError = 0.0;
		double AngularVelocity = 0.0;
		double Action = 0.0;
		bool bStable = false;
	};

	class FRLCartPoleSwingUpTaskMetrics : public IRLTaskMetrics
	{
	public:
		virtual bool BeginEpisode(const FRLEnvironmentSpec& Spec, const TMap<FName, float>& EnvironmentParameters, FString& OutError) override
		{
			if (Spec.GetObservationSize() != 5 || Spec.Action.Kind != ERLActionKind::ContinuousBox || Spec.Action.GetActionDimension() != 1)
			{
				OutError = TEXT("the cart-pole swing-up metrics need five observation values and one continuous action");
				return false;
			}
			if (!(Spec.StepSeconds > 0.0f) || Spec.MaxEpisodeSteps <= 0)
			{
				OutError = TEXT("the cart-pole swing-up metrics need the environment's step duration and episode step limit");
				return false;
			}
			const float* TrackLength = EnvironmentParameters.Find(RLCartPoleTrackLengthName);
			const float* MaxForce = EnvironmentParameters.Find(RLCartPoleMaxForceName);
			HalfTrack = TrackLength ? static_cast<double>(*TrackLength) * 0.5 : 2.4;
			MaxForceNewtons = MaxForce ? static_cast<double>(*MaxForce) : 10.0;
			if (!(HalfTrack > 0.0) || !(MaxForceNewtons > 0.0))
			{
				OutError = TEXT("TrackLengthMeters and MaxForceNewtons must be positive");
				return false;
			}
			// The spec carries the step duration in single precision (0.02f is 0.0199999996). A duration
			// that is a whole number of steps per second is taken exactly, so that durations are exact
			// multiples of it, as in the study's records.
			const double StepRate = 1.0 / static_cast<double>(Spec.StepSeconds);
			const double WholeRate = FMath::RoundToDouble(StepRate);
			StepSeconds = (WholeRate >= 1.0 && FMath::Abs(StepRate - WholeRate) < 1.e-4 * WholeRate)
				? 1.0 / WholeRate : static_cast<double>(Spec.StepSeconds);
			EpisodeStepLimit = Spec.MaxEpisodeSteps;
			CaptureWindow = FMath::Max(1, FMath::RoundToInt32(RLCartPoleCaptureSeconds / StepSeconds));
			FinalWindow = FMath::Max(1, FMath::RoundToInt32(RLCartPoleFinalSeconds / StepSeconds));
			Samples.Reset();
			Return = 0.0;
			bTerminated = false;
			bTruncated = false;
			return true;
		}

		virtual void AddStep(const TArray<float>& NextObservation, const FRLEnvironmentAction& Action, float Reward,
			bool bInTerminated, bool bInTruncated) override
		{
			if (NextObservation.Num() != 5 || Action.ContinuousAction.Num() != 1)
			{
				return; // The runner validates sizes before it calls; nothing to add otherwise.
			}
			FRLCartPoleSample Sample;
			Sample.Position = static_cast<double>(NextObservation[0]) * HalfTrack;
			Sample.Velocity = static_cast<double>(NextObservation[1]) * 3.0;
			Sample.AngleError = FMath::Atan2(static_cast<double>(NextObservation[2]), static_cast<double>(NextObservation[3]));
			Sample.AngularVelocity = static_cast<double>(NextObservation[4]) * 6.0;
			Sample.Action = static_cast<double>(Action.ContinuousAction[0]);
			Sample.bStable = FMath::Abs(Sample.AngleError) <= RLCartPoleStableAngle
				&& FMath::Abs(Sample.Position) <= RLCartPoleStablePosition
				&& FMath::Abs(Sample.Velocity) <= RLCartPoleStableVelocity
				&& FMath::Abs(Sample.AngularVelocity) <= RLCartPoleStableAngularVelocity;
			Samples.Add(Sample);
			Return += static_cast<double>(Reward);
			bTerminated = bInTerminated;
			bTruncated = bInTruncated && !bInTerminated;
		}

		virtual void FinishEpisode(TMap<FName, double>& OutValues) override
		{
			OutValues.Reset();
			const int32 Steps = Samples.Num();
			OutValues.Add(TEXT("steps"), Steps);
			OutValues.Add(TEXT("terminated"), bTerminated ? 1.0 : 0.0);
			OutValues.Add(TEXT("truncated"), bTruncated ? 1.0 : 0.0);
			OutValues.Add(TEXT("return"), Return);
			if (Steps == 0)
			{
				return;
			}

			int32 Run = 0;
			int32 Longest = 0;
			int32 StableCount = 0;
			int32 UprightCount = 0;
			int32 CaptureStep = INDEX_NONE;
			double MaxDisplacement = 0.0;
			double MaxAngleError = 0.0;
			double ActionSquares = 0.0;
			double CapturedPositionSquares = 0.0;
			for (int32 Index = 0; Index < Steps; ++Index)
			{
				const FRLCartPoleSample& Sample = Samples[Index];
				Run = Sample.bStable ? Run + 1 : 0;
				Longest = FMath::Max(Longest, Run);
				if (Run == CaptureWindow && CaptureStep == INDEX_NONE)
				{
					CaptureStep = Index - (CaptureWindow - 1);
				}
				if (Sample.bStable)
				{
					++StableCount;
					CapturedPositionSquares += FMath::Square(Sample.Position);
				}
				UprightCount += FMath::Abs(Sample.AngleError) <= RLCartPoleStableAngle ? 1 : 0;
				MaxDisplacement = FMath::Max(MaxDisplacement, FMath::Abs(Sample.Position));
				MaxAngleError = FMath::Max(MaxAngleError, FMath::Abs(Sample.AngleError));
				ActionSquares += FMath::Square(Sample.Action);
			}

			const bool bComplete = Steps == EpisodeStepLimit;
			bool bFinalStable = bComplete && !bTerminated && bTruncated && Steps >= FinalWindow;
			for (int32 Index = Steps - FinalWindow; bFinalStable && Index < Steps; ++Index)
			{
				bFinalStable = Samples[Index].bStable;
			}

			OutValues.Add(TEXT("rail_failure"), (bTerminated && FMath::Abs(Samples.Last().Position) > HalfTrack) ? 1.0 : 0.0);
			OutValues.Add(TEXT("captured"), CaptureStep != INDEX_NONE ? 1.0 : 0.0);
			if (CaptureStep != INDEX_NONE)
			{
				OutValues.Add(TEXT("time_to_balance_seconds"), StepSeconds * (CaptureStep + 1));
			}
			OutValues.Add(TEXT("final_success"), bFinalStable ? 1.0 : 0.0);
			OutValues.Add(TEXT("longest_stable_seconds"), StepSeconds * Longest);
			OutValues.Add(TEXT("stable_seconds"), StepSeconds * StableCount);
			OutValues.Add(TEXT("upright_seconds"), StepSeconds * UprightCount);
			OutValues.Add(TEXT("maximum_displacement_m"), MaxDisplacement);
			OutValues.Add(TEXT("maximum_angle_error_rad"), MaxAngleError);
			OutValues.Add(TEXT("force_squared_integral_N2_s"), StepSeconds * MaxForceNewtons * MaxForceNewtons * ActionSquares);
			OutValues.Add(TEXT("force_rms_N"), MaxForceNewtons * FMath::Sqrt(ActionSquares / Steps));
			if (StableCount > 0)
			{
				OutValues.Add(TEXT("captured_position_rms_m"), FMath::Sqrt(CapturedPositionSquares / StableCount));
			}

			AddRms(OutValues, 0, Steps, TEXT(""));
			if (bComplete && Steps >= FinalWindow)
			{
				AddRms(OutValues, Steps - FinalWindow, Steps, TEXT("final_"));
			}
		}

	private:
		/** Root mean squares of the four state values over [Begin, End). */
		void AddRms(TMap<FName, double>& OutValues, int32 Begin, int32 End, const TCHAR* Prefix) const
		{
			double Position = 0.0;
			double Velocity = 0.0;
			double Angle = 0.0;
			double AngularVelocity = 0.0;
			for (int32 Index = Begin; Index < End; ++Index)
			{
				Position += FMath::Square(Samples[Index].Position);
				Velocity += FMath::Square(Samples[Index].Velocity);
				Angle += FMath::Square(Samples[Index].AngleError);
				AngularVelocity += FMath::Square(Samples[Index].AngularVelocity);
			}
			const double Count = End - Begin;
			OutValues.Add(FName(*(FString(Prefix) + TEXT("position_rms_m"))), FMath::Sqrt(Position / Count));
			OutValues.Add(FName(*(FString(Prefix) + TEXT("speed_rms_m_s"))), FMath::Sqrt(Velocity / Count));
			OutValues.Add(FName(*(FString(Prefix) + TEXT("angle_rms_rad"))), FMath::Sqrt(Angle / Count));
			OutValues.Add(FName(*(FString(Prefix) + TEXT("angular_speed_rms_rad_s"))), FMath::Sqrt(AngularVelocity / Count));
		}

		TArray<FRLCartPoleSample> Samples;
		double HalfTrack = 2.4;
		double MaxForceNewtons = 10.0;
		double StepSeconds = 0.02;
		double Return = 0.0;
		int32 EpisodeStepLimit = 1000;
		int32 CaptureWindow = 50;
		int32 FinalWindow = 250;
		bool bTerminated = false;
		bool bTruncated = false;
	};

	FRLEvaluationStart RLCartPoleMakeStart(double Position, double Velocity, double Tilt, double AngularVelocity)
	{
		FRLEvaluationStart Start;
		Start.State = {
			static_cast<float>(Position),
			static_cast<float>(Velocity),
			static_cast<float>(UE_DOUBLE_PI + Tilt),
			static_cast<float>(AngularVelocity),
		};
		return Start;
	}
}

FName RLCartPoleSwingUpMetrics::GetMetricsName()
{
	return FName(TEXT("CartPoleSwingUp"));
}

FName RLCartPoleSwingUpMetrics::GetProtocolName()
{
	return FName(TEXT("CartPoleSwingUp12"));
}

TSharedPtr<IRLTaskMetrics> RLCartPoleSwingUpMetrics::Create()
{
	return MakeShared<RLCartPoleTaskMetricsPrivate::FRLCartPoleSwingUpTaskMetrics>();
}

TArray<FRLEvaluationStart> RLCartPoleSwingUpMetrics::MakeEvaluationStarts()
{
	using namespace RLCartPoleTaskMetricsPrivate;
	TArray<FRLEvaluationStart> Starts;
	for (const double Tilt : { -0.10, -0.05, -0.02, 0.02, 0.05, 0.10 })
	{
		Starts.Add(RLCartPoleMakeStart(0.0, 0.0, Tilt, 0.0));
	}
	struct FOffsetStart
	{
		double Position;
		double Velocity;
		double Tilt;
		double AngularVelocity;
	};
	for (const FOffsetStart& Offset : { FOffsetStart{ 0.25, 0.30, 0.08, 0.20 }, FOffsetStart{ 0.25, -0.30, 0.08, -0.20 }, FOffsetStart{ 0.40, 0.0, -0.10, 0.30 } })
	{
		Starts.Add(RLCartPoleMakeStart(Offset.Position, Offset.Velocity, Offset.Tilt, Offset.AngularVelocity));
		Starts.Add(RLCartPoleMakeStart(-Offset.Position, -Offset.Velocity, -Offset.Tilt, -Offset.AngularVelocity));
	}
	return Starts;
}

void RLCartPoleSwingUpMetrics::RegisterBuiltIns()
{
	RLTaskMetrics::RegisterMetrics(GetMetricsName(), []() { return Create(); });
	RLTaskMetrics::RegisterProtocol(GetProtocolName(), []() { return MakeEvaluationStarts(); });
}
