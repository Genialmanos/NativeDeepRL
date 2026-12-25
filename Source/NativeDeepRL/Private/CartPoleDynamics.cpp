// Copyright (c) 2026 Génialmanos. See LICENSE.txt.

#include "CartPoleDynamics.h"

FCartPoleStepResult UCartPoleDynamics::StepCartPole(const FCartPoleState& State, float Action, int32 ElapsedSteps)
{
    return StepCartPoleConfigured(State, Action, ElapsedSteps, FCartPoleParameters());
}

bool UCartPoleDynamics::IsValidCartPoleParameters(const FCartPoleParameters& Parameters)
{
    // UMG SpinBox supplies single-precision values; its displayed 1.2 endpoint must be valid.
    constexpr double MaxPoleLength = static_cast<double>(1.2f);
    return FMath::IsFinite(Parameters.TrackLengthMeters) && Parameters.TrackLengthMeters >= 2.0 && Parameters.TrackLengthMeters <= 10.0 &&
        FMath::IsFinite(Parameters.PoleLengthMeters) && Parameters.PoleLengthMeters >= 0.5 && Parameters.PoleLengthMeters <= MaxPoleLength &&
        FMath::IsFinite(Parameters.MaxForceNewtons) && Parameters.MaxForceNewtons >= 5.0 && Parameters.MaxForceNewtons <= 20.0;
}

FCartPoleStepResult UCartPoleDynamics::StepCartPoleConfigured(const FCartPoleState& State, float Action,
    int32 ElapsedSteps, const FCartPoleParameters& Parameters)
{
    FCartPoleStepResult Result;
    Result.State = State;
    Result.ElapsedSteps = ElapsedSteps;
    if (!FMath::IsFinite(State.Position) || !FMath::IsFinite(State.Velocity) ||
        !FMath::IsFinite(State.Angle) || !FMath::IsFinite(State.AngularVelocity) ||
        !FMath::IsFinite(Action) || ElapsedSteps < 0 || ElapsedSteps >= 500 || !IsValidCartPoleParameters(Parameters))
    {
        Result.bTerminated = true;
        return Result;
    }

    // Continuous-force variant of the classic cart-pole equations, explicit Euler.
    constexpr double Gravity = 9.8;
    constexpr double CartMass = 1.0;
    constexpr double PoleMass = 0.1;
    const double HalfLength = Parameters.PoleLengthMeters * 0.5;
    constexpr double Delta = 0.02;
    constexpr double TotalMass = CartMass + PoleMass;
    const double PoleMassLength = PoleMass * HalfLength;
    constexpr double AngleLimit = UE_DOUBLE_PI / 2.0;
    const double Force = Parameters.MaxForceNewtons * FMath::Clamp(static_cast<double>(Action), -1.0, 1.0);
    const double Sin = FMath::Sin(State.Angle);
    const double Cos = FMath::Cos(State.Angle);
    const double Temp = (Force + PoleMassLength * State.AngularVelocity * State.AngularVelocity * Sin) / TotalMass;
    const double AngularAcceleration = (Gravity * Sin - Cos * Temp) /
        (HalfLength * (4.0 / 3.0 - PoleMass * Cos * Cos / TotalMass));
    const double Acceleration = Temp - PoleMassLength * AngularAcceleration * Cos / TotalMass;
    Result.State.Position += Delta * State.Velocity;
    Result.State.Velocity += Delta * Acceleration;
    Result.State.Angle += Delta * State.AngularVelocity;
    Result.State.AngularVelocity += Delta * AngularAcceleration;
    Result.ElapsedSteps = ElapsedSteps + 1;
    Result.bValid = FMath::IsFinite(Result.State.Position) && FMath::IsFinite(Result.State.Velocity) &&
        FMath::IsFinite(Result.State.Angle) && FMath::IsFinite(Result.State.AngularVelocity);
    Result.bTerminated = !Result.bValid || FMath::Abs(Result.State.Position) > Parameters.TrackLengthMeters * 0.5 ||
        FMath::Abs(Result.State.Angle) > AngleLimit;
    Result.bTruncated = Result.ElapsedSteps >= 500 && !Result.bTerminated;
    Result.Reward = Result.bValid ? 1.0f : 0.0f;
    return Result;
}
