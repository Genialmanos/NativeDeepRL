// Copyright (c) 2026 Génialmanos. See LICENSE.txt.

#include "CartPoleSwingUpDynamics.h"

namespace
{
bool IsFiniteState(const FCartPoleState& S)
{
    return FMath::IsFinite(S.Position) && FMath::IsFinite(S.Velocity) &&
        FMath::IsFinite(S.Angle) && FMath::IsFinite(S.AngularVelocity);
}

double WrapAngle(double Angle)
{
    const double Remainder = FMath::Fmod(Angle, 2.0 * UE_DOUBLE_PI);
    return Remainder >= UE_DOUBLE_PI ? Remainder - 2.0 * UE_DOUBLE_PI :
        (Remainder < -UE_DOUBLE_PI ? Remainder + 2.0 * UE_DOUBLE_PI : Remainder);
}

FCartPoleState Derivative(const FCartPoleState& S, double Force, double HalfLength)
{
    constexpr double TotalMass = 1.1;
    const double PoleMassLength = 0.1 * HalfLength;
    const double Sin = FMath::Sin(S.Angle);
    const double Cos = FMath::Cos(S.Angle);
    const double Temp = (Force + PoleMassLength * S.AngularVelocity * S.AngularVelocity * Sin) / TotalMass;
    FCartPoleState D;
    D.Position = S.Velocity;
    D.Angle = S.AngularVelocity;
    D.AngularVelocity = (9.8 * Sin - Cos * Temp) / (HalfLength * (4.0 / 3.0 - 0.1 * Cos * Cos / TotalMass));
    D.Velocity = Temp - PoleMassLength * D.AngularVelocity * Cos / TotalMass;
    return D;
}

FCartPoleState Offset(const FCartPoleState& S, const FCartPoleState& D, double Scale)
{
    FCartPoleState R;
    R.Position = S.Position + Scale * D.Position;
    R.Velocity = S.Velocity + Scale * D.Velocity;
    R.Angle = S.Angle + Scale * D.Angle;
    R.AngularVelocity = S.AngularVelocity + Scale * D.AngularVelocity;
    return R;
}
}

FCartPoleStepResult UCartPoleSwingUpDynamics::StepCartPoleSwingUp(const FCartPoleState& State, float Action, int32 ElapsedSteps)
{
    return StepCartPoleSwingUpConfigured(State, Action, ElapsedSteps, FCartPoleParameters());
}

FCartPoleStepResult UCartPoleSwingUpDynamics::StepCartPoleSwingUpConfigured(const FCartPoleState& State, float Action,
    int32 ElapsedSteps, const FCartPoleParameters& Parameters)
{
    FCartPoleStepResult Result;
    Result.State = State;
    Result.ElapsedSteps = ElapsedSteps;
    Result.bTerminated = true;
    if (!IsFiniteState(State) || !FMath::IsFinite(Action) || ElapsedSteps < 0 || ElapsedSteps >= 1000 ||
        !UCartPoleDynamics::IsValidCartPoleParameters(Parameters))
    {
        return Result;
    }
    const double Force = Parameters.MaxForceNewtons * FMath::Clamp(static_cast<double>(Action), -1.0, 1.0);
    const double HalfLength = Parameters.PoleLengthMeters * 0.5;
    constexpr double Delta = 0.005;
    FCartPoleState S = State;
    S.Angle = WrapAngle(S.Angle);
    for (int32 Substep = 0; Substep < 4; ++Substep)
    {
        const auto K1 = Derivative(S, Force, HalfLength);
        const auto K2 = Derivative(Offset(S, K1, Delta / 2.0), Force, HalfLength);
        const auto K3 = Derivative(Offset(S, K2, Delta / 2.0), Force, HalfLength);
        const auto K4 = Derivative(Offset(S, K3, Delta), Force, HalfLength);
        FCartPoleState Sum;
        Sum.Position = K1.Position + 2.0 * K2.Position + 2.0 * K3.Position + K4.Position;
        Sum.Velocity = K1.Velocity + 2.0 * K2.Velocity + 2.0 * K3.Velocity + K4.Velocity;
        Sum.Angle = K1.Angle + 2.0 * K2.Angle + 2.0 * K3.Angle + K4.Angle;
        Sum.AngularVelocity = K1.AngularVelocity + 2.0 * K2.AngularVelocity + 2.0 * K3.AngularVelocity + K4.AngularVelocity;
        S = Offset(S, Sum, Delta / 6.0);
        if (!IsFiniteState(S))
        {
            return Result;
        }
        S.Angle = WrapAngle(S.Angle);
    }
    Result.State = S;
    Result.ElapsedSteps = ElapsedSteps + 1;
    Result.bValid = true;
    Result.bTerminated = FMath::Abs(S.Position) > Parameters.TrackLengthMeters * 0.5;
    Result.bTruncated = Result.ElapsedSteps == 1000 && !Result.bTerminated;
    // Task rewards are computed by the environment Blueprint from this final state.
    Result.Reward = 0.0f;
    return Result;
}
