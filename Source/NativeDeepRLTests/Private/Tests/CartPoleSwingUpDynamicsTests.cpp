// Copyright (c) 2026 Génialmanos. See LICENSE.txt.

#include "CartPoleSwingUpDynamics.h"
#include "Misc/AutomationTest.h"
#include <limits>

IMPLEMENT_SIMPLE_AUTOMATION_TEST(FCartPoleSwingUpDynamicsTest, "DeepRL.CartPole.SwingUp.Dynamics",
    EAutomationTestFlags::EditorContext | EAutomationTestFlags::EngineFilter)

bool FCartPoleSwingUpDynamicsTest::RunTest(const FString& Parameters)
{
    FCartPoleState Down;
    Down.Angle = UE_DOUBLE_PI;
    const auto Still = UCartPoleSwingUpDynamics::StepCartPoleSwingUp(Down, 0.0f, 0);
    TestTrue(TEXT("Downward equilibrium remains active"), Still.bValid && !Still.bTerminated && !Still.bTruncated);
    TestTrue(TEXT("Downward equilibrium remains at rest"), FMath::Abs(Still.State.AngularVelocity) < 1e-14);
    const auto Right = UCartPoleSwingUpDynamics::StepCartPoleSwingUp(Down, 1.0f, 0);
    const auto Left = UCartPoleSwingUpDynamics::StepCartPoleSwingUp(Down, -1.0f, 0);
    TestTrue(TEXT("Right force moves the downward cart right"), Right.State.Position > 0.0 && Right.State.Velocity > 0.0);
    TestTrue(TEXT("Force symmetry"), FMath::Abs(Right.State.Velocity + Left.State.Velocity) < 1e-12);
    TestEqual(TEXT("Force saturation"), UCartPoleSwingUpDynamics::StepCartPoleSwingUp(Down, 2.0f, 0).State.Velocity, Right.State.Velocity);
    for (double Sign : {-1.0, 1.0})
    {
        FCartPoleState Rotating;
        Rotating.AngularVelocity = Sign * 14.0;
        Rotating.Velocity = -0.05 * Rotating.AngularVelocity / 1.1;
        double Travel = 0.0;
        for (int32 Step = 0; Step < 100; ++Step)
        {
            const auto Next = UCartPoleSwingUpDynamics::StepCartPoleSwingUp(Rotating, 0.0f, Step);
            TestTrue(TEXT("Full rotation never triggers angular failure"), Next.bValid && !Next.bTerminated);
            Travel += 0.01 * (Rotating.AngularVelocity + Next.State.AngularVelocity);
            Rotating = Next.State;
            TestTrue(TEXT("Angle is periodic"), Rotating.Angle >= -UE_DOUBLE_PI && Rotating.Angle < UE_DOUBLE_PI);
        }
        TestTrue(TEXT("More than one complete revolution"), FMath::Abs(Travel) > 2.0 * UE_DOUBLE_PI);
    }
    const auto Limit = UCartPoleSwingUpDynamics::StepCartPoleSwingUp(Down, 0.0f, 999);
    TestTrue(TEXT("Exact 20-second truncation"), Limit.bValid && Limit.bTruncated && !Limit.bTerminated && Limit.ElapsedSteps == 1000);
    Down.Position = 2.401;
    const auto Failure = UCartPoleSwingUpDynamics::StepCartPoleSwingUp(Down, 0.0f, 999);
    TestTrue(TEXT("Rail failure takes precedence"), Failure.bValid && Failure.bTerminated && !Failure.bTruncated);
    TestFalse(TEXT("Counter beyond horizon rejected"), UCartPoleSwingUpDynamics::StepCartPoleSwingUp(Down, 0.0f, 1000).bValid);
    TestFalse(TEXT("Negative counter rejected"), UCartPoleSwingUpDynamics::StepCartPoleSwingUp(Down, 0.0f, -1).bValid);
    TestFalse(TEXT("Nonfinite action rejected"), UCartPoleSwingUpDynamics::StepCartPoleSwingUp(Down, std::numeric_limits<float>::quiet_NaN(), 0).bValid);
    Down.Angle = std::numeric_limits<double>::infinity();
    TestFalse(TEXT("Nonfinite state rejected"), UCartPoleSwingUpDynamics::StepCartPoleSwingUp(Down, 0.0f, 0).bValid);
    return true;
}

IMPLEMENT_SIMPLE_AUTOMATION_TEST(FCartPoleSwingUpParametersTest, "DeepRL.CartPole.SwingUp.Parameters",
    EAutomationTestFlags::EditorContext | EAutomationTestFlags::EngineFilter)

bool FCartPoleSwingUpParametersTest::RunTest(const FString& TestParameters)
{
    for (double Track : {2.0, 4.8, 10.0})
    for (double Pole : {0.5, 1.0, 1.2})
    for (double Force : {5.0, 10.0, 20.0})
    {
        FCartPoleParameters P;
        P.TrackLengthMeters = Track; P.PoleLengthMeters = Pole; P.MaxForceNewtons = Force;
        for (int32 Pattern = 0; Pattern < 4; ++Pattern)
        {
            FCartPoleState S; S.Angle = UE_DOUBLE_PI;
            FRandomStream Random(4711);
            bool Ended = false;
            for (int32 Step = 0; Step < 1000; ++Step)
            {
                const float Action = Pattern == 0 ? 0.0f : Pattern == 1 ? 1.0f : Pattern == 2 ? (Step % 2 ? -1.0f : 1.0f) : Random.FRandRange(-1.0f, 1.0f);
                const auto Next = UCartPoleSwingUpDynamics::StepCartPoleSwingUpConfigured(S, Action, Step, P);
                const auto Repeat = UCartPoleSwingUpDynamics::StepCartPoleSwingUpConfigured(S, Action, Step, P);
                if (!TestTrue(TEXT("RK4 matrix trajectory stays finite, periodic and deterministic"), Next.bValid && Next.State.Position == Repeat.State.Position && Next.State.Angle == Repeat.State.Angle && Next.State.Angle >= -UE_DOUBLE_PI && Next.State.Angle < UE_DOUBLE_PI)) return false;
                S = Next.State;
                if (Next.bTerminated || Next.bTruncated) { Ended = true; break; }
            }
            TestTrue(TEXT("RK4 matrix trajectory reaches failure or exact horizon"), Ended);
        }
        for (double Sign : {-1.0, 1.0})
        {
            FCartPoleState S; S.Position = Sign * Track * 0.5;
            TestFalse(TEXT("Configured RK4 rail boundary remains active"), UCartPoleSwingUpDynamics::StepCartPoleSwingUpConfigured(S, 0.0f, 0, P).bTerminated);
            S.Position += Sign * 0.001;
            const auto Beyond = UCartPoleSwingUpDynamics::StepCartPoleSwingUpConfigured(S, 0.0f, 999, P);
            TestTrue(TEXT("Configured RK4 rail failure precedes horizon"), Beyond.bValid && Beyond.bTerminated && !Beyond.bTruncated);
        }
        // Conservation tests short-pole stiffness independently of the integrator implementation.
        const double L = Pole * 0.5;
        auto Energy = [L](const FCartPoleState& S)
        {
            return 0.55 * S.Velocity * S.Velocity + 0.1 * L * S.Velocity * S.AngularVelocity * FMath::Cos(S.Angle) +
                (0.1 * L * L * 2.0 / 3.0) * S.AngularVelocity * S.AngularVelocity + 0.98 * L * FMath::Cos(S.Angle);
        };
        FCartPoleState Rotating; Rotating.AngularVelocity = 14.0; Rotating.Velocity = -0.1 * L * 14.0 / 1.1;
        const double InitialEnergy = Energy(Rotating);
        for (int32 Step = 0; Step < 1000; ++Step)
        {
            const auto Next = UCartPoleSwingUpDynamics::StepCartPoleSwingUpConfigured(Rotating, 0.0f, Step, P);
            if (!TestTrue(TEXT("Free rotation remains within every supported rail"), Next.bValid && !Next.bTerminated)) return false;
            Rotating = Next.State;
        }
        TestTrue(TEXT("Free-rotation energy drift below 0.1 percent over 20 seconds"), FMath::Abs(Energy(Rotating) - InitialEnergy) < FMath::Abs(InitialEnergy) * 0.001);
    }
    for (int32 Field = 0; Field < 3; ++Field)
    for (double Value : {0.0, 100.0, std::numeric_limits<double>::quiet_NaN()})
    {
        FCartPoleParameters P;
        if (Field == 0) P.TrackLengthMeters = Value;
        if (Field == 1) P.PoleLengthMeters = Value;
        if (Field == 2) P.MaxForceNewtons = Value;
        const auto Invalid = UCartPoleSwingUpDynamics::StepCartPoleSwingUpConfigured(FCartPoleState(), 0.0f, 0, P);
        TestTrue(TEXT("RK4 rejects invalid physical parameters"), !Invalid.bValid && Invalid.bTerminated && Invalid.ElapsedSteps == 0);
    }
    return true;
}
