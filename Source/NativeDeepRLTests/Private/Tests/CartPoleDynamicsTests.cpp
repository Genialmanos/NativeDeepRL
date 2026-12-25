// Copyright (c) 2026 Génialmanos. See LICENSE.txt.

#include "CartPoleDynamics.h"
#include "Misc/AutomationTest.h"
#include <limits>

IMPLEMENT_SIMPLE_AUTOMATION_TEST(FCartPoleDynamicsTest, "DeepRL.CartPole.Dynamics",
    EAutomationTestFlags::EditorContext | EAutomationTestFlags::EngineFilter)

bool FCartPoleDynamicsTest::RunTest(const FString& Parameters)
{
    const FCartPoleState Upright;
    const auto Still = UCartPoleDynamics::StepCartPole(Upright, 0.0f, 0);
    TestTrue(TEXT("Upright equilibrium is valid"), Still.bValid && !Still.bTerminated && !Still.bTruncated);
    TestEqual(TEXT("Equilibrium position"), Still.State.Position, 0.0);
    TestEqual(TEXT("Equilibrium angle"), Still.State.Angle, 0.0);
    TestEqual(TEXT("Equilibrium velocity"), Still.State.Velocity, 0.0);
    TestEqual(TEXT("Equilibrium angular velocity"), Still.State.AngularVelocity, 0.0);
    const auto Right = UCartPoleDynamics::StepCartPole(Upright, 1.0f, 0);
    const auto Left = UCartPoleDynamics::StepCartPole(Upright, -1.0f, 0);
    TestTrue(TEXT("Right force moves cart right and tilts pole left"), Right.State.Velocity > 0 && Right.State.AngularVelocity < 0);
    TestEqual(TEXT("Cart acceleration reference"), Right.State.Velocity, 0.1951219512195122);
    TestEqual(TEXT("Pole acceleration reference"), Right.State.AngularVelocity, -0.2926829268292683);
    TestEqual(TEXT("Force symmetry, velocity"), Right.State.Velocity, -Left.State.Velocity);
    TestEqual(TEXT("Force symmetry, angular velocity"), Right.State.AngularVelocity, -Left.State.AngularVelocity);
    TestEqual(TEXT("Force is saturated"), UCartPoleDynamics::StepCartPole(Upright, 2.0f, 0).State.Velocity, Right.State.Velocity);
    FCartPoleState Moving; Moving.Velocity = 1.0; Moving.AngularVelocity = 0.2;
    const auto Advanced = UCartPoleDynamics::StepCartPole(Moving, 0.0f, 8);
    TestEqual(TEXT("Fixed-step position"), Advanced.State.Position, 0.02);
    TestEqual(TEXT("Fixed-step angle"), Advanced.State.Angle, 0.004);
    TestEqual(TEXT("Elapsed step ownership is explicit"), Advanced.ElapsedSteps, 9);
    FCartPoleState Recoverable; Recoverable.Angle = 0.22;
    TestFalse(TEXT("Tilting past the former twelve-degree cutoff remains recoverable"),
        UCartPoleDynamics::StepCartPole(Recoverable, 0.0f, 0).bTerminated);
    FCartPoleState Horizontal; Horizontal.Angle = UE_DOUBLE_PI / 2.0;
    TestFalse(TEXT("Horizontal pole is still in play"), UCartPoleDynamics::StepCartPole(Horizontal, 0.0f, 0).bTerminated);
    Horizontal.Angle = -UE_DOUBLE_PI / 2.0;
    TestFalse(TEXT("Negative horizontal pole is still in play"), UCartPoleDynamics::StepCartPole(Horizontal, 0.0f, 0).bTerminated);
    FCartPoleState Crossing; Crossing.Angle = UE_DOUBLE_PI / 2.0 - 0.001; Crossing.AngularVelocity = 0.1;
    TestTrue(TEXT("Crossing below horizontal ends the episode after integration"),
        UCartPoleDynamics::StepCartPole(Crossing, 0.0f, 0).bTerminated);
    Crossing.Angle = -Crossing.Angle; Crossing.AngularVelocity = -Crossing.AngularVelocity;
    TestTrue(TEXT("Crossing below horizontal on the opposite side also ends the episode"),
        UCartPoleDynamics::StepCartPole(Crossing, 0.0f, 0).bTerminated);
    FCartPoleState Fallen; Fallen.Angle = UE_DOUBLE_PI / 2.0 + 0.001;
    const auto Failure = UCartPoleDynamics::StepCartPole(Fallen, 0.0f, 499);
    TestTrue(TEXT("Failure takes precedence over time limit"), Failure.bTerminated && !Failure.bTruncated);
    TestEqual(TEXT("Terminal step receives survival reward"), Failure.Reward, 1.0f);
    const auto Limit = UCartPoleDynamics::StepCartPole(Upright, 0.0f, 499);
    TestTrue(TEXT("Time limit is truncation, not terminal"), Limit.bTruncated && !Limit.bTerminated);
    FCartPoleState BeyondRail; BeyondRail.Position = 2.401;
    TestTrue(TEXT("Rail limit ends episode"), UCartPoleDynamics::StepCartPole(BeyondRail, 0.0f, 0).bTerminated);
    TestFalse(TEXT("Stepping beyond budget is rejected"), UCartPoleDynamics::StepCartPole(Upright, 0.0f, 500).bValid);
    TestFalse(TEXT("Negative counter is rejected"), UCartPoleDynamics::StepCartPole(Upright, 0.0f, -1).bValid);
    const auto Repeat = UCartPoleDynamics::StepCartPole(Moving, 0.0f, 8);
    TestEqual(TEXT("Deterministic state"), Repeat.State.Velocity, Advanced.State.Velocity);
    return true;
}

IMPLEMENT_SIMPLE_AUTOMATION_TEST(FCartPoleParametersTest, "DeepRL.CartPole.Parameters",
    EAutomationTestFlags::EditorContext | EAutomationTestFlags::EngineFilter)

bool FCartPoleParametersTest::RunTest(const FString& TestParameters)
{
    FCartPoleParameters SliderEndpoint;
    SliderEndpoint.PoleLengthMeters = static_cast<double>(1.2f);
    TestTrue(TEXT("Single-precision menu endpoint is valid"), UCartPoleDynamics::IsValidCartPoleParameters(SliderEndpoint));
    for (double Track : {2.0, 4.8, 10.0})
    for (double Pole : {0.5, 1.0, 1.2})
    for (double Force : {5.0, 10.0, 20.0})
    {
        FCartPoleParameters P;
        P.TrackLengthMeters = Track; P.PoleLengthMeters = Pole; P.MaxForceNewtons = Force;
        TestTrue(TEXT("Supported parameter combination"), UCartPoleDynamics::IsValidCartPoleParameters(P));
        FCartPoleState S;
        const auto Right = UCartPoleDynamics::StepCartPoleConfigured(S, 1.0f, 0, P);
        const auto Left = UCartPoleDynamics::StepCartPoleConfigured(S, -1.0f, 0, P);
        TestTrue(TEXT("Reference cart acceleration scales with force"), FMath::IsNearlyEqual(Right.State.Velocity, 0.1951219512195122 * Force / 10.0, 1e-12));
        TestTrue(TEXT("Reference angular acceleration scales inversely with length"), FMath::IsNearlyEqual(Right.State.AngularVelocity, -0.2926829268292683 * Force / (10.0 * Pole), 1e-12));
        TestEqual(TEXT("Configured force symmetry"), Right.State.Velocity, -Left.State.Velocity);
        TestEqual(TEXT("Configured action saturation"), UCartPoleDynamics::StepCartPoleConfigured(S, 2.0f, 0, P).State.AngularVelocity, Right.State.AngularVelocity);
        for (double Sign : {-1.0, 1.0})
        {
            S.Position = Sign * Track * 0.5;
            TestFalse(TEXT("Rail boundary remains active"), UCartPoleDynamics::StepCartPoleConfigured(S, 0.0f, 0, P).bTerminated);
            S.Position += Sign * 0.001;
            const auto Beyond = UCartPoleDynamics::StepCartPoleConfigured(S, 0.0f, 499, P);
            TestTrue(TEXT("Configured rail failure precedes horizon"), Beyond.bValid && Beyond.bTerminated && !Beyond.bTruncated);
        }
        for (int32 Pattern = 0; Pattern < 4; ++Pattern)
        {
            S = FCartPoleState();
            FRandomStream Random(4711);
            bool Ended = false;
            for (int32 Step = 0; Step < 500; ++Step)
            {
                const float Action = Pattern == 0 ? 0.0f : Pattern == 1 ? 1.0f : Pattern == 2 ? (Step % 2 ? -1.0f : 1.0f) : Random.FRandRange(-1.0f, 1.0f);
                const auto Next = UCartPoleDynamics::StepCartPoleConfigured(S, Action, Step, P);
                const auto Repeat = UCartPoleDynamics::StepCartPoleConfigured(S, Action, Step, P);
                if (!TestTrue(TEXT("Matrix trajectory stays finite and deterministic"), Next.bValid && Next.State.Angle == Repeat.State.Angle && Next.State.Velocity == Repeat.State.Velocity)) return false;
                S = Next.State;
                if (Next.bTerminated || Next.bTruncated) { Ended = true; break; }
            }
            TestTrue(TEXT("Matrix trajectory reaches failure or exact horizon"), Ended);
        }
    }
    for (int32 Field = 0; Field < 3; ++Field)
    for (double Value : {-1.0, 0.0, std::numeric_limits<double>::infinity(), std::numeric_limits<double>::quiet_NaN()})
    {
        FCartPoleParameters P;
        if (Field == 0) P.TrackLengthMeters = Value;
        if (Field == 1) P.PoleLengthMeters = Value;
        if (Field == 2) P.MaxForceNewtons = Value;
        const auto Invalid = UCartPoleDynamics::StepCartPoleConfigured(FCartPoleState(), 0.0f, 0, P);
        TestTrue(TEXT("Invalid physical parameters reject the transition"), !UCartPoleDynamics::IsValidCartPoleParameters(P) && !Invalid.bValid && Invalid.bTerminated && Invalid.ElapsedSteps == 0);
    }
    for (int32 Field = 0; Field < 3; ++Field)
    for (bool Above : {false, true})
    {
        FCartPoleParameters P;
        if (Field == 0) P.TrackLengthMeters = Above ? 10.001 : 1.999;
        if (Field == 1) P.PoleLengthMeters = Above ? 1.201 : 0.499;
        if (Field == 2) P.MaxForceNewtons = Above ? 20.001 : 4.999;
        TestFalse(TEXT("Values immediately outside the supported range are rejected"), UCartPoleDynamics::IsValidCartPoleParameters(P));
    }
    return true;
}
