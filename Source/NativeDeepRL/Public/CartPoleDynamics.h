// Copyright (c) 2026 Génialmanos. See LICENSE.txt.

#pragma once

#include "CoreMinimal.h"
#include "Kismet/BlueprintFunctionLibrary.h"
#include "CartPoleDynamics.generated.h"

/** Physical map parameters. Lengths are full lengths, in metres; force is in newtons. */
USTRUCT(BlueprintType)
struct NATIVEDEEPRL_API FCartPoleParameters
{
    GENERATED_BODY()

    UPROPERTY(EditAnywhere, BlueprintReadWrite, Category="Cart Pole", meta=(ClampMin="2.0", ClampMax="10.0", Units="m"))
    double TrackLengthMeters = 4.8;
    UPROPERTY(EditAnywhere, BlueprintReadWrite, Category="Cart Pole", meta=(ClampMin="0.5", ClampMax="1.2", Units="m"))
    double PoleLengthMeters = 1.0;
    UPROPERTY(EditAnywhere, BlueprintReadWrite, Category="Cart Pole", meta=(ClampMin="5.0", ClampMax="20.0"))
    double MaxForceNewtons = 10.0;
};

/** State in metres, seconds and radians. Zero angle is upright. */
USTRUCT(BlueprintType)
struct NATIVEDEEPRL_API FCartPoleState
{
    GENERATED_BODY()

    UPROPERTY(EditAnywhere, BlueprintReadWrite, Category="Cart Pole")
    double Position = 0.0;
    UPROPERTY(EditAnywhere, BlueprintReadWrite, Category="Cart Pole")
    double Velocity = 0.0;
    UPROPERTY(EditAnywhere, BlueprintReadWrite, Category="Cart Pole")
    double Angle = 0.0;
    UPROPERTY(EditAnywhere, BlueprintReadWrite, Category="Cart Pole")
    double AngularVelocity = 0.0;
};

USTRUCT(BlueprintType)
struct NATIVEDEEPRL_API FCartPoleStepResult
{
    GENERATED_BODY()

    UPROPERTY(BlueprintReadOnly, Category="Cart Pole")
    FCartPoleState State;
    UPROPERTY(BlueprintReadOnly, Category="Cart Pole")
    int32 ElapsedSteps = 0;
    UPROPERTY(BlueprintReadOnly, Category="Cart Pole")
    float Reward = 0.0f;
    UPROPERTY(BlueprintReadOnly, Category="Cart Pole")
    bool bTerminated = false;
    UPROPERTY(BlueprintReadOnly, Category="Cart Pole")
    bool bTruncated = false;
    UPROPERTY(BlueprintReadOnly, Category="Cart Pole")
    bool bValid = false;
};

/** Explicit data-only simulation; Blueprint owns the actor, state and episode lifecycle. */
UCLASS()
class NATIVEDEEPRL_API UCartPoleDynamics : public UBlueprintFunctionLibrary
{
    GENERATED_BODY()
public:
    /** Advance exactly 0.02 seconds using a continuous action in [-1, 1] (up to 10 N).
     *  Call only during an active episode. Stop at termination or the 500-step time limit.
     */
    UFUNCTION(BlueprintPure, Category="Deep RL|Cart Pole")
    static FCartPoleStepResult StepCartPole(const FCartPoleState& State, float Action, int32 ElapsedSteps);

    /** Reject nonfinite parameters and values outside the supported physical/visual range. */
    UFUNCTION(BlueprintPure, Category="Deep RL|Cart Pole")
    static bool IsValidCartPoleParameters(const FCartPoleParameters& Parameters);

    /** Same integrator and horizon as StepCartPole, with explicit physical parameters. */
    UFUNCTION(BlueprintPure, Category="Deep RL|Cart Pole")
    static FCartPoleStepResult StepCartPoleConfigured(const FCartPoleState& State, float Action,
        int32 ElapsedSteps, const FCartPoleParameters& Parameters);
};
