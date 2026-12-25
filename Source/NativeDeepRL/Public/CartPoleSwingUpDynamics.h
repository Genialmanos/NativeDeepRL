// Copyright (c) 2026 Génialmanos. See LICENSE.txt.

#pragma once

#include "CartPoleDynamics.h"
#include "CartPoleSwingUpDynamics.generated.h"

/** Full-circle cart-pole simulation. Blueprint owns state, resets and rewards. */
UCLASS()
class NATIVEDEEPRL_API UCartPoleSwingUpDynamics : public UBlueprintFunctionLibrary
{
    GENERATED_BODY()
public:
    /** Advance 20 ms with four 5 ms RK4 substeps. Only the +/-2.4 m rail is terminal.
     *  The 1000-step horizon is truncation. Zero angle is upright; pi is downward.
     *  Action is normalized to +/-1 (10 N). Invalid input is never a valid transition.
     */
    UFUNCTION(BlueprintPure, Category="Deep RL|Cart Pole Swing Up")
    static FCartPoleStepResult StepCartPoleSwingUp(const FCartPoleState& State, float Action, int32 ElapsedSteps);

    /** Same RK4 integrator and horizon, with an explicit track, pole length and force. */
    UFUNCTION(BlueprintPure, Category="Deep RL|Cart Pole Swing Up")
    static FCartPoleStepResult StepCartPoleSwingUpConfigured(const FCartPoleState& State, float Action,
        int32 ElapsedSteps, const FCartPoleParameters& Parameters);
};
