// Copyright (c) 2026 Génialmanos. See LICENSE.txt.

#pragma once

#include "CoreMinimal.h"
#include "Experiment/RLTaskMetrics.h"

/**
 * Metrics of the cart-pole swing-up task, as defined before the October 2026 study
 * (Docs/DeepRL/CartPoleSwingUp.md, "Frozen experiment protocol"). Experimental tier.
 *
 * They need the swing-up observation [x / (track / 2), v / 3, sin, cos, omega / 6], one continuous
 * action normalized to [-1, 1], a step duration and an episode step limit. The half track and the
 * maximum force come from the environment parameters TrackLengthMeters and MaxForceNewtons, with
 * the defaults 4.8 m and 10 N; the study only ever used those defaults.
 *
 * Samples are the states after each step; the start state is not a sample.
 * - A sample is stable when |angle error| <= 10 degrees, |x| <= 0.5 m, |v| <= 0.5 m/s and
 *   |omega| <= 0.5 rad/s.
 * - Capture is the first run of one second of consecutive stable samples (50 at 20 ms). The time
 *   to balance is the time of the first sample of that run.
 * - Final success: the episode ran to its step limit without a physical failure and every sample of
 *   its last five seconds (250 at 20 ms) is stable.
 * - A rail failure is a termination with the cart beyond the half track.
 * Whole-episode values stop at a physical failure; the final_* values exist only for a complete
 * episode; time_to_balance_seconds exists only after a capture, and captured_position_rms_m only
 * when at least one sample is stable.
 *
 * Observations travel as single-precision values, so a sample within about 1e-7 of a threshold can
 * be classified differently from a double-precision computation.
 */
namespace RLCartPoleSwingUpMetrics
{
	/** Name under which the metrics are registered. */
	NATIVEDEEPRL_API FName GetMetricsName();

	/** Name of the registered 12-start evaluation protocol. */
	NATIVEDEEPRL_API FName GetProtocolName();

	NATIVEDEEPRL_API TSharedPtr<IRLTaskMetrics> Create();

	/**
	 * The study's 12 fixed starts as [x, v, theta, omega]: six at rest in the centre with tilts about
	 * the hanging position of -0.10, -0.05, -0.02, 0.02, 0.05 and 0.10 rad, then (0.25, 0.30, 0.08,
	 * 0.20), (0.25, -0.30, 0.08, -0.20) and (0.40, 0, -0.10, 0.30), each followed by its sign mirror.
	 */
	NATIVEDEEPRL_API TArray<FRLEvaluationStart> MakeEvaluationStarts();

	/** Called by the registry the first time it is used. */
	void RegisterBuiltIns();
}
