# Discretized cart-pole DQN adapter

`/Deep_Learning_and_Reinforcement_Learning/Demo_Plugin/Blueprints/Actor_Agent_DQN` implements the existing
`BPI_ContinuousAgent` contract and uses the existing native `UDeepQLearningAgent`.
The environment still exposes four continuous observations and one normalized
force. The adapter encodes observations and converts a discrete action index into
that force; the generic runner and its interfaces require no changes.

## Observation and action representation

The environment observation is `[x / 2.4, v / 3, theta / (pi/2), omega / 6]`.
The adapter creates a 364-element float32 vector:

- Indices 0 through 360 represent angle centres from -90 to +90 degrees, spaced
  by 0.5 degrees. Exactly one entry is one; the others are zero.
- Index 361 contains normalized cart position.
- Index 362 contains normalized cart velocity.
- Index 363 contains normalized pole angular velocity.

The angle bin is `clamp(round(180 * observation[2] + 180), 0, 360)`.
At exact half-bin boundaries, rounding selects the higher angle centre. The
within-range quantization error is at most 0.25 degrees. Angles beyond the range
are clamped for encoding, including actual terminal observations; the environment
still detects physical failure beyond 90 degrees. Position and velocities remain
continuous scalar inputs. The allocated one-hot array is reused by clearing its
previous hot entry and setting the new one.

Five Q outputs correspond to normalized forces `[-1, -0.5, 0, 0.5, 1]`, or
`[-10, -5, 0, 5, 10]` N. The mapping is `u = 0.5 * action_index - 1`.
The runner executes the selected force, and the adapter records its exact matching
native action index. Off-grid forces are rejected.

## Native learning settings

| Setting | Value |
| --- | --- |
| Network layers | 364, 64, 64, 5 |
| Hidden / output activations | Leaky ReLU / Linear |
| Optimizer / learning rate | Adam / 0.001 |
| Discount / target interpolation | 0.99 / 0.005 |
| Weight initialization / gradient stabilization | He / parameter gradient clipping at 1.0 |
| Minibatch / replay capacity | 64 / 100000 |
| First update | After collecting transition 1000 |
| Epsilon | 1.0, multiplied by 0.9999 per accepted training transition, floor 0.05 |
| Replay / return horizon | Uniform / one step |
| Double / Dueling / Noisy / Distributional / Prioritized replay | Disabled |

This is plain DQN rather than Rainbow. Networks, gradients, optimizer state,
replay sampling and learning are native CPU operations.

For each sampled transition, the native learner uses `y = reward + gamma *
(1 - terminated) * max_a Q_target(next_state, a)`. Only the replay action output
receives a TD error; minibatch gradients are averaged into one Adam update. The
target network receives a soft update after each successful training call.

Physical termination masks next-state bootstrapping. A time-limit truncation
retains bootstrapping from the actual final observation. One-step transitions
cannot aggregate rewards across episode resets. State and next-state arrays are
copied independently before native replay insertion.

Evaluation uses greedy Q actions, suppresses replay recording and updates, and
freezes epsilon. Invalid dimensions or non-finite values are rejected. The native
agent is created and seeded before network initialization.

## Run with the existing map

1. Open `/Deep_Learning_and_Reinforcement_Learning/Demo_Plugin/Maps/Map_CartPole`.
2. Find the placed `Actor_Agent_DQN`, labelled `ContinuousAgent_DQN`.
3. Select the `ContinuousRLRunner` and assign that actor to `AgentActor`. Its
   `EnvironmentActor` reference remains valid.
4. For a bounded fresh run, set `Seed`, `MaxRunSteps` and `UpdatesPerStep` (one in
   this study). Start PIE and focus the viewport. T starts training, E evaluates,
   M returns to manual control, and Space pauses.
5. For a trained demonstration, set the runner's `ModelPath` to a saved model
   prefix before PIE, then press F9 followed by E. Select this DQN actor before
   loading a DQN checkpoint.

`ModelPath` is relative to `Saved/Models`, without extensions. Native persistence
writes `.bin` and `.bin.replay`. Loading initializes a candidate agent, verifies
364 inputs and five outputs, and commits it only after successful loading. A
failed load preserves the current agent. Deterministic policy playback is tested;
persistence does not guarantee an exact continuation of target networks and all
stochastic training state. Use a new prefix for each run.

## Validation

The new Blueprint compiled with warnings treated as errors. Actual PIE checks
passed 13 angle/boundary samples, one-hot and scalar encoding, invalid input and
illegal action rejection, current/next-state replay alignment, exact executed
force indices, physical terminal and time-limit flags, and one-step returns.
A 1152-step functional run produced 153 native updates. Evaluation preserved
online and target network, optimizer and replay checkpoint hashes. Save/load
preserved greedy actions; a missing model preserved the active agent. An exact
seven-step budget stopped and released external simulation ownership.

## Comparison protocol

The confirmation uses reward profile 3, `ExponentialRegulation`, and exactly
50000 training steps for each seed 4444, 5555 and 6666. Checkpoints at 0, 10000,
25000 and 50000 steps use the same twelve initial states as the continuous
confirmation. Evaluation has no exploration or learning and restores the
interrupted training state. Every logged evaluation reward is reconstructed from
the actual post-step physical state and executed action.

Stable balance means a full 500-step episode without failure, angle RMS at most
10 degrees, and cart position RMS at most 0.5 m. RMS summaries average the twelve
individual episode RMS values; failed episodes contain shorter observed prefixes.
Three policies are independent training replications. The 36 final evaluation
episodes are repeated measurements, not 36 independent training seeds.

The DQN experiment changes the learner, observation representation and action
resolution together. Differences from continuous algorithms cannot be attributed
to the learner alone. Half-degree categories have no explicit scalar adjacency;
the network has 27845 online parameters versus smaller continuous networks.
Five force levels can also produce different control corrections. No claim of
indefinite balance, swing-up, global optimality or exhaustive tuning is made.

## Fresh-seed results at 50000 steps

| Seed | Mean survival | Cap / 12 | Stable / 12 | Angle RMS (deg) | Position RMS (m) |
| --- | ---: | ---: | ---: | ---: | ---: |
| 4444 | 500.0 | 12 | 9 | 4.33 | 0.440 |
| 5555 | 500.0 | 12 | 12 | 2.03 | 0.168 |
| 6666 | 223.0 | 1 | 1 | 6.60 | 0.680 |

Across the three policies, DQN completed 25/36 final episodes and met the stable-balance criterion in 22/36. Mean survival was 407.7 steps. Mean episode angle RMS was 4.32 degrees, position RMS 0.429 m, cart speed RMS 0.661 m/s and pole speed RMS 0.326 rad/s. There were 11 rail failures and 0 pole failures; a terminal state may satisfy both limits.

All three runs stopped at exactly 50000 training steps, contained 50000 replay transitions and completed 49001 native optimizer updates each. Final epsilon reached its 0.05 floor. Reloading each final checkpoint reproduced all twelve recorded deterministic trajectories exactly.

### Scheduled learning checkpoints

| Steps | Mean survival | Cap / 36 | Stable / 36 |
| --- | ---: | ---: | ---: |
| 0 | 39.2 | 0 | 0 |
| 10000 | 215.9 | 0 | 0 |
| 25000 | 500.0 | 36 | 36 |
| 50000 | 407.7 | 25 | 22 |

### Model prefixes of the study

These models are not published. The names identify the runs.

- Seed 4444: `CartPoleDQN/Seed_4444_546920ff72f04d7ead954cd28537fa42/Agent_50000`
- Seed 5555: `CartPoleDQN/Seed_5555_2c95b73604174f789d06a728e1ce12d6/Agent_50000`
- Seed 6666: `CartPoleDQN/Seed_6666_1610fd4ffc5f4badbf1ceca1d8154d23/Agent_50000`

The previously completed continuous confirmation measured SAC and PPO at 36/36 stable final starts each, TD3 at 27/36 and DDPG at 12/36. This frozen DQN addition uses the same reward, training budgets, seeds and physical evaluation starts, but changes the input encoding and available forces. Its measured outcome is specific to this implementation and protocol.

A final check compared 41861 logged DQN evaluation steps with the explicit-Euler equations and the reconstructed rewards. It verified all 150000 final replay records for one-hot shape, finite scalar observations, legal action indices and one-step returns.
