# Cart-pole reward study — 2026-10-06

Status: complete — 60 trials and 1320000 native training steps.
All four Blueprint adapters passed functional validation; SAC and PPO achieved
stable balance on all 36 fresh-seed final evaluations each.

## Task and physical criteria

The task is upright regulation with a centred cart. The action is a continuous
normalized force in `[-1,1]`, multiplied by 10 N. The existing environment advances
at 20 ms, fails beyond a 2.4 m rail or 90-degree pole angle, and truncates at 500
steps. These settings, resets and observation normalization are shared by every
reward and learner. The wider fall threshold remains independent of performance
preferences: a recoverable tilt can still receive a lower reward.

Evaluation reports both survival and stable balance. Stable balance requires a
500-step episode without physical failure, angle RMS at most 10 degrees and cart
position RMS at most 0.5 m. Speed, angular speed, action RMS, maximum displacement,
mean upright cosine and rail/fall failure counts remain separate measurements.

## Research and reward candidates

DeepMind's dense cart-pole reward multiplies upright orientation, centring,
control effort and angular-velocity factors. This study adapts that calculation
to the existing Unreal task; it does not adopt DeepMind's dynamics, resets or
termination rules. Sources: [cartpole.py](https://github.com/google-deepmind/dm_control/blob/main/dm_control/suite/cartpole.py)
and [rewards.py](https://github.com/google-deepmind/dm_control/blob/main/dm_control/utils/rewards.py).

Quadratic state and effort costs provide a standard starting point for upright
regulation. The bounded exponential candidate below is a hypothesis for learning,
not a claim of LQR equivalence. Reference:
[MIT Underactuated Robotics, Linear Quadratic Regulators](https://underactuated.mit.edu/lqr.html).

Let `x` be position in metres, `v` speed in m/s, `theta` upright angle in radians,
`omega` angular speed in rad/s and `u` normalized action. Define
`T(z;m) = exp(-ln(10)*(z/m)^2)`.

| Profile | Nonterminal post-step reward |
| --- | --- |
| 0 — Legacy | `1 - (theta/(pi/2))^2 - 0.1*(x/2.4)^2 - 0.001*u^2` |
| 1 — DeepMindBalance | `((1+cos(theta))/2) * ((1+T(x;2))/2) * (1-0.2*u^2) * ((1+T(omega;5))/2)` |
| 2 — DeepMindCartDamping | Profile 1 multiplied by `(1+T(v;2))/2` |
| 3 — ExponentialRegulation | `exp(-[(theta/(pi/9))^2 + (x/0.6)^2 + 0.1*v^2 + 0.1*(omega/2)^2 + 0.01*u^2])` |

The effort factor in profile 1 equals `(4+max(0,1-u^2))/5` for valid bounded
actions. Every profile overrides physical failure with `-1`. Invalid inputs are
rejected and receive zero. Time limits retain the normal reward and bootstrap
from the actual final observation. Metrics record the environment reward before
PPO's learning-only bootstrap adjustment.

`ComputeContinuousReward` owns the selectable controlled reward in
`BP_CartPoleEnvironment`. Manual dynamics keep their existing native reward.

## Integration

The unchanged `BP_ContinuousRLRunner` and its two existing Blueprint interfaces
control all four agents. The map contains passive `Actor_Agent_DDPG`,
`Actor_Agent_TD3`, `Actor_Agent_SAC` and `Actor_Agent_PPO`; select the desired actor
through the runner's `AgentActor` reference. All gameplay actors remain Blueprint.
Networks, gradients, optimizers, replay and rollout learning remain native CPU.

All agents use two 64-unit hidden layers with Leaky ReLU and Adam. DDPG and TD3
use actor learning rate `1e-4`, critic `1e-3`, gamma `0.99`, tau `0.005`, replay
capacity 100000, minibatch 64, 1000 warmup steps and exploration noise `0.1`.
TD3 uses target noise `0.2`, clipping `0.5` and policy delay 2. SAC uses actor,
critic and alpha learning rates `3e-4`, initial alpha `0.2`, automatic entropy
tuning, the same replay/warmup/batch/gamma/tau, and log-standard-deviation bounds
`[-5,1]`. PPO uses actor/value rates `3e-4`, gamma `0.99`, GAE lambda `0.95`,
clipping `0.2`, entropy coefficient zero, rollout 512, minibatch 64, ten epochs
and the same log-standard-deviation bounds. These settings are frozen across
reward profiles; this is not an algorithm hyperparameter search.

PPO preserves the selected policy sample's old log probability and value. Its
adapter stores `r + gamma*V(final_state)` with a segment boundary at time limits,
preventing GAE from crossing into reset observations. Physical terminations
store `r` with a boundary; ordinary rollout cuts bootstrap from the actual last
state. The new native `EvaluateStateValue` query consumes no policy randomness
and creates no pending action.

`SetContinuousSimulationSnapshot` is an explicit Blueprint state-restoration
function used by the evaluation harness. Evaluation imposes reproducible initial
states, then restores the training state and runner counters before continuing.
It never saves the runtime instances or changes the generic runner asset.

## Bounded protocol

Screening: four profiles × four algorithms × seeds 1111, 2222, 3333, with 15000
training steps per fresh policy. Evaluate at 0, 5000, 10000 and 15000 steps.
Rank shared rewards by cap fraction, survival, upright angle, centring and speed
quality, in that order. Cross-profile numerical returns are never a ranking input.

Confirmation: the selected profile × four algorithms × fresh seeds 4444, 5555,
6666, with 50000 steps per fresh policy. Evaluate at 0, 10000, 25000 and 50000.
Total: 60 complete trials and 1320000 training steps. Native update counts and
wall time are reported separately because replay and on-policy schedules differ.

Each evaluation uses the original six symmetric tilts plus six fixed held-out
starts with position, velocity, angle and angular-speed offsets generated with
seed 17061. The twelve episodes are repeated measurements of a policy, not twelve
independent training replications. Screening and confirmation each have three
training seeds per algorithm/reward cell. Selection results are exploratory;
confirmation provides a separate seed test, not proof of global optimality.

## Validation and evidence

- Native build passed; focused native tests passed: DDPG 7, TD3 5, SAC 10, PPO 11.
- The four changed/created Blueprints compiled with warnings treated as errors.
- All four adapters passed actual PIE training, bounded action/dimension checks,
  deterministic save/load, failure-preserving loads and exact seven-step budgets.
- Evaluation preserved native network/optimizer and replay/rollout checkpoint
  hashes. PPO's time-limit bootstrap and reset boundary were checked from its
  native serialized rollout without exposing protected state.
- Thirty-six reward samples passed numerical reconstruction, symmetry, maximum,
  invalid-input and failure-override checks. Actual evaluation rewards are also
  reconstructed from every logged post-step state and action.
- The earlier DDPG runs on three seeds were reproduced exactly: same episode lengths, same actor
  and critic files.

The [table of results](research/continuous_runs_summary.csv) has one line per checkpoint.

## Screening results at 15000 steps

All 48 fresh screening trials completed (720000 training steps). Profile 3,
ExponentialRegulation, was selected by the frozen physical ranking. Its small cap-rate
advantage over profile 2 is descriptive; three training seeds do not establish a
statistically significant or globally optimal reward.

| Shared profile | Cap fraction | Stable fraction | Mean survival (steps) |
| --- | ---: | ---: | ---: |
| ExponentialRegulation | 58.3% | 41.7% | 375.4 |
| DeepMindCartDamping | 54.9% | 35.4% | 361.7 |
| DeepMindBalance | 35.4% | 30.6% | 321.1 |
| Legacy | 15.3% | 1.4% | 207.8 |

The selected reward is not each algorithm's individual winner: DDPG and PPO had
higher final cap fractions with profile 2; TD3 and SAC favoured profile 3. SAC
achieved 36/36 capped, stable and centred evaluations with profile 3, across
three independently trained policies. This is screening evidence, not fresh-seed
confirmation.

All twelve algorithm/seed cells had identical initial physical/action traces
across the four profiles, excluding the intentionally different reward column.

## Fresh-seed confirmation at 50000 steps

All twelve confirmation trials completed with profile 3 and fresh training seeds
4444, 5555 and 6666. Each final policy was evaluated from the same twelve fixed
starts. Counts below pool those repeated measurements across three policies;
the independent training replication count is three, not 36.

| Algorithm | Cap / 36 | Stable / 36 | Mean survival | Angle RMS (deg) | Position RMS (m) | Speed RMS (m/s) | Angular speed RMS (rad/s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| DDPG | 24 | 12 | 371.9 | 3.54 | 0.754 | 0.629 | 0.092 |
| TD3 | 30 | 27 | 473.9 | 1.10 | 0.349 | 0.153 | 0.069 |
| SAC | 36 | 36 | 500.0 | 0.42 | 0.058 | 0.059 | 0.048 |
| PPO | 36 | 36 | 500.0 | 0.53 | 0.046 | 0.066 | 0.045 |

Seed-level final confirmation:

| Algorithm | Seed | Cap / 12 | Stable / 12 | Mean survival | Native updates | Wall seconds |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| DDPG | 4444 | 12 | 0 | 500.0 | 49001 | 1264.1 |
| DDPG | 5555 | 12 | 12 | 500.0 | 49001 | 1151.8 |
| DDPG | 6666 | 0 | 0 | 115.7 | 49001 | 996.2 |
| PPO | 4444 | 12 | 12 | 500.0 | 97 | 366.0 |
| PPO | 5555 | 12 | 12 | 500.0 | 97 | 163.8 |
| PPO | 6666 | 12 | 12 | 500.0 | 97 | 166.4 |
| SAC | 4444 | 12 | 12 | 500.0 | 49001 | 2438.6 |
| SAC | 5555 | 12 | 12 | 500.0 | 49001 | 2009.8 |
| SAC | 6666 | 12 | 12 | 500.0 | 49001 | 2014.4 |
| TD3 | 4444 | 10 | 9 | 475.2 | 49001 | 1426.9 |
| TD3 | 5555 | 8 | 6 | 446.4 | 49001 | 1343.1 |
| TD3 | 6666 | 12 | 12 | 500.0 | 49001 | 1341.1 |

Wall times include orchestration, evaluation, shared-machine load and client
recovery delays. They are not isolated learner benchmarks. A PPO update is
a rollout with ten minibatch epochs; a replay update has a different cost.

SAC and PPO each reached the cap with stable, centred balance on all 36 final
evaluations. TD3 regressed on some seeds after a successful intermediate
checkpoint. DDPG results must be read from the table rather than inferred
from its 25000-step successes. More training does not guarantee monotonic
improvement; the selected reward alone does not remove learner instability.

The tested shared default is `RewardProfile = 3` (ExponentialRegulation),
saved in the environment Blueprint and map. The map still starts manually
and retains its existing DDPG runner reference. The 90-degree fall threshold
and physical dynamics are unchanged. This is the best shared reward tested
under the frozen settings; DDPG and PPO preferred profile 2 in screening.

These policies were tested for ten simulated seconds near upright. This
does not demonstrate indefinite balance, recovery from large tilts, swing-up
or generalization beyond the twelve chosen starts. No reward coefficient
or algorithm hyperparameter search beyond these four profiles was run.

## Saved policies and playback

The models below are not published; the prefixes identify the runs. To play one of your own models,
select the matching map actor in the runner's `AgentActor`, enter its `ModelPath` prefix, relative
to `Saved/Models` and without an extension, start PIE, then press F9 and E. These final checkpoints
were selected after measurement for demonstration; they do not replace the three-seed reliability
results.

| Algorithm | Showcase seed | Final model prefix |
| --- | ---: | --- |
| DDPG | 5555 | `CartPoleStudy/confirmation_DDPG_R3_S5555_34d96e648e80456fa821ba5f0390694e/Agent_50000` |
| TD3 | 6666 | `CartPoleStudy/confirmation_TD3_R3_S6666_a191987d0936428996bbebd25caa804b/Agent_50000` |
| SAC | 4444 | `CartPoleStudy/confirmation_SAC_R3_S4444_2a4ff3337db8483290b11bf2f29017cd/Agent_50000` |
| PPO | 6666 | `CartPoleStudy/confirmation_PPO_R3_S6666_cf88a2c1ccc549c29fccd268b899b3ac/Agent_50000` |

All four selected models were reloaded and reproduced their recorded twelve
deterministic trajectories exactly. Networks, replay, rollout and optimizers
remain native CPU. The generic runner and interfaces were not edited.

## Figures and full screening seeds

![Full episodes for each reward and algorithm after 15,000 steps](research/figures/cartpole_balance_reward_screening.png)

![Learning curves of the four algorithms with the selected reward](research/figures/cartpole_balance_confirmation.png)

Both figures are drawn from the [table of results](research/continuous_runs_summary.csv). The bands
show the lowest and the highest of three independently trained policies; they are not a confidence
interval.

| Algorithm | Profile | Seed | Cap / 12 | Stable / 12 | Mean survival |
| --- | ---: | ---: | ---: | ---: | ---: |
| DDPG | 0 | 1111 | 0 | 0 | 126.5 |
| DDPG | 0 | 2222 | 0 | 0 | 132.9 |
| DDPG | 0 | 3333 | 0 | 0 | 94.7 |
| DDPG | 1 | 1111 | 0 | 0 | 264.5 |
| DDPG | 1 | 2222 | 0 | 0 | 289.3 |
| DDPG | 1 | 3333 | 0 | 0 | 65.6 |
| DDPG | 2 | 1111 | 0 | 0 | 225.9 |
| DDPG | 2 | 2222 | 11 | 11 | 479.8 |
| DDPG | 2 | 3333 | 0 | 0 | 119.1 |
| DDPG | 3 | 1111 | 0 | 0 | 114.8 |
| DDPG | 3 | 2222 | 0 | 0 | 205.8 |
| DDPG | 3 | 3333 | 0 | 0 | 198.6 |
| PPO | 0 | 1111 | 12 | 2 | 500.0 |
| PPO | 0 | 2222 | 0 | 0 | 223.5 |
| PPO | 0 | 3333 | 10 | 0 | 487.4 |
| PPO | 1 | 1111 | 0 | 0 | 404.8 |
| PPO | 1 | 2222 | 12 | 12 | 500.0 |
| PPO | 1 | 3333 | 10 | 10 | 447.8 |
| PPO | 2 | 1111 | 8 | 7 | 405.2 |
| PPO | 2 | 2222 | 12 | 0 | 500.0 |
| PPO | 2 | 3333 | 12 | 12 | 500.0 |
| PPO | 3 | 1111 | 4 | 1 | 341.8 |
| PPO | 3 | 2222 | 9 | 0 | 460.8 |
| PPO | 3 | 3333 | 12 | 12 | 500.0 |
| SAC | 0 | 1111 | 0 | 0 | 160.3 |
| SAC | 0 | 2222 | 0 | 0 | 158.5 |
| SAC | 0 | 3333 | 0 | 0 | 280.6 |
| SAC | 1 | 1111 | 12 | 12 | 500.0 |
| SAC | 1 | 2222 | 12 | 10 | 500.0 |
| SAC | 1 | 3333 | 0 | 0 | 301.4 |
| SAC | 2 | 1111 | 12 | 2 | 500.0 |
| SAC | 2 | 2222 | 11 | 9 | 487.1 |
| SAC | 2 | 3333 | 11 | 9 | 498.9 |
| SAC | 3 | 1111 | 12 | 12 | 500.0 |
| SAC | 3 | 2222 | 12 | 12 | 500.0 |
| SAC | 3 | 3333 | 12 | 12 | 500.0 |
| TD3 | 0 | 1111 | 0 | 0 | 94.5 |
| TD3 | 0 | 2222 | 0 | 0 | 133.9 |
| TD3 | 0 | 3333 | 0 | 0 | 100.7 |
| TD3 | 1 | 1111 | 5 | 0 | 289.5 |
| TD3 | 1 | 2222 | 0 | 0 | 139.7 |
| TD3 | 1 | 3333 | 0 | 0 | 150.8 |
| TD3 | 2 | 1111 | 2 | 1 | 343.6 |
| TD3 | 2 | 2222 | 0 | 0 | 109.7 |
| TD3 | 2 | 3333 | 0 | 0 | 170.6 |
| TD3 | 3 | 1111 | 12 | 11 | 500.0 |
| TD3 | 3 | 2222 | 11 | 0 | 473.6 |
| TD3 | 3 | 3333 | 0 | 0 | 209.0 |

A final check covered the 60 trials, their 1320000 training steps and all 240 checkpoints: finite
bounded actions, reconstructed rewards and physical metrics.
