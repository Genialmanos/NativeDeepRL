# Examples

This page describes the demo maps. If a description and a Blueprint differ, the Blueprint is
right: please report it.

## Demo maps

The four maps are under `/Deep_Learning_and_Reinforcement_Learning/Demo_Plugin/Maps/`.
Enable **Show Plugin Content** in the Content Browser to see them.

| Map | What it shows | How to start | Checked |
| --- | --- | --- | --- |
| `Menu` | The experiment menu: map and algorithm, training budget, stop conditions, presets, evaluation and campaigns | Set the [GameInstance](QuickStart.md#project-settings), open the map and press **Play** | Menu launches in PIE on 24 November 2026: Grid World with DQN, swing-up with SAC, balance with PPO |
| `Map_Labyrinth` | Grid World: a discrete agent on fixed, seeded dynamic or curated hard maps, with the score panel | Press **Play** in the map, which uses `BP_GridDQLRunner.Direct_launch_config`, or choose `Grid_world` in the menu | PIE from the menu on 24 November 2026; a short Grid World campaign (preflight) in a packaged Win64 game the same day |
| `Map_CartPole` | Upright cart-pole balance with DDPG, TD3, SAC, PPO or the DQN adapter, with a control panel | Choose `CartPole_balance` in the menu, or press **Play** in the map and use the control panel | PIE on 13 October 2026 (all five learners from the menu) and on 24 November 2026 (PPO from the menu) |
| `Map_CartPoleSwingUp` | Cart-pole swing-up: the learner must swing the pole up and keep it balanced | Choose `CartPole_swing_up` in the menu, or press **Play** in the map and use the control panel | PIE on 13 October 2026 and on 24 November 2026 (SAC from the menu, DDPG in the map) |

All four maps pass Unreal's Map Check with no error and no warning. [Quick start](QuickStart.md)
gives the launch steps, including the agent assignment for a direct cart-pole launch.

## Included Grid World

The plugin contains `Demo_Plugin/Maps/Menu`, `Maps/Map_Labyrinth`,
`BP_GridDQLRunner`, `Map_Manager`, `Actor_Agent_DQL`, `Table/DT_Maps`,
`Table/DT_HardMaps` and `UI/Score_agent`. Open them under the plugin mount,
`/Deep_Learning_and_Reinforcement_Learning/`, not `/Game/`.

`Map_Manager` supplies the grid, observations and reset state. `Actor_Agent_DQL`
performs discrete movement. `BP_GridDQLRunner` orchestrates selection, rewards,
transition storage, updates, evaluation and experiment completion.

### Observations and actions

For view radius `R`, the documented observation dimension is
`(2*R+1)^2 * 4 + 2`. With `R=2`, it is 102. Each local tile contributes wall,
lava, bonus and normalized visit count, followed by two signed direction values
toward the primary bonus. Out-of-grid cells are encoded as walls. Resolve size
with `Map_Manager.Get_observation_size()`; do not hard-code 102 for every radius.
The network's output size follows the selected `DT_Maps` action count.

`Map_Manager` holds the exact order and normalization. Keep the encoding used by a model: changing
the channel order, the traversal, the normalization or the view radius changes its meaning even
when the dimension matches.

| Index | Movement | Coordinate delta |
| --- | --- | --- |
| 0 | Down | (-1, 0) |
| 1 | Up | (+1, 0) |
| 2 | Left | (0, -1) |
| 3 | Right | (0, +1) |

Tile storage is row-major, `index = Y * width + X`. The four outputs remain
selectable; walls and boundaries create self-transitions, and lava is not removed
by an action mask. Capture the actual resulting observation before reset.

### Episodes, maps and rewards

An episode ends on the bonus, on lava, after too many visits of the same tile (`Repeat`) or at the
step limit (`Frames`). The reward adds a term for the tile or the outcome to the shaping terms of
the configuration. `BP_GridDQLRunner` holds the current coefficients.

Fixed, seeded dynamic and curated hard maps are documented. The native generator
validates obstacle budgets and a safe BFS path; it evaluates at most 1000 candidates.
Transient failure needs a deliberately different seed; the documented runner retries
once, then aborts. It must not silently train on a stale map.

Maps can be rectangular. After each evaluation, the runner also plays one episode on every curated
map of `DT_HardMaps` when `Evaluate_hard_maps` is enabled, which is the default. These episodes
take time but do not count as training. See [curated maps](../DeepRL/HARD_MAP_EVALUATION.md).

Campaigns load preset snapshots, definitions, CSV sources or the built-in DataTable.
They support ordered runs and journal resume. No long campaign is needed for the
[quick start](QuickStart.md). CSV files are research inputs, not learned policies.

## Upright cart-pole

See [Quick start](QuickStart.md#upright-cart-pole-plugin-example) for the assets and the controls.
The native upright dynamics, `UCartPoleDynamics`, use:

| Property | Value / behavior |
| --- | --- |
| State | Position, velocity, angle, angular velocity; metres, seconds, radians; zero angle upright |
| Step | 0.02 s, explicit Euler, numerical X/Z-plane simulation |
| Action | One normalized force in [-1,1], up to 10 N; positive moves right |
| Parameters | Cart mass 1 kg, pole mass 0.1 kg, full length 1 m, gravity 9.8 m/s² |
| Physical failure | Beyond ±2.4 m or ±90 degrees |
| Time limit | 500 steps (10 simulated seconds), truncation |
| Native manual reward | +1 per valid step, including a valid terminal step; invalid input has zero reward and invalid status |

The Blueprint observation is `[x/2.4, v/3, theta/(pi/2), omega/6]`, without
clipping velocities or final observations. Manual reset starts with angle 0.03
radians. Controlled training resets use seeded tilts in [-0.05,0.05]; interactive
evaluation cycles six fixed tilts. The separate study uses twelve fixed starts.
Visual components follow the numerical state; engine rigid-body physics does not
drive this example.

Controlled reward is selected by `BP_CartPoleEnvironment.RewardProfile`. The default is
profile 3, ExponentialRegulation:

```text
exp(-[(theta/(pi/9))^2 + (x/0.6)^2
      + 0.1*v^2 + 0.1*(omega/2)^2 + 0.01*u^2])
```

It is evaluated after the step. Physical failure overrides it with -1; time limits
retain the ordinary reward, and invalid input is rejected. This is Blueprint
controlled reward, distinct from the native manual +1 reward.

## Upright cart-pole comparison

The completed October 2026 reports describe 48 reward-screening trials at 15000
steps and twelve fresh-seed continuous confirmation trials at 50000 steps using
profile 3. DQN was then tested with the same confirmation seeds, budgets, reward
and physical starts, using its different angle encoding and discrete forces.

Each algorithm has **three independently trained policies** (seeds 4444, 5555,
6666). Each final policy is measured on twelve fixed starts. The totals of 36 are
repeated measurements, not 36 independent training seeds. Stable balance requires
all 500 steps without failure, angle RMS <=10 degrees and position RMS <=0.5 m.

| Algorithm | Capped episodes / 36 | Stable episodes / 36 | Mean survival (steps) |
| --- | ---: | ---: | ---: |
| DDPG | 24 | 12 | 371.9 |
| TD3 | 30 | 27 | 473.9 |
| SAC | 36 | 36 | 500.0 |
| PPO | 36 | 36 | 500.0 |
| DQN adapter | 25 | 22 | 407.7 |

These results come from [the continuous reward study](../DeepRL/CartPoleRewardStudy.md)
and [the DQN adapter study](../DeepRL/CartPoleDQNAdapter.md). The trained models and the step
traces are not published.

The reward was selected after a three-seed screening, not proven globally optimal.
DDPG and PPO individually favored profile 2 in screening. SAC and PPO's successful
confirmation is restricted to the tested near-upright starts and ten-second limit.
It establishes neither indefinite balance nor large-tilt recovery or swing-up.
DQN's comparison changes learner, representation and force resolution together,
so differences cannot be attributed to the learner alone. DQN was stable on all
36 starts at 25000 steps but fell to 22 at 50000: more training need not improve
the measured policy. Wall times include orchestration and shared-machine load,
and replay updates are not computationally equivalent to PPO rollout updates.

## Cart-pole swing-up

`Map_CartPoleSwingUp` starts with the pole hanging down. The agent must raise it, then keep it
balanced. `BP_CartPoleSwingUpEnvironment` is the environment and `Actor_Agent_DQN_SwingUp` its DQN
adapter. The dynamics, the rewards and the results are separate from the upright balance, and are
described in [the swing-up study](../DeepRL/CartPoleSwingUp.md). Two other rewards were tried and
did not become defaults: the [additive reward](../DeepRL/CartPoleAdditiveReward.md) and the
[height-gated braking](../DeepRL/CartPoleCaptureReward.md), which helped SAC only.
