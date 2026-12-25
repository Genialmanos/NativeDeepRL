# Cart-pole height-gated braking reward

Experiment date: 2026-10-08. This bounded reward ablation starts from the
original swing-up reward. It changes the preference for angular speed near
upright while retaining the original position and control factors.

## Frozen hypothesis and formula

The original reward achieved 24/36 final successes for SAC and 5/36 for TD3.
The additive height-plus-regulation experiment achieved zero final successes
for all five algorithms. Its SAC policies repeatedly rotated: height supplied
93.80% to 98.63% of mean reward, with 33 to 45 mean absolute net rotations per
twenty-second episode. Those measurements suggest testing a stronger preference
for arriving upright slowly; they do not prove a unique cause of learning failure.

Let theta be the angle from upright, x the cart position in meters, omega the
angular velocity in rad/s, and u the normalized action in [-1, 1]:

```text
H = (1 + cos(theta)) / 2
G = (1 + exp(-ln(10) * (x / 2)^2)) / 2
T = exp(-ln(10) * (omega / 5)^2)
Q = 1 - 0.2 * u^2
Original ordinary reward = H * G * Q * (1 + T) / 2
Profile 3 ordinary reward = H * G * Q * ((1 - H) + H * T)
```

The speed factor is weak near downward, allowing momentum for swing-up, and
approaches T near upright. Centred, motionless upright still returns 1. Centred
upright at 5 rad/s with zero instantaneous action returns 0.1 rather than the
original 0.55. The ordinary reward remains in [0, 1]. Rail failure returns -1;
invalid transitions return zero and are not recorded. A time limit receives the
ordinary transition reward with truncation, not physical termination. There is
no success bonus or early stopping.

This is a project-specific hypothesis. The original product structure is based
on the primary [DeepMind cart-pole implementation](https://github.com/google-deepmind/dm_control/blob/main/dm_control/suite/cartpole.py).
The proposed height gate is not claimed to be its published reward or a
potential-based shaping term.

## Protocol

- SAC, TD3, PPO and DDPG: 50,000 native training transitions per seed, with seeds
  4444, 5555 and 6666; 12 trials and 600,000 training steps in total.
- Fresh models and the same network, optimizer and exploration configurations
  as the original experiment; no hyperparameter tuning during this ablation.
- Same full-circle analytical dynamics, observations, 20 ms step, 1,000-step
  horizon, reset distribution and 12 fixed evaluation starts per checkpoint.
- Evaluate at 0, 10,000, 25,000 and 50,000 steps. Initial trajectories must match
  the original experiment exactly apart from their reward values.
- Final success: no physical termination during the episode and every sample
  of the final five seconds within 10 degrees of upright, 0.5 m of centre,
  0.5 m/s cart speed and 0.5 rad/s angular speed.
- Capture requires one consecutive second satisfying those same stability
  thresholds. Capturing and later losing balance does not count as final success.
- Evaluation uses separately loaded transient Blueprint actors. Native model,
  optimizer, replay and rollout snapshots must remain unchanged across evaluation.
- Reloaded final checkpoints must reproduce all final evaluation trajectories.

Native CPU learners perform all actions and learning updates. DQN
receives integration validation for the new reward but is not included in this
600,000-step training campaign.

## Validation

The reward is computed by `ComputeContinuousReward` in `BP_CartPoleSwingUpEnvironment`. The
default `RewardProfile` remains 0, and profiles 0, 1 and 2 are unchanged.

PIE preflight passed downward reset, reproducible variation, full-angle dynamics,
force direction, finite inputs, rail failure and time-limit handling. It verified
63 new reward cases and mirror symmetry, 252 preserved-profile cases, and
1,152 separate preflight transitions for each of the five adapters, including
evaluation isolation and native checkpoint loading. These 5,760 preflight
transitions are outside the 600,000-step experiment.

## Results

The campaign completed all 12 trials: exactly 600,000 native training steps,
48 checkpoint evaluations of twelve starts (576 episodes), and 144 additional
final replay episodes to verify checkpoint reload. No reward or learner settings
were tuned after freezing. The preflight transitions are separate.

| Algorithm | Original success / 36 | Additive success / 36 | Profile 3 success / 36 | Profile 3 captures / 36 | Profile 3 rail failures / 36 |
| --- | --- | --- | --- | --- | --- |
| DDPG | 0 | 0 | 0 | 0 | 9 |
| TD3 | 5 | 0 | 0 | 0 | 35 |
| SAC | 24 | 0 | 36 | 36 | 0 |
| PPO | 0 | 0 | 0 | 0 | 24 |

| Algorithm | Seed 4444 success / 12 | Seed 5555 success / 12 | Seed 6666 success / 12 |
| --- | --- | --- | --- |
| DDPG | 0 | 0 | 0 |
| TD3 | 0 | 0 | 0 |
| SAC | 12 | 12 | 12 |
| PPO | 0 | 0 | 0 |

| Algorithm | Capture time (s) | Total stable duration (s) | Longest stable duration (s) | Cart RMS (m) | Angle RMS (deg) | Force RMS (N) | Effort integral (N2 s) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| DDPG | N/A | 0.122 | 0.117 | 0.928 | 98.655 | 7.868 | 893.194 |
| TD3 | N/A | 0.000 | 0.000 | 1.179 | 86.122 | 5.432 | 152.626 |
| SAC | 5.013 | 15.119 | 14.516 | 0.326 | 40.848 | 2.329 | 108.970 |
| PPO | N/A | 0.000 | 0.000 | 1.174 | 119.292 | 4.639 | 127.605 |

Metrics are episode means. Capture time is conditional on captured episodes.
Angle and cart RMS cover the whole episode, including swing-up. Force is
reported in newtons; the effort integral is the sum of force squared times
the 20 ms simulation step. Rail-failed episodes can be shorter than 20 s.
The 36 starts are repeated measurements of three policies, not 36 independent
training runs. Seed-level results must be retained when interpreting improvement.

| Algorithm | Steps | Success / 36 | Capture / 36 | Rail failure / 36 |
| --- | --- | --- | --- | --- |
| DDPG | 0 | 0 | 0 | 36 |
| DDPG | 10000 | 0 | 0 | 36 |
| DDPG | 25000 | 0 | 0 | 24 |
| DDPG | 50000 | 0 | 0 | 9 |
| TD3 | 0 | 0 | 0 | 36 |
| TD3 | 10000 | 0 | 0 | 36 |
| TD3 | 25000 | 0 | 0 | 24 |
| TD3 | 50000 | 0 | 0 | 35 |
| SAC | 0 | 0 | 0 | 36 |
| SAC | 10000 | 0 | 0 | 12 |
| SAC | 25000 | 24 | 24 | 1 |
| SAC | 50000 | 36 | 36 | 0 |
| PPO | 0 | 0 | 0 | 36 |
| PPO | 10000 | 0 | 0 | 32 |
| PPO | 25000 | 0 | 0 | 32 |
| PPO | 50000 | 0 | 0 | 24 |

Every off-policy trial recorded exactly 50,000 replay transitions and 49,001
successful native update calls. PPO completed 97 rollout updates and retained
336 samples. These are different update units and are not equivalent optimizer
workloads. Every checkpoint evaluation was isolated and all twelve final loaded
policies reproduced their previously measured trajectories exactly.

[Full checkpoint ledger](research/cartpole_capture_reward_runs_summary.csv).

![Original versus height-gated braking](research/figures/cartpole_capture_reward_comparison.png)

Bars are three-seed means and dots show each individual training seed.

### Interpretation and additional checks

The candidate improves SAC's final success from 24/36 to 36/36, with every
training seed succeeding on all twelve starts. Two seeds already succeeded
12/12 at 25,000 steps, whereas the original reward had no successes then.
SAC's mean longest stable interval increases from 11.466 to 14.516 s, cart RMS
decreases from 0.378 to 0.326 m, and mean force RMS decreases from 2.406 to
2.329 N. Mean time to capture remains similar: 5.107 versus 5.013 s.

The intended improvement across multiple algorithms is not achieved. TD3 loses
its original five successes and has 35 rail failures rather than 19. PPO still
has no captures or successes and its rail failures rise from 2 to 24. DDPG has
no captures or successes and nine rail failures rather than five. Its brief
stable samples do not meet the one-second capture criterion. These results
support the candidate as a useful SAC variant in this experiment, not as a
better shared reward for the five-algorithm comparison. The original profile
remains the saved default. Reward alone, under these fixed configurations and
budgets, has not unlocked PPO or DDPG. This does not establish that another
reward could never help them, or identify a unique implementation or exploration
cause. Further tuning needs its own experiment, with a protocol fixed in advance.

After training, an inspection of all 450,000 saved off-policy transitions
verified finite inputs, action bounds, post-transition reward alignment, rail
masks, state continuity and 1,000-step reset boundaries. Maximum reward error
was below 5.7e-8. All 1,008 retained PPO rollout samples were finite and their
normalized actions matched their saved pre-tanh actions. The 997 ordinary
transitions with available next states matched the reward formula; boundary
rewards and the final sample of each rollout were excluded from that numerical
comparison because their next state is not stored in the sidecar. The original
PPO termination/truncation adapter contracts are unchanged.

The current compiled Blueprint also passed a fresh PIE clearance sweep after
training: 72 angles at three cart positions, 4,752 mesh/obstacle checks, and a
minimum downward floor gap of 41 cm. Camera properties matched the original
1050 cm orthographic presentation. This checks current component bounds;
rendered screenshots from the original scene validation remain applicable to
the unchanged geometry.

## Configuration and comparisons

Use RewardProfile = 3 on a transient environment instance to select this reward.
The saved map and Blueprint defaults continue to use the original profile 0.
Native checkpoint loading does not select the reward profile automatically.
The ledger names the model of every checkpoint; these models are not published.

Previous experiments: [original swing-up](CartPoleSwingUp.md) and
[additive reward](CartPoleAdditiveReward.md).
