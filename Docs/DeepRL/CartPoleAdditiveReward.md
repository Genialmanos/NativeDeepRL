# Cart-pole additive reward experiment — 2026-10-07

Status: complete. All 15 trials completed exactly 750000 main training
transitions. The additive reward produced zero final successes and zero
one-second captures at 50000 steps for all five algorithms.

## Registered reward and comparison

This experiment tests a simple additive reward: normalized pole-tip height plus the
upright map's selected `ExponentialRegulation` reward. Profile 2,
`HeightPlusRegulation`, was added to `BP_CartPoleSwingUpEnvironment` without changing
profiles 0 and 1 or the saved map's default profile 0.

For post-transition position `x` in metres, velocity `v` in m/s, upright angular
error `theta = atan2(sin(angle), cos(angle))` in radians, angular speed `omega`
in rad/s and normalized action `u = force/10 N`, the ordinary reward is:

`r = (1+cos(theta))/2 + exp(-[(theta/(pi/9))^2 + (x/0.6)^2 + 0.1*v^2 + 0.1*(omega/2)^2 + 0.01*u^2])`.

Both terms have unit weight. No division, clipping, additional shaping or success
bonus is applied. Valid ordinary rewards range from zero to two. Downward at rest
and centred yields about `exp(-81)`; horizontal at rest and centred yields about
`0.5 + exp(-20.25)`; upright at rest and centred with zero force yields 2.
Physical rail failure overrides the sum with -1. Invalid transitions return zero
and are not stored. Time-limit truncation retains the ordinary reward and the
existing bootstrap handling.

This is an ablation of the environment reward, including its changed scale.
Algorithm settings are not retuned or normalized to compensate for that scale.
Absolute returns across the old and new reward are therefore not a performance
ranking. Physical success, capture, centring, error, duration and effort are used.

## Fixed protocol

The five existing native CPU learners, DDPG, TD3, SAC, PPO and periodic discretized
DQN, each train from fresh initialization for exactly 50000 transitions on seeds
4444, 5555 and 6666: 15 trials and 750000 training transitions. Evaluation occurs
at 0, 10000, 25000 and 50000 steps using the previous comparison's same 12 fixed
downward starts. Checkpoint-zero trajectories must match their corresponding old
reward trajectories exactly except for reward values.

The existing runner and agent interfaces, networks, optimizer settings, stochastic
resets, analytical full-circle RK4 physics, 20 ms simulation step, 20-second
horizon, observations and force levels are reused without modification. There is
no Python learning backend or CUDA.

Final success requires no physical failure during all 1000 transitions and every
sample in the final 250 transitions satisfying angle error <=10 degrees,
position magnitude <=0.5 m, velocity magnitude <=0.5 m/s and angular speed magnitude
<=0.5 rad/s. Capture requires 50 consecutive stable samples. The three training
seeds are the independent replications; their 12 starts are repeated evaluations.

Separate transient Blueprint environment, adapter and runner actors evaluate
loaded checkpoints. Native networks, replay/rollout and optimizer snapshots must
be unchanged by evaluation. Exact budgets and native update counts are checked;
PPO stops with 97 rollout updates and 336 remaining samples, without flushing an
extra rollout. Every final model is loaded a second time to reproduce its full
evaluation trajectories exactly.

## Results

Validation passed 42 existing reward samples, 63 additive reward samples and
1000 independent numerical comparisons against height plus the old map formula.
Actual PIE passed downward and seeded resets, full rotation, force direction,
rail termination, exact time limits and finite-input rejection. All five adapters
completed 1152 preflight training transitions with the expected successful native
updates, loaded-checkpoint evaluation and unchanged training snapshots. These
preflight transitions are separate from the 750000-step main budget.

The class default of the environment remains profile 0.

All checkpoint evaluations passed isolation checks. Every final model was loaded
a second time and reproduced all twelve trajectories exactly. Initial trajectories
matched the corresponding original-reward policies except for reward values.
Native update counts were 49001 for each off-policy trial; every PPO trial had
97 rollout updates and 336 retained samples. No partial rollout was flushed.

| Algorithm | Original success / 36 | Additive success / 36 | Original capture / 36 | Additive capture / 36 | Original rail failures / 36 | Additive rail failures / 36 |
| --- | --- | --- | --- | --- | --- | --- |
| DDPG | 0 | 0 | 1 | 0 | 5 | 13 |
| TD3 | 5 | 0 | 5 | 0 | 19 | 16 |
| SAC | 24 | 0 | 36 | 0 | 0 | 0 |
| PPO | 0 | 0 | 0 | 0 | 2 | 20 |
| DQN | 0 | 0 | 0 | 0 | 23 | 33 |

All additive final success counts were 0/12 on each of the three training seeds.
SAC completed every episode without physical failure but never captured for one
second. Survival does not establish upright balance. There were no failure types
other than rail exits.

| Algorithm | Episode duration (s) | Longest stable (s) | Total stable (s) | Upright angular range (s) | Cart RMS (m) | Angle RMS (deg) | Force RMS (N) | Force² integral (N² s) | Time limits / 36 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| DDPG | 13.735 | 0.000 | 0.000 | 0.686 | 0.907 | 110.238 | 8.829 | 1038.096 | 23 |
| TD3 | 12.526 | 0.000 | 0.000 | 0.571 | 0.842 | 115.012 | 7.646 | 558.289 | 20 |
| SAC | 20.000 | 0.056 | 0.057 | 1.404 | 0.491 | 101.299 | 5.104 | 522.968 | 36 |
| PPO | 13.072 | 0.000 | 0.000 | 0.773 | 1.333 | 107.580 | 5.858 | 450.117 | 16 |
| DQN | 10.353 | 0.000 | 0.000 | 0.582 | 1.173 | 111.461 | 7.774 | 602.667 | 3 |

These are means of the three seed means. Time to balance is absent because no
final evaluation contained a one-second capture. Whole-episode metrics stop at
physical failure; shorter failed episodes can have lower effort integrals or
position errors. Angular upright range ignores speed and centring and therefore
includes fast passages that do not satisfy the stable criterion.

| Algorithm | Final-five-second angle RMS (deg) | Final-five-second angular speed RMS (rad/s) |
| --- | --- | --- |
| DDPG | 103.432 | 51.492 |
| TD3 | 103.137 | 28.533 |
| SAC | 102.293 | 20.228 |
| PPO | 102.464 | 47.622 |
| DQN | 103.411 | 40.480 |

Final-window metrics use only episodes reaching all 1000 transitions and then
average available seed means. They describe surviving episodes, including
policies that continue rotating rather than balancing.

### Checkpoint progression

| Algorithm | Steps | Success / 36 | Capture / 36 | Rail failures / 36 |
| --- | --- | --- | --- | --- |
| DDPG | 10000 | 0 | 0 | 36 |
| DDPG | 25000 | 0 | 1 | 28 |
| DDPG | 50000 | 0 | 0 | 13 |
| TD3 | 10000 | 0 | 0 | 36 |
| TD3 | 25000 | 0 | 0 | 24 |
| TD3 | 50000 | 0 | 0 | 16 |
| SAC | 10000 | 0 | 0 | 24 |
| SAC | 25000 | 0 | 0 | 36 |
| SAC | 50000 | 0 | 0 | 0 |
| PPO | 10000 | 0 | 0 | 35 |
| PPO | 25000 | 0 | 0 | 24 |
| PPO | 50000 | 0 | 0 | 20 |
| DQN | 10000 | 0 | 0 | 36 |
| DQN | 25000 | 0 | 0 | 31 |
| DQN | 50000 | 0 | 0 | 33 |

Every checkpoint-zero evaluation had zero captures and successes and twelve
rail failures per seed. DDPG seed 6666 captured once at 25000 steps but did not
retain that behavior in its final policy.

### Reward and behavior diagnostics

The final SAC policies made an average of 33 to 45 absolute net rotations during
the twenty-second episodes. Their component means were:

| Seed | Height reward | Regulation reward | Height share of total | Absolute net rotations |
| --- | --- | --- | --- | --- |
| 4444 | 0.5074 | 0.0071 | 98.63% | 43.85 |
| 5555 | 0.5460 | 0.0361 | 93.80% | 44.64 |
| 6666 | 0.5163 | 0.0122 | 97.70% | 33.01 |

The height term rewards each upward passage and does not directly penalize
angular speed or effort. The regulation term supplies those preferences, but its
exponential becomes very small at the high speeds these policies visit. The
observed behavior is consistent with a learned rotating strategy that earns
height reward without catching upright. This does not establish a unique
optimization mechanism or make upright balance mathematically impossible: centred,
motionless upright remains the global maximum of the ordinary reward.

Under the fixed configurations and 50000-step budgets, this simpler additive
formula did not improve PPO and removed the original reward's SAC and TD3 final
successes. The comparison changes both formula and reward scale; it does not
identify which component, hyperparameter interaction or exploration behavior
accounts for the entire effect. Three seeds do not establish a universal ranking.
Profile 2 remains available for inspection. The saved map and environment default
remain on the original profile 0.

### Artifacts and configuration

The full [60-row ledger](research/cartpole_additive_reward_runs_summary.csv)
contains all physical metrics, native checkpoint counters, exact model prefixes
and isolation/load evidence. The previous comparison is documented in
[CartPoleSwingUp.md](CartPoleSwingUp.md).

![Original versus additive reward](research/figures/cartpole_additive_reward_comparison.png)

Bars are three-seed means; dots show individual training seeds. The twelve starts
of a policy are repeated measurements and the dots are not confidence intervals.

To inspect the new reward in PIE, set the environment instance's `RewardProfile`
to 2. Select an existing adapter through the runner's `AgentActor`, and set `Seed`,
`MaxRunSteps` and `ModelPath` as usual. Use a fresh model prefix before saving. Loading a native policy does not select
its environment reward automatically.
