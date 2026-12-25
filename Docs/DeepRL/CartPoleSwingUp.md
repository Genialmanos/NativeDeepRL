# Cart-pole swing-up

The separate `/Deep_Learning_and_Reinforcement_Learning/Demo_Plugin/Maps/Map_CartPoleSwingUp` map starts with the pole
hanging downward. The cart applies horizontal force to raise the pole and then
maintain upright balance.

## Run and configure

To launch from the home screen, select `CartPole_swing_up` on the plugin `Maps/Menu`
map with DDPG, TD3, SAC, PPO or Deep Q-Learning; menu runs override this map's manual
seed, budget, model prefix and physical parameters only for that run. See
[Experiment menu](EXPERIMENT_MENU.md#continuous-maps-cart-pole).

Map settings supports full track length **2–10 m**, full pole length **0.5–1.2 m**
and maximum force **5–20 N**, with defaults **4.8 m**, **1 m** and **10 N**.
Values are stored in presets; older presets use the defaults. Model files do not
store these settings, so reload the matching preset for customized physics.

Open `Map_CartPoleSwingUp`, start PIE and focus its viewport. Startup is manual.
`A` / `D` apply left / right force, `R` resets downward, and Space pauses.
`T` starts or restarts training, `E` evaluates, and `M` returns to manual control.
`F5` saves and `F9` loads the configured model and stops the runner.
Interactive `E` repeats the six centred downward tilts. The research campaign
uses the separate 12-start evaluation protocol below, including cart and velocity
offsets, and records its full metrics independently.

On the level's `ContinuousRLRunner`, set `AgentActor` to `SwingUpAgent_DDPG`,
`SwingUpAgent_TD3`, `SwingUpAgent_SAC`, `SwingUpAgent_PPO` or `SwingUpAgent_DQN`.
Set `Seed`, `MaxRunSteps` and `ModelPath` on this same actor. The map defaults to
seed 4444, a 50000-step budget and a unique prefix under
`Saved/Models/CartPoleSwingUp/Manual_<guid>/Agent`. A zero budget means unlimited
training; the experiment always uses an explicit budget. `AcceleratedTraining`
and `StepsPerTick` configure bounded batches; simulation time remains 20 ms per
transition. `AutoStart` can start training when entering PIE.

`ModelPath` is relative to `Saved/Models` and excludes native file extensions.
Select the matching agent, set the prefix, then press F9 followed by E. Use a new
prefix before F5 to preserve experiment checkpoints. Missing and incompatible
models are rejected without replacing the current agent. Old upright models have
different observation dimensions and cannot be used as swing-up policies.
Saved models support deterministic evaluation; the native format does not capture
every training random stream or target-network state for exact stochastic resume.

## Architecture

The existing `BP_ContinuousRLRunner`, `BPI_ContinuousEnvironment` and
`BPI_ContinuousAgent` are reused without changes. The four continuous adapters
derive their dimensions from the environment, so their existing Blueprints are
reused. `Actor_Agent_DQN_SwingUp` is a separate periodic-angle adapter.
Actors, scene components, camera, input, reset, observations, rewards and
experiment stepping remain Blueprint responsibilities. Networks, optimizers,
replay, rollouts and learning run in the existing native CPU implementations.
There is no Python learning or inference backend and no CUDA path.

`UCartPoleSwingUpDynamics::StepCartPoleSwingUpConfigured` is a pure, data-only helper:
explicit state, action, completed-step count and `FCartPoleParameters` in; next state,
flags and validity out. It finds no actors and mutates no Blueprint-owned state.
The original `StepCartPoleSwingUp` entry point uses the default physical parameters.

The map is `Maps/Map_CartPoleSwingUp`, the environment `Blueprints/BP_CartPoleSwingUpEnvironment`
and the DQN adapter `Blueprints/Actor_Agent_DQN_SwingUp`. The native part is
`Public/CartPoleSwingUpDynamics.h` and `Private/CartPoleSwingUpDynamics.cpp`, tested by
`Private/Tests/CartPoleSwingUpDynamicsTests.cpp` in the test module.

## Physics, observations and boundaries

The analytical planar model retains cart mass 1 kg, pole mass 0.1 kg and gravity
9.8 m/s². It uses the selected full pole length and normalized action `u` in
`[-1,1]` producing `F = maximum force * u`. Defaults remain 1 m and 10 N.
Pole angle zero is upright; ±pi is downward. RK4 advances four
5 ms substeps per 20 ms external step, wrapping angle into `[-pi,pi)`.
No angular position, including passage through 90 degrees, terminates an episode.

Physical failure is `abs(x) > track length / 2` (2.4 m by default). Completing 1000 transitions gives the
20-second time-limit truncation. A simultaneous rail failure takes precedence
over truncation. Invalid or nonfinite input is rejected without recording a
transition. The runner records the actual next observation before any reset.
Off-policy learners mask bootstrapping on termination only. PPO uses its existing
time-limit value bootstrap and rollout boundary to avoid crossing a reset.

Continuous observations are `[x/(track length/2), v/3, sin(theta), cos(theta), omega/6]`.
Position and velocity use metres and seconds, and angular velocity uses radians
per second. The divisors are scales, not clipping bounds. Sine/cosine remove the
angular discontinuity at downward; velocities are not clipped.

Manual reset is exactly downward at rest. Training reset uses Blueprint
`RandomStream(seed + episodeIndex*7919)` and four separately cached uniform draws
in `[-0.05,0.05]` for position, velocity, angular tilt about pi and angular
velocity. The same seed and episode index reproduce the same state.

DQN retains 0.5-degree categories around the complete circle. It decodes
`atan2(sin(theta),cos(theta))`, rounds to the nearest category, and applies
positive modulo 720. One-hot categories 0 and 360 represent upright and downward;
±pi share the same category. Three scaled values `x/(track length/2)`, `v/3`, `omega/6` are
appended, giving 723 native inputs. No downward angle is clamped into an upright
bin. For maximum force `F`, the five actions are `[-F,-F/2,0,F/2,F]`, retaining
`[-10,-5,0,5,10]` N with default settings.

## Scene clearance

The following dimensions and original clearance checks describe the default map.
Configured track length moves the limit markers to ±half-length, extends the rail
and floor, repositions the supports and widens the camera. Pole geometry uses the
selected hinge-to-tip length. On 16 October 2026, all nine minimum/default/maximum
track/pole combinations passed 1944 pose checks (72 angles × three cart positions
× nine combinations), including both rail ends. Floor clearance remained at least
21 cm with the 1.2 m pole; the swept pole stayed in front of the cart, rail and
supports and inside the camera frame.

The hinge is 135 cm above world zero; the floor top is -10 cm. The pole rotates
in the X/Z plane at Y=-45 cm, in front of the cart and rail. A visible axle,
bearing and bracket connect this plane to the cart. Rear supports are outside
the pole's swept area, at X=±365 cm and Y=40 cm. Primitive collisions are disabled
because the analytical model owns dynamics. The oblique orthographic camera spans
1050 cm horizontally, covering both rail limits plus the full pole radius. It
looks from `(300,-1000,360)` cm toward the hinge area, showing the depth between
the rail and the rotation plane. Its Blueprint explicitly disables automatic
orthographic clipping-plane updates so the saved view persists in PIE.
Simulation-positive X maps to world-negative X so that right force moves right
on this camera; pole pitch uses the corresponding presentation convention.

Actual mesh bounds were checked at 72 angles and three cart positions against
the floor, rail, cart, wheels, limit markers, bracket and supports: 4752 bounds
checks passed. Intentional axle/bearing contact is excluded. Minimum pole-tip
clearance above the floor was 41 cm. PIE images cover downward, horizontal,
upright and intermediate orientations.

## Reward research and candidates

The historical studies below used the default 4.8 m track, 1 m pole and 10 N force.
They do not establish learning performance across the newly configurable ranges.

The 16 October 2026 native build and `DeepRL.CartPole.SwingUp.Dynamics` /
`DeepRL.CartPole.SwingUp.Parameters` tests passed, including all 27 physical parameter
combinations, invalid values, rail boundaries and zero-force energy drift below
0.1% over 1000 transitions. Bounded menu runs with DDPG/PPO at the minimum/maximum
settings, DQN at maximum settings and PPO at defaults each completed exactly 64
steps with complete checkpoints. The 5–20 N range is integration-tested; these short
checks do not establish successful swing-up learning at every setting.

DeepMind's primary implementation uses a dense product of pole height, cart
centring, angular-speed damping and small control. Candidate A adopts its
single-pole reward structure for this project's physics and action scale.
Sources: [cartpole.py](https://github.com/google-deepmind/dm_control/blob/main/dm_control/suite/cartpole.py)
and [rewards.py](https://github.com/google-deepmind/dm_control/blob/main/dm_control/utils/rewards.py).

McAllister's primary [thesis, Appendix D.1](https://mlg.eng.cam.ac.uk/pub/pdf/Mca16.pdf)
uses the pole-tip saturating cost `1-exp(-d²/(2*lambda²))`. Its Chapter 5 scale is
0.25 m. With this variant's 2 m tip-to-goal distance at downward, the complementary
reward would be about `exp(-32)`, providing negligible guidance there. Candidate B
therefore combines global height guidance with a separate local capture term;
this combination is a project hypothesis, not an attributed published formula.

Let `H=(1+cos(theta))/2`, `T(z;m)=exp(-ln(10)*(z/m)^2)` and
`G=(1+T(x;2))/2`. Let `e=atan2(sin(theta),cos(theta))` and
`C=exp(-[(e/(pi/9))²+(x/0.6)²+0.1*v²+0.1*(omega/2)²])`.

| Profile | Name | Ordinary post-step reward |
| --- | --- | --- |
| 0 | DeepMindSwingUp | `H*G*(1+T(omega;5))/2*(1-0.2*u²)` |
| 1 | HeightAndCapture | `H*G*(0.6+0.4*C)*(1-0.01*u²)` |

Both range from zero to one for valid bounded actions. They reward raising the
pole over the complete angular range and peak at centred, stationary upright
balance with zero effort. Candidate A's maximum-action penalty is 20%; its
angular-speed scale is 5 rad/s. Candidate B reserves 60% of its height component
for global guidance and 40% for capture, with 20-degree angular and 0.6 m cart
scales; maximum action costs 1%. The local velocity costs have scales specified
in the formula. Physical rail failure overrides the reward to -1; invalid input
receives zero and is not stored. Truncation retains ordinary reward. There is no
terminal success bonus or early stop on capture.

## Frozen experiment protocol

A preliminary comparison is bounded to two profiles × five algorithms × three
seeds (1111, 2222, 3333) × 10000 training transitions: 300000 transitions.
Profiles are ranked by equally weighted algorithm/seed means of final success,
one-second capture fraction, longest stable duration, then lower centring RMS
during stable samples in captured episodes. An exact tie selects profile 0.
The selected profile, physics, implementation, hyperparameters and fixed
evaluation starts are frozen before the main experiment.

The completed screening produced no final successes or one-second captures for
either candidate. Profile A won the third ranking criterion: mean longest stable
duration was 0.000778 s across algorithm/seed evaluations, versus zero for B.
This very short event is weak evidence, not a successful swing-up. Profile A was
frozen as `DeepMindSwingUp`; the main experiment makes no further reward changes.

The main comparison uses DDPG, TD3, SAC, PPO and DQN, each for exactly 50000
training transitions on seeds 4444, 5555 and 6666: 15 trials and 750000 transitions.
Evaluation checkpoints are 0, 10000, 25000 and 50000. Evaluation transitions do
not contribute to these budgets. Independent native agents in separate PIE
instances may execute concurrently; algorithms and seeds share the same task.

Each checkpoint uses the same 12 fixed starts. Six have zero position and
velocities, with angular tilts about downward of ±0.02, ±0.05 and ±0.10 rad.
The other six are these `(x,v,tilt,omega)` tuples and their sign mirrors:
`(0.25,0.30,0.08,0.20)`, `(0.25,-0.30,0.08,-0.20)` and
`(0.40,0,-0.10,0.30)`.

Success is defined before training: no physical failure throughout the full
20-second episode, and every sample in the final five seconds satisfies
`abs(e)<=10 degrees`, `abs(x)<=0.5 m`, `abs(v)<=0.5 m/s` and
`abs(omega)<=0.5 rad/s`. Capture requires 50 consecutive stable samples (one
second). Time to balance is the time of the first sample of that stable window.
Passing upright rapidly does not count as capture or final success.

The report includes capture and final success rates, time to balance, longest
and total stable duration, time within the angular upright range, centring RMS,
angular error RMS, force RMS and `integral(F² dt)`, plus rail failures and time
limits. Whole-episode metrics stop at physical failure; final-five-second metrics
are available only for complete episodes. Ranges reflect three independently
trained seeds; repeated fixed starts are not independent training replications.
Aggregate metrics average starts within each seed and then available seed means.
Time to balance is conditional on capture; absent values remain blank in the CSV.

All settings reuse the current native-backed adapters: two 64-unit hidden
layers, Leaky ReLU and Adam. DDPG/TD3 use actor rate 1e-4, critic 1e-3, gamma 0.99,
tau 0.005, 100000 replay capacity, batch 64, 1000 warmup steps and noise 0.1.
TD3 adds target noise 0.2, clipping 0.5 and delay 2. SAC uses actor/critic/alpha
rates 3e-4, initial alpha 0.2 and automatic entropy tuning. PPO uses actor/value
rates 3e-4, gamma 0.99, GAE 0.95, clip 0.2, entropy coefficient zero, rollout 512,
minibatch 64 and ten epochs. SAC/PPO log-standard-deviation bounds are [-5,1].
DQN uses `[723,64,64,5]`, rate 0.001, gamma 0.99, tau 0.005, the same replay,
batch and warmup, and epsilon 1 to 0.05 with decay 0.9999. This compares existing
configurations under equal transition budgets, without a hyperparameter search
or equal wall-clock compute guarantee.

## Validation and evidence

The native dynamics automation test passed. An independent smaller-step RK4
reference differed by at most 1.87e-9 on tested one-step states; unforced energy
drift over 20 seconds was 2.04e-10 J. Actual Blueprint PIE tests passed downward
and seeded resets, full rotation, force direction, finite observations/rewards,
rail failure, exact time limits, reward formulas and periodic DQN categories.
All five adapters passed serialized action/transition alignment, successful
native updates, seven-step exact-budget stopping, evaluation isolation, matching
loaded actions, and missing/incompatible model rejection. The saved map was
reloaded and tested in PIE. Actual Slate key presses exercised reset, pause,
training, evaluation, manual control and save/load.

Checkpoint evaluation spawns separate transient environment, runner and adapter
actors, then loads the saved model. Training agents receive no evaluation action,
reset, transition or update call. Native model, replay, rollout, optimizer and
online/target-network hashes are compared before and after evaluation. Final
loaded evaluations must reproduce their saved trajectories exactly. Off-policy
runs require 49001 native update calls at 50000 steps; PPO requires 97 rollout
updates and 336 retained samples, with no extra steps to flush that partial
rollout.

A saved SAC policy was also loaded into a visible PIE session and run through the runner from a
downward tilt. At 901 evaluation steps (18.02 simulated seconds), the cart was at -0.193 m and the
pole error was about 0.0011 degrees, with near-zero velocities.

![The loaded SAC policy balances the pole](../Images/cartpole_swingup_sac.png)

## Results

All 45 trials completed: 300000 screening transitions and exactly 750000 main
training transitions. The 15 main trials each recorded exactly 50000 transitions.
All checkpoints, isolation checks and loaded trajectory comparisons passed. No additional steps flushed PPO rollouts.

| Algorithm | Success / 36 | Capture / 36 | Rail failures / 36 | Longest stable (s) | Cart RMS (m) | Angle RMS (deg) | Force RMS (N) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| DDPG | 0 | 1 | 5 | 0.031 | 1.092 | 96.059 | 6.054 |
| TD3 | 5 | 5 | 19 | 2.207 | 1.078 | 101.808 | 5.400 |
| SAC | 24 | 36 | 0 | 11.466 | 0.378 | 45.146 | 2.406 |
| PPO | 0 | 0 | 2 | 0.000 | 0.634 | 99.080 | 5.563 |
| DQN | 0 | 0 | 23 | 0.000 | 1.219 | 108.895 | 6.664 |

Values are means across the three training seeds; counts pool their 12 fixed
starts each. Longest stable duration includes zero for episodes without capture.

| Algorithm | Time to balance (s) | Total stable (s) | Upright range (s) | Final cart RMS (m) | Final angle RMS (deg) | Force² integral (N² s) | Time limits / 36 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| DDPG | 2.340 | 0.031 | 1.671 | 1.317 | 92.740 | 770.645 | 31 |
| TD3 | 4.128 | 2.208 | 2.751 | 0.575 | 51.222 | 158.550 | 17 |
| SAC | 5.107 | 13.177 | 16.117 | 0.301 | 15.008 | 118.813 | 36 |
| PPO | — | 0.000 | 1.674 | 0.553 | 93.104 | 635.104 | 34 |
| DQN | — | 0.000 | 0.833 | 0.980 | 90.557 | 437.806 | 13 |

Time to balance is conditional on one-second capture. Final cart and angle
metrics use trajectories containing all 1000 samples, including policies
that survive without balancing. Whole-episode RMS and effort stop at rail
failure, so short failed episodes can have a lower effort integral.
There were no failures other than rail exits.

| Algorithm | Seed 4444 success / 12 | Seed 5555 success / 12 | Seed 6666 success / 12 |
| --- | --- | --- | --- |
| DDPG | 0 | 0 | 0 |
| TD3 | 0 | 5 | 0 |
| SAC | 0 | 12 | 12 |
| PPO | 0 | 0 | 0 |
| DQN | 0 | 0 | 0 |

SAC achieved one-second capture on all 36 starts, with no rail failures, but
seed 4444 lost the required final stability. Seeds 5555 and 6666 succeeded
on all 12 starts. TD3 succeeded on five starts for seed 5555 and none for
the other seeds. DDPG briefly captured once without final success. PPO and
DQN never captured for one second in their final evaluations.

These results compare the existing configurations on the registered starts.
Three training seeds and their wide outcome ranges do not establish a
universal algorithm ranking or performance on unseen starts. DQN also uses
a different, 723-input representation. There was no hyperparameter search.

### Checkpoint progression

| Algorithm | Steps | Success / 36 | Capture / 36 | Rail failures / 36 | Longest stable (s) |
| --- | --- | --- | --- | --- | --- |
| DDPG | 0 | 0 | 0 | 36 | 0.000 |
| DDPG | 10000 | 0 | 0 | 36 | 0.000 |
| DDPG | 25000 | 0 | 0 | 24 | 0.000 |
| DDPG | 50000 | 0 | 1 | 5 | 0.031 |
| TD3 | 0 | 0 | 0 | 36 | 0.000 |
| TD3 | 10000 | 0 | 0 | 36 | 0.000 |
| TD3 | 25000 | 0 | 0 | 36 | 0.000 |
| TD3 | 50000 | 5 | 5 | 19 | 2.207 |
| SAC | 0 | 0 | 0 | 36 | 0.000 |
| SAC | 10000 | 0 | 0 | 35 | 0.002 |
| SAC | 25000 | 0 | 0 | 0 | 0.019 |
| SAC | 50000 | 24 | 36 | 0 | 11.466 |
| PPO | 0 | 0 | 0 | 36 | 0.000 |
| PPO | 10000 | 0 | 0 | 36 | 0.000 |
| PPO | 25000 | 0 | 0 | 12 | 0.000 |
| PPO | 50000 | 0 | 0 | 2 | 0.000 |
| DQN | 0 | 0 | 0 | 36 | 0.000 |
| DQN | 10000 | 0 | 0 | 24 | 0.000 |
| DQN | 25000 | 0 | 0 | 8 | 0.000 |
| DQN | 50000 | 0 | 0 | 23 | 0.000 |

The full 120-row [run ledger](research/cartpole_swingup_runs_summary.csv)
contains checkpoint counts, centring and angle errors, durations, effort,
native update evidence, failure handling and exact model prefixes.

![Mean curves and ranges across three training seeds](research/figures/cartpole_swingup_comparison.png)

### Load a policy

The trained models are not published. To play one of your own, select the matching agent, for example
`SwingUpAgent_SAC`, on the runner, set `ModelPath` to its prefix, start PIE, then press F9 followed
by E. Use a new prefix before saving with F5.

## Hyperparameter study with the native campaign engine

The results above compare the algorithms at their default settings, without a
hyperparameter search. This study adds the search. It follows the method of the
[Grid World study](research/GRID_WORLD_STUDY_REPORT.md):
1. a broad single-factor screen that includes network shapes;
2. a tightened stage on five seeds, with combinations;
3. a comparison on fresh seeds.

It ran on a Linux server with the [native campaign engine](../UserGuide/Campaigns.md).
Every run used the campaign child Blueprint `BP_CartPoleSwingUpCampaignEnvironment`,
reward profile 0, the 12 fixed starts of the frozen protocol (`CartPoleSwingUp12`)
and default physics.

The native defaults equal the October configuration:

| Algorithm | Defaults |
| --- | --- |
| DDPG | Actor learning rate 1e-4, critic learning rate 1e-3, gamma 0.99, tau 0.005, batch 64, replay 100000, 1000 uniform warmup actions, exploration noise 0.1, hidden layers 64-64 |
| TD3 | The DDPG defaults, plus target policy noise 0.2, noise clip 0.5 and policy delay 2 |
| SAC | Actor, critic and alpha learning rates 3e-4, gamma 0.99, tau 0.005, batch 64, replay 100000, 1000 uniform warmup actions, initial alpha 0.2 with automatic entropy tuning, hidden layers 64-64 |
| PPO | Actor and value learning rates 3e-4, gamma 0.99, GAE lambda 0.95, clip 0.2, entropy coefficient 0, rollout 512, minibatch 64, 10 epochs, hidden layers 64-64 |

### Stage 1: single-factor screening (18 November 2026)

**Design.** Stage 1 has 88 configurations: each algorithm's defaults, plus one change
at a time. Each algorithm gets four hidden-layer shapes (32-32, 128-128, 64-64-64
and 128-64), and every tunable hyperparameter gets one value below and one above its
default.

Each configuration ran on seeds 1111, 2222 and 3333, for 50000 training steps, with
evaluations at 25000 and 50000 steps. That gives 264 runs. The four definitions
`grid_s1_w0` to `grid_s1_w3` were balanced by estimated cost and ran in four
containers, each pinned to its own physical core. The campaign ran on 18 November
2026 from 13:46 to 23:28 (9 h 42 min, 37.6 machine hours).

**Checks.** All 264 runs completed with exactly 50000 training steps, and every
evaluation block was isolation-verified. Update counts match the settings:
- Off-policy agents made 50000 − warmup + 1 updates: 49001 with the default warmup,
  45001 with a warmup of 5000 and 49751 with a warmup of 250.
- PPO made 97, 48 and 24 updates for rollouts of 512, 1024 and 2048 steps.

The [run ledger](research/cartpole_swingup_grid_s1_runs.csv) has one line per run,
with both checkpoints.

**Results at 50000 steps.** The tables are ranked by final successes, then by longest
stable time. In each table:
- counts pool 3 seeds × 12 starts;
- continuous values are averaged over the starts of a seed, then over the seeds;
- minutes are the training wall time per run on one core of the server.

SAC:

| Variant | Change | Success / 36 | Per seed (1111 / 2222 / 3333) | Capture / 36 | Rail failures / 36 | Longest stable (s) | Angle RMS (deg) | Success / 36 at 25000 | Minutes per run |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| LR1e-3 | `actorLearningRate` 0.001, `criticLearningRate` 0.001 | 36 | 12 / 12 / 12 | 36 | 0 | 16.57 | 34.8 | 30 | 12.4 |
| RB20K | `replayBufferSize` 20000 | 36 | 12 / 12 / 12 | 36 | 0 | 12.24 | 49.6 | 8 | 12.5 |
| H128x64 | hidden layers 128-64 | 35 | 12 / 11 / 12 | 35 | 1 | 14.87 | 37.1 | 14 | 23.7 |
| H128x128 | hidden layers 128-128 | 34 | 12 / 10 / 12 | 34 | 0 | 14.84 | 37.9 | 23 | 45.1 |
| BS128 | `batchSize` 128 | 33 | 12 / 11 / 10 | 35 | 1 | 11.64 | 35.9 | 9 | 24.6 |
| H64x64x64 | hidden layers 64-64-64 | 24 | 12 / 12 / 0 | 26 | 0 | 11.46 | 42.9 | 21 | 23.4 |
| IA10 | `initialAlpha` 1 | 24 | 12 / 0 / 12 | 36 | 0 | 10.78 | 49.0 | 0 | 12.4 |
| **DEFAULT** | defaults | 24 | 12 / 0 / 12 | 24 | 0 | 10.02 | 57.1 | 12 | 12.4 |
| WU5000 | `warmupSteps` 5000 | 24 | 12 / 0 / 12 | 24 | 0 | 9.88 | 61.8 | 0 | 11.4 |
| G995 | `gamma` 0.995 | 24 | 12 / 12 / 0 | 24 | 0 | 9.51 | 63.0 | 0 | 12.4 |
| H32x32 | hidden layers 32-32 | 13 | 12 / 1 / 0 | 15 | 0 | 6.02 | 62.8 | 0 | 3.7 |
| ALR1e-4 | `alphaLearningRate` 0.0001 | 12 | 12 / 0 / 0 | 21 | 0 | 6.16 | 58.8 | 0 | 12.4 |
| IA005 | `initialAlpha` 0.05 | 1 | 1 / 0 / 0 | 30 | 0 | 4.57 | 51.6 | 12 | 12.4 |
| TAU2e-2 | `tau` 0.02 | 0 | 0 / 0 / 0 | 12 | 0 | 1.01 | 86.7 | 0 | 12.4 |
| BS32 | `batchSize` 32 | 0 | 0 / 0 / 0 | 11 | 0 | 0.64 | 70.6 | 12 | 6.3 |
| WU250 | `warmupSteps` 250 | 0 | 0 / 0 / 0 | 10 | 0 | 0.48 | 72.9 | 0 | 12.6 |
| TAU1e-3 | `tau` 0.001 | 0 | 0 / 0 / 0 | 3 | 32 | 0.37 | 90.2 | 0 | 12.4 |
| ALR1e-3 | `alphaLearningRate` 0.001 | 0 | 0 / 0 / 0 | 5 | 0 | 0.29 | 69.2 | 0 | 12.4 |
| G95 | `gamma` 0.95 | 0 | 0 / 0 / 0 | 1 | 3 | 0.08 | 58.9 | 7 | 12.4 |
| LR1e-4 | `actorLearningRate` 0.0001, `criticLearningRate` 0.0001 | 0 | 0 / 0 / 0 | 0 | 0 | 0.00 | 97.0 | 0 | 12.4 |

TD3:

| Variant | Change | Success / 36 | Per seed (1111 / 2222 / 3333) | Capture / 36 | Rail failures / 36 | Longest stable (s) | Angle RMS (deg) | Success / 36 at 25000 | Minutes per run |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| H128x64 | hidden layers 128-64 | 23 | 0 / 12 / 11 | 23 | 0 | 9.95 | 59.7 | 0 | 16.2 |
| H128x128 | hidden layers 128-128 | 21 | 12 / 0 / 9 | 21 | 0 | 7.66 | 64.6 | 0 | 30.8 |
| G95 | `gamma` 0.95 | 12 | 0 / 12 / 0 | 12 | 24 | 5.50 | 82.5 | 0 | 8.4 |
| TN01 | `targetPolicyNoise` 0.1 | 12 | 0 / 12 / 0 | 12 | 1 | 5.31 | 62.2 | 0 | 8.5 |
| **DEFAULT** | defaults | 12 | 12 / 0 / 0 | 12 | 12 | 4.96 | 95.3 | 0 | 8.4 |
| PD4 | `policyDelay` 4 | 4 | 4 / 0 / 0 | 4 | 25 | 1.70 | 98.1 | 0 | 7.4 |
| BS128 | `batchSize` 128 | 0 | 0 / 0 / 0 | 12 | 12 | 1.12 | 64.9 | 1 | 16.8 |
| RB20K | `replayBufferSize` 20000 | 0 | 0 / 0 / 0 | 9 | 15 | 0.95 | 97.1 | 0 | 8.5 |
| WU5000 | `warmupSteps` 5000 | 0 | 0 / 0 / 0 | 4 | 24 | 0.33 | 107.5 | 0 | 7.7 |
| CLR3e-4 | `criticLearningRate` 0.0003 | 0 | 0 / 0 / 0 | 7 | 29 | 0.25 | 124.9 | 0 | 8.4 |
| CLR3e-3 | `criticLearningRate` 0.003 | 0 | 0 / 0 / 0 | 3 | 12 | 0.21 | 85.9 | 0 | 8.5 |
| EN20 | `explorationNoise` 0.2 | 0 | 0 / 0 / 0 | 0 | 24 | 0.07 | 106.6 | 0 | 8.5 |
| G995 | `gamma` 0.995 | 0 | 0 / 0 / 0 | 1 | 35 | 0.07 | 105.0 | 0 | 8.5 |
| EN05 | `explorationNoise` 0.05 | 0 | 0 / 0 / 0 | 1 | 24 | 0.06 | 114.1 | 0 | 8.4 |
| WU250 | `warmupSteps` 250 | 0 | 0 / 0 / 0 | 1 | 12 | 0.05 | 78.5 | 0 | 8.6 |
| PD1 | `policyDelay` 1 | 0 | 0 / 0 / 0 | 0 | 24 | 0.01 | 110.8 | 0 | 10.6 |
| BS32 | `batchSize` 32 | 0 | 0 / 0 / 0 | 0 | 8 | 0.01 | 72.9 | 0 | 4.3 |
| TN04 | `targetPolicyNoise` 0.4 | 0 | 0 / 0 / 0 | 0 | 23 | 0.01 | 106.9 | 0 | 8.5 |
| H32x32 | hidden layers 32-32 | 0 | 0 / 0 / 0 | 0 | 12 | 0.01 | 113.6 | 0 | 2.5 |
| ALR3e-5 | `actorLearningRate` 3e-05 | 0 | 0 / 0 / 0 | 0 | 0 | 0.00 | 101.7 | 0 | 8.5 |
| ALR3e-4 | `actorLearningRate` 0.0003 | 0 | 0 / 0 / 0 | 0 | 24 | 0.00 | 118.4 | 0 | 8.4 |
| H64x64x64 | hidden layers 64-64-64 | 0 | 0 / 0 / 0 | 0 | 36 | 0.00 | 108.5 | 0 | 16.0 |
| TAU1e-3 | `tau` 0.001 | 0 | 0 / 0 / 0 | 0 | 24 | 0.00 | 119.1 | 0 | 8.5 |
| TAU2e-2 | `tau` 0.02 | 0 | 0 / 0 / 0 | 0 | 12 | 0.00 | 111.3 | 0 | 8.4 |

DDPG:

| Variant | Change | Success / 36 | Per seed (1111 / 2222 / 3333) | Capture / 36 | Rail failures / 36 | Longest stable (s) | Angle RMS (deg) | Success / 36 at 25000 | Minutes per run |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| H128x64 | hidden layers 128-64 | 12 | 12 / 0 / 0 | 15 | 0 | 6.11 | 62.2 | 0 | 15.3 |
| H128x128 | hidden layers 128-128 | 12 | 0 / 12 / 0 | 12 | 12 | 5.83 | 92.5 | 12 | 28.7 |
| **DEFAULT** | defaults | 10 | 0 / 10 / 0 | 10 | 0 | 4.39 | 75.8 | 0 | 7.9 |
| ALR3e-4 | `actorLearningRate` 0.0003 | 0 | 0 / 0 / 0 | 24 | 12 | 1.97 | 78.7 | 0 | 7.8 |
| H64x64x64 | hidden layers 64-64-64 | 0 | 0 / 0 / 0 | 10 | 2 | 0.93 | 48.8 | 0 | 15.1 |
| BS128 | `batchSize` 128 | 0 | 0 / 0 / 0 | 6 | 8 | 0.59 | 77.3 | 0 | 15.7 |
| RB20K | `replayBufferSize` 20000 | 0 | 0 / 0 / 0 | 1 | 0 | 0.17 | 106.3 | 0 | 7.9 |
| CLR3e-3 | `criticLearningRate` 0.003 | 0 | 0 / 0 / 0 | 1 | 0 | 0.16 | 98.0 | 0 | 7.9 |
| TAU2e-2 | `tau` 0.02 | 0 | 0 / 0 / 0 | 0 | 0 | 0.11 | 118.0 | 0 | 7.9 |
| EN05 | `explorationNoise` 0.05 | 0 | 0 / 0 / 0 | 1 | 12 | 0.06 | 108.1 | 0 | 7.9 |
| ALR3e-5 | `actorLearningRate` 3e-05 | 0 | 0 / 0 / 0 | 0 | 25 | 0.00 | 103.8 | 0 | 7.9 |
| BS32 | `batchSize` 32 | 0 | 0 / 0 / 0 | 0 | 12 | 0.00 | 99.9 | 0 | 4.0 |
| CLR3e-4 | `criticLearningRate` 0.0003 | 0 | 0 / 0 / 0 | 0 | 24 | 0.00 | 124.8 | 0 | 7.9 |
| EN20 | `explorationNoise` 0.2 | 0 | 0 / 0 / 0 | 0 | 0 | 0.00 | 114.5 | 0 | 7.9 |
| G95 | `gamma` 0.95 | 0 | 0 / 0 / 0 | 0 | 36 | 0.00 | 94.4 | 0 | 7.9 |
| G995 | `gamma` 0.995 | 0 | 0 / 0 / 0 | 0 | 19 | 0.00 | 102.8 | 0 | 7.9 |
| H32x32 | hidden layers 32-32 | 0 | 0 / 0 / 0 | 0 | 13 | 0.00 | 125.7 | 0 | 2.3 |
| TAU1e-3 | `tau` 0.001 | 0 | 0 / 0 / 0 | 0 | 33 | 0.00 | 108.5 | 0 | 7.9 |
| WU250 | `warmupSteps` 250 | 0 | 0 / 0 / 0 | 0 | 12 | 0.00 | 108.3 | 0 | 8.0 |
| WU5000 | `warmupSteps` 5000 | 0 | 0 / 0 / 0 | 0 | 0 | 0.00 | 81.3 | 0 | 7.3 |

PPO: none of the 24 configurations reached a final success. The most captures any
configuration made was 2 out of 36 (hidden layers 128-128), and the longest stable
time stayed at or below 0.16 s. The PPO lines are in the ledger.

**Reading.**
- **Outcomes are almost all-or-nothing per seed.** A seed solves 10 to 12 starts or
  almost none. With three seeds, a configuration moves in steps of about 12
  successes, so a difference of one seed is not evidence on its own.
- **SAC.** Setting the actor and critic learning rates to 1e-3 solves all three
  seeds (36/36) and holds balance longest (16.6 s). It is also the only setting that
  already has most of its successes at 25000 steps (30/36), and it costs no more than
  the default.
  - A replay of 20000 also solves 36/36, but later (8/36 at 25000 steps).
  - Wider networks (128-64, 128-128) and a batch of 128 reach 33 to 35 out of 36, at
    two to four times the cost per run.
  - SAC fails with a learning rate of 1e-4, either change of tau, a warmup of 250, a
    batch of 32, a gamma of 0.95 or an alpha learning rate of 1e-3.
  - An initial alpha of 0.05 captures on 30 starts but keeps the pole up on only one.
- **TD3 and DDPG.** Only the wider networks beat the defaults: TD3 reaches 23 and 21
  out of 36 against 12, and DDPG 12 against 10, which is within the noise. Almost
  every other change gives 0. The seed that succeeds changes from one configuration
  to the next (TD3 defaults 12/0/0, gamma 0.95 0/12/0), so these successes are
  fragile.
- **PPO.** PPO does not learn the swing-up in 50000 steps, whatever the setting. That
  is only 97 policy updates, so the limit is the budget, not a hyperparameter.
- **Defaults depend on the seed.** On seeds 1111 to 3333, the defaults give SAC 24,
  TD3 12, DDPG 10 and PPO 0 successes out of 36. On seeds 4444 to 6666 (native
  campaign of 17 November 2026) they gave 21, 0, 0 and 0. The successes of TD3 and
  DDPG therefore depend on the seed.

### Stage 2: tightening (19 November 2026)

Every retained configuration ends with five seeds, 1111 to 5555. Configurations
already measured in stage 1 run on seeds 4444 and 5555 only. New combinations run on
all five seeds.

| Algorithm | Configurations |
| --- | --- |
| SAC | Defaults, learning rates 1e-3, replay 20000, hidden layers 128-64, batch 128 (two seeds added); learning rates 1e-3 with replay 20000, learning rates 1e-3 with 128-64, and all three together (five seeds) |
| TD3 | Defaults, 128-64, 128-128, target policy noise 0.1 (two seeds added); 128-64 with target policy noise 0.1 (five seeds) |
| DDPG | Defaults, 128-64, 128-128 (two seeds added) |
| PPO | Budget test at 500000 steps: defaults, actor learning rate 1e-3, value learning rate 1e-3, hidden layers 128-128 (five seeds; evaluations at 50000, 100000, 250000 and 500000 steps) |

Off-policy runs are evaluated at 10000, 25000 and 50000 steps. The default rows on
seeds 4444 and 5555 repeat runs of the 17 November campaign, with the same build and
the same settings.

Stage 2 has 20 configurations and 64 runs, split into the four definitions
`grid_s2_w0` to `grid_s2_w3`. They ran on 19 November 2026 from 01:22 to 05:57
(4 h 34 min, 17.4 machine hours), with results in `results_native_grid_s2_20261119`.

**Checks.** All 64 runs completed with the expected update counts: 49001 for the
off-policy agents and 976 for PPO at 500000 steps. Every evaluation block was
isolation-verified. The [run ledger](research/cartpole_swingup_grid_s2_runs.csv) has
one line per run.

**Repeat check.** The default runs of DDPG, TD3 and SAC on seeds 4444 and 5555 are
identical to the runs of the 17 November campaign. Counters, the return of every
evaluation episode and the metric sums all match at 10000, 25000 and 50000 steps;
SAC again gives 9 and 0 successes. For PPO on the same seeds, the 50000-step
evaluation of the 500000-step runs is identical to the 50000-step evaluation of
17 November, so a longer budget does not change the first 50000 steps. Runs repeat
exactly on this build, so the stage-1 and stage-2 runs of a configuration pool as one
set of five seeds.

**Results at 50000 steps, seeds 1111 to 5555.** Counts pool 5 seeds × 12 starts. A
seed is "solved" when it succeeds on at least 10 of its 12 starts. Each configuration
is compared with its algorithm's defaults seed by seed:
- the "against defaults" column counts the seeds with more, fewer and equal final
  successes, and gives the exact two-sided sign-test p over the seeds that differ;
- the paired difference is the mean difference in longest stable time over the five
  seeds.

| Configuration | Success / 60 | Per seed (1111 / 2222 / 3333 / 4444 / 5555) | Seeds solved | Capture / 60 | Rail failures / 60 | Longest stable (s) | Angle RMS (deg) | Success / 60 at 25000 | Against defaults: better / worse / tied (p) | Paired longest-stable difference (s) | Minutes per run |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| SAC, learning rates 1e-3 + replay 20000 | 60 | 12 / 12 / 12 / 12 / 12 | 5 | 60 | 0 | 17.62 | 35.1 | 59 | 3 / 0 / 2 (0.25) | +9.32 | 12.4 |
| SAC, learning rates 1e-3 + hidden layers 128-64 | 60 | 12 / 12 / 12 / 12 / 12 | 5 | 60 | 0 | 15.38 | 34.9 | 55 | 3 / 0 / 2 (0.25) | +7.07 | 25.8 |
| SAC, hidden layers 128-64 | 59 | 12 / 11 / 12 / 12 / 12 | 5 | 59 | 1 | 13.73 | 38.7 | 26 | 3 / 0 / 2 (0.25) | +5.43 | 23.7 |
| SAC, learning rates 1e-3 + replay 20000 + 128-64 | 57 | 12 / 12 / 12 / 12 / 9 | 4 | 57 | 3 | 15.08 | 38.7 | 38 | 3 / 0 / 2 (0.25) | +6.78 | 23.6 |
| SAC, learning rates 1e-3 | 48 | 12 / 12 / 12 / 0 / 12 | 4 | 48 | 0 | 13.20 | 34.8 | 54 | 2 / 1 / 2 (1.00) | +4.89 | 12.4 |
| SAC, batch 128 | 45 | 12 / 11 / 10 / 0 / 12 | 4 | 59 | 1 | 11.12 | 35.5 | 18 | 2 / 2 / 1 (1.00) | +2.82 | 24.6 |
| SAC, replay 20000 | 36 | 12 / 12 / 12 / 0 / 0 | 3 | 42 | 12 | 7.48 | 68.0 | 8 | 1 / 1 / 3 (1.00) | −0.82 | 12.3 |
| **SAC, defaults** | 33 | 12 / 0 / 12 / 9 / 0 | 2 | 33 | 0 | 8.30 | 59.6 | 12 | — | — | 12.4 |
| TD3, hidden layers 128-64 | 29 | 0 / 12 / 11 / 0 / 6 | 2 | 34 | 0 | 7.69 | 60.1 | 0 | 3 / 1 / 1 (0.63) | +4.71 | 16.1 |
| TD3, hidden layers 128-128 | 21 | 12 / 0 / 9 / 0 / 0 | 1 | 32 | 13 | 4.88 | 73.8 | 0 | 1 / 0 / 4 (1.00) | +1.90 | 30.8 |
| TD3, target policy noise 0.1 | 12 | 0 / 12 / 0 / 0 / 0 | 1 | 12 | 1 | 3.19 | 79.3 | 0 | 1 / 1 / 3 (1.00) | +0.21 | 8.2 |
| **TD3, defaults** | 12 | 12 / 0 / 0 / 0 / 0 | 1 | 12 | 35 | 2.98 | 100.6 | 0 | — | — | 8.4 |
| TD3, 128-64 + target policy noise 0.1 | 7 | 0 / 0 / 0 / 7 / 0 | 0 | 11 | 14 | 2.01 | 90.6 | 0 | 1 / 1 / 3 (1.00) | −0.97 | 16.1 |
| DDPG, hidden layers 128-64 | 20 | 12 / 0 / 0 / 8 / 0 | 1 | 23 | 1 | 6.00 | 67.5 | 6 | 2 / 1 / 2 (1.00) | +3.37 | 15.1 |
| DDPG, hidden layers 128-128 | 12 | 0 / 12 / 0 / 0 / 0 | 1 | 12 | 12 | 3.50 | 84.5 | 12 | 1 / 0 / 4 (1.00) | +0.86 | 28.8 |
| **DDPG, defaults** | 10 | 0 / 10 / 0 / 0 / 0 | 1 | 10 | 0 | 2.63 | 84.9 | 0 | — | — | 7.8 |

No configuration has a final success at 10000 steps.

**PPO budget test, seeds 1111 to 5555.** No configuration has a final success at 50000
or 100000 steps.

| Configuration | Success / 60 at 250000 | Success / 60 at 500000 | Per seed at 500000 | Capture / 60 at 500000 | Longest stable (s) at 500000 | Angle RMS (deg) at 500000 | Minutes per run |
| --- | --- | --- | --- | --- | --- | --- | --- |
| PPO, actor learning rate 1e-3 | 43 | 47 | 12 / 5 / 9 / 10 / 11 | 47 | 12.42 | 54.4 | 7.6 |
| PPO, hidden layers 128-128 | 4 | 34 | 0 / 2 / 9 / 11 / 12 | 46 | 8.18 | 61.8 | 27.8 |
| **PPO, defaults** | 14 | 12 | 1 / 5 / 1 / 5 / 0 | 12 | 3.16 | 79.8 | 7.6 |
| PPO, value learning rate 1e-3 | 8 | 12 | 0 / 12 / 0 / 0 / 0 | 24 | 3.29 | 81.3 | 7.6 |

**Reading.**
- **SAC.** The best configuration sets the learning rates to 1e-3 and the replay to
  20000. All five seeds solve all 12 starts, 59 of the 60 evaluations already succeed
  at 25000 steps, and the longest stable time is 17.6 s against 8.3 s for the
  defaults, at the cost of the defaults. Learning rates 1e-3 with hidden layers 128-64
  also reach 60/60, at twice the cost.
- **The stage-1 winners regress on new seeds, as selection predicts.** Both single
  changes that solved 36/36 in stage 1 lose ground on seeds 4444 and 5555. Learning
  rates 1e-3 alone reach 48/60, because seed 4444 fails. Replay 20000 alone reaches
  36/60, because both new seeds fail. Their combination stays robust on all five
  seeds.
- **Five seeds cannot make the comparison significant.** The defaults already solve
  two seeds, so the best possible outcome is 3 better, 0 worse and 2 tied, which gives
  p = 0.25. This is why stage 3 uses ten fresh seeds.
- **TD3 and DDPG.** Hidden layers 128-64 give TD3 29/60 against 12, on 2 solved seeds
  against 1, which is not significant. Adding target policy noise 0.1 makes TD3 worse.
  DDPG with 128-64 reaches 20/60 against 10, which is within the noise.
- **PPO.** The budget was the limit. With an actor learning rate of 1e-3, PPO reaches
  43/60 at 250000 steps and 47/60 at 500000 steps. Hidden layers 128-128 are still
  rising at 500000 steps (34/60). Per-seed results are not monotonic: seed 2222 with
  actor learning rate 1e-3 succeeds on 12 starts at 250000 steps and on 5 at 500000.
  A 500000-step run takes 7.6 min, against 12.4 min for 50000 steps of the best SAC,
  but PPO needs five to ten times more environment steps.

### Stage 3: comparison on fresh seeds (19 and 20 November 2026)

The retained configurations and each algorithm's defaults run on ten seeds never used
before in this study: 7777 to 17776, in steps of 1111. Seeds 1111 to 6666 were used by
stages 1 and 2 and by the campaign of 17 November. On new seeds, the comparison is free
of the selection made on seeds 1111 to 5555.

| Algorithm | Configurations |
| --- | --- |
| SAC | Defaults; learning rates 1e-3 with replay 20000; learning rates 1e-3 with hidden layers 128-64; hidden layers 128-64 |
| TD3 | Defaults; hidden layers 128-64 |
| DDPG | Defaults; hidden layers 128-64 |
| PPO, 500000 steps | Defaults; actor learning rate 1e-3; hidden layers 128-128; actor learning rate 1e-3 with hidden layers 128-128 |

Off-policy runs are evaluated at 25000 and 50000 steps. PPO runs are evaluated at
50000, 100000, 250000 and 500000 steps. Each configuration will be compared with its
defaults seed by seed (sign test over ten seeds) and on the pooled counts.

Stage 3 has 12 configurations and 120 runs, split into the four definitions
`grid_s3_w0` to `grid_s3_w3`. They ran from 17:01 on 19 November 2026 to 01:14 on
20 November (8 h 13 min, 31.8 machine hours), with results in
`results_native_grid_s3_20261119`.

**Checks.** All 120 runs completed with the expected update counts: 49001 for the
off-policy agents and 976 for PPO. Every evaluation block was isolation-verified. The
[run ledger](research/cartpole_swingup_grid_s3_runs.csv) has one line per run.

**Results at 50000 steps, ten fresh seeds.** The per-seed column follows the seed
order 7777, 8888, 9999, 11110, 12221, 13332, 14443, 15554, 16665, 17776. Counts pool
10 seeds × 12 starts. "Seeds solved" and the comparison with the defaults are
defined as in stage 2.

| Configuration | Success / 120 | Per seed | Seeds solved | Capture / 120 | Rail failures / 120 | Longest stable (s) | Angle RMS (deg) | Success / 120 at 25000 | Against defaults: better / worse / tied (p) | Paired longest-stable difference (s) | Minutes per run |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| SAC, learning rates 1e-3 + hidden layers 128-64 | 100 | 12/12/12/12/0/12/12/12/12/4 | 8 | 112 | 0 | 14.56 | 39.4 | 84 | 5 / 1 / 4 (0.22) | +6.78 | 23.7 |
| SAC, learning rates 1e-3 + replay 20000 | 90 | 12/12/12/9/12/12/6/3/0/12 | 6 | 101 | 10 | 12.43 | 41.8 | 51 | 4 / 2 / 4 (0.69) | +4.65 | 12.3 |
| SAC, hidden layers 128-64 | 59 | 11/12/0/12/12/0/0/0/12/0 | 5 | 59 | 1 | 7.55 | 53.6 | 12 | 4 / 4 / 2 (1.00) | −0.23 | 23.6 |
| **SAC, defaults** | 56 | 0/0/12/12/0/12/8/0/0/12 | 4 | 83 | 0 | 7.78 | 56.1 | 18 | — | — | 12.5 |
| TD3, hidden layers 128-64 | 41 | 0/0/11/0/12/0/6/12/0/0 | 3 | 51 | 32 | 5.12 | 71.5 | 0 | 4 / 1 / 5 (0.38) | +3.49 | 16.1 |
| **TD3, defaults** | 12 | 0/0/0/0/0/0/0/0/0/12 | 1 | 15 | 64 | 1.63 | 96.8 | 0 | — | — | 8.5 |
| DDPG, hidden layers 128-64 | 12 | 0/0/0/12/0/0/0/0/0/0 | 1 | 34 | 11 | 2.21 | 81.4 | 3 | 1 / 0 / 9 (1.00) | +2.18 | 15.1 |
| **DDPG, defaults** | 0 | 0/0/0/0/0/0/0/0/0/0 | 0 | 1 | 36 | 0.02 | 103.7 | 0 | — | — | 7.9 |

At 25000 steps, SAC with learning rates 1e-3 and hidden layers 128-64 beats the defaults
on 7 seeds, loses on 1 and ties on 2 (p 0.07). With replay 20000 instead it is 5 / 2 / 3
(p 0.45), and hidden layers 128-64 alone give 1 / 2 / 7 (p 1.00). Between the two best
SAC configurations at 50000 steps, the one with 128-64 wins on 4 seeds and loses on 2
(p 0.69).

**PPO at 500000 steps, ten fresh seeds.**

| Configuration | Success / 120 at 100000 | at 250000 | at 500000 | Per seed at 500000 | Seeds solved | Capture / 120 | Rail failures / 120 | Longest stable (s) | Angle RMS (deg) | Against defaults: better / worse / tied (p) | Paired longest-stable difference (s) | Minutes per run |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| PPO, actor learning rate 1e-3 | 2 | 62 | 88 | 10/6/12/12/5/12/11/12/0/8 | 6 | 88 | 22 | 11.83 | 57.7 | 9 / 0 / 1 (0.004) | +11.44 | 7.6 |
| PPO, actor learning rate 1e-3 + hidden layers 128-128 | 16 | 76 | 65 | 12/0/8/4/0/12/5/0/12/12 | 4 | 65 | 43 | 8.98 | 71.7 | 7 / 0 / 3 (0.016) | +8.58 | 27.6 |
| PPO, hidden layers 128-128 | 0 | 8 | 25 | 0/3/5/11/0/0/3/0/3/0 | 1 | 27 | 54 | 3.28 | 96.1 | 5 / 0 / 5 (0.062) | +2.88 | 28.5 |
| **PPO, defaults** | 0 | 0 | 0 | 0/0/0/0/0/0/0/0/0/0 | 0 | 12 | 51 | 0.39 | 103.5 | — | — | 7.7 |

At 500000 steps, the actor learning rate of 1e-3 alone and the same rate with hidden
layers 128-128 do not differ: 6 seeds better, 3 worse and 1 tied (p 0.51).

**Pooled with seeds 1111 to 5555 (15 seeds).** These figures include the seeds on which
the configurations were selected, so they are optimistic:
- SAC with learning rates 1e-3 and hidden layers 128-64 reaches 160/180 with 13 seeds
  solved. The defaults reach 89/180 with 6 solved. The comparison is 8 better, 1 worse
  and 6 tied (p 0.039).
- SAC with learning rates 1e-3 and replay 20000 reaches 150/180 (p 0.18).
- SAC with hidden layers 128-64 alone reaches 118/180 (p 0.55).
- TD3 with 128-64 reaches 70/180 against 24 (p 0.18).
- DDPG with 128-64 reaches 32/180 against 10 (p 0.63).
- PPO with an actor learning rate of 1e-3 reaches 135/180 against 12 at 500000 steps:
  13 better, 0 worse and 2 tied (p 0.0002).

**Reading.**
- **PPO.** The actor learning rate of 1e-3 is the only change that is significant on
  fresh seeds: 88/120 against 0 at 500000 steps, better on 9 of 10 seeds (p 0.004).
  Adding hidden layers 128-128 learns faster up to 250000 steps, but it is no better at
  500000 steps and it costs 3.6 times more.
- **SAC.** The useful change is the learning rate of 1e-3.
  - With hidden layers 128-64, it learns faster: 84/120 against 18 at 25000 steps
    (p 0.07).
  - It solves more seeds: 8 of 10 against 4 at 50000 steps, and 100/120 against 56,
    but with p 0.22 on ten fresh seeds.
  - Hidden layers 128-64 alone do not help SAC (59 against 56).
- **The stage-2 winner regresses on fresh seeds.** Learning rates 1e-3 with replay 20000
  fall from 60/60 to 90/120, the same selection effect as in stage 2.
- **TD3.** Hidden layers 128-64 help TD3 in every stage (41 against 12 here), without
  reaching significance (p 0.38).
- **DDPG.** DDPG has no reliable configuration for the swing-up in 50000 steps.

### Stage 4: confirmation on twenty fresh seeds (21 November 2026)

Stage 3 left the SAC and TD3 effects without significance, and SAC with learning
rates 1e-3 alone had never run on fresh seeds. Stage 4 therefore runs:
- SAC defaults, learning rates 1e-3, and learning rates 1e-3 with hidden layers 128-64;
- TD3 defaults and hidden layers 128-64;
- PPO defaults and actor learning rate 1e-3, for 1000000 steps, with evaluations at
  250000, 500000, 750000 and 1000000 steps.

SAC and TD3 run on twenty seeds never used before (20001 to 41110, in steps of 1111),
and PPO on the first ten of them (20001 to 30000). Each row was split into blocks of
five seeds to balance the four containers, and every container ran SAC first. The
campaign ran on 21 November 2026 from 01:42 to 09:12 (7 h 30 min, 29.4 machine hours),
with results in `results_native_grid_s4_20261121`.

**Checks.** All 120 runs completed with the expected update counts: 49001 for the
off-policy agents and 1953 for PPO at 1000000 steps. Every evaluation block was
isolation-verified. The [run ledger](research/cartpole_swingup_grid_s4_runs.csv)
has one line per run, including the per-seed results.

**SAC and TD3, twenty fresh seeds.** Counts pool 20 seeds × 12 starts. Comparisons with
the defaults are seed by seed, as in stages 2 and 3.

| Configuration | Success / 240 | Seeds solved | Capture / 240 | Rail failures / 240 | Longest stable (s) | Angle RMS (deg) | Success / 240 at 25000 | Against defaults at 50000: better / worse / tied (p) | Against defaults at 25000 (p) | Minutes per run |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| SAC, learning rates 1e-3 + hidden layers 128-64 | 218 | 18 | 219 | 0 | 15.25 | 35.1 | 121 | 10 / 2 / 8 (0.039) | 10 / 1 / 9 (0.012) | 23.7 |
| SAC, learning rates 1e-3 | 192 | 16 | 205 | 0 | 12.75 | 38.5 | 87 | 8 / 2 / 10 (0.11) | 10 / 3 / 7 (0.09) | 12.4 |
| **SAC, defaults** | 156 | 12 | 173 | 16 | 10.12 | 53.4 | 23 | — | — | 12.4 |
| TD3, hidden layers 128-64 | 15 | 1 | 23 | 115 | 0.95 | 106.9 | 0 | 2 / 2 / 16 (1.00) | — | 16.2 |
| **TD3, defaults** | 24 | 2 | 33 | 101 | 1.82 | 92.8 | 0 | — | — | 8.5 |

Between the two SAC configurations with learning rates 1e-3, hidden layers 128-64 win on
3 seeds, lose on 1 and tie on 16 at 50000 steps (p 0.63). At 25000 steps they win on 8,
lose on 4 and tie on 8 (p 0.39).

**PPO, 1000000 steps, ten fresh seeds.**

| Configuration | Success / 120 at 250000 | at 500000 | at 750000 | at 1000000 | Seeds solved at 1000000 | Rail failures / 120 at 1000000 | Longest stable (s) at 1000000 | Minutes per run |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| PPO, actor learning rate 1e-3 | 61 | 70 | 62 | 85 | 5 | 11 | 11.70 | 15.2 |
| **PPO, defaults** | 1 | 9 | 31 | 76 | 4 | 21 | 9.93 | 15.2 |

At 1000000 steps, the actor learning rate of 1e-3 is better on 4 seeds, worse on 4 and
tied on 2 (p 1.00).

**Pooled figures.**
- On the 30 fresh seeds of stages 3 and 4, SAC with learning rates 1e-3 and hidden
  layers 128-64 beats the defaults on 15 seeds, loses on 3 and ties on 12 (p 0.008).
  It solves 13 seeds that the defaults do not, against 3 the other way (p 0.021).
  Stage 3 helped choose this configuration, so this figure is slightly optimistic.
- On the same 30 seeds, TD3 with 128-64 is 6 / 3 / 21 against its defaults (p 0.51).
- On all the seeds of the study, SAC with learning rates 1e-3 and 128-64 reaches 378/420
  (31 of 35 seeds solved), against 245/420 (18 of 35) for the defaults: 18 / 3 / 14
  (p 0.001). Learning rates 1e-3 alone reach 240/300 (20 of 25 seeds): 10 / 3 / 12
  against the defaults (p 0.09).

**Reading.**
- **SAC.** Learning rates 1e-3 with hidden layers 128-64 beat the defaults on twenty fresh
  seeds: p 0.039 at 50000 steps and p 0.012 at 25000 steps. This is the confirmed SAC
  result of the study.
  - Learning rates 1e-3 alone fall between the two. They beat the defaults on 8 seeds
    against 2 (p 0.11), and they cannot be told apart from the 128-64 version (3 / 1 / 16).
  - The learning rate therefore carries most of the gain. The wider network adds a
    little that cannot be demonstrated, at twice the cost.
- **The defaults depend on the seed set.** SAC defaults solve 12 of 20 seeds here,
  against 4 of 10 in stage 3.
- **TD3.** The width effect does not hold: hidden layers 128-64 reach 15/240 against 24
  for the defaults (2 / 2 / 16). The earlier gains came from seed luck.
- **PPO.** The actor learning rate of 1e-3 makes PPO learn sooner: 61/120 against 1 at
  250000 steps, and 70 against 9 at 500000 steps. By 1000000 steps, the defaults catch
  up (76 against 85, 4 / 4 / 2). It is a speed gain, not a better final policy. Neither
  curve rises steadily on every seed.

### Conclusions of the study

- **The engine.** All 568 runs of the four stages completed. The repeat check showed that
  native runs are reproducible on the same build, so runs on the same seed can be pooled
  across campaigns.
- **Results are all-or-nothing per seed.** A seed solves nearly all 12 starts or none,
  so a configuration's success rate rests on few independent outcomes. Every winner
  chosen on a few seeds lost ground on new ones (stages 2, 3 and 4), and twenty fresh
  seeds were needed to confirm one effect.
- **Confirmed for the swing-up task:**
  - **SAC** with actor and critic learning rates of 1e-3, with hidden layers 128-64, is
    better than the defaults on fresh seeds (p 0.039 on twenty seeds, p 0.008 on
    thirty) and learns sooner. With the default 64-64 layers, the learning rate alone
    gives most of that gain at half the cost, but its own comparison with the defaults
    is not significant (p 0.11 on twenty seeds).
  - **PPO** with an actor learning rate of 1e-3 reaches, by 250000 to 500000 steps, the
    level the defaults reach at 1000000 steps (significant at 500000 steps in stage 3,
    p 0.004). It does not raise the final level.
- **Not supported.** TD3 with hidden layers 128-64 (refuted on twenty fresh seeds). Any
  DDPG configuration within 50000 steps. The other single changes, including replay
  20000 and batch 128 for SAC.
- **Native defaults are unchanged.** They keep the values of the original papers. The SAC actor and
  critic learning rates (1e-3) and the PPO actor learning rate (1e-3) are documented as settings for
  this task in the [algorithm guide](../UserGuide/Algorithms.md#starting-settings-versus-measured-settings).
