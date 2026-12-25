# Cart-pole environment

## Launch from the menu

Select `CartPole_balance` on the plugin `Maps/Menu` home screen, choose DDPG, TD3, SAC,
PPO or Deep Q-Learning and launch. The map also contains `Actor_Agent_DQN`
(`ContinuousAgent_DQN`) for the DQN route. See
[Experiment menu](EXPERIMENT_MENU.md#continuous-maps-cart-pole).

Map settings exposes full track length **2–10 m** (default **4.8 m**), full pole
length **0.5–1.2 m** (default **1 m**) and maximum force **5–20 N** (default **10 N**).
The selected values affect physics, observation scaling, scene dimensions and camera
framing, and are stored in presets. Older presets use the defaults. Saved model files
do not store map parameters; use the matching preset when resuming or evaluating.

## Open and play

Open `/Deep_Learning_and_Reinforcement_Learning/Demo_Plugin/Maps/Map_CartPole` and start Play In Editor. Click the game viewport to give it keyboard focus.

| Key | Action |
| --- | --- |
| A or Left Arrow | Apply leftward force |
| D or Right Arrow | Apply rightward force |
| Both directions | Apply zero force |
| R | Reset and resume the episode |
| Space | Toggle pause |
| T | Start training through the selected continuous agent |
| E | Evaluate the current agent without exploration or learning |
| M | Return to manual control |
| F5 / F9 | Save / load the runner's configured model |

Reset starts at position and velocity zero, angle 0.03 radians and angular velocity zero. An episode stops after a fall, leaving the scene visible until R is pressed.

## Ownership

`BP_CartPoleEnvironment` owns the state, episode counter, keyboard control, fixed-step accumulator, camera and all scene components. All authored gameplay actors are Blueprint. There is no custom native Actor or Pawn class.

`UCartPoleDynamics::StepCartPoleConfigured` is a pure, data-only native helper. It
takes a state, normalized force action, elapsed step count and explicit
`FCartPoleParameters`, and returns the next state, reward and validity/termination/
truncation flags. It does not discover actors or mutate Blueprint state. The original
`StepCartPole` entry point remains a wrapper using the default physical parameters.

The Blueprint caches the returned `LastStepResult` before writing its input state. This prevents a pure node from being reevaluated against partly updated inputs. Camera setup is explicit in `ConfigureCartPoleCamera`. A delayed Blueprint initialization removes the engine's unused default flying pawn and selects the environment camera.

`BP_ContinuousRLRunner` owns controlled episode stepping when external control is enabled. The environment's manual Tick is gated during that ownership. The selected `Actor_Agent_DDPG`, `Actor_Agent_TD3`, `Actor_Agent_SAC` or `Actor_Agent_PPO` owns its native learner. The map assigns both actors explicitly; the runner communicates only through the continuous environment and agent interfaces. See [ContinuousRLRunner.md](ContinuousRLRunner.md) for configuration and adapter contracts.

## Dynamics

State order is position, velocity, angle and angular velocity, in metres, seconds and radians. Zero angle is upright. Positive position and action move right on screen.

- Fixed simulation step: 0.02 seconds.
- Continuous action: clamped to [-1, 1], multiplied by the selected maximum force.
- Cart mass: 1 kg; pole mass: 0.1 kg; gravity: 9.8 m/s². The equations use half the
  selected full pole length.
- Integration: explicit Euler using the classic cart-pole equations.
- Failure: position beyond ±(track length / 2), or angle beyond ±90 degrees. The pole remains recoverable through horizontal and fails only once its tip falls below the pivot.
- Time limit: 500 steps, reported as truncation rather than termination.
- Reward: +1 per valid step, including a valid failure step. Invalid inputs receive zero reward and `bValid = false`.

The Blueprint advances only active, unpaused episodes. It caps incoming frame time at 0.1 seconds before processing fixed steps. Severe frame stalls therefore slow the simulation instead of creating an unbounded catch-up loop.

Dynamics use the X/Z plane. Visual distances convert metres to centimetres; meshes, lighting and the camera remain 3D. Engine rigid-body physics does not drive the simulation.

Physics reference: [Farama Gymnasium cart-pole implementation](https://raw.githubusercontent.com/Farama-Foundation/Gymnasium/main/gymnasium/envs/classic_control/cartpole.py). This version extends the force to continuous actions and changes the failure threshold. It is not a claim of identical benchmark settings.

## Continuous learning contract

Observations are `[position / (track length / 2), velocity / 3, angle / (pi/2),
angular_velocity / 6]`, without clipping velocity or terminal observations. The
default position divisor remains 2.4. The action is a one-element array in [-1,1].
Training resets use seeded small tilts in [-0.05,0.05] radians. Evaluation cycles
through [-0.1,-0.05,-0.02,0.02,0.05,0.1] radians.

The controlled reward is selected by `RewardProfile` in the environment. The saved default is profile 3, `ExponentialRegulation`, selected by the completed four-algorithm study. Four post-step profiles, their numerical validation and the bounded learning comparison are documented in [CartPoleRewardStudy.md](CartPoleRewardStudy.md). Profile 0 retains `1 - normalized_angle^2 - 0.1*normalized_position^2 - 0.001*action^2`. Every profile uses -1 on physical failure and zero on invalid input. Manual native dynamics still return their original +1 valid-step reward. The rail, 90-degree fall threshold and 500-step limit are shared between modes. The adapter receives the actual final observation before reset and distinguishes physical termination from truncation.

## Assets and implementation

Assets:

- `/Deep_Learning_and_Reinforcement_Learning/Demo_Plugin/Blueprints/BP_CartPoleEnvironment`
- `/Deep_Learning_and_Reinforcement_Learning/Demo_Plugin/Maps/Map_CartPole`
- `/Deep_Learning_and_Reinforcement_Learning/Demo_Plugin/Materials/CartPole/M_CartPoleCart`
- `/Deep_Learning_and_Reinforcement_Learning/Demo_Plugin/Materials/CartPole/M_CartPolePole`
- `/Deep_Learning_and_Reinforcement_Learning/Demo_Plugin/Materials/CartPole/M_CartPoleFloor`

Source files are `Public/CartPoleDynamics.h`, `Private/CartPoleDynamics.cpp` and `Private/Tests/CartPoleDynamicsTests.cpp`, in the runtime and test modules.

## Parameter validation on 2026-10-16

The native editor build and `DeepRL.CartPole.Dynamics` / `DeepRL.CartPole.Parameters`
passed. Tests cover all 27 minimum/default/maximum parameter combinations, invalid
and nonfinite values, force scaling, inverse-length angular acceleration, rail
boundaries and existing default dynamics. PIE menu checks covered presets and range
rejection, plus bounded DDPG/PPO launches with minimum, maximum and default physics.
All launches completed exactly 64 steps and saved complete checkpoints.

Nine track/pole combinations passed geometry and camera checks at both rail ends
and the centre, with the pole horizontal in both directions and upright (81 poses).
The 1.2 m upper length retains scene clearance and framing. The supported 5–20 N
force range passed bounded integration checks; convergence across these physical
settings has not been measured. Historical reward studies use the default physics.

## Validation on 2026-10-05

- Native compilation and `DeepRL.CartPole.Dynamics` passed: equilibrium, reference acceleration, symmetry, action saturation, fixed step, rail/angle limits, failure reward, time-limit semantics and counter validation.
- The new Blueprint compiled with warnings treated as errors.
- PIE verification passed: two rightward steps, exactly two state updates, visual position and pole angle, reset, camera direction and removal of the default flying pawn.
- Slate keyboard input verified Space unpausing and R resetting, followed by Space pausing. Directional bindings were inspected and force direction was exercised through the Blueprint step function.

The manual validation above describes the first version. Continuous runner integration adds the two interfaces, `Actor_Agent_DDPG` and `BP_ContinuousRLRunner`; its checks and bounded learning results are documented in [ContinuousRLRunner.md](ContinuousRLRunner.md).

Controlled evaluation uses the explicit `SetContinuousSimulationSnapshot` Blueprint function to impose held-out initial states and restore the interrupted training simulation. This helper changes no dynamics and saves no runtime state.
