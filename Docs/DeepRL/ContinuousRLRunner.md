# Continuous RL runner

`BP_ContinuousRLRunner` is a Blueprint experiment runner for continuous environments. It communicates with an environment actor and an algorithm actor through two Blueprint interfaces. It contains no cart-pole physics, fixed observation dimension or DDPG implementation.

The split follows the discrete demo's environment / agent / runner architecture. All authored gameplay actors remain Blueprint. Neural networks, optimizers, replay, rollouts and all learning algorithms remain native.

## Launch from the menu

Both cart-pole maps can be launched from the plugin `Maps/Menu` home screen with DDPG,
TD3, SAC, PPO or the cart-pole DQN adapters. Each map contains a
`BP_ContinuousMenuLauncher` actor. When the GameInstance holds a pending menu request,
it consumes the request once, selects the placed adapter for the requested algorithm,
writes the menu settings into that adapter and assigns `EnvironmentActor`, `AgentActor`,
`Seed`, `MaxRunSteps` and `ModelPath` on this runner before starting it. Without a request
it leaves startup manual and creates the same in-game controls. The runner itself
has no menu dependency. See
[Experiment menu](EXPERIMENT_MENU.md#continuous-maps-cart-pole).

## In-game controls

Both cart-pole maps display `UI/WBP_CartPoleControls`, created by their existing
`BP_ContinuousMenuLauncher`. The mouse is visible and unlocked. **Hide / Show**
collapses the panel; click the viewport to use the keyboard shortcuts below.
Typing in a control keeps keyboard input in the UI.

- **Train** starts a new run with the current initialized learner and the entered
  **Step budget**. **Pause / Resume** retains the episode, counters and environment
  ownership. **Stop** stops stepping and retains the model. Train after Stop starts
  fresh run counters and an episode; it does not recreate an initialized learner.
- **Evaluate model** runs the current policy for the entered budget without learning
  or exploration. The panel reports the mode, algorithm, steps, episodes and last return.
- **Save model / Load model** use the editable prefix relative to `Saved/Models`,
  without extensions. Save updates that prefix's complete checkpoint set. Load stops
  stepping and stays stopped; a rejected load retains the current learner. Use the
  matching algorithm, observation contract and physical settings. Parent traversal,
  absolute paths and empty prefixes are rejected.
- **Apply and reset episode** validates the staged track length (2–10 m), full pole
  length (0.5–1.2 m) and maximum force (5–20 N), stops stepping, then applies the values
  and resets the episode. Invalid input leaves the active settings unchanged. Learned
  state is retained; changing physics does not make an existing policy suitable for it.

The panel uses Blueprint calls to the existing runner and environment; learning and
persistence remain native CPU. A button-started run requires 1–1000000000 steps.
The first direct-launch panel budget is 50000 if the runner has no positive budget;
set **64** explicitly for a short check before pressing Train or Evaluate.

An untouched menu run keeps its automatic save and return to Menu. Pause/Resume and
Save preserve that lifecycle. Train, Evaluate, Stop, Load or applying physics take
interactive control and cancel automatic return; subsequent runs stay in the map.

## Run the cart-pole demo

Open `/Deep_Learning_and_Reinforcement_Learning/Demo_Plugin/Maps/Map_CartPole`, start PIE and focus the game viewport. The map starts in manual mode.

| Key | Behavior |
| --- | --- |
| T | Start or restart training episodes with the current agent |
| E | Evaluate the current agent without exploration or learning |
| M | Stop the runner and return control to the keyboard |
| Space | Pause or resume the current controller |
| R | Reset the current episode |
| F5 | Save the initialized agent |
| F9 | Load the configured model and stop the runner |

`EnvironmentActor` and `AgentActor` are explicitly assigned on the level's `ContinuousRLRunner` actor. `AutoStart` can start training after initialization. `AcceleratedTraining` executes bounded batches instead of real-time fixed steps. `MaxRunSteps` stops a run at an exact step budget; zero means no budget. `UpdatesPerStep` controls calls to the adapter, not its learning algorithm.

`ModelPath` is a prefix relative to `Saved/Models`, without the file extensions. A blank value generates a unique `ContinuousRL/<guid>/Agent` prefix on initialization. To load a previous model, set its prefix on the runner before PIE or through its model-loading function. Saving explicitly again to the same prefix updates that model.

Select the matching `AgentActor` before loading a model. The map's controlled reward defaults to profile 3; startup remains manual.

## Plug in an environment

Create a Blueprint actor implementing `/Deep_Learning_and_Reinforcement_Learning/Demo_Plugin/Interfaces/BPI_ContinuousEnvironment`, then assign it to `EnvironmentActor`.

| Function | Contract |
| --- | --- |
| `GetContinuousEnvironmentSpec` | Positive observation dimension, equally sized nonempty lower/upper action bounds, validity |
| `SetContinuousExternalControl` | Acquire/release exclusive stepping ownership; return success |
| `ResetContinuousEnvironment` | Seed, episode index and evaluation mode in; initial observation and validity out |
| `StepContinuousEnvironment` | Continuous action array in; actual next observation, reward, termination, truncation and validity out |

Reset and step observations must match the declared dimension and contain finite values. An invalid step stops the runner instead of inserting a transition. The environment must prevent manual input or another Tick loop from advancing simulation while external control is enabled.

Termination denotes a physical terminal state. Truncation denotes an external episode limit. The runner records both flags and the actual next observation before resetting. An algorithm adapter chooses how to use the flags for learning.

## Plug in an algorithm

Create a Blueprint actor implementing `/Deep_Learning_and_Reinforcement_Learning/Demo_Plugin/Interfaces/BPI_ContinuousAgent`, then assign it to `AgentActor`.

| Function | Contract |
| --- | --- |
| `InitializeContinuousAgent` | Receive observation dimension, action bounds and seed; return validity |
| `SelectContinuousAction` | Receive an observation and exploration flag; return bounded actions and validity |
| `RecordContinuousTransition` | Receive observation, action, reward, actual next observation and both end flags; return acceptance |
| `UpdateContinuousAgent` | Return whether an update occurred and whether the operation was valid |
| `SetContinuousEvaluation` | Change evaluation mode; return success |
| `SaveContinuousAgent` / `LoadContinuousAgent` | Persist or load the model prefix; return success |

The adapter owns algorithm settings, exploration, warmup and replay or rollout collection. A warmup update can return `Updated=false, Valid=true`. Evaluation skips transition recording and update calls entirely. Adapters should also guard their own learning methods against evaluation mode.

The map now contains native-backed DDPG, TD3, SAC and PPO adapters. Each passed training, evaluation isolation, save/load, dimension and exact-budget PIE contracts on 2026-10-06. Their physical learning comparison is recorded in [CartPoleRewardStudy.md](CartPoleRewardStudy.md). Select the desired actor with `AgentActor`; the runner remains unchanged.

## Hidden-layer sizes (all four adapters)

`Actor_Agent_DDPG`, `Actor_Agent_TD3`, `Actor_Agent_SAC` and `Actor_Agent_PPO` expose the instance-editable integer array `HiddenLayerSizes` (category `Network`). `InitializeContinuousAgent` builds the actor and critic layer lists from it: actor `[observation, hidden..., output]` and critic `[critic input, hidden..., 1]`, with Leaky ReLU on every hidden layer and the same output activations as before. The default is `[64, 64]`, which reproduces the earlier networks exactly (for example `[5, 64, 64, 1]` and `[6, 64, 64, 1]` for DDPG). An empty array is rejected by `InitializeContinuousAgent` (it returns false). Set the array before initialization; a saved model only loads into an adapter built with the same sizes.

## DDPG adapter

`Actor_Agent_DDPG` constructs the existing native `UDDPGAgent`, sets its seed before initialization, and derives network dimensions from the environment. The actor is observation-size–64–64–action-size; the critic is (observation-size + action-size)–64–64–1. Hidden activations are Leaky ReLU; outputs are Tanh and Linear respectively.

Initial settings are Adam, actor learning rate 0.0001, critic learning rate 0.001, discount 0.99, target interpolation 0.005, batch 64, replay capacity 100000, warmup 1000 and Gaussian exploration noise 0.1. Warmup uses seeded uniform actions. The adapter converts Blueprint double arrays to the native learner's float32 arrays explicitly.

Physical termination masks critic bootstrapping. Time-limit truncation does not. Evaluation disables exploration, replay insertion and updates. Invalid observations, actions or transitions are rejected. Model loading uses a candidate native object, verifies dimensions and action bounds, and commits it only after successful validation; a failed load preserves the current agent.

Persistence uses the existing native DDPG API. It restores the online actor/critic, replay and saved hyperparameters. The current native loader reconstructs target networks from online networks and does not serialize the exploration RNG stream; loading is not an exact continuation of every stochastic training state. Deterministic policy actions are checked after reloading.

## Validation

The Blueprints were tested in PIE. The tests check transition alignment from serialized native replay, physical termination, time-limit truncation, successful updates, unchanged actor/critic/target network files during evaluation, save/load actions, rejected missing/incompatible models, exact run budgets and adapter dimensions 4/1 and 3/2.

Seven existing native DDPG tests also passed. A bounded three-seed trial evaluates each initial and trained policy on the same six initial tilts after 5000 training steps. These integration trials are not evidence that DDPG has solved cart-pole.

| Seed | Initial mean episode length | Trained mean episode length | Native updates |
| --- | ---: | ---: | ---: |
| 1111 | 55.3 | 60.5 | 4001 |
| 2222 | 56.7 | 126.8 | 4001 |
| 3333 | 56.2 | 119.3 | 4001 |

Across seeds, mean survival increases from 56.1 to 102.2 steps. Episodes are capped at 500 steps. Seed variation remains substantial; these short trials validate learning and integration, not reliable balance.

All five Blueprints compile with warnings treated as errors. Inspection finds 14 interface message nodes in the runner and no concrete DDPG or cart-pole calls.

The saved map was reloaded in a fresh interactive editor session; its explicit actor references and manual startup were verified. Actual Slate keyboard input exercised T, E, M, Space, R, F5 and F9 in PIE. Pausing retained stepping ownership while both counters remained unchanged. Returning to manual mode released external ownership.
