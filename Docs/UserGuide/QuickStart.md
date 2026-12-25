# Quick start

This guide installs the plugin in your own project, then runs the demos. The checked engine
version and platforms are listed in [Compatibility](../../COMPATIBILITY.md).

## Install the plugin

You need Unreal Engine 5.6, 5.7, 5.8 or 5.9 on Windows. Choose one of two ways.

**Compiled ZIP.** The editor needs no compiler, even in a Blueprint-only project.

1. Close the editor.
2. Download the ZIP of your engine version from the
   [releases](https://github.com/Genialmanos/NativeDeepRL/releases). A ZIP made for one engine
   version does not open in another one.
3. Extract it in your project's `Plugins` folder, to get `Plugins/NativeDeepRL`. Create the
   `Plugins` folder if it does not exist.

If your project contains C++ code, Unreal compiles the plugin again with your project, from the
sources of the ZIP.

**Source code.** You need a C++ project and the C++ toolchain of your engine version (Visual Studio
2022 on Windows). For a Blueprint-only project, first add an empty class with
**Tools > New C++ Class**.

1. Close the editor.
2. Put the whole repository in your project's `Plugins` folder, for example as
   `Plugins/NativeDeepRL`. The folder name is free. Keep `Source`, `Content`, `Config`,
   `Resources` and the `.uplugin` file together. The `Config` folder holds the redirects that old
   assets need, and `Content/__ExternalActors__` holds the actors of a demo map.
3. Right-click your `.uproject` file, choose **Generate Visual Studio project files**, and build
   your project's **Development Editor / Win64** target.

**Then, for both ways:**

1. Open the project. If **Native Deep RL** is not enabled in **Edit > Plugins**, enable it and
   restart the editor.
2. In the Content Browser settings, turn on **Show Plugin Content**.

This is Unreal's usual
[project plugin layout](https://dev.epicgames.com/documentation/en-us/unreal-engine/plugins-in-unreal-engine).
Assets are found under `/Deep_Learning_and_Reinforcement_Learning/`, the plugin's internal name,
whatever the folder is called. On Windows, use a short project path: long build paths can exceed
the 260-character limit.

### Project settings

`Map_Labyrinth` and the cart-pole maps run without any setting. Starting an experiment from the
**menu** needs one:

- **Project Settings > Maps & Modes > Game Instance Class**: the plugin's `GI_RL_Research`.
  The menu hands its experiment or campaign to the Grid World map through this GameInstance.
  Without it, starting a campaign shows an error in the campaign status, and a game started with
  `-RLCampaign=` prints that error and requests exit code 1. If your project already has a
  GameInstance, check your game before you replace it.

### Packaged games

- Add the plugin maps that you need to **List of maps to include in a packaged build**.
- Add the folder of any Blueprint campaign environment to the cook (see [Campaigns](Campaigns.md)).
- For Grid World campaigns started with `-RLCampaign=`, start the game on the plugin's `Menu` map,
  as the default game map or on the command line.
- Packaging needs the C++ toolchain of your engine version, with the compiled ZIP too.
- The project must contain C++ code. A Blueprint-only project with the plugin in its `Plugins`
  folder is packaged without the plugin's code, and the game says that module `NativeDeepRL`
  could not be found. Add an empty class with **Tools > New C++ Class**, or install the compiled
  ZIP in the engine instead, in `Engine/Plugins/Marketplace`.

## First included demonstration: Grid World

1. Open `/Deep_Learning_and_Reinforcement_Learning/Demo_Plugin/Maps/Map_Labyrinth`.
2. Press **Play In Editor** (PIE). Direct launch uses the placed
   `BP_GridDQLRunner.Direct_launch_config` rather than requiring a menu visit.
3. Observe the agent moving among tiles and the score display. A fresh policy
   explores; visible movement is the first integration check, not proof of convergence.
4. For explicit settings, stop PIE, open the plugin `Maps/Menu` map and press Play.
   Select the Grid World entry and DQL, choose a map mode and a positive episode
   step limit, set a seed and a bounded training budget, then launch.

Use DQL for Grid World. Continuous learners cannot execute its four integer actions,
and the menu rejects that combination before launch. The cart-pole maps accept DDPG,
TD3, SAC, PPO and DQN; see the next section.

The score widget keeps exploration and training separate and offers **Save model**,
**Load model**, **Pause / Resume** and **Stop**. Enter a prefix relative to
`Saved/Models` in the model field. Load stays stopped and rejects missing or
incompatible models without replacing the current learner. The mouse is visible
and unlocked. Exploitation alone does not freeze replay or learning; use the menu's
**Evaluation** controls for a frozen measurement.

Grid World and cart-pole use the same compact dark panel at the top left, with
matching typography, blue buttons and model controls. **Hide / Show** folds the
Grid controls while keeping its status and read-only statistics visible. Its body
scrolls when needed to fit the window. **Pause** changes to **Resume** while stopped
or paused; the separate training and exploration toggles keep their existing roles.
Grid map-mode buttons are labelled **Fixed**, **Dynamic** and **Hard** under
**Map settings**.

For curated layouts, select **Hard map size** (5x5 or 10x10), choose **Map number**
(1–10 or 1–20 respectively, or Random), then press **Apply hard map**. The label
shows the actual layout. Size changes retain valid number choices and rebuild
geometry while keeping the learner. The automatic benchmark retains its separate
10x10 dataset. No curated 20x20 choice is included.

### Pause, reset and stop in Grid World

Use the in-game **Pause / Resume** to retain the current episode and counters.
In-game **Stop** retains the learner; Resume after Stop starts a new episode.
Interactive controls are locked during evaluation, hard-map suites and campaigns.
The editor's **Pause** and **Stop** still suspend or end the whole PIE session;
stopping PIE does not promise a final checkpoint. Starting PIE again creates a fresh
runtime session unless model loading is configured. The runner's
`Reset_episode` is an episode operation; do not call it between action execution
and transition recording.

For bounded experiments, `ST_RLStopConditions` exposes `Max_episodes`,
`Max_total_steps`, `Max_win`, `Max_lose` and `Max_wall_clock_seconds`. Nonpositive
values disable a condition; a campaign requires at least one enabled condition
and a positive episode step limit. The documented priority is episodes, total
steps, wins, losses, then wall time. Evaluation and hard-map suites add work beyond
the training budget. Set a small total-step budget for your first experiment.

`Common.Model_path` supplies a prefix; it does not trigger a save. Use the demo save
control or let a configured run finish through its checked final-save path. For
loading, configure `Common.Resume_from_model`, `Common.Model_path` and the replay
load option before launch. Verify the Boolean save/load result and Output Log;
see [Persistence](Persistence.md). Pause is not save, and reset is not reinitialization.

## Upright cart-pole: plugin example

The complete example is in the plugin's `Content/Demo_Plugin` folder. Launch it from the
menu, which needs the `GI_RL_Research` GameInstance, or open its map directly.

### Launch from the menu

1. Open the plugin `Maps/Menu` map and press Play.
2. Select `CartPole_balance` or `CartPole_swing_up`, then DDPG, TD3, SAC, PPO or
   Deep Q-Learning. The **Learning** page shows the settings the selected adapter uses
   and what it fixes.
3. The first cart-pole selection supplies **50000 training steps** (about 17 minutes
   at the real-time pace). For a quick integration check, change **Max total steps**
   to **64**. Grid-only map, stop and intermediate-evaluation controls are hidden;
   the menu automatically builds neutral values for them. Optional final evaluation
   is measured in steps.
4. To evaluate or resume a model, check **Resume from existing model?** and enter its
   prefix, for example `ContinuousRL/CartPole_balance/<run name>/Agent`.
5. Press **Launch**. Invalid settings are listed before travel. The level logs the
   applied settings, saves training runs to a new `ContinuousRL/...` prefix and returns
   to the menu when the budget is reached. **M** stops a menu run early without saving.

The badge beside **Algorithm** reports map/algorithm compatibility; **Launch** checks
the whole form. Switching between cart-pole maps keeps the edited budget, and
returning to Grid restores its remembered limits. To reload a saved configuration,
select it in **Preset** and press **Load preset**; its saved budget takes priority
over map-profile defaults.

Cart-pole **Map settings** offers **Track length (m)** from **2 to 10** (default
**4.8**), **Pole length (m)** from **0.5 to 1.2** (default **1**), and **Maximum force
(N)** from **5 to 20** (default **10**). Both lengths are full lengths: useful cart
travel and hinge-to-tip distance. These values affect the simulation and its display,
are retained when switching maps, and are saved in presets. Invalid typed/imported
values block Launch. Older presets use the defaults. Reload the matching preset
alongside a saved model when using customized physics.

Menu and campaign rules are described in
[Experiment menu](../DeepRL/EXPERIMENT_MENU.md#continuous-maps-cart-pole).

### Direct map launch

1. Confirm `Maps/Map_CartPole`, `Blueprints/BP_CartPoleEnvironment`,
   `Blueprints/BP_ContinuousRLRunner`, both `Interfaces/BPI_Continuous*` assets and
   the desired adapter are present under `/Deep_Learning_and_Reinforcement_Learning/Demo_Plugin/`.
2. Open `/Deep_Learning_and_Reinforcement_Learning/Demo_Plugin/Maps/Map_CartPole`. On `ContinuousRLRunner`, assign the
   environment to `EnvironmentActor` and the desired placed DDPG, TD3, SAC or PPO
   adapter to `AgentActor`. The documented map initially references DDPG.
3. Set `Seed`, `MaxRunSteps` (for example 5000), `UpdatesPerStep` (start with 1)
   and a new `ModelPath`, for example `MyCartPole/SAC_Seed1111/Agent` for a SAC run.
   `MaxRunSteps=0` means unlimited. Leave `AutoStart` disabled for manual startup.
4. Start PIE. A compact panel offers Train, Pause/Resume, Stop, Evaluate model,
   Save model and Load model, with a visible unlocked mouse. Set its **Step budget**
   to **64** before a short test. **Hide / Show** collapses the panel. Click the
   viewport for the keyboard controls:

| Key | Operation |
| --- | --- |
| A / Left, D / Right | Manual left/right force; both directions give zero force |
| T | Start/restart training episodes using the current agent |
| E | Evaluate the current agent without exploration or learning |
| M | Stop the runner and return stepping ownership to manual control |
| Space | Pause/resume the current controller |
| R | Reset the current episode |
| F5 | Save the initialized agent to the configured prefix |
| F9 | Load the configured prefix and stop the runner; press E for playback |

The in-game panel also stages the three physical map settings. **Apply and reset
episode** validates them, stops stepping and resets the episode while retaining
the learner. A failed edit leaves active physics unchanged. Save/load uses the
panel's prefix relative to `Saved/Models`; load stays stopped, and a failed load
retains the current model. Use matching physics and algorithm when reloading.

Pause/Resume retains the episode, counters and learner. Train starts fresh run
counters with the initialized learner; Evaluate skips learning and exploration. Reset
changes episode state, not the learner. While paused, the runner retains external
stepping ownership. `AcceleratedTraining` and `StepsPerTick` select bounded batches;
they do not change the physical simulation time per step. An untrained evaluation
policy may fail quickly, which is normal.

For DQN, assign the placed `Actor_Agent_DQN` (labelled `ContinuousAgent_DQN`) to
`AgentActor` before PIE. Its 364-value encoding and five forces are described in
[Blueprint integration](BlueprintIntegration.md#cart-pole-dqn-adapter). Without a menu
request, the map's `ContinuousMenuLauncher` creates the controls and leaves startup
manual. During a menu run, Pause/Resume and Save preserve automatic completion;
Train, Evaluate, Stop, Load or applying physics take interactive control and cancel
automatic return to Menu. See [Continuous RL runner](../DeepRL/ContinuousRLRunner.md#in-game-controls).

## Models and first-run checks

No trained model is provided, and the model prefixes named in the studies do not exist in a new
installation. Train your own policy, save it, then load it with the same adapter and the same
observations and actions. [Persistence](Persistence.md#checkpoint-file-sets) lists the files to
keep together.

Check that observations/actions are finite, steps advance, the budget stops the
run, save reports success, and deterministic evaluation works after loading.
Successful training calls and successful balance are different checks. See
[Support](Support.md) for missing assets, build errors and failed loads.
