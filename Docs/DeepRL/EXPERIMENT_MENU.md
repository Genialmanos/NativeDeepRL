# RL experiment menu and campaign runtime

Updated 16 October 2026.

This document describes what happens between the menu and a run.

## Runtime architecture

```text
/Deep_Learning_and_Reinforcement_Learning/Demo_Plugin/Maps/Menu
  GM_Menu
  PC_Menu
  Widget_menu
      -> Validate_form
      -> GI_RL_Research.Set_pending_experiment
      -> Open Level from DT_Maps

/Deep_Learning_and_Reinforcement_Learning/Demo_Plugin/Maps/Map_Labyrinth
  GM_DQL
  BP_GridDQLRunner
      -> Map_Manager
      -> Actor_Agent_DQL
      -> native UDeepQLearningAgent

/Deep_Learning_and_Reinforcement_Learning/Demo_Plugin/Maps/Map_CartPole (and Map_CartPoleSwingUp)
  BP_ContinuousMenuLauncher
      -> selected placed adapter (DDPG, TD3, SAC, PPO or DQN)
      -> BP_ContinuousRLRunner
      -> BP_CartPoleEnvironment / BP_CartPoleSwingUpEnvironment
```

`GI_RL_Research` persists across level travel and owns pending/active campaign state. It
does not own gameplay actors or native agents.

## Configuration

`ST_RLExperimentConfig` currently aggregates:

- `Common` (`ST_RLCommonConfig`);
- `Stop` (`ST_RLStopConditions`);
- `Evaluations` (`ST_RL_Eval_checkpoint`);
- `Discrete_env`;
- `Continuous_env`;
- `DQL`;
- `DDPG`;
- `TD3`;
- `SAC`;
- `PPO`.

`ST_RLPreset` contains a complete configuration snapshot plus `Preset_name`, `Enabled`,
`Repeat_count`, `Seed_start` and `Seed_step`.

Do not edit `ST_RLExperimentConfig` piecemeal. User Defined Struct changes can create
reinstanced types and `FallbackStruct` pins in consumers. Freeze all continuous fields,
perform one editor change, then compile/save every dependent Blueprint and DataTable.

## Map definition

`DT_Maps` is the source of map-level metadata:

- display name and level;
- action-space compatibility;
- logical action size;
- supported map-size range;
- description and preset metadata.

The Row Name is `Common.MapId`. DQL obtains the observation size from the active
`Map_Manager.Get_observation_size()` and the action size from the selected `DT_Maps`
row. Do not duplicate either value in runner formulas or hard-coded output sizes.

## Normal launch

The normal form path is:

```text
Widget fields
  -> Build/refresh experiment configuration
  -> Validate_form(Config)
  -> GI_RL_Research.Set_pending_experiment(Config, MapId)
  -> Open Level(DT_Maps.Level)
```

`Validate_form` must validate the passed configuration, including
`Config.Common.MapId`; it must not accidentally validate the map currently visible in a
different UI control when called for a campaign row.

Map configuration uses the same native rules as generation through
`Validate Grid Map Configuration`. N-step accepts the native `[1, 16]` range; `1` is
classic one-step DQN.

## Direct map launch

Opening `Map_Labyrinth` and pressing Play works without visiting the menu. The runner
uses its default/active configuration path, resolves observation/action sizes from the
same sources, generates a map and sets `Initialized?` only after initialization succeeds.

`Initialized?` is a result of successful setup. Forcing it to true is never a substitute
for resolving a configuration or handling map-generation failure.

## Campaign execution

The Campaign tab can build an ordered queue from saved presets, load a CSV or saved
definition, use the built-in `DT_RLCampaign`, and resume an interrupted campaign.
`GI_RL_Research` holds the ordered queue, current row/repeat/seed, remaining count,
campaign identifier, timestamps and progress entries.

At each run boundary:

1. `Prepare_next_campaign_run` resolves the resume point.
2. The agent seed is derived from `Seed_start`, `Seed_step` and repeat index.
3. The selected preset becomes `Pending_config`.
4. The map level opens through `DT_Maps`.
5. The runner evaluates campaign stop conditions during terminal and non-terminal steps.
6. `Finish_campaign_run` appends a progress entry.
7. The next snapshot starts, or the journal is finalized to `.done.csv` and Menu opens.

Stop-condition priority is:

```text
MaxEpisodes -> MaxTotalSteps -> MaxWin -> MaxLose -> MaxWallClock
```

A limit `<= 0` is disabled. `MaxTotalSteps` and `MaxWallClock` must be checked on the
non-terminal Tick path as well as after episode completion.

## Map-generation failure

Impossible configurations are rejected before launch. Runtime generation evaluates up
to 1,000 deterministic candidates. On transient failure, retry with a deliberately
advanced/different seed; `Out Next Seed` equals the input seed on failure and cannot be
fed back unchanged without creating an infinite retry loop.

After a second failure, the runner aborts explicitly. It must never continue on the
previous map with an unchanged seed.

## Files produced

```text
Saved/Logs/<RunName>.csv
Saved/Campaigns/<CampaignId>.progress.csv
Saved/Campaigns/<CampaignId>.done.csv
Saved/Models/<Model_path>.bin
Saved/Models/<Model_path>.bin.replay
```

Campaign identifiers and journal timestamps use UTC. `Common.Model_path` only supplies
the relative path; the runner must call `Save_model` once after final metrics are
recorded and before `Finish_campaign_run` advances to the next level.

## Campaign menu

Use **+ Add preset** to add independent rows. Each row selects a JSON preset from
`Saved/Presets/` and supplies repeats, first seed and seed step. **Up**, **Down** and
**X** reorder or remove the actual row. Reusing the same preset in several rows is
supported. Seeds use text inputs to preserve exact int32 values. The seed for repeat
`r` is `first + r * step`; overflow and noninteger inputs are rejected.

**Save campaign** snapshots the selected presets in a new, uniquely named file under
`Saved/CampaignDefinitions/`. **Start preset campaign** validates the queue again and
launches it. The source dropdown lists these saved definitions, CSV files in the
project's `CampaignPresets/` folder, and **Built-in DataTable**. Use **Refresh** after
adding a source file, then **Start selected campaign**. CSV imports use a transient
DataTable; the production asset is never reimported. CSV row order is preserved;
built-in table rows are sorted by row name. Disabled rows are skipped.

A new launch stores its immutable definition in `Saved/Campaigns/<id>.definition.json`
before creating a progress journal. Every attempt has a unique model/log identity.
Each campaign run starts a fresh agent; preset model-resume/replay-load flags do not
turn campaign repetitions into continued training. Models are stored under
`Saved/Models/Campaigns/<campaign-id>/`.

**Resume selected campaign** retains completed row/repeat/seed entries and restarts
the interrupted run from its beginning. It does not restore a mid-episode checkpoint.
New journals use their immutable snapshot even if the source preset or CSV changes.
Legacy journals require the original CSV selected above; row, repeat and seed must
match. Corrupt or mismatched journals stop with an explicit error.

Rows require a positive episode step limit and at least one current `Stop` condition.
An older preset with all `Stop` values zero (including the existing `Default_preset`)
is rejected rather than silently treated as an unlimited campaign. Set the desired
stop limits and save a new preset through the form before adding it to the queue.

## Evaluations and estimated duration

The Evaluation tab has aligned checkpoint columns and explicit final-evaluation
amount/unit controls. **Run final evaluation** controls the final phase. All five
visible stop fields, evaluation seed, checkpoint arrays and final settings are passed
to the current experiment configuration. No shared configuration struct was migrated.

The bottom recap shows an estimated *work budget*, including ordinary evaluation and
hard-map episodes when `BP_GridDQLRunner.Evaluate_hard_maps` is enabled. It initially
assumes 30 steps/s, then uses measured runner throughput for a matching network and
environment, stored under `Saved/Performance/`. Episode budgets assume their step
limit; early terminal outcomes can shorten the actual duration. Loading and resizing
costs are only indirectly represented by measured throughput. This is an estimate,
not a completion deadline. Outcome-only/unlimited criteria and invalid hard-map counts
are explicitly unavailable. Campaign estimates include row repeats.

## Campaign tables

A CSV table in the project's `CampaignPresets/` folder is one way to describe a campaign: one row
per experiment, with the columns of `DT_RLCampaign`. Export that table to get a file to start from.
Write readable stop units (Episodes, Steps, Wins, Losses, Time). Test a short campaign first, then
look at its journal and at `Saved/Logs/HardMapEvaluation/`.

## Continuous maps (cart-pole)

Continuous agents return bounded float vectors and are never routed through the four
integer Grid World actions. The environment/interface/adapter contract is documented
in [`ContinuousRLRunner.md`](ContinuousRLRunner.md),
[`CartPoleEnvironment.md`](CartPoleEnvironment.md) and
[`CartPoleSwingUp.md`](CartPoleSwingUp.md).

### Map and algorithm selection

`DT_Maps` contains `Grid_world`, `CartPole_balance` and `CartPole_swing_up`. The
cart-pole rows reference the plugin-mounted `Maps/Map_CartPole` and
`Maps/Map_CartPoleSwingUp`, with `Action_space = Continous` and `Action_size = 1`.
The algorithm combo lists Deep Q-Learning, DDPG, TD3, SAC and PPO; its index is the
`E_RLAlgorithm` value written to `Common.Algorithm`.

| Map | Deep Q-Learning | DDPG, TD3, SAC, PPO |
| --- | --- | --- |
| `Grid_world` | Existing Grid World route, unchanged | Rejected before launch |
| `CartPole_balance` | `Actor_Agent_DQN` (five discretized forces) | Matching continuous adapter |
| `CartPole_swing_up` | `Actor_Agent_DQN_SwingUp` (five discretized forces) | Matching continuous adapter |

`Validate_form` first calls `Validate_continuous_route(Config)`, which reads
`Config.Common.MapId` and the `DT_Maps` action space. Grid World with DQN continues
through the existing checks unchanged; every other combination is validated there and
reported in the existing error window before any level travel.

### Settings shown and validated

The form applies a map profile when the map selection changes. Cart-pole hides Grid
World's map dimensions, view radius, lava/wall/bonus counts and map seed. Its run
controls show **Max total steps**; episode limits, periodic save/evaluation controls,
wins, losses and wall time are hidden. The Evaluation page hides the Grid map seed
and intermediate-checkpoint controls while keeping final evaluation available.

Cart-pole **Map settings** contains three physical parameters:

| Setting | Supported range | Default | Meaning |
| --- | --- | --- | --- |
| Track length (m) | 2–10 | 4.8 | Full useful travel; failure beyond either half-length limit |
| Pole length (m) | 0.5–1.2 | 1 | Full distance from hinge to tip |
| Maximum force (N) | 5–20 | 10 | Force magnitude for a normalized action of ±1 |

These settings change native dynamics, scene geometry and camera framing. Position
observations use the selected track half-length as their scale. The three values
survive map switches and are saved in presets. Typed or imported out-of-range values
remain visible and prevent launch; validation does not silently replace them.

The first switch from Grid World to either cart-pole map supplies **50000 training
steps**, about 17 minutes at 50 steps/s. Edit that budget for the intended run; use
**64** for a short integration check. The form remembers each map family's budget
and Grid limits, and remembers final-evaluation settings separately for each family.
Switching between the two cart-pole maps preserves edits. The validation timer never
replaces user-entered values. On Grid World, a total-step limit of **0** remains
disabled; its positive episode limit can still bound the run.

The algorithm badge reports compatibility only: Grid World accepts Deep Q-Learning;
the two cart-pole maps accept all five algorithms. Its text and green/red background
update with the selection. **Launch** reflects the complete form validation, so a
compatible pair can still have an invalid budget or algorithm setting.

On a cart-pole map the **Learning** page shows `WBP_ContinuousAlgorithmSettings`.
For DDPG, TD3, SAC and PPO it exposes only the fields their adapters read, with the
current adapter defaults; a note lists what the adapter fixes.

| Algorithm | Menu fields passed to the adapter | Fixed by the adapter |
| --- | --- | --- |
| DDPG | Actor/critic learning rates, gamma, tau, batch, replay capacity, warmup, exploration noise | [64, 64] Leaky ReLU, Tanh actor, Adam |
| TD3 | DDPG fields, target policy noise, target noise clip, policy delay | As DDPG, twin critics |
| SAC | Actor/critic/alpha learning rates, gamma, tau, batch, replay, warmup, initial alpha, automatic entropy tuning | [64, 64] Leaky ReLU, Adam, log-std [-5, 1], default target entropy |
| PPO | Actor/value learning rates, gamma, GAE lambda, clip epsilon, entropy coefficient, rollout, minibatch, epochs | [64, 64] Leaky ReLU, Adam, value-loss 0.5, log-std [-5, 1] |
| DQN | The existing DQN form's learning rate, gamma, tau, batch, replay buffer and minimum experiences | Encoded state, [64, 64, 5], epsilon 1 to 0.05 (x0.9999), He, plain one-step DQN |

Ranges follow the native initializers, for example learning rates in ]0, 1], tau in
]0, 1[ for the off-policy learners, warmup between batch and replay capacity, PPO
minibatch at most the rollout size and rollouts of at most 262144 samples. DQN on a
cart-pole map rejects every Rainbow option. A cart-pole run also requires:

- `Max total steps >= 1`: it is the exact run budget.
- `Common.Max_episode`, `Stop.Max_episodes`, wins, losses and wall time equal to 0.
  The menu supplies these neutral values automatically when building a cart-pole
  configuration, preserving the hidden Grid control values.
- No intermediate evaluation checkpoints. The menu supplies empty checkpoint arrays
  for cart-pole without deleting Grid rows. The optional final evaluation is measured
  in steps and runs after training.
- Supported cart-pole parameters, neutral values for the other `Continuous_env`
  overrides, and no replay-memory option.
- For evaluation, or for training with **Resume from existing model**, a relative
  checkpoint prefix without file extension, such as `MyRuns/SAC_1111/Agent`.

`Max steps per episode`, save/evaluation intervals, simulation speed, the evaluation map
seed and the Network/Rainbow pages are Grid World settings and are not used: episode
limits come from the environment (500 steps for balance, 1000 for swing-up) and the
runner steps in real time (50 steps per second). The budget recap shows the step total.

### Preset loading

Select a saved preset in **Preset**, then press **Load preset**. The adjacent preset
icon uses the same selected-file loading path. Loading applies the map profile before
restoring saved values, so the profile's defaults do not replace the saved budget.
In addition to the existing map, algorithm, seed, episode and algorithm-settings
restoration, the form restores total steps, wins, losses, wall time and final-evaluation
enabled/amount/unit settings. The existing `Common.Max_episode` restoration is retained
for older Grid presets whose `Stop` fields were left empty.

The three physical values are stored in `Continuous_env.CartPoleParameters`. Older
presets without that member load the defaults above, including after loading a newer
preset. Model checkpoint formats are unchanged and do not record these map settings:
reload the matching preset when evaluating or resuming with customized physics.

### Launch and destination level

The existing `Set_pending_experiment` path stores the configuration in
`GI_RL_Research` and opens the `DT_Maps` level. Each cart-pole map contains one
`BP_ContinuousMenuLauncher` with explicit references to its runner, environment and
placed adapters. On BeginPlay it:

1. returns immediately when no request is pending, so direct map launch and keyboard
   control are unchanged;
2. clears `Has pending config?` before any other step, so a request is consumed once;
3. rejects an active campaign or a request for another map;
4. selects the placed adapter for `Common.Algorithm`, writes the menu settings into its
   variables and assigns `EnvironmentActor`, `AgentActor`, `Seed`, `MaxRunSteps` and
   `ModelPath` on `BP_ContinuousRLRunner`;
5. validates and applies the three physical parameters to the assigned environment
   before any runner initialization; invalid parameters abort the request;
6. loads the checkpoint when evaluating or resuming, then calls the runner's
   `StartContinuousTraining` or `StartContinuousEvaluation`. Observation size and
   action bounds come from the environment through the runner's initialization.

The launcher logs the map, algorithm, adapter, seed, budget, observation and action
sizes, mode and model prefix. A training run without **Resume** saves to a new prefix,
`ContinuousRL/<MapId>/<run name>/Agent`. A resumed run saves back to the loaded prefix.
Evaluation never saves.

When the runner reaches its budget, the launcher logs a summary, saves the complete
checkpoint set for training runs, optionally runs the final evaluation, then returns to
`Maps/Menu` after `Return_delay_seconds` (3 s). Load, save or runner failures stop the
run, print the reason and return to the menu without saving. Pressing **M** during a
menu run stops it early; the launcher then keeps manual control and does not save.
Evaluation disables exploration, transition recording and updates in the runner and
adapter.

### Campaigns

**Native campaigns (November 2026).** Campaigns for continuous and discrete environments now
exist as a native feature of the plugin, outside this menu: a JSON definition, a C++ engine
that trains, evaluates, journals and saves, and a headless command line
(`-DeepRLCampaign=<definition>`). See [Native campaigns](../UserGuide/Campaigns.md). They do
not go through `GI_RL_Research`, `Widget_menu` or the runners described on this page, and
nothing below changed: the menu's campaigns remain Grid World with Deep Q-Learning, and the
menu still rejects continuous rows. Listing and starting native campaigns from the menu is a
later, separate step.

Menu campaigns support Grid World with Deep Q-Learning only. `Check_campaign_rows_supported`
rejects any enabled row that uses a continuous map or algorithm: in the queue and
source previews (before a journal is written) and again in `Launch_prepared_campaign`,
which covers resume and headless starts; a rejected headless run exits with code 1.
The preset queue also keeps its existing DQN/Grid World checks.

### Verification on 13 October 2026

Recorded in PIE on UE 5.8.2:

- Menu to each cart-pole map with DDPG, TD3, SAC, PPO and DQN: 64-step runs used the
  selected adapter and settings, seed 12345, observation sizes 4 and 5 with one action,
  stopped at exactly 64 steps, performed native updates, saved complete checkpoint sets
  and returned to the menu. Repeated launches ran in one PIE session.
- Evaluation of a saved DDPG model: 50 steps in evaluation mode, zero updates and
  unchanged checkpoint hashes. A final evaluation after training and a resumed TD3 run
  also passed; a missing model was rejected and returned to the menu.
- Grid World with DDPG, PPO minibatch above rollout, gamma 1.5, DQN with a Rainbow
  option and a zero budget were rejected before travel. Continuous campaign rows were
  rejected without creating journals.
- Direct launch of both maps kept the level defaults, the launcher stayed idle, and T/M
  keyboard control worked. Menu launch of Grid World reached `Map_Labyrinth` and stopped
  at its 30-step budget.
- The session log contained no `Accessed None`, `FallbackStruct` or Blueprint runtime
  error. The Grid runner logs a warning when no evaluation checkpoint row exists.

Clean installation, cooked/packaged execution and long learning runs were not part of
this verification.

### Map-profile verification on 16 October 2026

Verified through the real menu in PIE on UE 5.8.2:

- All 15 map/algorithm pairs from a fresh menu, changing only map and algorithm:
  Grid/DQN and all ten cart-pole pairs had empty error arrays and green Launch;
  the other four Grid pairs had the compatibility error and red Launch. Badge text
  and color agreed with compatibility in every case.
- Grid fields disappeared on cart-pole and returned on Grid. Values of 1234 Grid
  episodes and 777 total steps survived a family round trip; a cart-pole budget of
  321 survived both cart-pole switching and a Grid round trip. Grid evaluation rows
  and final-evaluation settings also survived, with independent continuous settings.
- Saved Grid and cart-pole presets restored their budgets and applicable stop/final
  settings after changing map families. The existing `Default_preset` remained valid.
  An explicitly entered zero cart-pole budget stayed zero and was rejected while
  the compatibility badge remained green.
- DDPG and PPO on both cart-pole maps, plus DQN on swing-up: exactly 64 steps,
  matching adapter, complete checkpoint files and return to Menu. Adapter defaults
  were retained; these short runs did not reach their learning warmup/rollout limits.
- Grid launched and stopped at 30 steps with reason `MaxTotalSteps`. A separate
  run with total-step limit 0, two episodes and three steps per episode stopped
  at six steps with reason `MaxEpisodes`.
- Both direct cart-pole launches remained idle without a menu request; setting a
  64-step budget on the PIE runner instance and using T/M completed bounded training
  and restored manual ownership. The map assets were not saved.

`Widget_menu` compiled with warnings treated as errors. The known Grid initializer
warning for empty checkpoint arrays remains outside this fix. These checks do not
establish convergence, clean-installation, packaged-build or long-run acceptance.

### Physical-parameter verification on 16 October 2026

- Native editor build and all four cart-pole automation tests passed, including all
  27 minimum/default/maximum parameter combinations per environment, range rejection,
  rail boundaries, force scaling and swing-up integration stability.
- All 15 fresh menu map/algorithm combinations retained the expected validation and
  compatibility badge text. Physical values and budgets survived map-family changes;
  minimum/maximum presets and a legacy preset loaded correctly. Each of the six
  just-outside endpoints was rejected, as was an imported 100 N force.
- Seven menu runs covered both maps with DDPG/PPO, swing-up DQN, minimum/maximum
  settings and default physics: exactly 64 steps each, matching effective parameters
  and adapters, complete checkpoints and return to Menu. These runs did not reach
  the default learning warmup/rollout thresholds.
- Geometry and framing passed nine track/pole combinations per map: 81 balance
  poses and 1944 full-circle swing-up poses, including both rail ends. Minimum
  swing-up pole clearance above the floor was 21 cm. The default camera is preserved;
  longer tracks and poles remain framed.
- Direct T/M control on both maps completed 64 steps with explicit temporary budgets.
  Grid stopped at 30 total steps and, with total steps disabled, at two three-step
  episodes. The known empty-checkpoint-array Grid warnings remain.

The affected Blueprints compile with warnings treated as errors. These checks do
not establish learning convergence with customized physics, clean-installation or
cooked/packaged acceptance. Historical learning studies use the default physics.

## Verification checklist

- Form launch reaches the selected plugin-mounted level.
- Direct `Map_Labyrinth` launch initializes and runs.
- Simple, hard and dynamic map modes behave as intended.
- Invalid map configurations fail in the menu.
- Campaign rows execute in displayed order with expected seeds.
- All configured stop reasons terminate and journal correctly.
- Final model paths are unique and save succeeds before travel.
- Final run produces `.done.csv` and returns to Menu.
- No `FallbackStruct`, `LogProperty`, Blueprint runtime error or `Accessed None` occurs.
