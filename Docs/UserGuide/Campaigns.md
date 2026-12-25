# Native campaigns

Status: Experimental. A native campaign runs a list of experiments one after the other, for
continuous and discrete environments, entirely in C++: it trains, evaluates, saves and writes
its results without any script. It can be started from Blueprint, from the console or from the
command line of a headless process.

This page is about the native engine. The Grid World campaigns of the demo menu (schema
version 1, `-RLCampaign=`) are a separate path, described in
[Experiment menu](../DeepRL/EXPERIMENT_MENU.md#campaign-execution); the menu rejects continuous
rows.

## What a campaign is

- A **definition** is a JSON file: an ordered list of **rows**.
- A row holds one experiment configuration, a repeat count and seeds. Repeat `r` of a row uses
  the seed `seedStart + seedStep * r`.
- A **run** is one repeat of one row: a fresh agent trained for an exact step budget on a fresh
  environment, with evaluation blocks, then its final policy saved.
- Runs execute in row order. Each finished run is appended to a journal, so an interrupted
  campaign can be resumed.

## Write a definition

Put the file in `CampaignPresets/` at the project root (versioned definitions) or in
`Saved/CampaignDefinitions/` (local ones). The demo menu lists every JSON file of
`Saved/CampaignDefinitions/` among its Grid World campaign sources; a native definition chosen
there is refused with a version message and nothing is written. Use `CampaignPresets/` to keep
that list clean.

```json
{
  "schemaVersion": 2,
  "name": "native_smoke",
  "onRunFailure": "Continue",
  "rows": [
    {
      "name": "sac_swingup_reference",
      "repeatCount": 1,
      "seedStart": 4444,
      "seedStep": 1,
      "experiment": {
        "schemaVersion": 1,
        "config": {
          "common": { "algorithm": "SAC" },
          "stop": { "maxTotalSteps": 2000 },
          "environment": {
            "classPath": "/Script/NativeDeepRL.RLCartPoleSwingUpReferenceEnvironment"
          },
          "evaluation": {
            "checkpointSteps": [ 0 ],
            "protocol": "CartPoleSwingUp12",
            "taskMetrics": "CartPoleSwingUp"
          }
        }
      }
    },
    {
      "name": "dqn_chain_reference",
      "repeatCount": 2,
      "seedStart": 9001,
      "seedStep": 1,
      "experiment": {
        "schemaVersion": 1,
        "config": {
          "common": { "algorithm": "DQN" },
          "stop": { "maxTotalSteps": 2000 },
          "environment": {
            "classPath": "/Script/NativeDeepRL.RLChainReferenceEnvironment"
          },
          "evaluation": { "episodeCount": 5 },
          "dqn": { "minExperienceToTrain": 64, "epsilonDecay": 0.999 }
        }
      }
    }
  ]
}
```

This example needs no asset: both environments are native reference environments shipped with
the plugin. It is the recommended first campaign on a new machine.

### Rules of the file

- **Unknown fields are errors.** A misspelt setting is reported with its path, for example
  `rows[0].experiment.config.sac.tauu`; it never silently becomes a default.
- **Missing fields take their defaults.** Only write what differs. Field names ignore case.
- Boolean fields keep the `b` of their native name: `bEnabled`, `bEvaluateAtEnd`,
  `bVerifyIsolation`, `bSaveTraces`, `bUniformWarmupActions`, `bUseDoubleDQN`, and so on.
- A `schemaVersion` above the supported one is refused as written by a newer version.
- Row names are unique without regard to case and hold only letters, digits, `_` and `-`
  (64 at most). A row with `"bEnabled": false` is validated but not run.
- Seeds are not negative and must fit in 32 bits.
- The whole file is validated before anything is written. Every problem is listed at once.

### The experiment configuration

| Block | Main fields | Notes |
| --- | --- | --- |
| `common` | `algorithm` (`DQN`, `DDPG`, `TD3`, `SAC`, `PPO`), `updatesPerStep` | DQN needs a discrete environment; the others a continuous one |
| `stop` | `maxTotalSteps`, `maxEpisodes`, `maxWallClockSeconds` | 0 disables a limit; at least one is needed. The step budget is exact. A wall-clock limit makes a run non-reproducible. `maxWin` and `maxLose` must stay 0 |
| `environment` | `classPath`, `parameters` | See below |
| `evaluation` | `checkpointSteps`, `bEvaluateAtEnd`, `startStates`, `protocol`, `episodeCount`, `evaluationSeed`, `maxStepsPerEpisode`, `taskMetrics`, `bVerifyIsolation`, `bSaveTraces` | See below |
| `dqn`, `ddpg`, `td3`, `sac`, `ppo` | Hyperparameters and `network` (`hiddenLayerSizes`, `hiddenActivation`, `optimizer`) | Only the block of the selected algorithm is used and validated |

Defaults are the configuration of the recorded cart-pole studies (two hidden layers of 64
units, Leaky ReLU, Adam, replay capacity 100000, warmup 1000, SAC batch 64 and log-std
[-5, 1], PPO rollout 512, DQN epsilon 1 to 0.05 with multiplier 0.9999), not the default
arguments of the agents. The full list of fields, with their comments, is in
`Public/Config/RLConfigTypes.h`.

A model is only loadable into a run configured with the same hidden layers. The saved policy
carries a description file (`<prefix>.policy.json`) and a load with another shape is refused
with a message that names both.

### Environment

`classPath` names a class that implements the **RL Environment** interface
(`Experiment/RLEnvironment.h`):

- a native class: `/Script/<Module>.<ClassNameWithoutPrefix>`;
- a Blueprint class: `/<Mount>/<Folder>/BP_Name.BP_Name_C`.

An actor class is spawned in the level that is loaded, hidden and with its tick disabled; any
other class is created as a plain object. No map is opened. `parameters` is a map of named
numbers handed to the environment before the run; an environment refuses a name it does not
know.

The actor's `BeginPlay` still runs, and so do the timers it starts: hiding the actor and
disabling its tick do not stop them. An actor written to be the main actor of a map (taking the
camera, the input or the player's pawn) needs a campaign version whose `BeginPlay` does none of
that, for example a child Blueprint that overrides `BeginPlay` without calling the parent.

A Blueprint environment referenced only by a definition file is not included in a cooked build
unless something cooked references it. Reference it from a cooked map or add its folder to the
cook.

Reference environments shipped with the plugin:

| Class path | Task | Parameters |
| --- | --- | --- |
| `/Script/NativeDeepRL.RLCartPoleSwingUpReferenceEnvironment` | Cart-pole swing-up, one continuous action | `RewardProfile` (0 or 1), `TrackLengthMeters`, `PoleLengthMeters`, `MaxForceNewtons` |
| `/Script/NativeDeepRL.RLChainReferenceEnvironment` | A corridor to walk to its end, two discrete actions | `Length`, `MaxEpisodeSteps` |

Until 23 November 2026 the module was called `Deep_Learning_and_Reinforcement_Learning`.
Definitions that use the old class paths (`/Script/Deep_Learning_and_Reinforcement_Learning.…`)
still load: the plugin's `Config/DefaultDeep_Learning_and_Reinforcement_Learning.ini`
redirects them.

They exist to validate the engine and to give any build a campaign that needs no asset. The
Blueprint cart-pole actors remain the reference of the recorded studies; campaigns use them
through two child classes:

| Class path | Task | Parameters |
| --- | --- | --- |
| `/Deep_Learning_and_Reinforcement_Learning/Demo_Plugin/Blueprints/BP_CartPoleSwingUpCampaignEnvironment.BP_CartPoleSwingUpCampaignEnvironment_C` | Cart-pole swing-up (5 observations, 1000 steps) | `RewardProfile` (0 to 3), `TrackLengthMeters`, `PoleLengthMeters`, `MaxForceNewtons` |
| `/Deep_Learning_and_Reinforcement_Learning/Demo_Plugin/Blueprints/BP_CartPoleCampaignEnvironment.BP_CartPoleCampaignEnvironment_C` | Cart-pole balance (4 observations, 500 steps) | Same names, its own reward profiles |

Do not use the `CartPoleSwingUp12` protocol or the `CartPoleSwingUp` metrics with the balance
environment: both assume the swing-up observation and hanging starts.

### Evaluation

An evaluation block runs one episode per start with the policy frozen: no exploration, no
recorded transition, no update. It uses a second instance of the environment, so the training
episode in progress is not disturbed. Evaluation steps never count against the step budget.

- **When**: at the training step counts of `checkpointSteps` (0 evaluates the untrained
  policy), and when training stops if `bEvaluateAtEnd` is true (the default).
- **Starts**, in this order of precedence: explicit `startStates` (each `{ "state": [...] }`
  in the environment's own state layout), a named `protocol`, or `episodeCount` seeded starts.
- **Metrics**: every episode reports its return, length and end flags. `taskMetrics` adds the
  values of a named task.
- **Isolation check** (`bVerifyIsolation`, on by default): the policy is saved before and after
  each block and the two saved sets must be identical, otherwise the run fails.

Registered names:

| Name | Kind | Meaning |
| --- | --- | --- |
| `CartPoleSwingUp12` | protocol | The 12 fixed starts of the October 2026 swing-up study |
| `CartPoleSwingUp` | task metrics | Final success, capture, time to balance, stable and upright durations, RMS values, force integral, rail failure, as defined in [Cart-pole swing-up](../DeepRL/CartPoleSwingUp.md#frozen-experiment-protocol) |

## Start a campaign

A **source** names a definition: `Project/<path>.json`, `Saved/<path>.json`, or a bare file
name (with or without `.json`) looked up in `Project/CampaignPresets` and
`Saved/CampaignDefinitions`.

**Command line** (game or headless build):

```text
<Game> -DeepRLCampaign=native_smoke -DeepRLQuitWhenDone -nullrhi -unattended -nosound -nosplash -stdout
```

| Switch | Meaning |
| --- | --- |
| `-DeepRLCampaign=<source>` | Start the campaign of that definition once the first level has begun play |
| `-DeepRLResume=<campaign id>` | Continue an interrupted campaign (see below) |
| `-DeepRLQuitWhenDone` | End the process when the campaign ends, with the exit code of its outcome |
| `-DeepRLEngine=native` | Optional; any other value is refused |

Exit codes with `-DeepRLQuitWhenDone`:

| Code | Outcome |
| --- | --- |
| 0 | Every run completed |
| 2 | The definition or the resume was refused; nothing was started |
| 3 | The campaign finished and at least one run failed |
| 4 | The campaign stopped on its first failed run (`"onRunFailure": "Stop"`) |
| 5 | The campaign was cancelled |
| 6 | A result or journal file could not be written |

**The exit code is not reliable on every platform.** The engine asks the platform layer to end
the process with the code. A packaged Linux game returned the requested code in WSL (2
for a refused definition, 0 for a completed campaign), but in Docker containers it
crashed during shutdown after writing everything and ended with 139. With the Windows editor
executable in game mode the process was observed to end with 0 whatever the code requested. A
crash during engine teardown replaces any code. The record that holds everywhere is the file
`Saved/Campaigns/<id>/outcome.json`, written when the campaign ends: it holds the state, the
same code, and the run counts. A refused start has no identifier and no file; its reason is the
log line `Native campaign rejected: ...`.

The native switches do not overlap with the Grid World ones (`-RLCampaign=`, `-RLResume=`,
`-RLQuitWhenDone`). If both kinds are given, the native request is refused and the Grid World
campaign runs as usual.

**Console** (in a running game or in PIE): `DeepRL.StartCampaign <source>`,
`DeepRL.ResumeCampaign <campaign id>`, `DeepRL.CancelCampaign`, `DeepRL.CampaignStatus`.

**Blueprint**: get the campaign subsystem (`URLCampaignSubsystem`) from the game instance and call
`Start Native Campaign`, `Resume Native Campaign`, `Cancel Native Campaign`,
`Get Native Campaign Status`, `List Native Campaign Sources` or
`List Resumable Native Campaigns`; bind `On Campaign Finished` to know when it ends.

The campaign advances for a bounded time each frame (20 ms by default), so the game keeps
running. The slice length has no influence on the results.

## Read the results

Everything is written under `Saved/`. `<id>` is the campaign identifier (the definition name
and a unique suffix) printed in the log when the campaign starts.

```text
Saved/Campaigns/<id>.definition.json          snapshot of the definition, written first
Saved/Campaigns/<id>.progress.csv             journal while the campaign runs
Saved/Campaigns/<id>.done.csv                 the same journal once every run is done
Saved/Campaigns/<id>/summary.csv              one line per finished run
Saved/Campaigns/<id>/outcome.json             how the campaign ended; absent while it runs
Saved/Campaigns/<id>/runs/<RunName>.result.json
Saved/Models/Campaigns/<id>/<RunName>/Agent*  final policy of each completed run
```

- **Journal**: `RowName, RepeatIndex, Seed, RunName, Status, Episodes, TotalSteps, Wins, Losses,
  StopReason, StartedAt, EndedAt`. `Status` is `Completed` or `Failed`; a failed run carries
  its reason in `StopReason`. `Wins` and `Losses` are 0 for native runs. Timestamps are UTC.
- **Summary**: the journal's identity columns plus updates, wall time, training mean return,
  and the last evaluation block (step, episodes, mean return, mean length, end counts, and
  each task metric as `name=sum/count`).
- **Outcome**: `exitCode`, `endedAt` and `status` (`state`, `totalRuns`, `finishedRuns`,
  `failedRuns`, `lastError`). `state` is `Completed`, `CompletedWithFailures`,
  `StoppedOnFailure`, `Cancelled` or `Aborted`. The file is absent while the campaign runs and
  after a killed process, and a resume deletes it until the campaign ends again.
- **Result file** (`schemaVersion` 1): the configuration used, the seed, the counters
  (`totalSteps`, `episodes`, `updateRequests`, `updates`, `warmupActions`,
  `elapsedSeconds`), a training summary, and every evaluation block with its episodes
  (start state, steps, return, end flags, task metrics, and the per-step trace when
  `bSaveTraces` is true). For a failed run, `status` is `Failed` and `error` gives the reason.

What the update counter means: one minibatch for DQN, DDPG, TD3 and SAC, one complete rollout
for PPO. With one update request per step, a replay learner makes
`budget - warmup + 1` updates and PPO `floor(budget / rollout)`; a partial PPO rollout at the
end is not flushed.

A task metric that does not exist for an episode (a time to balance without a capture) is
absent from that episode, and the block's `count` says how many episodes produced it.

The files are plain CSV and JSON; any analysis tool can read them. Analysis is done offline
and is not part of the plugin.

## Resume

```text
<Game> -DeepRLResume=<id> -DeepRLQuitWhenDone -nullrhi -unattended -nosound -nosplash -stdout
```

- A run present in the journal is done, whatever its status: a failed run is not replayed.
- The run that was interrupted restarts from its beginning. There is no mid-run checkpoint.
- The resume uses the campaign's own snapshot, not the source file: editing the source after
  the start has no effect on a campaign in progress.
- The journal must match the snapshot (same fingerprint, rows, repeats and seeds). One
  unreadable last line, as a crash during a write leaves it, is tolerated and its run is
  replayed; more is refused.
- A campaign that stopped on a failure (`Stop` policy) or was cancelled is resumed the same way.

## Reproducibility

The same definition on the same build gives the same runs: every random draw comes from the
row seed (initial weights, exploration, replay sampling, warmup actions, environment resets),
and evaluation starts are fixed or seeded. Two things are outside this guarantee and are
recorded in the result file: a run stopped by `maxWallClockSeconds`, and comparisons between
different builds or platforms (Windows and Linux may differ in the last bits).

## Failures

- A refused definition starts nothing and writes nothing.
- A run fails when its environment returns an invalid value (wrong size, non-finite number),
  refuses a call, when the policy refuses a transition, when an update fails, when the isolation
  check finds a difference or when the final policy cannot be saved. The run is journaled as
  `Failed` with its reason and has no saved model.
- With `"onRunFailure": "Continue"` (the default) the campaign goes on; with `"Stop"` it stops
  there and stays resumable.

## Limits of this version

- The demo menu does not list or start native campaigns.
- Grid World is not available as a native environment; its campaigns stay on the Blueprint path.
- DQN on cart-pole (the discretized adapters of the demo) is not available natively.
- The cart-pole Blueprint environments cannot be spawned by a campaign as they are: their
  `BeginPlay` takes the player's camera and input and destroys the player's pawn. Use their
  campaign child classes, which implement the RL Environment interface and replace `BeginPlay`
  (see *Environment* above). They ran without a window on Windows, in PIE and in packaged Linux
  games (WSL and Docker). To use them in a packaged game, add their folder to the cook in your
  project's packaging settings.
