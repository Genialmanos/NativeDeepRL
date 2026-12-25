# Documentation

The README and the studies also exist [in French](French/README.md).

## User guide

| Document | Content |
| --- | --- |
| [Quick start](UserGuide/QuickStart.md) | Installation, project settings, demos, first training |
| [Blueprint integration](UserGuide/BlueprintIntegration.md) | Interfaces, transition order, custom environments |
| [Algorithm configuration](UserGuide/Algorithms.md) | Defaults and measured settings of each algorithm |
| [Persistence](UserGuide/Persistence.md) | Files of each agent, what a load restores |
| [Campaigns](UserGuide/Campaigns.md) | Native campaigns: definition, command line, results |
| [Examples](UserGuide/Examples.md) | The demo maps and how they work |
| [Limitations](UserGuide/Limitations.md) | What the plugin does not do |
| [Support](UserGuide/Support.md) | Common problems and how to report one |

## How the algorithms work

The intuition, the mathematics and the implementation of each algorithm:
[DQN and Rainbow](DeepRL/Rainbow_DQL.md), [DDPG](DeepRL/DDPG.md), [TD3](DeepRL/TD3.md) and
[PPO](DeepRL/PPO.md). SAC has no page of its own yet; its settings are in
[Algorithm configuration](UserGuide/Algorithms.md#sac-defaults).

## How the demos work

- [Experiment menu](DeepRL/EXPERIMENT_MENU.md): settings, presets and Grid World campaigns.
- [Random Grid World maps](DeepRL/SEEDED_DYNAMIC_MAP.md) and
  [curated maps](DeepRL/HARD_MAP_EVALUATION.md).
- [Continuous runner](DeepRL/ContinuousRLRunner.md), [cart-pole balance](DeepRL/CartPoleEnvironment.md)
  and its [DQN adapter](DeepRL/CartPoleDQNAdapter.md).

## Studies

| Study | Question |
| --- | --- |
| [Grid World](DeepRL/research/GRID_WORLD_STUDY_REPORT.md) | Which Rainbow components and settings are worth their cost? |
| [Cart-pole balance](DeepRL/CartPoleRewardStudy.md) | Which reward suits DDPG, TD3, SAC and PPO? |
| [Cart-pole swing-up](DeepRL/CartPoleSwingUp.md) | Which algorithm solves the task, and with which settings? |
| [Additive reward](DeepRL/CartPoleAdditiveReward.md), [height-gated braking](DeepRL/CartPoleCaptureReward.md) | Does another swing-up reward help? |

Each study describes the plugin at its date. The tables of results are in
[DeepRL/research](DeepRL/research), one line per run or per checkpoint. The trained models, the step
traces and the scripts that drove the editor are not published: a model path in a study names a
file that you have to train yourself.
