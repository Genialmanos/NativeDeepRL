# Persistence and reproducibility

This page lists the files of each agent and what a load restores. A saved agent is not a saved
Unreal world or a complete experiment.

## Prefixes and locations

Use a prefix relative to the host project's `Saved/Models/`, for example
`MyExperiment/SAC_Seed1111/Agent`. For the continuous runner, enter that prefix in
`ModelPath`, without algorithm suffixes. A blank prefix generates a unique
`ContinuousRL/<guid>/Agent` according to its integration report. For Grid World,
`Common.Model_path` supplies the file and the runner calls `Save_model` at the end of
training, which uses native `SaveAgent`. When `Model_path` is empty (a direct launch, or a
menu run without a model address), `Save_model` uses `<Run_name>.bin`, for example
`Direct_launch.bin`. A configured path alone never creates a checkpoint.

Every native save and load resolves its path through one shared path policy.
A path must stay under `Saved/Models/`: absolute paths, drive letters (`C:`),
UNC paths, a leading `/` or `\`, a `:` anywhere, any `..` segment, reserved
Windows device names (`CON`, `NUL`, `COM1`, ...), segments that end with a dot
or a space, and a file name with nothing before its extension (`.bin`, `Runs/.bin`)
are refused. An empty name is therefore refused instead of writing
`Saved/Models/.bin`. `\` is accepted as a separator. A refused path makes the
call return false and log an error; nothing is written or read. This is a
behavior change: a prefix that previously escaped `Saved/Models/` (for example
`../Other/Agent`) is now refused. Agents validate the prefix you pass, then append
their suffixes. A DQN load refused for its path leaves the agent untouched; SAC
and TD3 still mark themselves uninitialized before validating, as before.

Saving explicitly to the same prefix replaces files. Give new runs distinct
prefixes and check the Boolean result. Pause/reset/PIE Stop are not save operations.
Directories are created as needed. The game must be allowed to write to its `Saved` folder.

## Checkpoint file sets

For a prefix `P`, retain all files in the row together:

| Algorithm | Canonical files under `Saved/Models/` |
| --- | --- |
| DQN / Rainbow | `P.bin`, `P.bin.replay` |
| DDPG | `P.actor`, `P.critic`, `P.ddpg` |
| TD3 | `P.actor`, `P.critic`, `P.ddpg`, `P.critic2`, `P.td3` |
| SAC | `P.sac.actor`, `P.sac.critic1`, `P.sac.critic2`, `P.sac` |
| PPO | `P.ppo.actor`, `P.ppo.value`, `P.ppo` |

DQN appends `.bin` when missing; its replay sidecar follows that normalized name.
It can try an older extensionless model file as a fallback. The other agent APIs
append their suffixes directly. Do not add `.bin` to their files. Never mix networks
and sidecars from different generations or algorithms. For PPO recovery, preserve
a surviving complete `.bak` set until the canonical checkpoint has been verified.

This repository contains no trained model. The model prefixes in the studies name files that were
not published. If someone gives you a model, ask for its complete file set, the plugin version,
the configuration and the observation and action description. Copy it under `Saved/Models/` with
its relative prefix intact and select the matching adapter before loading.

## What loading restores

Network format 7 stores dense architecture/activations, parameters, optimizer
state and step counters, gradient-stabilization settings, initialization metadata
and applicable Dueling/Noisy/distributional head data, the same content as format
6, in a chunked container: a `DRLN` header with a network kind, then chunks that
each carry a type code, a Required flag, a length and a CRC-32. A file with a bad
CRC, a truncated or oversized length, a duplicate or missing mandatory chunk, an
unknown Required chunk or an unknown network kind is refused; an unknown Optional
chunk is skipped. The same network always produces the same bytes. Files of formats
1 to 6 still load and are written back as format 7 when saved; plugin builds from
before format 7 cannot read format-7 files. Earlier accepted formats do not
necessarily contain every newer field. The layout is documented in
`Public/IO/RLCheckpointFormat.h`.

| Algorithm | Agent state restored | Important omissions or behavior |
| --- | --- | --- |
| DQN | Online Q network and optimizer; structural Rainbow flags from the network; sidecar epsilon, training/interval/episode counters, current PER beta and the replay memory (steps with episode ids and flags, final observations, PER priorities) when present | Initialize before load. Target weights are synchronized from online Q, rather than restoring their previous lag. Agent hyperparameters and configured replay capacity are retained. n-step windows are computed when a batch is sampled, so nothing about them is saved; stochastic stream states are not restored. Load returns to training mode. |
| DDPG | Online actor/critic and optimizers; dimensions, bounds, optimizer choice, learning rates, gamma, tau, minibatch/capacity/warmup, behavior noise, the replay memory, training counter and evaluation flag | Target actor/critic are reconstructed from online networks. Random streams and environment state are not serialized. |
| TD3 | DDPG state plus second critic/optimizer, target policy noise, clipping and delay | Second target critic is also reconstructed from its online critic; stochastic streams are not restored. |
| SAC | Online actor/twin critics and optimizers; dimensions/bounds, learning settings, the replay memory, training counter, entropy settings, log-alpha and its optimizer state, log-std bounds and evaluation flag | Target critics are reconstructed from online critics; stochastic streams are not restored. |
| PPO | Actor/value networks and optimizers; dimensions/bounds, PPO and numerical settings, base seed/seeded mode, current policy/shuffle streams, update counter/metrics, evaluation flag and the in-progress rollout (a DRLX container) | Does not save world state, runner counters, reset RNG or an action selected but not yet recorded. Save rejects a pending policy selection. |

DQN's `bRequireReplayOnLoad` defaults to false. Without a sidecar it may report
success for a model-only load; that is not a full training-state restoration. With
the flag enabled, a missing sidecar fails, and so does a sidecar written by the
earlier replay code (see [Replay container and legacy sidecars](#replay-container-and-legacy-sidecars)).
An invalid existing sidecar fails. If stored capacity differs, replay loading
retains the configured capacity and loads the most recent steps that fit. Configure nonstructural settings (Double,
PER, n-step, gamma, rates, clipping and cadence) to match the original experiment.

A single network file is handled transactionally. `UNeuralNetwork::SaveModel`
writes `<file>.tmp`, checks its size and only then replaces the target, so a failed
save leaves the previous file in place (a crash during the final replace step can
leave only the complete `.tmp` file; `LoadModel` then falls back to that `.tmp` when the
target is missing, with a warning, and validates it like any other file, so a truncated one
is refused). `UNeuralNetwork::LoadModel` parses and
validates the whole file, including every count against the bytes that remain,
before it changes the network, so any failure leaves the network exactly as it was.
Files with a non-finite weight, bias or noisy sigma, or an unknown activation code,
are now refused.

These guarantees cover one network file, not an agent's complete file set.
Do not assume every native agent loader preserves an existing agent on failure. DQN
can already have replaced its network when sidecar loading fails, and SAC invalidates
initialization before attempting a load. The documented host adapters load a
candidate object, validate dimensions and bounds, and only then replace their live
reference. Preserve that pattern for custom adapters. Native PPO loading is
transactional and validates the complete set before committing it.

## Replay container and legacy sidecars

Every agent keeps its replay memory (the PPO rollout included) in one shared experience
store and writes it, inside its own sidecar, as a `DRLX` container: a header (magic,
version, flags, chunk count) followed by chunks that each carry a four-character code, a
Required flag, a length and a CRC-32. The chunks hold the layout, the counters, one column
each for observations, actions, rewards, flags, episode ids, step indices and extra
channels, the final observations of steps that ended an episode, the pending next
observation of a running episode and, when prioritized replay was used, the priority
leaves. Loading parses and validates the whole container into a candidate (every count
against the remaining bytes, finite values, flag and episode consistency) and replaces the
live memory only when it is valid, so a truncated or bit-flipped container is refused and
the agent's replay is left as it was. The layout is documented in
`Public/Experience/RLExperienceStore.h`.

Sidecars written before the experience store (DQN versions 1 and 2, DDPG, TD3 and SAC
version 1, PPO version 2) hold a replay in the old per-transition format, which is no longer
read. Loading such a sidecar still succeeds: the network files load, the settings and
counters stored in the sidecar header are applied, the replay memory (or rollout) restarts
empty, and a warning says "legacy replay ignored". DQN with `bRequireReplayOnLoad` enabled
refuses a legacy sidecar like an invalid one. DDPG, TD3, SAC and PPO have no such flag, and
their sidecars also carry the agent settings, so they always load with an empty replay.
There is no migration: re-collect experience, or keep the old build for old runs.

## Playback versus training continuation

Deterministic policy playback means the loaded policy chooses the same actions
for the same observations in evaluation mode. Full deterministic trajectories
also need the same environment dynamics, timestep, initial states, observation
encoding and action mapping. Historical cart-pole studies reported matching
trajectories after loading.

Exact stochastic training continuation additionally needs target lag, pending
experience, all RNG streams, optimizer/memory state, world state and the exact
call schedule. DQN, DDPG, TD3 and SAC do not serialize all of these. Their saves
support useful resumption, not an exact continuation guarantee.

PPO v3 preserves its seeded policy and shuffle streams and complete collected
rollout, so native agent continuation can reproduce its training sequence under
the same inputs and call order. That does not restore an Unreal session. Save
after recording the selected action, then separately preserve the environment,
reset stream, runner phase/counters and external inputs if exact experiment
continuation is required. Unseeded engine-global randomness is not serialized.

After loading, explicitly select training or evaluation. For DQN, call
`SetEvaluationMode(true)` after load to freeze learning and NoisyNet noise. For all
agents, the runner should omit recording/updates during evaluation. Do not infer
the desired playback mode from a checkpoint's stored evaluation flag.

## Seeds and format versions

Call `SetRandomSeed` before initialization. It controls native initialization and
agent-owned random streams, with derived streams for separate numerical roles.
Environment reset/map seeds are separate. Extra training selections or changed
update schedules may consume randomness differently. A seed alone is insufficient
to reproduce a result across configurations, engines or hardware.

| Format | Current writer | Loader scope inspected |
| --- | --- | --- |
| `UNeuralNetwork` | 7 | Versions 1..7 (format 6 checked against files written before format 7 existed) |
| DQN training sidecar | 3 | Versions 1..3; the replay of versions 1 and 2 is ignored with a warning |
| Replay memory (all agents) | DRLX 1 | Version 1 only |
| DDPG sidecar (`.ddpg`, also used by TD3) | 2 | Versions 1..2; the replay of version 1 is ignored with a warning |
| TD3 extra sidecar (`.td3`) | 1 | Version 1 (it holds no replay) |
| SAC sidecar | 2 | Versions 1..2; the replay of version 1 is ignored with a warning |
| PPO sidecar | 3 | Versions 2..3; the rollout of version 2 is ignored with a warning; unknown versions rejected |

Version acceptance is not an independently verified compatibility matrix for
every historical file. PPO v2 and v3 fingerprint the networks and checksum the sidecar;
saving stages and validates a complete temporary set and uses a validated backup
for recovery. Do not extrapolate that transaction behavior to other agents.
No automatic checkpoint migration, cross-engine/cross-platform bitwise guarantee
or backend-neutral tensor format is promised. See [Compatibility](../../COMPATIBILITY.md).

## Preserve an experiment

Archive the complete checkpoint set alongside:

- Plugin revision/commit and a record of any local changes, descriptor version and UE version.
- All native/adapter settings, network shapes/activations and observation/action/reward definitions.
- Agent and environment seeds, reset/evaluation starts, timestep and stopping budgets.
- Training/update counts, checkpoint selection rule, logs, metrics and hardware information.
- Relevant preset/campaign snapshots, map layouts/fingerprints and a checksum manifest.

Typical host outputs are `Saved/Logs/`, `Saved/Logs/TrainingDiagnostics/`,
`Saved/Logs/HardMapEvaluation/`, `Saved/Models/`, `Saved/Presets/`,
`Saved/CampaignDefinitions/` and `Saved/Campaigns/`. `Saved/` is ignored by Git;
copy wanted outputs to backed-up storage yourself. A fresh clone contains none
of those historical results.

Campaign journal resume retains completed row/repeat/seed entries and restarts
an interrupted run from its beginning, using its definition snapshot. It is not
mid-episode model continuation. Keep `.definition.json`, `.progress.csv` and
final `.done.csv` journals with the corresponding logs/configuration. Campaign
repetitions start fresh agents according to the recorded menu implementation.
