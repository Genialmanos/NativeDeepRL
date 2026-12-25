# Hard-map evaluation and resizable Grid World

After each evaluation, the Grid World demo can also play every curated map once. This page
describes this benchmark, the curated maps and the grid dimensions.

## Enable or disable the benchmark

Open `BP_GridDQLRunner` and find **Evaluate hard maps** (`Evaluate_hard_maps`) in
the **Hard Map Evaluation** category of Class Defaults or the placed runner's
Details. It defaults to true and is instance editable. No menu control is needed.

Each existing intermediate or final evaluation is followed by one episode per
validated hard map. The suite uses the existing Tick machinery, terminal rules and
`Common.Max_steps_per_episode`. A nonpositive limit fails explicitly. Disabling
the Boolean follows the ordinary evaluation completion path and writes no benchmark rows.

The runner keeps native evaluation mode enabled throughout both phases. Its
`Testing?` branch skips replay insertion, training and epsilon updates. Training
n-step queues are closed before an evaluation interrupts an episode. Evaluation
action selection does not consume epsilon-exploration RNG. The network, optimizer,
observation channel order and view radius are retained.

The suite snapshots ordinary evaluation metrics, pending continuation, manager
configuration, dimensions, map mode and selected map. It accumulates every step
reward separately. Intermediate completion restores the environment and resumes
training once; final completion restores a populated environment and saves/finalizes
once. Suite time and counters are excluded from training budgets and ordinary scores.
Relevant score-widget buttons ignore clicks while the suite is active.

## Customize curated maps

Edit `Demo_Plugin/Table/DT_HardMaps`, using the existing `ST_MapTileRow` schema.

Each table row is one tile:

| Field | Contract |
| --- | --- |
| MapNumber | Shared numeric identity for all tiles of one map; gaps are supported |
| MapId | Nonempty readable identity, consistent within one map and unique across numbers |
| X, Y | Complete zero-based rectangular coordinates |
| TileIndex | Exactly `Y * width + X`, with no duplicates |
| TileType | 0 Empty, 1 Lava, 2 Bonus, 3 Wall, 4 Spawn |

Width and height are derived independently from maximum X and Y plus one.
Each map requires exactly one Spawn and one primary Bonus: the current environment
has one bonus reference/direction, so multiple bonuses are rejected explicitly.
Missing cells, duplicate coordinates/indices, unsupported types and inconsistent
identities are errors. Row names and table iteration order are irrelevant.

The suite copies and numerically sorts all layouts at evaluation completion and
writes their fingerprints and snapshot. Editing the table cannot change a suite
halfway through. More or fewer than ten maps and noncontiguous numbers are supported.
Invalid groups remain in the expected-map denominator and receive failed results;
empty/invalid input cannot score stale geometry. A completely removed map cannot be
inferred from a table; compare the recorded snapshot and denominator between runs.

The in-game **Hard map size** selector offers **5x5** (ten maps, numbers 1–10) and
**10x10** (twenty maps, numbers 1–20). Choose **Map number**, then **Apply hard map**.
The number choices come from validated table layouts. **Random** chooses an available
map on each reset; the label reports the actual number, ID and dimensions. Switching
size keeps a number valid in both datasets, otherwise restores that size's previous
valid choice or its first map. Applying a selection resets the episode and rebuilds
geometry without replacing the learner or changing observation radius.

Manual selection reads `Map_Manager.ManualHardMapTable`: `Table/DT_HardMaps_5x5` holds
the 5x5 maps and `Table/DT_HardMaps` the 10x10 maps. The automatic benchmark still snapshots
the original `DT_HardMaps`, independently of the manual choice. Benchmark restoration
returns to the previous manual size and number. No curated 20x20 dataset is included.

The score widget also provides **Pause / Resume**, **Stop**, and a model-prefix field
for **Save model / Load model**. Pause preserves the episode and learner. Stop retains
the learner; Resume after Stop starts a new episode. Load creates a candidate using
the current run settings, checks the saved model and network dimensions, and replaces
the learner only on success. It remains stopped after loading. Prefixes are relative
to `Saved/Models`, without extensions. Interactive actions are disabled during ordinary
evaluation, hard-map suites and campaign ownership. Training and exploration remain
separate controls; exploitation alone does not freeze learning.

## Grid dimensions and geometry

Set **Map width** and **Map height** independently in the experiment menu, or edit
`Direct_launch_config.Discrete_env` on the runner for direct level launch. Keep a
valid obstacle budget and a positive episode step limit. Menu pending configuration
continues to take priority over direct-launch defaults.

Manager BeginPlay creates the existing agent actor but does not create default-sized
tiles. The runner supplies configuration, width, height and radius before explicit
geometry initialization. Rebuilds destroy only manager-owned tiles and borders,
clear stale references and visits, and verify exactly `width * height` valid tiles
plus four valid borders before stepping can resume. Resizing preserves the native agent.

Tile centers remain `(X * 120, Y * 120, 0)` and indices remain `Y * width + X`.
The manager's actor Z is not used as a new tile origin. Bonus coordinates use tile
spacing, matching actor movement. Logical bounds are checked before array access.
Four calculated `Border_wall` actors use the inspected cube bounds and place their
inner faces 10 units beyond the logical grid edges, with closed corners. With 120-unit
spacing and 100-unit tile meshes, the visible tile-to-wall gap is 20 units, matching
the visible gap between adjacent tiles. Inner faces are at -70 and `(size - 0.5) * 120 + 10`
on each axis. Logical bounds and actor movement remain unchanged. Border actors are separate
from playable cells. Camera framing uses both dimensions and the current viewport
aspect ratio. Manhattan distance normalization is `max(1, width + height - 2)`.

The original fixed 5x5 layout remains available. Other fixed sizes use an empty
rectangle with opposite-corner spawn and bonus. Dynamic generation keeps its native
seeded generator. Hard layouts always use their recorded dimensions: training 7x9
therefore changes to a hard layout's recorded size and returns to 7x9. The shipped
automatic suite currently contains twenty 10x10 maps.

## Results and failures

Files are separate from ordinary experiment scores and model names:

```text
Saved/Logs/HardMapEvaluation/<safe-run-name>_<GUID>.csv
Saved/Logs/HardMapEvaluation/<identity>.suites.csv
Saved/Logs/HardMapEvaluation/<identity>_<Intermediate|Final>_<index>.snapshot.csv
```

Schema version 1 includes campaign/run identity, model path and actual file-existence
flag, in-memory checkpoint identity, agent seed, checkpoint kind/index, training
steps/episodes, map identity/fingerprints, dimensions/radius/limit, terminal outcome,
step count, accumulated reward, status and error. `Bonus` determines a win; reward
sign does not. `Frames` must occur exactly at the configured limit.

The model path follows the existing agent convention: relative to `Saved/Models`,
with `.bin` normalized for existence checking. The in-memory checkpoint identity
does not claim that a distinct checkpoint file has been saved.

The summary records expected maps, completed maps, wins, wins/expected maps and
completion status. Identical write retries are idempotent; conflicting duplicate
rows, changed snapshots/context and partial CSV tails fail explicitly. Write failures
stop the runner and prevent premature campaign completion. Invalid layouts produce
failed/incomplete benchmark status rather than a successful reduced-denominator score.
