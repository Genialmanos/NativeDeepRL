# Seeded dynamic grid-map generation

Updated 14 August 2026.

## Implemented route

`Map_Manager.Type_and_color_tiles` calls the data-only native node:

```text
Build Seeded Opposite Corner Map Data
```

The native function generates tile codes only. Blueprint remains responsible for tile
actors, colors, Spawn/Bonus references, agent placement and configuration storage.

The generator supports independent rectangular dimensions and does not discover or
mutate any UObject.

## Configuration validation

Call the pure native node below from `Widget_menu.Validate_form`:

```text
Validate Grid Map Configuration
```

Inputs:

- `Map Width` and `Map Height`, each at least 3;
- `Lava Count`;
- `Wall Count`;
- `Bonus Count`, at least 1.

The function applies the generator's exact permanent-configuration rules. A rejected
configuration cannot be fixed by changing its seed and should never reach runtime.

## Generation contract

Inputs:

| Pin | Meaning |
|---|---|
| `Map Width` | Column count |
| `Map Height` | Row count |
| `Lava Count` | Lava tiles outside protected zones |
| `Wall Count` | Wall tiles outside protected zones |
| `Bonus Count` | Total bonuses; primary Bonus is protected |
| `Seed` | Complete deterministic random-stream state |

Outputs:

| Pin | Meaning |
|---|---|
| `Return Value` | True only for a solvable layout |
| `Out Tile Type Codes` | Row-major tile codes |
| `Out Next Seed` | Stream state after accepted generation |
| `Out Attempts Used` | Candidates evaluated, maximum 1,000 |
| `Out Error` | Explicit validation/generation error |

Tile codes are part of the Blueprint enum contract:

```text
0 Empty
1 Lava
2 Bonus
3 Wall
4 Spawn
```

Array ordering is:

```text
Index = Y * MapWidth + X
```

Reordering `ETileType` without updating the conversion/test would silently corrupt maps.

## Candidate rules

For each deterministic candidate, the generator:

1. selects one protected 2×2 corner zone;
2. selects the opposite protected zone;
3. places Spawn in the first and the primary Bonus in the second;
4. reserves both zones;
5. scatters Lava, Wall and additional Bonus tiles outside the reserved union;
6. runs a four-direction BFS where Wall and Lava are blocked;
7. accepts only a safe Spawn-to-primary-Bonus path.

Rejected candidates are never applied to Blueprint actors. A successful call returns a
solvable map by construction.

## Permanent and transient failures

Two failure categories must remain distinct:

1. `Validate Grid Map Configuration` rejects a permanently impossible tile budget.
2. A valid configuration can still exhaust 1,000 deterministic candidates for a
   particular seed.

On generation failure, `Out Next Seed` remains equal to the input `Seed`. Retrying with
that value repeats the same 1,000 candidates forever.

The implemented runtime policy is:

```text
first transient failure
  -> display/log Out Error
  -> deliberately change the seed
  -> retry Type_and_color_tiles

second transient failure
  -> stop initialization/run explicitly
  -> do not set Initialized? true
  -> do not continue on the previous map
```

## Blueprint application

Before modifying actors, validate:

```text
Length(MapData) == MapWidth * MapHeight
Length(Spawned_tiles) == Length(MapData)
```

Apply each tile using the explicit row-major index, reset visit state, update Spawn and
Bonus references, then place the agent only after the complete array is applied.

Advance the stored environment seed only after successful application. A failed or
partially applied map must not mutate the active seed/configuration.

## Determinism

```text
same dimensions and tile counts
+ same input seed
+ same call order
= same map, attempts and next-seed sequence
```

Observation size is independent from map dimensions:

```text
(2 * ViewRadius + 1)^2 * 4 + 2
```

The active Blueprint obtains this value from `Map_Manager.Get_observation_size()`.

## Validation status

### September 2026 geometry and benchmark extension

Grid width and height now initialize before tile creation. Manager-owned tiles and
four calculated perimeter actors rebuild explicitly when dimensions change; camera,
bonus coordinates and distance normalization follow the current rectangle. Native
dynamic generation and its stored next-seed convention remain in use. Post-evaluation
hard-map suites snapshot and restore the manager configuration before training resumes.
See [Hard-map evaluation](HARD_MAP_EVALUATION.md).

### Earlier generator validation

The dedicated native tests cover rectangular grids, tile budgets, exact tile counts,
BFS solvability, deterministic reproduction, continuation from `Out Next Seed`, failure
behavior and the Blueprint route to the data-only generator.

Runtime tests also verified valid launch, menu rejection of an impossible configuration,
transient retry and explicit second-failure abort behavior.
