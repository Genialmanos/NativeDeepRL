# Compatibility

## Supported versions

| Plugin version | Unreal Engine | Platforms |
| --- | --- | --- |
| 1.0.0 | 5.6, 5.7, 5.8 and 5.9 (checked with 5.6.1, 5.7.4, 5.8.2 and 5.9.0) | Windows (Win64); Linux x86_64 for packaged games, checked with 5.8.2 only |
| 1.0.0-beta.1 | 5.6, 5.7, 5.8 and 5.9 (checked with 5.6.1, 5.7.4, 5.8.2 and 5.9.0) | Windows (Win64); Linux x86_64 for packaged games, checked with 5.8.2 only |

Both modules declare the platforms Win64 and Linux. Unreal does not build the plugin's code for
other platforms. The same source code and the same assets serve every supported engine version. The
assets are saved with 5.6, the oldest one, because an asset does not open in an engine older than
the one that saved it. Older versions are not planned for now: open an
[issue](https://github.com/Genialmanos/NativeDeepRL/issues) if you need one.

## What was checked

Unless a line names other versions, these checks were made with Unreal Engine 5.8.2, MSVC 14.44
and Windows SDK 10.0.22621.0. The ones before 13 December 2026 were made in the author's
development project, before this repository existed. Each line is valid for the state of the plugin
at its date.

| Date | Check | Result |
| --- | --- | --- |
| 26 December 2026 | Compiled ZIPs of 1.0.0, one for each of 5.6.1, 5.7.4, 5.8.2 and 5.9.0, each extracted in two new projects on Windows | Blueprint-only project: the editor compiles nothing; 214 tests, 0 failed. C++ project that calls the plugin: editor build, packaged game (Development) and one campaign of four short runs completed |
| 26 December 2026 | 1.0.0 installed in the engine, for each of 5.7.4, 5.8.2 and 5.9.0, and used by an empty Blueprint-only project | 214 tests, 0 failed; the four demo maps play in the editor |
| 26 December 2026 | `RunUAT BuildPlugin` of 1.0.0 (editor, Development, Shipping): Windows with each of the four versions, and Linux games with 5.8.2 | No error, no compiler warning |
| 25 December 2026 | Compiled ZIPs of 1.0.0-beta.1, one for each of 5.6.1, 5.7.4, 5.8.2 and 5.9.0, each extracted in two new projects on Windows | Blueprint-only project: the editor compiles nothing; 214 tests, 0 failed. C++ project that calls the plugin: editor build, packaged game (Development) and one campaign of four short runs completed |
| 25 December 2026 | This repository in new C++ projects on Windows, one for each of 5.6.1, 5.7.4, 5.8.2 and 5.9.0: editor build, automation tests, and the four demo maps played in the editor | The same source code in every version, no compiler warning in the plugin. In each version: 214 tests, 0 failed, and the agents train |
| 25 December 2026 | `RunUAT BuildPlugin` for Windows (editor, Development, Shipping) with each of the four versions | No error, no warning |
| 25 December 2026 | Packaged Windows games (Development) made with each of the four versions, without a window: one campaign of four short runs (SAC, DQN, PPO, TD3) | Completed; the scores and the saved networks are identical in the four versions |
| 25 December 2026 | Assets saved with 5.6.1 opened by 5.8.2 and compared with the former 5.8 files | Same graphs, properties, tables and maps. Only the import paths of six icons were removed on purpose |
| 13 December 2026 | This repository in a new C++ project on Windows: editor build and automation tests | 214 tests, 0 failed. Three were skipped because they need tables of the author's project |
| 10 December 2026 | `RunUAT BuildPlugin`: Windows editor and games (Development, Shipping), Linux games (Development, Shipping) | No error, no warning |
| 10 December 2026 | Packaged Windows games (Development and Shipping), without a window: three short campaigns | Completed; same results as the earlier packages |
| 10 December 2026 | Packaged Linux game (Development), run in WSL Ubuntu 24.04: the same campaigns | Completed, with the same numbers of episodes and steps; the decimals differ from Windows |
| 10 December 2026 | Plugin installed in the engine, used by a Blueprint-only project without any setting | `Map_Labyrinth` trains in the editor and in the packaged game; the menu is shown; 0 failed tests |
| 4 December 2026 | Plugin alone in a new C++ project | The four maps load without a map error; the cart-pole maps and the menu play in the editor; the packaged game runs |
| 17 November 2026 | Campaigns in Linux containers, four at a time | Completed, with the same numbers as WSL. The processes crashed while closing, after writing every result (exit code 139) |

Not checked: the Linux editor, Linux with an engine other than 5.8.2, the other patch versions of
each engine, and any other platform.

## Reproducibility

The same settings and seeds give the same results with the same build. Results can differ between
Windows and Linux, between Development and Shipping, and between the editor and a packaged game:
small floating-point differences grow during training. Compare runs made with one kind of build.

## Saved models

| File | Written version | Versions that load |
| --- | --- | --- |
| Network | 7 | 1 to 7 |
| Replay memory | DRLX 1 | 1 only |

Files saved with a development build from before 24 October 2026 load without their replay memory.
[Persistence](Docs/UserGuide/Persistence.md) gives the versions of each agent's files and what a
loaded agent does not restore. Keep the plugin version, the settings and the observation layout
together with a model.

The network interfaces, the file containers, the policy objects and the native campaigns are
marked **Experimental**: they can change in a minor version.

## Version policy

- Versions follow `major.minor.patch`. A beta adds a suffix, for example `1.1.0-beta.1`. The
  descriptor's `Version` number increases with each release.
- During a beta, anything can change between two versions. The changelog says what breaks.
- From 1.0.0: a patch fixes, a minor version adds, and only a major version breaks the Blueprint
  nodes, structures and file formats that are not marked Experimental.
- Each release names the engine versions it was checked with, and provides one ZIP per engine
  version.
- Renamed C++ types and assets keep redirects, so that existing projects still load.
