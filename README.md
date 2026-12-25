# Native Deep RL for Unreal Engine

[Version française](Docs/French/README.md)

Train and run reinforcement-learning agents inside Unreal Engine, from Blueprint. The neural
networks, optimizers, replay memories and learning algorithms are written in C++ and run on the
CPU. No Python, PyTorch or TensorFlow is needed.

![A SAC policy trained by the plugin keeps the pole upright in the swing-up demo](Docs/Images/cartpole_swingup_sac.png)

*The swing-up demo: a SAC policy trained by the plugin raised the pole and keeps it balanced.*

This is a **beta**. The plugin is free and open source, under the [MIT License](LICENSE.txt).

## Learning algorithms

| Algorithm | Action space | Implementation |
| --- | --- | --- |
| DQN | Discrete | Optional Double DQN, Dueling, Noisy Networks, n-step returns, prioritized replay and C51 distributional values. All six together make Rainbow |
| DDPG | Bounded continuous | Deterministic actor and Q critic, replay, exploration noise |
| TD3 | Bounded continuous | Twin critics, target policy smoothing and delayed actor updates |
| SAC | Bounded continuous | Squashed Gaussian policy, twin critics and optional automatic entropy tuning |
| PPO | Bounded continuous | Clipped on-policy updates, diagonal Gaussian policy and GAE |

Networks are dense multilayer perceptrons. [Algorithm configuration](Docs/UserGuide/Algorithms.md)
lists the defaults and the settings that worked in our studies. Results depend on observations,
rewards, action spaces and training budgets: an algorithm being available does not guarantee that
it solves your environment.

## Install

You need **Unreal Engine 5.6, 5.7, 5.8 or 5.9** on Windows. Neither way below contains trained
models.

### Compiled ZIP

This is the simplest way. The editor needs no compiler, even in a Blueprint-only project.

1. Close the editor.
2. Download the ZIP of your engine version from the
   [releases](https://github.com/Genialmanos/NativeDeepRL/releases).
3. Extract it in your project's `Plugins` folder, to get `<YourProject>/Plugins/NativeDeepRL`.
   Create the `Plugins` folder if it does not exist.
4. Open the project and enable **Native Deep RL** in **Edit > Plugins** if it is not already.

Packaging a game always needs the C++ toolchain, and a Blueprint-only project needs one more step:
see [Packaged games](Docs/UserGuide/QuickStart.md#packaged-games).

### Source code

Choose this way to change the plugin or to follow its development. You need a **C++ project** and the
[C++ toolchain](https://dev.epicgames.com/documentation/en-us/unreal-engine/setting-up-visual-studio-development-environment-for-cplusplus-projects-in-unreal-engine)
of your engine version.

1. Close the editor.
2. Put this repository in your project's `Plugins` folder:

   ```text
   cd <YourProject>/Plugins
   git clone https://github.com/Genialmanos/NativeDeepRL.git
   ```

   Keep all folders together, `Config` included.
3. Regenerate the project files and build your project's editor target.
4. Open the project and enable **Native Deep RL** in **Edit > Plugins** if it is not already.

## Try the demos

Turn on **Show Plugin Content** in the Content Browser settings, then open a map in
`Deep_Learning_and_Reinforcement_Learning Content/Demo_Plugin/Maps`:

| Map | What it shows |
| --- | --- |
| `Map_Labyrinth` | A DQN agent learns to reach a bonus in a grid world. Press **Play**: training starts by itself |
| `Map_CartPole` | Keep a pole upright on a moving cart, with DDPG, TD3, SAC, PPO or DQN |
| `Map_CartPoleSwingUp` | Swing the pole up from the bottom, then keep it balanced |
| `Menu` | Choose a map, an algorithm and a budget, save presets, run campaigns. Needs one [project setting](Docs/UserGuide/QuickStart.md#project-settings) |

The [quick start](Docs/UserGuide/QuickStart.md) explains training, evaluation, saving and loading.

## Compatibility

| Engine and platform | Status |
| --- | --- |
| Unreal Engine 5.6 to 5.9, Windows | Checked with 5.6.1, 5.7.4, 5.8.2 and 5.9.0: editor, Development and Shipping builds, packaged games |
| Unreal Engine 5.8, Linux | Checked with 5.8.2: packaged game only. The Linux editor was not tried |
| Older engine versions | Not supported, and not planned for now. Open an [issue](https://github.com/Genialmanos/NativeDeepRL/issues) if you need one |
| macOS, consoles, mobile | Not supported |

[Compatibility](COMPATIBILITY.md) lists the checks, their limits and the version policy.

## Documentation

- [Quick start](Docs/UserGuide/QuickStart.md): installation, project settings and demos.
- [Blueprint integration](Docs/UserGuide/BlueprintIntegration.md): connect your own environment.
- [Algorithm configuration](Docs/UserGuide/Algorithms.md): defaults, exploration, replay and rollouts.
- [Persistence](Docs/UserGuide/Persistence.md): save and load agents, and what is not restored.
- [Campaigns](Docs/UserGuide/Campaigns.md): run lists of experiments, also without a window.
- [Examples](Docs/UserGuide/Examples.md), [limitations](Docs/UserGuide/Limitations.md) and
  [support](Docs/UserGuide/Support.md).
- [All documents](Docs/README.md), with the mathematics of each algorithm and the results of the
  Grid World and cart-pole studies.

## Contribute

Bug reports, questions and pull requests are welcome. [Contributing](CONTRIBUTING.md) explains how
to build and test the plugin. The [changelog](CHANGELOG.md) lists the changes of each version.

## License

The original code and assets are under the [MIT License](LICENSE.txt), copyright 2026 Génialmanos.
Keep its notice when you redistribute them. The cart-pole dynamics follow the formulation of
Gymnasium, whose license is in the [third-party notices](THIRD_PARTY_NOTICES.md). Unreal Engine
keeps its own license.
