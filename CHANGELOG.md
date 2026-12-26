# Changelog

Versions are described in [Compatibility](COMPATIBILITY.md#version-policy).

## 1.0.0 — December 2026

First version without the beta label, for Unreal Engine 5.6, 5.7, 5.8 and 5.9. From now on, versions
follow the rules of the [version policy](COMPATIBILITY.md#version-policy). The learning code and the
file formats are those of 1.0.0-beta.1: existing models still load.

- The built-in campaign of the menu starts again. The rows of `DT_RLCampaign` were out of date and were
  refused; they are now a short comparison of DQN and Rainbow in the Grid World, with three seeds each.
- French copies of the README and of the Grid World and cart-pole studies, in `Docs/French`.

## 1.0.0-beta.1 — December 2026

First public version, for Unreal Engine 5.6, 5.7, 5.8 and 5.9.

### Learning

- DQN with optional Double DQN, Dueling, Noisy Networks, n-step returns, prioritized replay and
  C51 distributional values.
- DDPG, TD3, SAC and continuous PPO, with bounded actions.
- Dense networks with SGD, Adam and RMSprop, written in C++ for the CPU.
- One replay memory shared by all agents, with save and load of networks, optimizers and replay.
- Seeded training: the same build, settings and seeds give the same run.

### Demos

- Grid World with fixed, random and curated maps, and an evaluation on curated maps.
- Cart-pole balance and cart-pole swing-up, with adjustable track, pole and force.
- A menu to choose a map, an algorithm and a budget, with presets and Grid World campaigns.
- A continuous runner and two Blueprint interfaces, to connect your own environment and agent.

### Campaigns (Experimental)

- Lists of experiments defined in JSON, trained and evaluated without a script, from Blueprint,
  the console or the command line, with resume after an interruption.

### Known limits

- The menu and its campaigns need the plugin's `GI_RL_Research` GameInstance in the project
  settings.
- On Windows, the exit code of a game started without a window is not reliable. The campaign's
  `outcome.json` file is.
- Three fields of the Grid World configuration have no effect. They are listed in
  [Limitations](Docs/UserGuide/Limitations.md).
