# Attribution and distribution boundaries

Original project contributions are covered by [LICENSE.txt](LICENSE.txt), MIT,
copyright 2026 Génialmanos. Preserve that file in source and binary
distributions. This notice does not relicense third-party code, assets, or tools.

## Unreal Engine

The plugin uses Unreal Engine modules and references engine assets. Unreal Engine,
Epic source notices, and engine content retain their own terms. Do not copy engine
source or engine content into a standalone plugin merely to make an asset dependency
resolve. Preserve existing copyright notices.

The six icon textures in the plugin's `Demo_Plugin/img` folder are original drawings,
made for this project on 4 December 2026 to replace icons of unknown origin. Their
SVG sources are in [Art/Icons](Art/Icons/README.md), and [LICENSE.txt](LICENSE.txt)
covers them.

## CartPole equations and reward references

`CartPoleDynamics.cpp` and `CartPoleSwingUpDynamics.cpp` follow the formulation of the
classic cart-pole equations in
[Gymnasium's cartpole.py](https://github.com/Farama-Foundation/Gymnasium/blob/main/gymnasium/envs/classic_control/cartpole.py),
which itself credits Rich Sutton et al. This plugin changes the action mapping and the
termination rules, makes three physical parameters configurable and uses another integrator
for the swing-up task. Gymnasium is distributed under this license:

```text
The MIT License

Copyright (c) 2016 OpenAI
Copyright (c) 2022 Farama Foundation

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in
all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
THE SOFTWARE.
```

The CartPole documentation also identifies the following reference material:

- [DeepMind dm_control cartpole.py](https://github.com/google-deepmind/dm_control/blob/main/dm_control/suite/cartpole.py)
  and [reward utilities](https://github.com/google-deepmind/dm_control/blob/main/dm_control/utils/rewards.py)
  for reward design. The reward profiles whose names start with `DeepMind` write the
  published formulas in C++ and Blueprint; no dm_control source file is included.
  dm_control is licensed under Apache-2.0.
- [Underactuated Robotics, LQR](https://underactuated.mit.edu/lqr.html) and
  [McAllister's thesis](https://mlg.eng.cam.ac.uk/pub/pdf/Mca16.pdf) for control/reward discussion.

These references do not establish that the Unreal task matches their benchmarks.
No third-party model weights, tokenizer, or pretrained checkpoint are distributed.

The plugin has no external machine-learning library and no third-party binary.
