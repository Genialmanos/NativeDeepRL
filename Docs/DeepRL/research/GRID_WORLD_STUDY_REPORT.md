# Grid World study: Rainbow DQN components, tuning and comparison

Status: 9 November 2026. Scope: the discrete agents of the plugin (plain DQN, NoisyNet, and the Rainbow
components) on the 10×10 Grid World, engine epoch 2. The continuous agents (DDPG, TD3, SAC, PPO) are covered by
the cart-pole studies in [`CartPoleRewardStudy.md`](../CartPoleRewardStudy.md) and are not part of this report.

This report is a self-contained summary of the study. Every completed run has one line in
[`runs_summary_epoch2.csv`](runs_summary_epoch2.csv) (1,134 runs) or [`runs_summary.csv`](runs_summary.csv)
(1,417 runs from the previous engine epoch).

## Summary

1. **With the same tuning effort for every agent, the Rainbow components are worth about 2 to 3 points of success at
   50,000 training steps and at most 1 point (not resolved) at 150,000 steps.** On five seeds never used for tuning,
   the tuned agents reach 97.78 % (R52, NoisyNet + C51 + PER), 97.34 % (R55, Rainbow without n-step), 96.24 %
   (NoisyNet) and 94.64 % (plain DQN) at 50,000 steps, and 98.36 %, 98.10 %, 97.30 % and 97.62 % at 150,000 steps.
2. **Most of the gap observed at the start came from the settings of the plain DQN, not from the algorithm.** With
   default settings the same seeds gave 95.48 % for R55 and 86.70 % for plain DQN (8.8 points). A smaller replay
   buffer, a wider hidden layer and a lower epsilon floor bring plain DQN to 94.64 %.
3. **NoisyNet, C51 and prioritised replay (PER) form the useful core of Rainbow.** Double DQN adds little and
   Dueling nothing measurable. Multi-step returns (n-step) are what holds the full Rainbow agent back: R55, which
   does not use them, beats full Rainbow by 6 points.
4. **The training budget matters more than the algorithm.** Tripling the steps adds 3.0 points to plain DQN and 0.6
   point to R52; the weaker an agent is at 50,000 steps, the more it gains.
5. **The reward design decided whether some agents could learn at all.** A dense visit cost that was thought to be
   dead code, and a step cost of −0.2, made multi-step agents and C51 collapse. These were found and removed
   before the comparison below.
6. **Limits:** five seeds (the exact paired test cannot go below p = 0.0625), one family of 10×10 maps, settings chosen at
   50,000 steps. The ranking is not claimed to hold on other tasks.

![Success of the four agents on five fresh seeds](figures/fig1_final_comparison.png)

*Figure 1. Success on 1,000 random grids, mean and standard deviation over five seeds that were never used for
tuning (6666, 7777, 8888, 9999, 101010). Default settings spread the agents over 8.8 points; tuned for 150,000
steps, the four agents are within 1.06 points.*

## 1. Purpose

The plugin offers a DQN agent with six combinable components: Double DQN, Dueling networks, NoisyNet, multi-step
returns, prioritised experience replay and C51 distributional values. With all six active the agent is Rainbow. The study
answers three questions that users will ask:

- Which components are worth their computation cost?
- Which settings matter, and what are sensible defaults?
- Is the comparison between agents fair, that is, does every agent receive the same tuning effort?

All learning is native C++; no Python or external deep-learning backend is involved.

## 2. Experimental setup

### Environment and measures

- **Task.** A 10×10 Grid World regenerated at random for every episode (17 lava tiles, 8 walls, a goal bonus), view
  radius 3, network 198-128-64-4 unless a width is stated, 50,000 training steps unless stated.
- **Reward (current build).** Dense visit cost off, lava −10, repeat-limit terminal −10, small bounded step cost.
- **Grid success.** Fraction of the final 1,000 evaluation episodes on random maps in which the agent reaches the
  goal.
- **Hard suite.** 20 fixed hand-designed maps, one episode per map per checkpoint. It is noisy (standard deviation
  between seeds 3.5 to 15.6 points); differences below roughly 10 points are not interpretable, and it is not used to
  rank agents.
- **Loops.** Fraction of episodes ending at the repeat limit; the dominant remaining failure.

### Agents

| Code | Agent | Components |
|---|---|---|
| R00 | Plain DQN | none, epsilon-greedy exploration |
| R04 | NoisyNet | NoisyNet (epsilon forced to 0) |
| R52 | NoisyNet + C51 + PER | NoisyNet, C51, prioritised replay |
| R55 | Rainbow without n-step | Double, Dueling, NoisyNet, PER, C51, 1-step targets |
| R63 | Full Rainbow | R55 plus multi-step returns (n = 2 or 3) |

Other codes (R01 Double, R08 n-step, R16 PER, R36, R37, R38, R53, R54) are intermediate combinations used in the
build-up and leave-one-out tests; the code encodes the active components as a bit mask.

### Statistics

Configurations are compared on the same seeds (paired). With five seeds the exact paired sign-flip test has a minimum
p of 0.0625 (0.25 with three seeds), so no single comparison can reach p < 0.05; the evidence is the consistency
of the sign across seeds and the size of the effect. Seeds 1111 to 5555 are used to tune, seeds 6666 to 101010 only
to confirm. Pooled p values across cells reuse the same seeds and are optimistic.

### Infrastructure

Campaigns ran headless on a Linux machine (Development build, four parallel shards). The experience store was
rewritten on 24 October 2026 (engine epoch 2); all agents were re-measured on the new engine, and the previous
results are kept as a separate ledger. Every campaign preset has a recorded SHA-256 and the build binary was
verified before each launch.

## 3. Method

Each stage asked one narrow question, changed one factor at a time, confirmed on fresh seeds, and corrected earlier
conclusions when a measurement contradicted them.

| Stage | Period (2026) | Runs | Question | Main result |
|---|---|---:|---|---|
| Full 2⁶ factorial on 5×5 and 10×10 | Sept. | 512 | Which of the six components help? | 5×5 saturated (plain DQN 98.3 %); 10×10: plain DQN 82.8 %, full Rainbow 18.5 % |
| Hyper-parameter pilot, then 10×10 factorial v2 | 9–11 Sept. | 410 | gamma, learning rate, network size, view radius | gamma 0.99 and lr 1e-3: +7.2 points; all multi-step agents at 0 % |
| Reward interventions | 13–26 Sept. | 450 | Why do multi-step agents and C51 collapse? | Step cost −0.2 and the dense visit cost; Rainbow 0 → 65.6 % once removed |
| Leave-one-out, n = 2, 150k (epoch 1) | 28 Sept.–2 Oct. | 45 | Which component limits Rainbow? | Multi-step (n = 3): R55 86.8 % against 65.6 % |
| Engine epoch 2 re-measurement | 24–25 Oct. | 125 | Do results survive the engine change? | Yes: 0.7 to 2.2 points difference, no regression |
| gamma × lr grid: plain DQN, then every agent | 25–31 Oct. | 509 | Compare each agent at its best (gamma, lr) | lr 1e-4 for all; R55 95.48 % on fresh seeds, ahead of all |
| R55 leave-one-out; build-up from NoisyNet | 31 Oct.–3 Nov. | 60 | Which components form the core? | NoisyNet + C51 + PER; Double small; Dueling none |
| Hyper-parameter screening (passes 1a, 1b) | 3–7 Nov. | 276 | Which settings move the result? | Replay, width, epsilon floor; budget; three inert fields |
| 5×5 transfer | 7 Nov. | 12 | Do the 10×10 settings transfer? | All agents saturate at 99.1–99.6 % |
| Pass 2: joint tuning, five seeds | 7 Nov. | 107 | Same tuning effort for every agent | Plain DQN to R55 gap 9.8 → 2.6 points |
| Pass 3: final comparison on fresh seeds | 7–9 Nov. | 45 | Final ranking at 50k and 150k steps | Section 4.6 |

## 4. Results

### 4.1 The reward design decided whether multi-step agents could learn

The first factorials (September) left every multi-step agent at 0 % at gamma 0.99, and C51 collapsed. Interventions on the
reward found why:

- **Step cost of −0.2:** dying in lava was worth more than wandering. Lowering it to −0.01 restored Double + C51 from
  40.7 % to 84.3 %.
- **Dense visit cost** (documented as dead code, in fact active, including on first visits): a slow failure cost more
  than an immediate death. Removing it took full Rainbow from 0 % to 65.6 % and the multi-step agent R08 from 2.1 % to
  36.0 %, while NoisyNet alone fell from 94.6 % to 83.5 %. No tested reward is best for every agent.
- **Bounded visit costs** (0.01 per visit, or 0.02 per revisit) behave like no cost.
- **Remaining failures** are mostly loops where a detour is needed and the goal is out of view; a better route was
  visible in 94 to 98 % of the looping states, so this is a policy failure and not an observation limit.

In the current reward build the plain DQN at the historical default (gamma 0.99, lr 1e-3) reaches only 68 to 71 % on
10×10, against 86.9 % at lr 1e-4. The conclusions about multi-step returns were drawn against that weak baseline, so gaps
between agents measured at that time are overstated, and some statements (for example "C51 is neutral or harmful") are
superseded below.

### 4.2 gamma and learning rate per agent

A grid of gamma (0.90, 0.95, 0.99) and learning rate (3e-4, 1e-4, 3e-5) was run for each agent, narrowed around the
best point with five seeds, then confirmed on fresh seeds. The learning rate 1e-4 is best for every agent, and the
historical default 1e-3 is poor for the simple agents. On fresh seeds R55 (95.48 %) was ahead of every other agent in
all five seeds (full Rainbow with n = 2 93.00, NoisyNet 89.40, plain DQN 86.70). For R52 the response is flat in gamma from
0.90 to 0.99 at lr 1e-4 (93.9 to 94.1 %).

### 4.3 Which components matter

Two independent measurements agree (three seeds, gamma 0.99).

![Component structure](figures/fig2_components.png)

*Figure 2. Left: points lost when one component is removed from R55. Right: success as components are added to
NoisyNet.*

- NoisyNet, C51 and PER form the core. Removing them from R55 costs 7.7, 4.5 and 2.5 points; at gamma 0.95 the
  losses are 1.3, 2.3 and 0.3.
- C51 and PER complement each other: +2.5 and +0.5 alone, +5.4 together.
- Double adds 1.0 to 1.8 points. Dueling adds at most 0.6 and is negative at gamma 0.95.
- With multi-step returns (n = 2), NoisyNet becomes essential (−9.67 points without it) and each other component
  costs 1.2 to 1.7 points. The multi-step returns, not one specific component, limit full Rainbow: 90.43 % against
  96.40 % for R55.

### 4.4 Network and replay settings

A one-factor-at-a-time screening (28 variants for R55 and R52, 22 for plain DQN, three seeds) showed that most
defaults are close to the optimum, with clear exceptions:

- **Help:** a smaller replay buffer (10,000 to 25,000 instead of 100,000, which a 50,000-step run never fills), a
  wider hidden layer (198-256-4), and for plain DQN an epsilon floor of 0.01.
- **Hurt:** updating the target network only every 4,000 steps (−4.6 to −7.3 points), a fourth hidden layer, NoisyNet
  sigma0 = 1.0, a minimum experience of 5,000.
- **No measurable effect:** batch size (batch 128 costs 3.9 times as much for nothing), C51 atoms and support, PER alpha
  and beta0.

**Three configuration fields have no effect in the campaign path:** `Train_every_n_steps` and
`Network_updates_per_step` (24 bit-identical runs) and `Gradient_clipping_val` for the C51 agents (it does act on plain
DQN). Wiring them or removing them from the configuration is an open decision; nothing was changed.

### 4.5 The same tuning effort for every agent (pass 2)

A five-seed factorial of replay buffer {10,000, 25,000, 100,000} × hidden layer {128-64, 256} (× epsilon floor
{0.05, 0.01} for plain DQN) was run for every agent, on seeds 1111 to 5555 (success %, mean of five seeds):

| Setting | Plain DQN | NoisyNet | R52 | R55 |
|---|---:|---:|---:|---:|
| Defaults (replay 100,000, layer 128-64, epsilon floor 0.05) | 86.40 | 90.70 | 94.26 | 96.18 |
| Replay 25,000 | 89.90 | 94.16 | 96.96 | **97.68** |
| Replay 10,000 | 90.06 | 94.90 | 96.86 | not run |
| Layer 256 | 91.20 | 91.16 | 96.36 | 97.22 |
| Replay 25,000 + layer 256 | 94.34 | 95.48 | **97.52** | 97.26 |
| Replay 10,000 + layer 256 | 92.56 | **96.32** | 96.94 | not run |
| Replay 10,000 + layer 256 + epsilon floor 0.01 | **95.12** | n/a | n/a | n/a |

![Tuning of the plain DQN](figures/fig3_plain_dqn_tuning.png)

*Figure 3. Plain DQN gains 8.7 points from three nearly additive settings. Dashed lines: tuned R52 and R55 on the
same seeds.*

The best configuration of each agent was chosen with a rule fixed before the data: the highest five-seed mean, unless a
combination within 0.5 point is at least 25 % cheaper. The choice is made on the seeds that give the means, so each
winner's advantage is optimistic; pass 3 re-measures it. The wide layer makes R52 twice as expensive (85 against 41
minutes per run) for 0.56 point over the replay change alone, and does not help R55.

### 4.6 Final comparison on fresh seeds (pass 3)

Each agent runs its pass 2 configuration (plain DQN: replay 10,000, layer 256, epsilon floor 0.01; NoisyNet: replay 10,000,
layer 256; R52: replay 25,000, layer 256; R55: replay 25,000) on five seeds never used for tuning, at 50,000 and 150,000
steps. Grid success (%), standard deviation between seeds in brackets, minutes per run:

| Agent | Defaults, 50k | Tuned, 50k | Tuned, 150k | Loops (150k) | Hard suite (150k) |
|---|---|---|---|---:|---:|
| R52 NoisyNet + C51 + PER | 95.44 (0.37), 40 min | **97.78** (0.43), 87 min | **98.36** (0.54), 265 min | 1.0 % | 87 % |
| R55 Rainbow without n-step | 95.48 (0.66), 54 min | 97.34 (0.26), 58 min | 98.10 (0.53), 179 min | 1.4 % | 80 % |
| Plain DQN | 86.70 (1.80), 18 min | 94.64 (0.78), 21 min | 97.62 (0.62), 70 min | 2.3 % | 86 % |
| NoisyNet | 89.40 (1.51), 28 min | 96.24 (0.42), 39 min | 97.30 (0.75), 113 min | 2.4 % | 82 % |

The default-setting runs of R00, R04 and R55 come from an earlier confirmation campaign on the same seeds; those of R52
are in pass 3.

- **The tuning gains replicate**: tuned against default at 50k, plain DQN +7.94, NoisyNet +6.84, R52 +2.34, R55 +1.86,
  each in 5 of 5 seeds (p = 0.0625). Pass 2 had estimated +8.72, +5.62, +3.26 and +1.50.
- **At 50,000 steps** the ranking is R52 ≥ R55 > NoisyNet > plain DQN. R52 and R55 are not resolved (difference 0.44, four seeds
  for R52, one tie, p = 0.125); each other step is 1.1 to 1.6 points, in the same direction in all five seeds. With equal
  tuning the gap from plain DQN is 2.70 points for R55 and 3.14 for R52, against 8.8 with default settings.
- **At 150,000 steps** the four agents are within 1.06 points and nothing is resolved with five seeds: R52 over plain DQN
  +0.74 (4 of 5 seeds, p = 0.19), R55 over plain DQN +0.48 (4 of 5, p = 0.19), plain DQN over NoisyNet +0.32.
- **The budget helps the weaker agents most**: tripling the steps adds 2.98 (plain DQN), 1.06 (NoisyNet), 0.76 (R55) and
  0.58 (R52).
- **Failures at 150,000 steps**: loops 1.0 % (R52), 1.4 % (R55), 2.3 % (plain DQN), 2.4 % (NoisyNet); lava deaths 0.0 to
  0.6 %. The hard suite (65 to 87 % across configurations) does not rank the agents.

![Learning curves](figures/fig4_learning_curves.png)

*Figure 4. Mean learning curves of the tuned agents (five fresh seeds). NoisyNet reaches 80 % success first (12,000
steps); the others at about 20,000. The sample-efficiency advantage of R52 over plain DQN measured before tuning
(20,000 against 32,000 steps) disappears once plain DQN is tuned.*

### 4.7 Computation cost

![Success against run time](figures/fig5_success_vs_time.png)

*Figure 5. Success against minutes per run (indicative; run time depends on machine load). Open circles: default
settings; filled circles: tuned, 50k steps; diamonds: tuned, 150k steps.*

The cheapest way to reach 97 % is R55 tuned at 50,000 steps (58 minutes), then plain DQN at 150,000 steps (70 minutes), then
R52 at 50,000 steps (87 minutes). R52 and R55 at 150,000 steps cost 265 and 179 minutes for 98.4 and 98.1 %.

### 4.8 The 5×5 map

With the 10×10 settings transferred unchanged, the four agents reach 99.07 to 99.63 %, so the 5×5 map no longer separates them.
The earlier 5×5 gap (plain DQN 87.2 %, R55 98.9 %) came from the learning rate 1e-3: at lr 1e-4 plain DQN gains 12.6 points,
NoisyNet 10.5 and R55 0.7.

## 5. Limitations

- **Five seeds.** The minimum exact paired p is 0.0625, so no single comparison is significant in the usual sense; most
  differences at 150,000 steps are not resolved.
- **Selection on the tuning seeds.** The pass 2 winners were chosen on the seeds that give their means; fresh seeds confirm the
  gains (same direction, same order of magnitude) but do not remove this bias from other comparisons.
- **One map family.** 10×10 random maps, view radius 3, the current reward. Nothing here shows that the ranking holds on
  harder maps, on 20×20, on other tasks or with another reward; no reward was best for every agent.
- **Tuned at 50,000 steps.** The settings were not re-tuned for 150,000 steps (lower learning rate, larger replay), and no budget
  beyond 150,000 steps was tested.
- **Partial tuning.** Parameters were screened one at a time (three seeds); only replay size, width and epsilon floor were crossed.
  The smallest replay tested (10,000) is the best level for plain DQN and NoisyNet, so the optimum may be lower; R55 was not run
  at 10,000; the epsilon floor was varied for plain DQN only.
- **Noisy hard suite.** 20 maps, one episode each; it ranks no agent reliably.
- **Run times are indicative.**

## 6. Practical guidance

These are starting points taken from a single environment, to be checked on your own task; they are not applied as plugin
defaults.

- Tune the replay buffer size, the layer width and the learning rate before choosing an algorithm. For a budget of about 50,000
  steps the study favoured lr 1e-4, a replay buffer of 10,000 to 25,000 (one fifth to one half of the budget), a 256-unit
  hidden layer, a target update every 1,000 steps or less and, for epsilon-greedy agents, an epsilon floor of 0.01.
- A tuned plain DQN is a strong and cheap baseline. NoisyNet + C51 + PER (R52) gave the best final level; R55 gave the best level
  per unit of compute at 50,000 steps.
- Dueling showed no measurable benefit here and Double a small one. Multi-step returns hurt full Rainbow and need their own
  tuning (lower gamma, target update) when used.
- Check the reward before blaming the algorithm: a step cost or a visit cost that makes dying cheaper than exploring made whole
  agent families fail.
- Compare agents with the same tuning effort and confirm on seeds not used for tuning.

## 7. Data

- Every completed run has one row in [`runs_summary_epoch2.csv`](runs_summary_epoch2.csv) (engine epoch 2) or
  [`runs_summary.csv`](runs_summary.csv) (epoch 1): its components, seed, settings, map and results.
- The campaign tables, the scripts that generated them and the scripts that drew the figures are not published.
