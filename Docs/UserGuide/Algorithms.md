# Algorithm configuration

This page lists the defaults of the native public headers. Blueprint Class Defaults, placed
actors and menu presets can override them. The adapter settings below come from the upright
cart-pole study. Do not confuse a native default, a suggested starting point and an
experimentally measured result.

## Native entry points and networks

All agents expose `SetRandomSeed`, `SelectAction`, `StoreTransition`,
`TrainAgent`, `SetEvaluationMode`, `SaveAgent` and `LoadAgent`. Retain the
native UObject in a strong Blueprint reference. Dimensions, activation arrays
and action bounds are explicit inputs without general-purpose environment defaults.

| Native class | Initialization | Network contract |
| --- | --- | --- |
| `UDeepQLearningAgent` | `InitializeAgent`; `ConfigureRainbow` first for structural options | Q network: `S -> number of discrete actions`; Linear output |
| `UDDPGAgent` | `InitializeAgent` | Actor `S -> A` Tanh; critic `S+A -> 1` Linear |
| `UTD3Agent` | `InitializeTD3Agent` | DDPG actor plus two Q critics |
| `USACAgent` | `InitializeAgent` | Actor `S -> 2*A` Linear mean/log-std; two `S+A -> 1` critics |
| `UPPOAgent` | `InitializeAgent` | Actor `S -> 2*A` Linear mean/log-std; value `S -> 1` Linear |

Each layer array includes input/output. Each activation array has one entry per
connection. Bounded continuous action APIs return physical actions in the supplied
low/high bounds; do not scale those a second time. See [Blueprint integration](BlueprintIntegration.md)
for validity checks and transition alignment.

## DQN and Rainbow defaults

Source: [DeepQLearningAgent.h](../../Source/NativeDeepRL/Public/DeepQLearningAgent.h).

`InitializeAgent` defaults:

| API parameter | Default |
| --- | --- |
| `InOptimizer` | `ENNOptimizer::Adam` |
| `InLearningRate` | `0.001` |
| `InGamma` | `0.99` |
| `InEpsilonStart` | `1.0` |
| `InEpsilonEnd` | `0.1` |
| `InEpsilonDecay` | `0.999` |
| `InBatchSize` | `64` |
| `InReplayBufferSize` | `100000` |
| `InTargetUpdateFrequency` | `100` |
| `InMinExperienceToTrain` | `1000` |
| `InWeightInit` | `ENNWeightInit::He` |
| `InLossType` | `ENNLossType::Gradient_clipping` |
| `InGradientClipping` | `1.0` |
| `InTau` | `0.005` |
| `InUseRewardClipping` | `false` |
| `InRewardClipMin` | `-1.0` |
| `InRewardClipMax` | `1.0` |

With `InTau=0`, targets are copied at `InTargetUpdateFrequency` successful
training steps. A positive soft-update tau uses interpolation after training.
Reward clipping acts on incoming rewards when they are stored, before any n-step aggregation. Gradient
clipping bounds individual parameter gradients; Huber bounds output errors.
Neither is a promise that all trajectories or network parameters remain stable.

`ConfigureRainbow` defaults:

| API parameter | Default |
| --- | --- |
| `bInUseDoubleDQN` | `false` |
| `bInUseDuelingArchitecture` | `false` |
| `bInUseNoisyNetworks` | `false` |
| `bInUseDistributionalRL` | `false` |
| `InNStepReturns` | `1` |
| `bInUsePrioritizedReplay` | `false` |
| `InPriorityAlpha` | `0.6` |
| `InPriorityBetaStart` | `0.4` |
| `InPriorityBetaIncrement` | `0.0001` |
| `InNoisySigma0` | `0.5` |
| `InDistributionalAtoms` | `51` |
| `InDistributionalVMin` | `-10.0` |
| `InDistributionalVMax` | `10.0` |

| Option | Effect |
| --- | --- |
| Double DQN | Choose the bootstrap action online and evaluate it with the target network |
| Dueling | Separate state value and centered action advantages |
| Noisy Networks | Learned parameter noise replaces epsilon-greedy exploration |
| n-step | Aggregate up to `NStepReturns` rewards, computed when a batch is sampled; valid configuration range 1..16 |
| Prioritized replay (PER) | Sample using priorities, alpha and importance-correction beta |
| Categorical distributional RL | Project returns onto a fixed atom support; 51 atoms by default |

Dueling, Noisy and distributional options change network structure: set them
before initialization. All switches off and n-step=1 give plain DQN. In the
documented Grid World configuration, `N_steps_value > 1` controls the horizon.
Distributional atom count accepts 2..501; VMax must exceed VMin. Choose support
bounds to cover discounted returns; clipping onto too narrow a support loses information.

`TrainEveryNSteps=1` is an additional exposed property. Eligible `TrainAgent`
calls advance its interval counter even during warmup; the first successful
update still requires both the minibatch size and minimum experience. The metadata
range is 1..100. It counts calls, so callers making several calls per environment
step change the effective cadence.

Replay memory counts stored steps: `GetReplayBufferSize`, `MinExperienceToTrain` and the
batch-size check all use that count. A step is drawn only once its n-step window is known
(its episode ended, or the observation after its last step exists), so the newest
`NStepReturns` steps of a running episode wait; call `NotifyEpisodeEnd` when an episode
ends without `bIsDone` so they become available. The same rule applies to the continuous
agents with a horizon of one: their newest step waits for its successor.

`UpdateEpsilon` is explicit and separate from training. Call it at the intended
training-step frequency. With Noisy Networks, epsilon is forced to zero and unused.
For deterministic evaluation, use `SetEvaluationMode(true)` after initialization
or load, and prevent transition insertion and epsilon updates in your runner.
`OutActionProbabilities` from `SelectAction` contains raw Q values, not probabilities.
Do not interpret those values as calibrated confidence.

## DDPG defaults

Source: [DDPGAgent.h](../../Source/NativeDeepRL/Public/DDPGAgent.h).

| API parameter | Default |
| --- | --- |
| `InOptimizer` | `ENNOptimizer::Adam` |
| `InActorLearningRate` | `0.0001` |
| `InCriticLearningRate` | `0.001` |
| `InGamma` | `0.99` |
| `InTau` | `0.005` |
| `InBatchSize` | `64` |
| `InReplayBufferSize` | `1000000` |
| `InMinExperienceToTrain` | `1000` |
| `InNoiseStdDev` | `0.1` |

`SelectAction(State, bAddNoise=true)` adds Gaussian exploration to the actor's
normalized action and returns the bounded physical action. Native minimum replay
experience gates learning; it does not by itself define the adapter's uniform
warmup policy. The host adapter supplies that policy separately.

## TD3 defaults

Source: [TD3Agent.h](../../Source/NativeDeepRL/Public/TD3Agent.h).
Use `InitializeTD3Agent` to supply the TD3-specific settings explicitly.

| API parameter | Default |
| --- | --- |
| `InOptimizer` | `ENNOptimizer::Adam` |
| `InActorLearningRate` | `0.0001` |
| `InCriticLearningRate` | `0.001` |
| `InGamma` | `0.99` |
| `InTau` | `0.005` |
| `InBatchSize` | `64` |
| `InReplayBufferSize` | `1000000` |
| `InMinExperienceToTrain` | `1000` |
| `InNoiseStdDev` | `0.1` |
| `InTargetPolicyNoise` | `0.2` |
| `InTargetNoiseClip` | `0.5` |
| `InPolicyDelay` | `2` |

Target policy noise/clipping are in normalized action space. Both critics update
on a successful learning call. The actor and target networks update every
`InPolicyDelay` critic steps. TD3 inherits DDPG's interaction API; target smoothing
noise and behavior exploration noise serve different purposes.

## SAC defaults

Source: [SACAgent.h](../../Source/NativeDeepRL/Public/SACAgent.h).

| API parameter | Default |
| --- | --- |
| `InOptimizer` | `ENNOptimizer::Adam` |
| `InActorLearningRate` | `0.0003` |
| `InCriticLearningRate` | `0.0003` |
| `InAlphaLearningRate` | `0.0003` |
| `InGamma` | `0.99` |
| `InTau` | `0.005` |
| `InBatchSize` | `256` |
| `InReplayBufferSize` | `1000000` |
| `InMinExperienceToTrain` | `1000` |
| `InInitialAlpha` | `0.2` |
| `bInAutoTuneEntropy` | `true` |
| `bInUseDefaultTargetEntropy` | `true` |
| `InTargetEntropy` | `-1.0` |
| `InLogStdMin` | `-20.0` |
| `InLogStdMax` | `2.0` |

The policy samples a diagonal Gaussian, applies Tanh and scales to physical bounds.
`SelectAction(State, bDeterministic=false)` samples during training; deterministic
selection uses the mean policy. Automatic entropy tuning learns alpha. With default
target entropy enabled, target entropy is derived as minus the action dimension;
`InTargetEntropy` is used for the explicit override. The exposed
`LogProbabilityEpsilon` defaults to `0.000001` for numerical stability.

## PPO defaults

Source: [PPOAgent.h](../../Source/NativeDeepRL/Public/PPOAgent.h).

| API parameter | Default |
| --- | --- |
| `In_optimizer` | `ENNOptimizer::Adam` |
| `In_actor_learning_rate` | `0.0003` |
| `In_value_learning_rate` | `0.0003` |
| `In_gamma` | `0.99` |
| `In_gae_lambda` | `0.95` |
| `In_clip_epsilon` | `0.2` |
| `In_entropy_coefficient` | `0.0` |
| `In_value_loss_coefficient` | `0.5` |
| `In_rollout_size` | `2048` |
| `In_minibatch_size` | `64` |
| `In_update_epochs` | `10` |
| `In_log_std_min` | `-20.0` |
| `In_log_std_max` | `2.0` |

PPO stores the old action log probability and value from the same policy selection.
`IsReadyToTrain` becomes true at rollout capacity; `TrainAgent(Last_state,
bLast_state_terminal)` runs the configured shuffled minibatch epochs and consumes
the rollout on success. There is no replay warmup or replay reuse. The entropy
bonus is pre-Tanh Gaussian entropy. KL is a diagnostic, not an early-stop rule.
PPO supports bounded continuous actions, not discrete PPO.
For time-limit boundaries use the adapter treatment in
[Blueprint integration](BlueprintIntegration.md#transition-order-and-episode-boundaries).

## Collection, exploration and evaluation

DQN, DDPG, TD3 and SAC sample old experience from a bounded replay buffer. The buffer
must contain sufficient usable records before learning starts. PPO collects a
fresh on-policy rollout, uses it for its epochs and discards it after a successful
update. A false training return during collection can be expected readiness behavior.

The host replay adapters report seeded uniform actions during their 1000-step
warmup. Afterward DDPG/TD3 use behavior noise, SAC uses its stochastic policy, and
DQN uses epsilon-greedy selection. PPO samples its policy from the start. Evaluation
must disable exploration, recording and updates; a deterministic action flag by
itself is not a full evaluation protocol. Freeze the learner and use fixed starts
that are independent of training resets.

## What an update counter means

| Algorithm / counter | Meaning |
| --- | --- |
| Environment steps | Executed transitions, including steps without any learning |
| Runner update requests | Adapter calls, controlled by `UpdatesPerStep` |
| Runner `SuccessfulUpdates` | Adapter calls reporting `Updated=true`, not a sum of every network optimizer operation |
| DQN | One successful training minibatch and Q optimizer update |
| DDPG | One replay minibatch with actor and critic updates |
| TD3 | One twin-critic minibatch; actor updates only at the policy-delay cadence |
| SAC | One replay minibatch updating twin critics and actor, plus entropy tuning when enabled |
| PPO | One complete rollout update, containing several epochs and minibatches for actor/value networks |

With uninterrupted one-call-per-step replay training, minimum experience 1000
and a 50000-step budget, the reported study produced 49001 updates per replay
agent. A PPO capacity of 512 produced 97 rollout updates; the remaining partial
rollout was not an extra update. These counts are not comparable amounts of
computation.

## Starting settings versus measured settings

For a first integration check, start with a small bounded run, `UpdatesPerStep=1`,
finite scaled observations and a small dense network. Confirm contracts before
tuning rewards or increasing throughput. This is an integration recommendation,
not an experimentally established universal learning recipe.

The upright study used two 64-unit Leaky ReLU hidden layers and Adam:

| Setting | Study configuration (reported) |
| --- | --- |
| DDPG / TD3 | Actor rate 0.0001, critic 0.001, gamma 0.99, tau 0.005, replay 100000, batch 64, warmup 1000, behavior noise 0.1 |
| TD3 extra | Target noise 0.2, clip 0.5, delay 2 |
| SAC | All rates 0.0003, alpha 0.2, automatic entropy, replay 100000, batch 64, warmup 1000, gamma/tau as above, log-std [-5,1] |
| PPO | Actor/value rates 0.0003, rollout 512, minibatch 64, ten epochs, gamma 0.99, GAE 0.95, clip 0.2, entropy coefficient 0, value coefficient 0.5, log-std [-5,1] |
| Cart-pole DQN | [364,64,64,5], rate 0.001, replay 100000, batch 64, warmup 1000, gamma 0.99, tau 0.005, epsilon 1 -> 0.05 with 0.9999 multiplier, one step, Rainbow disabled |

These differ from native defaults, especially replay capacity, SAC batch/log-std
and PPO rollout capacity. They were held fixed in a bounded reward comparison,
not exhaustively optimized. See [Examples](Examples.md#upright-cart-pole-comparison)
for outcomes and [Limitations](Limitations.md) before generalizing.

The native defaults keep the values of the original papers. The swing-up
hyperparameter study (568 runs, confirmed on twenty fresh seeds) found two changes
worth trying on a similar task:

| Algorithm | Measured improvement on cart-pole swing-up |
| --- | --- |
| SAC | Actor and critic learning rates 0.001 with hidden layers 128-64: better than the defaults on fresh seeds and learns sooner. The learning rate alone gives most of the gain. |
| PPO | Actor learning rate 0.001: reaches by 250,000 to 500,000 steps the level the defaults reach at 1,000,000 steps. It does not raise the final level. |

These are task-specific results, not new defaults. Changing a default would also
change the results of earlier experiments. Details are in
[the swing-up study](../DeepRL/CartPoleSwingUp.md#hyperparameter-study-with-the-native-campaign-engine).
