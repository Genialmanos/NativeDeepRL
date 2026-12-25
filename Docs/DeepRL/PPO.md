# PPO for bounded continuous actions

> The cart-pole demos use this agent through `Actor_Agent_PPO`. Its results are in
> [`CartPoleRewardStudy.md`](CartPoleRewardStudy.md) and [`CartPoleSwingUp.md`](CartPoleSwingUp.md).

`UPPOAgent` implements the continuous-action variant advertised by
`E_RLAlgorithm::PPOContinuous`. It is a native Unreal C++ implementation built on the plugin's
existing `UNeuralNetwork`; it does not require Python or an external machine-learning runtime.

The agent uses clipped Proximal Policy Optimization (PPO), a diagonal Gaussian policy followed by
`tanh`, one independent state-value network, and Generalized Advantage Estimation (GAE). It is
strictly on-policy: a collected rollout is reused only for the configured PPO epochs and is then
discarded after a successful update.

## Network contract

The caller supplies the complete layer-size and activation arrays for both networks.

- The actor input size is `State_dim` and its output size must be `2 * Action_dim`.
- Actor outputs are ordered as `[Mu_0 ... Mu_A-1, RawLogStd_0 ... RawLogStd_A-1]`.
- The value-network input size is the same `State_dim` and its output size must be one.
- Both output activations are forced to `Linear`, even if another output activation is supplied.
- `RawLogStd` is clamped to `[Log_std_min, Log_std_max]`, then
  `StandardDeviation = exp(LogStd)`.

The actor and value network are separate. PPO does not use a Q critic, target networks, replay
buffer, prioritized replay, or a shared actor/value trunk.

## Action and probability convention

For action dimension `i`, stochastic selection uses the reparameterized sample

```text
epsilon_i ~ Normal(0, 1)
u_i       = mu_i + exp(logStd_i) * epsilon_i
a_i       = tanh(u_i)
```

`a_i` is the normalized action. It is converted to the physical environment range with

```text
physical_i = low_i + 0.5 * (a_i + 1) * (high_i - low_i)
```

`SelectAction` always returns this physical action. Every bound must be finite and satisfy
`low_i < high_i`.

The returned log probability is the density in **physical action space**. It includes both the
mandatory `tanh` correction and the constant physical-scaling Jacobian:

```text
log pi(physical | state) = sum_i [
    -0.5 * (epsilon_i^2 + 2 * logStd_i + log(2*pi))
    - log(1 - tanh(u_i)^2 + stabilityEpsilon)
    - log(0.5 * (high_i - low_i))
]
```

Including the physical Jacobian makes reported densities comparable across different physical
bounds. It is constant with respect to the policy parameters and cancels from the PPO old/new
probability ratio because both probabilities use the same convention.

The rollout stores the normalized and pre-tanh action. Outside evaluation mode, `SelectAction`
retains exact policy samples up to the remaining rollout capacity, and `StoreTransition` matches
the state, physical action, old log probability, and old value to preserve the original
`u = Mu + Sigma * Epsilon`, including when `tanh(u)` rounds to an exact endpoint. Identical matches
are consumed FIFO, so vectorized callers must store results in selection order. If outstanding
selections exceed the remaining capacity, an unmatched later store fails explicitly instead of
silently reconstructing the wrong sample. If an action did not come from the selection cache, the
fallback path normalizes it and clamps away from exact `-1` and `1` only before `atanh`. Do not
externally clip, rescale, or otherwise alter a selected action before storing it: the action, old
log probability, and old value must describe the same policy decision.

When either `bDeterministic` or evaluation mode is true, action selection uses
`a = tanh(Mu)` without a random draw. The returned action still respects the physical bounds, and
the method still reports the value estimate and the physical-density log probability of that
chosen action.

## Rollout and GAE

Each `FPPOTransition` contains the state, normalized action, pre-tanh action, reward, terminal flag,
old log probability, old value, advantage, and return. A rollout can cross multiple episode
boundaries. Every `bIs_done` flag independently masks bootstrapping at that boundary.

Advantages are computed backwards over the complete rollout:

```text
delta_t     = reward_t + gamma * (1 - done_t) * value_(t+1) - value_t
advantage_t = delta_t + gamma * gaeLambda * (1 - done_t) * advantage_(t+1)
return_t    = advantage_t + value_t
```

For a terminal final transition, `value_(t+1)` is zero. For a non-terminal rollout cut,
`TrainAgent(Last_state, false)` evaluates `V(Last_state)` and uses it as the final bootstrap. When
`bLast_state_terminal` is true, `Last_state` may be empty and the bootstrap is zero.

Advantages are normalized once across the complete rollout before minibatch training. The mean and
variance calculation is numerically stable. If the variance is effectively zero, normalized
advantages become finite, zero-centered values instead of being divided by zero. Returns are not
normalized; they remain the regression targets for the value network.

`IsReadyToTrain` becomes true only when the configured rollout capacity has been reached.
`TrainAgent` returning false before that point is normal collection flow, not an error. A successful
update consumes the rollout. Failed validation or a failed update leaves the rollout available for
inspection or retry; `ClearRollout` is the explicit way to discard it.

## Clipped update

For each stored sample, the current policy recomputes the log probability of the fixed stored
pre-tanh action. The probability ratio and clipped objective are

```text
ratio     = exp(newLogProbability - oldLogProbability)
unclipped = ratio * advantage
clipped   = clamp(ratio, 1 - clipEpsilon, 1 + clipEpsilon) * advantage
objective = min(unclipped, clipped)
```

The log-ratio is bounded internally before `exp` so extreme inputs remain finite. The clipped
plateau contributes no probability-ratio gradient:

- for a non-negative advantage, the gradient is zero when `ratio > 1 + clipEpsilon`;
- for a negative advantage, the gradient is zero when `ratio < 1 - clipEpsilon`;
- otherwise, `dObjective / dLogProbability = advantage * ratio`.

For fixed pre-tanh action `u` under the current policy,

```text
z                    = (u - mu) / sigma
dLogPi / dMu         = z / sigma
dLogPi / dLogStd     = z^2 - 1
```

The `tanh` and physical-scaling corrections are constant for this fixed action. The derivative with
respect to `RawLogStd` is active only strictly inside the configured clamp interval. Actor output
gradients are submitted in the same order as actor outputs:

```text
[dJ/dMu_0 ... dJ/dMu_A-1, dJ/dRawLogStd_0 ... dJ/dRawLogStd_A-1]
```

`UNeuralNetwork::TrainWithOutputGradientBatch` applies these as positive objective-ascent
gradients. It already averages each submitted minibatch, so PPO does not divide the gradients by
the minibatch size a second time. Indices are shuffled for every epoch, and all configured epochs
operate only on the current on-policy rollout. Both PPO networks use the native per-parameter
gradient-clipping mode with threshold `1.0`; analytic actor output gradients are also bounded before
submission.

The value network is trained toward `Return` with `TrainRegressionBatch`. The
`Value_loss_coefficient` is applied once as the value-regression sample weight; it is not also
folded into the value learning rate.

For `Delta = newLogProbability - oldLogProbability`, the per-sample KL diagnostic is

```text
approximateKL = exp(clamp(Delta, -20, 20)) - 1 - clamp(Delta, -20, 20)
```

`Last_approximate_kl` is the mean of this quantity over all samples and epochs in the latest update.
It is diagnostic: this implementation does not perform KL-based early stopping or use a KL
penalty.

### Entropy bonus

When `Entropy_coefficient` is positive, PPO adds the entropy of the diagonal **pre-tanh Gaussian**:

```text
H = sum_i [logStd_i + 0.5 * (1 + log(2*pi))]
```

Its gradient adds a positive `Entropy_coefficient` to every unclamped `RawLogStd` output. This is a
stable exploration bonus, but it is not the exact entropy of the post-tanh, physically scaled
distribution.

## Blueprint API and defaults

`UPPOAgent` is a `BlueprintType` and `Blueprintable` `UObject`. Keep a strong Blueprint reference to
the created instance for as long as it is used.

`InitializeAgent` has these defaults:

| Parameter | Default |
| --- | ---: |
| `Optimizer` | `Adam` |
| `Actor_learning_rate` | `0.0003` |
| `Value_learning_rate` | `0.0003` |
| `Gamma` | `0.99` |
| `Gae_lambda` | `0.95` |
| `Clip_epsilon` | `0.2` |
| `Entropy_coefficient` | `0.0` |
| `Value_loss_coefficient` | `0.5` |
| `Rollout_capacity` | `2048` |
| `Minibatch_size` | `64` |
| `Update_epochs` | `10` |
| `Log_std_min` | `-20.0` |
| `Log_std_max` | `2.0` |

Layer sizes, activation arrays, and physical action bounds are required and have no defaults.
Initialization rejects inconsistent dimensions, invalid counts, invalid scalar values, non-finite
bounds, and bounds whose low value is not strictly below the high value. Use `IsInitialized` after
initialization or loading before beginning collection.

### Minimal call order

1. Create and retain a `UPPOAgent` object.
2. Call `SetRandomSeed` if deterministic initialization and training are required.
3. Call `InitializeAgent`, then verify `IsInitialized`.
4. For every environment step, call `SelectAction` with the current state.
5. Apply `Out_action` directly to the environment.
6. Call `StoreTransition` with the same state and physical action, the observed reward and terminal
   flag, and the `Out_log_probability` and `Out_value` returned by that selection.
7. Once `IsReadyToTrain` is true, call `TrainAgent` with the state following the final collected
   transition and the correct terminal flag.
8. For evaluation, call `SetEvaluationMode(true)`. Return to collection with
   `SetEvaluationMode(false)`.

Conceptual Blueprint loop:

```text
SetRandomSeed(ExperimentSeed)                 // once, before initialization
InitializeAgent(...)

while experiment is running:
    State = Environment.GetObservation()

    if SelectAction(State, false, Action, OldLogProbability, OldValue):
        Reward, NextState, IsDone = Environment.Step(Action)

        if StoreTransition(
            State, Action, Reward, IsDone, OldLogProbability, OldValue):

            if IsReadyToTrain():
                Updated = TrainAgent(NextState, IsDone)

        if IsDone:
            Environment.Reset()
```

An episode ending inside a rollout does not trigger an early PPO update; collection continues after
reset until the rollout reaches capacity. A time-limit truncation should be marked non-terminal when
the environment permits bootstrapping, while a true terminal state should set `bIs_done`.

## Determinism

`SetRandomSeed` must be called before `InitializeAgent` to control initial weights. The base seed is
deterministically split into independent sources for:

- actor initialization;
- value-network initialization;
- Gaussian policy sampling (`Policy_random_stream`);
- rollout shuffling (`Shuffle_random_stream`).

Separating policy sampling from shuffling prevents extra action selections from changing minibatch
permutations. Evaluation performs no Gaussian draws. Save/load version 3 preserves the base seed,
seeded/unseeded mode, and the current policy and shuffle stream states so a loaded agent can continue
the same deterministic training sequence.

Without `SetRandomSeed`, the agent uses engine-global randomness and reproducibility is not
guaranteed.

## Save and load format

`SaveAgent(File_path)` writes under the project's `Saved/Models` directory. The checkpoint consists
of `<File_path>.ppo.actor`, `<File_path>.ppo.value`, and the versioned sidecar
`<File_path>.ppo`. The two `UNeuralNetwork` files include optimizer moments and optimizer step
counters. PPO sidecar version 3 stores:

- PPO magic and version;
- state/action dimensions and physical bounds;
- optimizer selection and all PPO hyperparameters;
- numerical stability settings required to preserve probability conventions;
- base seed, seeded mode, and current policy/shuffle stream states;
- update counter, latest metrics, and evaluation mode;
- the complete in-progress rollout, as a DRLX experience container (the rollout is an ordered experience
  store): observations, normalized actions, rewards, done flags, and the pre-tanh action, old log probability,
  old value, advantage, and return of every step.
- a CRC32 over the complete sidecar payload; the sidecar also fingerprints each network file by
  byte size and CRC32.

A non-empty rollout is therefore permitted and survives a round trip. After loading, collection or
training can continue from the restored rollout. `LoadAgent` validates sizes, finite values,
dimensions, bounds, enum values, counters, rollout consistency, file version, and network shapes.
Loading is transactional: failure leaves an existing valid in-memory agent unchanged. Version 3
does not silently accept unknown future sidecar versions or incomplete model sets. A version 2
sidecar (written before the experience store) still has its header and checksum verified, but its
rollout is not read: the agent loads with an empty rollout and a warning. A selected action
that has not yet been passed to `StoreTransition` is not persistent state: `SaveAgent` rejects that
condition explicitly. Store the transition or call `ClearRollout` before saving.

Saving first writes, loads, probes, and validates a complete temporary three-file set. A valid
canonical checkpoint is copied to a separate `.bak.tmp` generation and fully validated before it
replaces any older `.bak` generation. Actor and value are then published first and the checksummed
sidecar is published last. The published set is loaded and probed again before the backup is
removed. A publication failure restores the validated backup; if restoration itself is interrupted,
the backup remains available. `LoadAgent` also tries that complete backup set when the canonical set
is missing or invalid, which allows recovery from an interruption during either rotation window.

Defensive limits cap a rollout at 262,144 transitions and an update at 100 epochs. A combined
256 MiB rollout/pending-sample budget uses the state dimension, action dimension, and configured
capacity before any large reservation or deserialization. Training observations and rewards are
limited to absolute magnitude `1e6`, value estimates/targets to `1e12`, log probabilities to `1e7`,
and entropy/value-loss coefficients to `1.0`. These defensive limits reject unscaled values before
they can overflow native float gradient accumulation.

Because an agent save consists of multiple files, keep the complete file set together when copying,
renaming, or archiving a checkpoint.

## Limitations

- Only bounded continuous actions are supported. Discrete PPO is not implemented.
- The policy is a state-dependent diagonal Gaussian; correlated action covariance is not supported.
- The rollout is on-policy and must reach `Rollout_capacity`; there is no replay reuse or prioritized
  replay.
- Recurrent policies, observation normalization, reward normalization, clipped value loss, KL early
  stopping, and adaptive learning-rate schedules are not included.
- The entropy bonus is pre-tanh Gaussian entropy, not exact post-tanh entropy.
- Time-limit truncations are not inferred automatically; the caller must choose the correct terminal
  mask and bootstrap state.
- CPU execution uses the plugin's native neural network. CUDA and external ML backends are outside
  this implementation.

## References

- Schulman et al., [Proximal Policy Optimization Algorithms](https://arxiv.org/abs/1707.06347), 2017.
- Schulman et al., [High-Dimensional Continuous Control Using Generalized Advantage Estimation](https://arxiv.org/abs/1506.02438), 2015.

## Blueprint value query and cart-pole time limits

`EvaluateStateValue(State, Out_value)` validates initialization, dimensions and bounded
finite inputs, predicts the existing value network, and returns acceptance. Invalid
queries return false and zero. It consumes no policy randomness and changes no rollout,
pending sample or update state. `DeepRL.PPO.StateValueQueryPreservesPolicyState` verifies
these properties.

The cart-pole adapter uses this query at a time limit to store
`reward + gamma * V(actual_final_observation)` with a rollout segment boundary.
Physical terminations store the raw reward with the boundary; normal rollout cuts
bootstrap from the last observation. Experiment returns retain the raw reward.
