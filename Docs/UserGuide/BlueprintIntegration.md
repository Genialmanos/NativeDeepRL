# Blueprint integration

The continuous runner, both Blueprint interfaces and the agent adapters are plugin content
under `/Deep_Learning_and_Reinforcement_Learning/Demo_Plugin/`. You can use them as they are,
copy them, or call the native learners directly from your own Blueprints.

## Responsibilities and ownership

| Component | Owns |
| --- | --- |
| Environment actor | Simulation state, observations, rewards, episode end rules, reset and presentation |
| Agent adapter actor | A strongly referenced native learner, algorithm configuration, action conversion, exploration, memory and update readiness |
| Runner | Explicit environment/agent references, step order, mode, pause, budgets, episode counters and save/load requests |
| Native learner | Dense networks, gradients, optimizer state, replay/rollout data and algorithm math |

Create a native agent with **Construct Object from Class** and retain it in a
Blueprint object variable for its entire lifetime. Call `SetRandomSeed` before
initialization. DQN structural Rainbow options must also precede initialization.
The runner should use explicit assigned actors instead of discovering arbitrary
actors or modifying their state through reflection.

## Environment interface

Asset: `/Deep_Learning_and_Reinforcement_Learning/Demo_Plugin/Interfaces/BPI_ContinuousEnvironment`.

| Function | Inputs | Outputs and required meaning |
| --- | --- | --- |
| `GetContinuousEnvironmentSpec` | None | `ObservationDim`, `ActionLow`, `ActionHigh`, `Valid`; positive observation size and finite nonempty bounds |
| `SetContinuousExternalControl` | `Enabled` | `Success`; acquire/release exclusive stepping ownership |
| `ResetContinuousEnvironment` | `Seed`, `EpisodeIndex`, `Evaluation` | `Observation`, `Valid`; initial state after one reset |
| `StepContinuousEnvironment` | `Actions` | `NextObservation`, `Reward`, `Terminated`, `Truncated`, `Valid`; exactly one actual transition |

`ActionLow` and `ActionHigh` must have identical lengths, with `low[i] < high[i]`.
Their length defines the action dimension. Every reset/step observation must have
exactly `ObservationDim` elements. Observations, actions, bounds and rewards must
be finite; convert Blueprint numeric arrays explicitly to native float arrays.
Reject invalid lengths or unsupported actions instead of producing a plausible
zero observation. A reported invalid step stops the documented runner and is not
inserted into training memory.

External control must gate manual inputs and any independent Tick/physics advance.
Pausing the runner keeps ownership and does not permit a second controller to step.
On stop or failure, release ownership. Reset does not transfer ownership. If using
engine physics, arrange your own synchronization so one runner action corresponds
to one captured transition; the cart-pole's explicit numerical stepping is not an
automatic physics integration framework.

## Agent interface

Asset: `/Deep_Learning_and_Reinforcement_Learning/Demo_Plugin/Interfaces/BPI_ContinuousAgent`.

| Function | Inputs | Outputs |
| --- | --- | --- |
| `InitializeContinuousAgent` | `ObservationDim`, `ActionLow`, `ActionHigh`, `Seed` | `Valid` |
| `SelectContinuousAction` | `Observation`, `Explore` | `Actions`, `Valid` |
| `RecordContinuousTransition` | `Observation`, `Actions`, `Reward`, `NextObservation`, `Terminated`, `Truncated` | `Accepted` |
| `UpdateContinuousAgent` | None | `Updated`, `Valid` |
| `SetContinuousEvaluation` | `Evaluation` | `Success` |
| `SaveContinuousAgent` / `LoadContinuousAgent` | `ModelPath` | `Success` |

`Updated=false, Valid=true` is normal during warmup or rollout collection. Preserve
the exact executed action when recording. PPO additionally retains the old log
probability and value from that same action selection inside its adapter.
Evaluation must skip recording and updates, disable exploration, and guard the
adapter's learning methods as well. DQN requires `SetEvaluationMode`, since setting
epsilon to zero alone does not disable Noisy Networks.

Initialize DDPG with `InitializeAgent`, TD3 with `InitializeTD3Agent`, SAC with
`InitializeAgent`, and PPO with `InitializeAgent`. DDPG/TD3 actors produce `A`
Tanh outputs; their Q critics take `S+A` inputs and produce one Linear output.
SAC actors produce `2*A` Linear mean/log-standard-deviation outputs with two Q
critics. PPO uses the same actor output size and a separate `S -> 1` value network.
Full layer arrays include input and output; activation arrays contain one entry per
connection. See [Algorithm configuration](Algorithms.md).

## Transition order and episode boundaries

```text
Reset -> initial observation
Select action from current observation
Execute that action once
Capture actual next observation, reward and both end flags
Record the complete transition, then request an update
Only then reset if the episode ended
```

Physical termination ends the task, such as falling or crossing the rail.
Time-limit truncation cuts an otherwise continuing task. Both end the current
episode, but only physical termination removes the continuing-state bootstrap.
Never substitute the next reset's observation for the actual final observation.

For DDPG, TD3, SAC and one-step DQN, pass physical termination to native
`StoreTransition(..., bIsDone)`; time-limit transitions retain bootstrap.
For n-step DQN, call `NotifyEpisodeEnd` at a nonterminal reset boundary to flush
shortened returns. The native API has one done mask, not two separate end flags.

PPO also has one native done mask, used for both value bootstrap and GAE boundaries.
The documented adapter handles a time limit by storing the learning reward
`r + gamma * V(actual_final_state)` with `bIs_done=true`. This keeps the bootstrap
while preventing GAE from flowing into the reset episode. Physical termination
stores `r` with a boundary. An ordinary rollout cut calls
`TrainAgent(actual_last_state, false)`. `EvaluateStateValue` queries the bootstrap
without selecting another policy action. Keep the environment reward unchanged
in metrics. Passing truncation as merely nonterminal across resets would join
unrelated episodes; simply treating it as terminal would lose its bootstrap.

## Walkthrough: connect a custom one-axis environment

This exercise is not an included demo. It uses the plugin's interfaces and runner.

1. Create `BP_TargetEnvironment`, implement `BPI_ContinuousEnvironment`, and add
   position, velocity, elapsed-step and external-control variables. Define your
   target-distance observation and your simulation units before choosing rewards.
2. Return two normalized values (distance and velocity), `ObservationDim=2`, and
   action bounds `[-1]` / `[1]`. Use one fixed simulation interval per step.
3. Implement reset using the supplied seed and episode index, clearing elapsed
   steps and returning a finite two-element observation. Keep evaluation starts
   reproducible and independent of the learner seed.
4. Implement step: validate one bounded action, advance once, calculate reward,
   capture the resulting observation and report physical failure separately from
   your episode time limit. Leave reset to the runner.
5. Gate manual stepping with `SetContinuousExternalControl`. Place the environment,
   a compatible adapter and `BP_ContinuousRLRunner`; assign both references.
6. With the documented generic DDPG adapter, the derived networks would be
   `[2,64,64,1]` and `[3,64,64,1]`. Verify those dimensions in the current adapter,
   set `MaxRunSteps=32`, then run. Zero updates before its 1000-transition warmup
   is expected. Verify reset, pause, ownership release and invalid-input handling
   before lengthening the budget.
7. Evaluate without recording or updates. Save to a new prefix, reload through
   the matching adapter and compare deterministic actions on fixed observations.

A Grid World custom environment instead needs a discrete orchestration path:
`SelectAction` returns an index, and `StoreTransition` receives that same index.
The continuous interface is not a generic discrete-action interface.

## Native environment interface (Experimental)

`RL Environment` (`Experiment/RLEnvironment.h`) is a native interface that a Blueprint actor or
a native object implements to be trained by the native experiment runner and by
[native campaigns](Campaigns.md). It serves discrete and continuous environments: the action
kind is part of the spec. It does not replace `BPI_ContinuousEnvironment`, which the Blueprint
runner keeps using; an environment can implement both.

| Function | Inputs | Outputs and required meaning |
| --- | --- | --- |
| `Get RL Environment Spec` | None | `Out Spec`: observation spec, action spec (discrete count or continuous bounds), step duration, explicit-state size (0 when unsupported), episode step limit; returns validity |
| `Set RL External Control` | `Enabled` | Returns true once nothing else advances the simulation |
| `Apply RL Environment Parameters` | Map of named numbers | Returns false and names the unknown parameter in `Out Error`; returns true for an empty map |
| `Reset RL Environment` | `Request`: seed, episode index, evaluation flag, optional explicit state | `Out Observation`; the seed and the episode index must fully determine a seeded start |
| `Step RL Environment` | `Action`: discrete index or continuous vector | `Out Result`: actual next observation, reward, terminated, truncated |

Every function returns false to report a failure, and a function that is not implemented
returns false: implement all five. The runner validates every output (size, finite values) and
stops the run with a message instead of recording an invalid transition. The helper nodes of
the category `Experimental|RL|Environment` (`Make Continuous Environment Spec`,
`Make Discrete Environment Spec`, `Make Environment Step Result`, `Make Environment Observation`,
`Get Continuous Action`, `Get Explicit State`, `Read Environment Parameter`,
`Find Unknown Environment Parameters`) convert between Blueprint's double-precision values and
the single-precision arrays of the interface.

The demo cart-pole Blueprints do not implement this interface yet. Two native reference
environments do and can be used as examples: `URLCartPoleSwingUpReferenceEnvironment` and
`URLChainReferenceEnvironment`.

## Policy objects (Experimental)

Native code now offers a policy contract (`Contracts/RLPolicy.h`) and adapters over
the existing agents (`Policies/RLAgentPolicyAdapters.h`). They are Experimental: the
nodes sit under `Experimental|RL|Policy` and may change in a minor release. No included
Blueprint uses them yet, and the agent nodes above are unchanged.

Create a policy object with **Create DQN Policy**, **Create DDPG or TD3 Policy**,
**Create SAC Policy** or **Create PPO Policy**, and keep references to both the policy
and the agent: the policy holds its agent weakly. The DQN node needs the observation
spec and action count of the Q-network, which the agent does not expose. The others read
dimensions and bounds from an initialized agent.

| Step | Node | Agent calls behind it |
| --- | --- | --- |
| Select | `Decide` | DQN `SelectAction`; DDPG/TD3 `SelectAction(.., bAddNoise=true)`; SAC `SelectAction(.., bDeterministic=false)`; PPO `SelectAction(.., false, ..)` |
| Record | `Record Transition` | DQN `StoreTransition(.., bIsDone=Terminated)`, then `NotifyEpisodeEnd` on a truncation that is not a termination, then `UpdateEpsilon`; DDPG/TD3/SAC `StoreTransition(.., bIsDone=Terminated)` with the executed action untouched; PPO as below |
| Learn | `Update Policy` | `TrainAgent`; PPO only once the rollout is full |
| Mode | `Set Evaluation Mode` | The agent's own `SetEvaluationMode` |
| Persist | `Save Policy`, `Load Policy` | `SaveAgent`, `LoadAgent` |

The transition record carries separate `Terminated` and `Truncated` flags; the adapters
map them to each agent's single done mask exactly as described in
[Transition order and episode boundaries](#transition-order-and-episode-boundaries).
The PPO adapter records only an action it selected for that observation, and passes the
log probability and value of that same selection. A time-limit truncation stores
`r + Gamma * V(actual final observation)` with a boundary, `V` coming from
`EvaluateStateValue`; a termination stores `r` with a boundary; an ordinary rollout cut
trains with the actual last observation as bootstrap.

A request whose observation has the wrong size or a non-finite value, a malformed action
mask, or a mask that excludes an action (no adapter supports exclusion yet) returns
`Invalid` and never reaches the agent. In evaluation mode `Record Transition` is refused
and `Update Policy` changes nothing. `Load Policy` re-applies the evaluation mode last
requested through the policy. A result requested with `Begin Decide` before a load is
returned as `Stale`. Load is only as transactional as the agent's own loader: PPO is,
DQN, DDPG, TD3 and SAC are not (see [Persistence](Persistence.md)).

## Cart-pole DQN adapter

`Actor_Agent_DQN` adapts the continuous cart-pole interface to `UDeepQLearningAgent`.
It is specific to the upright cart-pole contract, not a dimension-independent DQN adapter.
Its documented input is `[x/2.4, v/3, theta/(pi/2), omega/6]`.

The encoded native observation has 364 float values:

- Indices 0..360: one-hot angle centers from -90 to +90 degrees, every 0.5 degrees.
- Index 361: normalized position; 362: velocity; 363: angular velocity.

The bin is `clamp(round(180 * observation[2] + 180), 0, 360)`. Reported half-bin
ties select the higher center; within-range error is at most 0.25 degrees. Terminal
angles are clamped for encoding, while physical failure is still checked by the
environment. The five Q outputs map to normalized forces `[-1,-0.5,0,0.5,1]`:
`force = 0.5 * action_index - 1`, or `[-10,-5,0,5,10]` N. Off-grid forces are rejected
by the documented adapter, and replay stores the index matching the executed force.

Its recorded network is `[364,64,64,5]`, with Leaky ReLU hidden layers and Linear
output. It uses plain one-step DQN; Rainbow options are disabled. See
[Examples](Examples.md#upright-cart-pole-comparison) for the limits of its comparison
with continuous agents, and the [adapter study](../DeepRL/CartPoleDQNAdapter.md) for the details.
