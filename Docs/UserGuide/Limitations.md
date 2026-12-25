# Limitations

## Runtime and compute

Learning and inference run on the native CPU dense-network implementation.
Inference performs policy prediction; training additionally samples replay or
collects rollouts, backpropagates gradients, maintains optimizers and updates targets.
Training can be substantially more expensive than inference and may reduce editor
responsiveness. Larger networks, batch sizes, replay observations and update counts
increase CPU/memory costs. Accelerated runner batches do not provide a GPU backend
or an automatic asynchronous/vectorized training framework.

No isolated throughput benchmark or performance promise is supplied. Historical
cart-pole wall times include evaluation, orchestration and shared-machine effects.
Menu duration estimates are work-budget estimates, not completion deadlines.

## Networks and action spaces

`UNeuralNetwork` currently implements dense MLPs using float arrays, with Sigmoid,
ReLU, Leaky ReLU, Tanh and Linear activations; SGD, Adam and RMSprop optimizers;
Uniform, Xavier and He initialization; and no clipping, per-parameter gradient
clipping or Huber output-error stabilization. Dueling, factorized Noisy layers and
categorical distributional heads are available through DQN configuration.

CNN/Conv2D, recurrent/LSTM and attention/Transformer/VLM networks are not implemented
by the current engine. There is no PyTorch, TensorFlow or Python learning backend.
There is no GPU backend.

DQN supports discrete actions. DDPG, TD3, SAC and PPO require finite bounded
continuous actions; discrete PPO is not implemented. SAC/PPO policies use diagonal
Gaussian action distributions, without correlated covariance. The cart-pole DQN
adapter is environment-specific and does not make Grid World a continuous task.

Three fields of the Grid World demo configuration have no effect on training. In
`ST_DQL_config`, `Train_every_n_steps` and `Network_updates_per_step` gave
bit-identical runs for plain DQN and for the distributional (C51) agents, and
`Gradient_clipping_val` gave bit-identical runs for the C51 agents. Gradient clipping
does act on plain DQN. The native agent exposes `TrainEveryNSteps` as a property
that is not an argument of `InitializeAgent`, it has no updates-per-step setting,
and its clipping acts on the scalar-error path, not on the categorical loss. These
fields are kept so that saved presets and campaign tables still load. To change the
training cadence, set the agent's `TrainEveryNSteps` property directly, or call
`TrainAgent` more than once per environment step.

PPO has no prioritized replay, recurrent policy, built-in observation/reward
normalization, clipped value loss, KL early stopping or adaptive rate schedule.
Its entropy bonus uses the pre-Tanh Gaussian. Episode truncation is a caller/adapter
responsibility, not inferred from a reset. Native PPO rejects unreasonable dimensions,
non-finite/unscaled values and pending-sample saves; validation is not a universal
guarantee that all other agent operations are transactional.

## Distribution and reliability

Unreal Engine 5.6.1, 5.7.4, 5.8.2 and 5.9.0 were checked on Windows (editor and packaged games).
Only 5.8.2 was checked as a packaged Linux game. The Linux editor, other engine versions, macOS,
mobile and consoles are unverified. See [Compatibility](../../COMPATIBILITY.md) for the dated
checks. The compiled ZIPs are for Windows only, and no distribution contains a pretrained model.

The menu runs the cart-pole maps as single experiments from its Parameters page; its
campaigns cover Grid World with Deep Q-Learning only. Campaigns on continuous environments
use the separate, Experimental [native campaign engine](Campaigns.md).

Checkpoint loaders have algorithm-specific omissions. Deterministic playback is
not exact stochastic experiment continuation. See [Persistence](Persistence.md).
No cross-platform bitwise reproducibility or automatic format migration is promised.

Learning outcomes depend on environment definition, reset distribution, reward,
encoding, action range and training budget. Three-seed evidence does not establish
universal reliability. Intermediate success can regress. Preserve checkpoints and
evaluate on separate starts; do not select a showcase policy and present it as
the reliability of an algorithm family.

## Future work

Convolutional and recurrent networks and a GPU backend are ideas for later: no date is promised.
Engine versions before 5.6 are not planned for now. See [Compatibility](../../COMPATIBILITY.md) for
the version policy.
