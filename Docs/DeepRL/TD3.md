# TD3 — Twin Delayed Deep Deterministic Policy Gradient

> The cart-pole demos use this agent through the runner described in
> [`ContinuousRLRunner.md`](ContinuousRLRunner.md).

TD3 is an extension of DDPG designed to reduce the impact of the critic's approximation errors. It keeps a deterministic policy and off-policy replay, but adds two critics, target policy smoothing and delayed updates.

## Notation

| Symbol | Meaning |
|---|---|
| $\mu_\phi$ | online actor |
| $\mu_{\bar\phi}$ | target actor |
| $Q_{\theta_1},Q_{\theta_2}$ | two online critics |
| $Q_{\bar\theta_1},Q_{\bar\theta_2}$ | two target critics |
| $\sigma_{target}$ | standard deviation of the target smoothing noise |
| $c$ | absolute bound of the target noise |
| $k$ | policy update delay |

---

# 1. Overview

## 1.1 Why TD3 exists

In DDPG, the actor directly seeks the actions to which the critic assigns a high value. If the critic overestimates a region of the action space, the actor can exploit this error instead of learning a genuinely better action.

TD3 introduces three safeguards:

1. **two critics**: the target uses the smaller of the two estimates;
2. **a smoothed target action**: the critic must be good around the target action, not only at one very precise point;
3. **a delayed actor**: the critics get several updates to improve before the actor follows their gradients.

## 1.2 What does not change compared with DDPG

TD3 remains:

- actor-critic;
- deterministic;
- off-policy;
- intended for continuous actions;
- based on a replay buffer;
- stabilized by target networks and Polyak averaging.

Exploration in the environment is still noise added to the online action. The target smoothing noise is a second, separate noise, used only while computing the training targets.

---

# 2. Detailed operation

## 2.1 Two independent critics

The two critics share the same architecture, but have independent initializations and optimizer states. Both are trained on the same target.

To build this target, TD3 computes both values of the next state-action pair and keeps their minimum. An isolated overestimate by one of the critics is thereby ignored.

This operation can introduce a pessimistic bias, but it protects the actor from the more dangerous optimistic bias it could exploit.

## 2.2 Target policy smoothing

The target actor outputs a normalized action. TD3 adds Gaussian noise to it, clamps that noise, then clamps the final action to $[-1,1]$.

The target critic is therefore trained on a small region around the action produced by the target actor. This limits very narrow artificial peaks of the $Q$ function, which the online actor could otherwise exploit.

The hyperparameters `TargetPolicyNoise` and `TargetNoiseClip` are expressed in the normalized space, not in the environment's physical units.

## 2.3 Delayed policy updates

The two critics are trained at every step. The actor, the target actor and the two target critics are updated only every `PolicyDelay` steps.

With `PolicyDelay = 2`, the critics receive two updates for each actor update. The counter is persisted so that a save and resume does not shift the schedule.

## 2.4 Actor gradient

The actor is optimized with the first online critic, as in the reference TD3 algorithm. The second critic takes part in the pessimistic target, but its gradient is not averaged with the first one's to update the policy.

The sign is the same as in DDPG: the actor performs an ascent on $Q_{\theta_1}(s,\mu_\phi(s))$.

## 2.5 Target networks

TD3 has three target networks: target actor, target critic 1 and target critic 2. They are initialized by a hard copy, then updated together only on a delayed policy step.

## 2.6 Exploration and action space

The action stored in the replay buffer is always normalized in $[-1,1]$. The behaviour exploration inherited from DDPG adds Gaussian noise before physical scaling.

The following must be told apart:

- `NoiseStdDev`: exploration while interacting with the environment;
- `TargetPolicyNoise`: regularization of the training targets;
- `TargetNoiseClip`: bound of the second noise.

---

# 3. Detailed mathematical formulation

## 3.1 Smoothed target action

The target actor first computes:

$$
a'_i=\mu_{\bar\phi}(s'_i).
$$

A Gaussian noise is drawn:

$$
\epsilon_i\sim\mathcal N(0,\sigma_{target}^2I).
$$

The noise is clamped component by component:

$$
\hat\epsilon_i=\operatorname{clip}(\epsilon_i,-c,c).
$$

The smoothed target action is:

$$
\tilde a'_i=
\operatorname{clip}(a'_i+\hat\epsilon_i,-1,1).
$$

The first clamp stops an extreme Gaussian sample from moving the target strongly. The second respects the normalized domain of the actor and the critics.

## 3.2 Pessimistic target

The two target critics evaluate the same pair:

$$
q'_{1,i}=Q_{\bar\theta_1}(s'_i,\tilde a'_i),
$$

$$
q'_{2,i}=Q_{\bar\theta_2}(s'_i,\tilde a'_i).
$$

The TD3 target is:

$$
y_i=r_i+(1-d_i)\gamma
\min(q'_{1,i},q'_{2,i}).
$$

When terminal:

$$
d_i=1\Longrightarrow y_i=r_i.
$$

## 3.3 Losses of the two critics

Each critic minimizes its own MSE:

$$
\mathcal L_{Q_1}(\theta_1)=
\frac{1}{|B|}\sum_i
\frac{1}{2}
\left(y_i-Q_{\theta_1}(s_i,a_i)\right)^2,
$$

$$
\mathcal L_{Q_2}(\theta_2)=
\frac{1}{|B|}\sum_i
\frac{1}{2}
\left(y_i-Q_{\theta_2}(s_i,a_i)\right)^2.
$$

Both networks see the same target but keep distinct parameters:

$$
\theta_1\neq\theta_2.
$$

The minimum would be useless if the two critics shared exactly the same weights and errors.

## 3.4 Delayed actor update

Let $t_{train}$ be the number of critic updates performed. The actor is updated only if:

$$
t_{train}\bmod k=0.
$$

Its objective is:

$$
J(\phi)=\mathbb E_s
\left[Q_{\theta_1}(s,\mu_\phi(s))\right].
$$

The deterministic gradient is:

$$
\nabla_\phi J=
\mathbb E_s
\left[
\left.\nabla_aQ_{\theta_1}(s,a)\right|_{a=\mu_\phi(s)}
\nabla_\phi\mu_\phi(s)
\right].
$$

The update is an ascent:

$$
\phi\leftarrow\phi+\eta_\mu\nabla_\phi J.
$$

In the plugin, `ComputeInputGradient` returns the gradient with respect to `[state; action]`. The final slice of size `ActionDim` is passed to the actor with a positive sign.

## 3.5 Delayed target update

On the same delayed step:

$$
\bar\phi\leftarrow\tau\phi+(1-\tau)\bar\phi,
$$

$$
\bar\theta_1\leftarrow
\tau\theta_1+(1-\tau)\bar\theta_1,
$$

$$
\bar\theta_2\leftarrow
\tau\theta_2+(1-\tau)\bar\theta_2.
$$

Between two delayed steps, only $\theta_1$ and $\theta_2$ change.

## 3.6 Why the minimum reduces overestimation

Suppose the critics contain errors:

$$
\hat Q_1=Q^*+e_1,
\qquad
\hat Q_2=Q^*+e_2.
$$

A target that uses a single critic passes its error on directly. The minimum passes on:

$$
\min(\hat Q_1,\hat Q_2)=
Q^*+\min(e_1,e_2).
$$

If only one estimate carries a large positive error, it is not kept. TD3 does not guarantee an unbiased estimate: it deliberately trades part of the optimistic bias for a more cautious estimate.

## 3.7 Why smoothing regularizes the critic

Without smoothing, the target evaluates exactly $Q(s',\mu(s'))$. A narrow error peak around this action can dominate learning. With smoothing, the target implicitly depends on a local average:

$$
\mathbb E_{\epsilon}
\left[Q(s',\operatorname{clip}(\mu(s')+\epsilon))\right].
$$

The implementation uses one Monte Carlo sample of this quantity per transition and per update. A high value must therefore stay reasonably robust to small perturbations of the action.

## 3.8 Complete algorithm

At each training step:

1. sample a mini-batch;
2. produce the next actions with the target actor;
3. add and clamp the target noise;
4. evaluate the two target critics;
5. build $y$ with their minimum and the terminal mask;
6. train the two online critics;
7. increment the training counter;
8. if the counter is divisible by `PolicyDelay`:
   - take the actor ascent step through critic 1;
   - Polyak-update the target actor and the two target critics.

---

# 4. Mapping to the Unreal plugin

- Class: `UTD3Agent`, derived from `UDDPGAgent`.
- Interaction, exploration noise, normalization and continuous replay are inherited from DDPG.
- `Critic` and `TargetCritic` act as the first pair.
- `Critic2` and `TargetCritic2` form the second, independent pair.
- `InitializeTD3Agent` adds `TargetPolicyNoise`, `TargetNoiseClip` and `PolicyDelay`.
- The inherited DDPG Blueprint initializer uses virtual dispatch and also builds a complete TD3 with the configured TD3 values.
- The DDPG save keeps the actor, critic 1, the replay buffer and the shared parameters; TD3 adds critic 2 and a versioned sidecar for its hyperparameters.
- Resuming training also restores the counter used by the delay.

---

# 5. Summary comparison

| Element | DDPG | TD3 |
|---|---:|---:|
| Deterministic actor | yes | yes |
| Online critics | 1 | 2 |
| Target critics | 1 | 2 |
| Minimum of the targets | no | yes |
| Target smoothing noise | no | yes |
| Delayed actor update | no | yes |
| Off-policy replay | yes | yes |
| Exploration by action noise | yes | yes |

---

# 6. Main reference

- [Addressing Function Approximation Error in Actor-Critic Methods — TD3](https://arxiv.org/abs/1802.09477)
