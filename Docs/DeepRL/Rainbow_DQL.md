# DQL and Rainbow

This document first describes Deep Q-Learning (DQL/DQN), then Rainbow as implemented in the Unreal plugin. It moves through three levels: overall intuition, detailed operation, then the detailed mathematical formulation.

## Notation

| Symbol | Meaning |
|---|---|
| $s_t$ | state at time $t$ |
| $a_t$ | discrete action chosen at time $t$ |
| $r_t$ | reward observed after $a_t$ |
| $s_{t+1}$ | next state |
| $d_t$ | terminal flag: 1 if the episode has ended, otherwise 0 |
| $\gamma$ | discount factor |
| $Q_\theta(s,a)$ | estimated value of action $a$ in state $s$ |
| $Q_{\bar\theta}$ | target network, slower or periodically synchronized |
| $\delta$ | temporal-difference error (TD error) |

---

# 1. Overview

## 1.1 DQL in one idea

Deep Q-Learning learns to associate with each state a value for each of the available discrete actions. A value $Q(s,a)$ is the expected future return if the agent chooses action $a$ in state $s$ and then keeps acting well.

At each interaction:

1. the agent observes the state;
2. it chooses an action, usually with an $\varepsilon$-greedy policy;
3. the environment returns a reward and the next state;
4. the transition is stored in a replay memory;
5. the agent samples past transitions and trains its network to bring the predicted value closer to a Bellman target.

The replay buffer breaks the temporal correlations between successive observations and lets the same experience be reused several times. A target network stabilizes the learning target: without it, the network would chase a target that moves exactly as its own weights do.

## 1.2 Rainbow in one idea

Rainbow does not replace DQL with an entirely different algorithm. It combines several complementary improvements of DQN:

- **Double DQN** reduces value overestimation;
- **Dueling architecture** separates the value of the state from the advantage of each action;
- **Prioritized Experience Replay** replays informative transitions more often;
- **n-step returns** propagate rewards faster over several steps;
- **Noisy Networks** learn an exploration noise directly in the parameters;
- **distributional C51** predicts a distribution of returns rather than a mere mean.

The goal is still to choose a high-value discrete action, but each component fixes a different weakness of the basic DQN.

---

# 2. Detailed operation

## 2.1 DQL: one step

The online network receives the state $s$ and outputs a vector with one value per action. During $\varepsilon$-greedy exploration, a random action is chosen with probability $\varepsilon$; otherwise the agent picks the action with the highest value.

The transition $(s,a,r,s',d)$ is inserted into the replay buffer. Once enough experience is available, a mini-batch is sampled. For each transition, the target is:

- simply $r$ if the transition is terminal;
- otherwise $r$ plus the best discounted future value.

Only the output that matches the action actually played receives an error. The other outputs must not be pulled toward arbitrary targets. The target network is then synchronized periodically or by a soft update.

## 2.2 Double DQN

In DQN, the same maximum both chooses and evaluates the future action. An accidentally high estimate is therefore more likely to be selected and fed back into the target. Double DQN separates these roles:

- the online network chooses the future action;
- the target network evaluates this action.

These are not two independent critics as in TD3. The second network is DQN's target network.

## 2.3 Dueling architecture

In some states, knowing that the state is good or bad overall matters more than immediately telling all actions apart. The Dueling network therefore outputs:

- a scalar value $V(s)$;
- an advantage $A(s,a)$ per action.

The $Q$ values are rebuilt by centering the advantages. This architecture shares information between actions better and removes the ambiguity of adding a constant to $V$ while subtracting it from every advantage.

In the plugin, this head is transparent: the caller always sees an ordinary vector of Q-values.

## 2.4 Prioritized Experience Replay

Uniform replay treats a transition that is already well understood the same way as a transition whose prediction is badly wrong. PER gives a high priority to transitions with a large temporal-difference error.

This sampling bias speeds learning up, but it changes the data distribution. Importance-sampling weights gradually compensate for it. The parameter $\alpha$ sets the strength of the prioritization; $\beta$ sets the statistical correction and is usually raised toward 1 during training.

## 2.5 n-step returns

DQN normally propagates the information of a reward one step at a time. With an n-step return, the target accumulates several consecutive rewards before adding a bootstrap on the last state reached.

A large reward thus influences earlier states sooner. The trade-off is slightly more variance and, off-policy, a potential bias when the intermediate actions come from an older policy.

The end of an episode always truncates the sum and removes the bootstrap. In the plugin, `NotifyEpisodeEnd()` also flushes the n-step queue correctly on a timeout or a reset that did not produce an explicit terminal transition.

## 2.6 Noisy Networks

NoisyNet replaces $\varepsilon$-greedy exploration with parametric noise in the network layers. The weights have a learned mean and a learned noise amplitude. One noise draw stays fixed during a decision or a mini-batch, then is resampled explicitly.

Exploration becomes state-dependent: one draw changes several decisions consistently instead of injecting an independent random action. When NoisyNet is enabled in the plugin, epsilon is forced to zero.

## 2.7 C51, distributional learning

Classic DQN predicts only the expected return. C51 predicts a discrete distribution over a fixed support of 51 atoms by default.

To choose an action, the agent still computes the expectation of this distribution. To learn, it applies the Bellman operator to the target distribution, then projects the result onto the fixed support. Training uses a cross-entropy rather than a scalar MSE.

The support bounds, `VMin` and `VMax`, matter: returns outside this interval are projected onto the ends.

## 2.8 How Rainbow combines them

In a full Rainbow update of the plugin:

1. an n-step transition is sampled, possibly through PER;
2. Double DQN chooses the future action with the online network;
3. the target network provides the C51 distribution of this action;
4. the n-step rewards and the terminal mask shift this distribution;
5. the distribution is projected onto the C51 support;
6. the Dueling head produces the value/advantage logits per atom;
7. the network is trained by cross-entropy, weighted by the PER weight;
8. the distribution divergence is used to update the priority;
9. NoisyNet provides exploration without epsilon-greedy.

---

# 3. Detailed mathematical formulation

## 3.1 Decision process and return

An environment is modelled as a Markov decision process $(\mathcal S,\mathcal A,P,R,\gamma)$. For a trajectory, the discounted return is:

$$
G_t = \sum_{k=0}^{\infty}\gamma^k r_{t+k}.
$$

The action-value function of a policy $\pi$ is:

$$
Q^\pi(s,a)=\mathbb E_\pi[G_t\mid s_t=s,a_t=a].
$$

The optimal function satisfies the Bellman equation:

$$
Q^*(s,a)=\mathbb E\left[r_t+\gamma(1-d_t)\max_{a'}Q^*(s_{t+1},a')\right].
$$

## 3.2 DQN target and loss

With an online network $Q_\theta$ and a target network $Q_{\bar\theta}$:

$$
y_t^{\text{DQN}}=r_t+\gamma(1-d_t)\max_{a'}Q_{\bar\theta}(s_{t+1},a').
$$

The raw temporal-difference error is:

$$
\delta_t=y_t-Q_\theta(s_t,a_t).
$$

The MSE on a mini-batch $B$ is:

$$
\mathcal L_Q(\theta)=\frac{1}{|B|}\sum_{i\in B}\frac{1}{2}\delta_i^2.
$$

With a Huber loss of threshold $\kappa$:

$$
\ell_\kappa(\delta)=
\begin{cases}
\frac{1}{2}\delta^2,& |\delta|\le \kappa,\\
\kappa\left(|\delta|-\frac{1}{2}\kappa\right),& |\delta|>\kappa.
\end{cases}
$$

In the internal convention of `UNeuralNetwork`, the output error is $y-Q$. The update `parameter += LR × gradient` therefore moves the prediction toward the target.

## 3.3 Epsilon-greedy policy

For $|\mathcal A|$ actions:

$$
\pi(a\mid s)=
\begin{cases}
1-\varepsilon+\frac{\varepsilon}{|\mathcal A|},&a=\arg\max_b Q_\theta(s,b),\\
\frac{\varepsilon}{|\mathcal A|},&\text{otherwise}.
\end{cases}
$$

## 3.4 Double DQN

The bootstrap action is chosen by the online network:

$$
a^*=\arg\max_{a'}Q_\theta(s_{t+1},a').
$$

It is evaluated by the target network:

$$
y_t^{\text{Double}}=r_t+\gamma(1-d_t)Q_{\bar\theta}(s_{t+1},a^*).
$$

Selection and evaluation therefore do not use exactly the same noisy estimate.

## 3.5 Dueling

The network outputs $V_\theta(s)$ and $A_\theta(s,a)$. The centred combination is:

$$
Q_\theta(s,a)=V_\theta(s)+A_\theta(s,a)
-\frac{1}{|\mathcal A|}\sum_b A_\theta(s,b).
$$

For an error $e_a$ carried by a single Q-value:

$$
\frac{\partial Q(s,a)}{\partial V}=1,
$$

$$
\frac{\partial Q(s,a)}{\partial A(s,j)}=
\mathbf 1[j=a]-\frac{1}{|\mathcal A|}.
$$

The plugin uses this Jacobian explicitly to backpropagate from the public output to the internal value/advantage units.

## 3.6 n-step return

With no terminal state before $t+n$, the n-step target is:

$$
y_t^{(n)}=\sum_{k=0}^{n-1}\gamma^k r_{t+k}
+\gamma^n Q_{\bar\theta}(s_{t+n},a^*_{t+n}).
$$

If a terminal transition occurs after $m<n$ steps:

$$
y_t^{(m)}=\sum_{k=0}^{m-1}\gamma^k r_{t+k},
$$

with no bootstrap at all. In the aggregated transition, the effective bootstrap factor is therefore $\gamma^m$, not always $\gamma^n$.

## 3.7 Prioritized Experience Replay

A non-zero priority can be defined as:

$$
p_i=|\delta_i|+\varepsilon_{\text{PER}}.
$$

The sampling probability is:

$$
P(i)=\frac{p_i^\alpha}{\sum_k p_k^\alpha}.
$$

- $\alpha=0$ gives back uniform replay;
- the larger $\alpha$, the more the large errors dominate.

The importance-sampling weight is:

$$
\tilde w_i=(N P(i))^{-\beta},
$$

then normalized within the mini-batch:

$$
w_i=\frac{\tilde w_i}{\max_j \tilde w_j}.
$$

The loss becomes:

$$
\mathcal L(\theta)=\frac{1}{|B|}\sum_{i\in B}w_i\,\ell(\delta_i).
$$

$\beta$ is raised toward 1 so that the bias is corrected more and more completely as learning progresses.

## 3.8 Factorized Noisy Networks

A noisy layer replaces its deterministic parameters with:

$$
W=\mu_W+\sigma_W\odot\varepsilon_W,
\qquad
b=\mu_b+\sigma_b\odot\varepsilon_b.
$$

In the factorized version, two independent Gaussian vectors $\epsilon^{in}$ and $\epsilon^{out}$ are drawn, then:

$$
f(x)=\operatorname{sign}(x)\sqrt{|x|},
$$

$$
\varepsilon_W=f(\epsilon^{out})f(\epsilon^{in})^\top,
\qquad
\varepsilon_b=f(\epsilon^{out}).
$$

The means $\mu$ and amplitudes $\sigma$ are all learned. For an effective weight gradient $g_W$:

$$
\frac{\partial \mathcal J}{\partial \mu_W}=g_W,
\qquad
\frac{\partial \mathcal J}{\partial \sigma_W}=g_W\odot\varepsilon_W.
$$

## 3.9 C51

The fixed support contains $K$ atoms:

$$
z_i=V_{min}+i\Delta z,
\qquad
\Delta z=\frac{V_{max}-V_{min}}{K-1},
\qquad i\in\{0,\dots,K-1\}.
$$

The network outputs logits $l_i(s,a)$, turned into probabilities:

$$
p_i(s,a)=\frac{\exp(l_i(s,a))}{\sum_j\exp(l_j(s,a))}.
$$

The Q-value used to select the action is the expectation:

$$
Q(s,a)=\sum_i z_i p_i(s,a).
$$

For each target atom $z_j$, the Bellman operator gives:

$$
Tz_j=\operatorname{clip}
\left(r^{(n)}+(1-d)\gamma^n z_j,V_{min},V_{max}\right).
$$

Its fractional position in the support is:

$$
b_j=\frac{Tz_j-V_{min}}{\Delta z},
\qquad
l_j=\lfloor b_j\rfloor,
\qquad
u_j=\lceil b_j\rceil.
$$

The target mass $p'_j$ is split over the two neighbouring atoms:

$$
m_{l_j}\mathrel{+}=p'_j(u_j-b_j),
\qquad
m_{u_j}\mathrel{+}=p'_j(b_j-l_j).
$$

When $l_j=u_j$, all the mass goes to that atom. The loss is the cross-entropy:

$$
\mathcal L_{C51}=-\sum_i m_i\log p_i(s,a_t).
$$

Only the distribution of the action played receives a gradient. In the plugin's Rainbow composition, the divergence between target and prediction is also used as the PER priority signal.

## 3.10 Target network update

A hard copy periodically performs:

$$
\bar\theta\leftarrow\theta.
$$

A Polyak update performs:

$$
\bar\theta\leftarrow\tau\theta+(1-\tau)\bar\theta.
$$

The target network stabilizes the bootstrap by slowing down how fast the Bellman target changes.

---

# 4. Mapping to the Unreal plugin

- Class: `UDeepQLearningAgent`.
- Actions: discrete `int32` indices.
- Shared replay: `UReplayBuffer`, now a facade over `FRLExperienceStore`; `FTransition` remains only as a deprecated data type.
- Online network and target network: `UNeuralNetwork`.
- Double DQN, Dueling, NoisyNet, n-step, PER and C51 can each be disabled separately.
- The structural components Dueling, NoisyNet and C51 must be configured before `InitializeAgent`.
- Mini-batch gradients are accumulated, then averaged before a single optimizer update.
- The terminal mask strictly removes any bootstrap.

---

## 4.1 Measured results

The [Grid World study](research/GRID_WORLD_STUDY_REPORT.md) compares these components on the plugin's
demo: which ones help, with which settings, and at what cost.

---

# 5. Main references

- [Human-level control through deep reinforcement learning — DQN](https://www.nature.com/articles/nature14236)
- [Deep Reinforcement Learning with Double Q-learning](https://arxiv.org/abs/1509.06461)
- [Dueling Network Architectures for Deep Reinforcement Learning](https://arxiv.org/abs/1511.06581)
- [Prioritized Experience Replay](https://arxiv.org/abs/1511.05952)
- [Noisy Networks for Exploration](https://arxiv.org/abs/1706.10295)
- [A Distributional Perspective on Reinforcement Learning — C51](https://arxiv.org/abs/1707.06887)
- [Rainbow: Combining Improvements in Deep Reinforcement Learning](https://arxiv.org/abs/1710.02298)
