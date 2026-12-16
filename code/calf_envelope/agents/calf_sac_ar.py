"""CALF-SAC: the decision rule of ``calf_td3_ar.CalfTD3AR`` on top of CleanRL SAC.

The backbone is CleanRL ``sac_continuous_action.py`` with its default hyperparameters:
policy lr 3e-4, Q lr 1e-3, batch 256, gamma 0.99, tau 0.005, ``learning_starts`` 5000,
delayed policy updates (every 2 steps, 2 updates), target networks updated every step,
and either a fixed entropy temperature ``alpha`` (CleanRL ``--autotune False``; the
paper's main runs use ``alpha = 0.2``) or an automatically tuned one with target entropy
``-dim(A)`` (``alpha = None``; appendix).

The candidate is a sample of the squashed Gaussian policy (uniform random during
warm-up), and the score is ``min(Q1_targ, Q2_targ)(s, a)``.  The SAC critic estimates
the soft value, so its ceiling adds a bound on the discounted entropy bonus,

    Q_bar = Q_bar_r + alpha_hat gamma / (1 - gamma) max(0, sum_i log(high_i - low_i)),

where ``alpha_hat`` is the temperature fixed for the episode: ``alpha`` itself, or, with
the tuned temperature, the largest temperature seen at the episode starts so far
(``alpha_hat_e = max_{k <= e} alpha_k``), so that ``Q_bar`` is constant within an episode
and bounds the soft value of every policy.  ``evaluate`` uses the deterministic policy
``tanh(mean)``.

The entropy temperature, its optimiser state and ``alpha_hat`` are kept in the
``actor_target`` slot of the carry (SAC has no target actor).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import flax.linen as nn
import jax
import jax.numpy as jnp
import numpy as np
import optax

from .calf_td3 import DoubleQ, TorchDense
from . import kappa as K
from .calf_td3_ar import CalfTD3AR, CarryAR

LOG_STD_MAX, LOG_STD_MIN = 2.0, -5.0


@dataclass(frozen=True)
class SACConfig:
    policy_lr: float = 3e-4
    q_lr: float = 1e-3
    buffer_size: int = 1_000_000
    gamma: float = 0.99
    tau: float = 0.005
    batch_size: int = 256
    learning_starts: int = 5_000
    policy_frequency: int = 2
    alpha_lr: float = 1e-3  # CleanRL uses q_lr for the temperature
    alpha: float | None = None  # fixed temperature (CleanRL --autotune False); None: tuned
    # CALF decision rule (calf_envelope.agents.kappa)
    nu: float = 0.01
    kappa_low: tuple | None = None
    kappa_up: tuple | None = None
class GaussianActor(nn.Module):
    action_dim: int

    @nn.compact
    def __call__(self, obs):
        x = nn.relu(TorchDense(256)(obs))
        x = nn.relu(TorchDense(256)(x))
        mean = TorchDense(self.action_dim)(x)
        log_std = jnp.tanh(TorchDense(self.action_dim)(x))
        log_std = LOG_STD_MIN + 0.5 * (LOG_STD_MAX - LOG_STD_MIN) * (log_std + 1)
        return mean, log_std


@dataclass(frozen=True)
class _Deterministic:
    """``apply(params, obs)`` -> deterministic action, as the TD3 actor (used by ``evaluate``)."""

    net: Any
    scale: Any
    bias: Any

    def init(self, key, obs):
        return self.net.init(key, obs)

    def apply(self, params, obs):
        mean, _ = self.net.apply(params, obs)
        return jnp.tanh(mean) * self.scale + self.bias


class CalfSACAR(CalfTD3AR):
    def __init__(self, env, cfg: SACConfig = SACConfig(), horizon: int | None = None):
        self.env, self.cfg = env, cfg
        self.horizon = horizon or env.n_steps
        low, high = env.action_low, env.action_high
        self.low, self.high = low, high
        self.action_scale = (high - low) / 2.0
        self.action_bias = (high + low) / 2.0
        self.policy = GaussianActor(env.action_dim)
        self.actor = _Deterministic(self.policy, self.action_scale, self.action_bias)
        self.qnet = DoubleQ()
        self.actor_tx = optax.adam(cfg.policy_lr)
        self.q_tx = optax.adam(cfg.q_lr)
        self.alpha_tx = optax.adam(cfg.alpha_lr)
        self.target_entropy = -float(env.action_dim)

    def init(self, key, gate):
        c = super().init(key, gate, record=False)  # actor_params are the Gaussian policy (``self.actor.init``)
        log_alpha = jnp.zeros(()) if self.cfg.alpha is None else jnp.log(jnp.asarray(self.cfg.alpha, jnp.float32))
        temp = dict(log_alpha=log_alpha, opt=self.alpha_tx.init(log_alpha), alpha_hat=jnp.exp(log_alpha))
        c = c._replace(actor_target=temp)
        return self._initial_record(c)  # needs alpha_hat (ceiling)

    def _sample(self, params, obs, key):
        mean, log_std = self.policy.apply(params, obs)
        std = jnp.exp(log_std)
        x = mean + std * jax.random.normal(key, mean.shape)
        y = jnp.tanh(x)
        logp = -0.5 * ((x - mean) / std) ** 2 - log_std - 0.5 * jnp.log(2 * jnp.pi)
        logp = logp - jnp.log(self.action_scale * (1 - y**2) + 1e-6)
        return y * self.action_scale + self.action_bias, logp.sum(-1)

    def _propose(self, c: CarryAR, key):
        return self._sample(c.actor_params, c.obs, key)[0]

    def _q_upper(self, c: CarryAR):
        """Ceiling of the soft value with the temperature ``alpha_hat`` of the episode."""
        h_max = float(np.sum(np.log(np.asarray(self.high) - np.asarray(self.low))))
        return K.q_upper(self.env) + self.cfg.gamma / (1.0 - self.cfg.gamma) * c.actor_target["alpha_hat"] * max(h_max, 0.0)

    def _episode_start(self, c: CarryAR, done) -> CarryAR:
        """``alpha_hat_e = max(alpha_hat_{e-1}, alpha_e)`` at an episode start."""
        temp = c.actor_target
        alpha_hat = jnp.where(done, jnp.maximum(temp["alpha_hat"], jnp.exp(temp["log_alpha"])), temp["alpha_hat"])
        return c._replace(actor_target=dict(temp, alpha_hat=alpha_hat))

    def _update(self, c: CarryAR, key) -> CarryAR:
        cfg = self.cfg
        k_idx, k_next, k_pi = jax.random.split(key, 3)
        idx = jax.random.randint(k_idx, (cfg.batch_size,), 0, jnp.maximum(c.buffer.size, 1))
        b = c.buffer
        obs, nobs, act, rew, term = b.obs[idx], b.next_obs[idx], b.act[idx], b.rew[idx], b.term[idx]
        alpha = jnp.exp(c.actor_target["log_alpha"])

        next_act, next_logp = self._sample(c.actor_params, nobs, k_next)
        q1_t, q2_t = self.qnet.apply(c.q_target, nobs, next_act)
        target = jax.lax.stop_gradient(rew + cfg.gamma * (1.0 - term) * (jnp.minimum(q1_t, q2_t) - alpha * next_logp))

        def q_loss(qp):
            q1, q2 = self.qnet.apply(qp, obs, act)
            return jnp.mean((q1 - target) ** 2) + jnp.mean((q2 - target) ** 2)

        q_grads = jax.grad(q_loss)(c.q_params)
        q_upd, q_opt = self.q_tx.update(q_grads, c.q_opt, c.q_params)
        q_params = optax.apply_updates(c.q_params, q_upd)

        def policy_branch(_):
            def one(carry, k):
                pi_params, pi_opt, temp = carry
                k_a, k_t = jax.random.split(k)

                def pi_loss(pp):
                    a, logp = self._sample(pp, obs, k_a)
                    q1, q2 = self.qnet.apply(q_params, obs, a)
                    return jnp.mean(jnp.exp(temp["log_alpha"]) * logp - jnp.minimum(q1, q2))

                g = jax.grad(pi_loss)(pi_params)
                upd, pi_opt = self.actor_tx.update(g, pi_opt, pi_params)
                pi_params = optax.apply_updates(pi_params, upd)
                # as CleanRL: the temperature loss uses a fresh sample from the updated policy
                logp = jax.lax.stop_gradient(self._sample(pi_params, obs, k_t)[1])
                a_grad = jax.grad(lambda la: jnp.mean(-jnp.exp(la) * (logp + self.target_entropy)))(temp["log_alpha"])
                a_upd, a_opt = self.alpha_tx.update(a_grad, temp["opt"], temp["log_alpha"])
                if cfg.alpha is None:
                    temp = dict(temp, log_alpha=optax.apply_updates(temp["log_alpha"], a_upd), opt=a_opt)
                return (pi_params, pi_opt, temp), None

            (pi_params, pi_opt, temp), _ = jax.lax.scan(
                one, (c.actor_params, c.actor_opt, c.actor_target), jax.random.split(k_pi, cfg.policy_frequency)
            )
            return pi_params, pi_opt, temp

        def no_policy(_):
            return c.actor_params, c.actor_opt, c.actor_target

        pi_params, pi_opt, temp = jax.lax.cond(c.global_step % cfg.policy_frequency == 0, policy_branch, no_policy, None)
        soft = lambda t, p: cfg.tau * p + (1 - cfg.tau) * t  # noqa: E731
        return c._replace(
            actor_params=pi_params,
            actor_opt=pi_opt,
            actor_target=temp,
            q_params=q_params,
            q_opt=q_opt,
            q_target=jax.tree.map(soft, c.q_target, q_params),
        )
