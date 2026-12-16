"""CALF-PPO: the decision rule of ``calf_td3_ar.CalfTD3AR`` on top of CleanRL PPO.

The backbone is CleanRL ``ppo_continuous_action.py`` with its default hyperparameters:
one environment, rollouts of 2048 steps, 10 epochs of 32 minibatches, lr 3e-4 annealed
linearly to 0, gamma 0.99, GAE lambda 0.95, clip 0.2 (also for the value loss), no
entropy bonus, value coefficient 0.5, gradient norm 0.5, advantage normalisation, 64-64
tanh networks with orthogonal initialisation and a state-independent log-std, running
normalisation of observations (clipped to +-10) and of rewards by the std ``sigma_t`` of
the discounted return (clipped to +-10).  Actions are sampled from the Gaussian and
clipped to the bounds when applied.  As in CleanRL, truncation is treated as termination.

Decision rule.  PPO trains a state-value network on normalised rewards, so the score
restores reward units, ``q_t = sigma_t V(S_t)``, and does not depend on the action; the
test, the record, ``S_0^kappa`` and the relaxation are those of ``CalfTD3AR``.

The learner is not modified, except that the steps of the nominal policy are not
samples of the learned policy: the rollout stores the applied actions, the clipped policy
surrogate uses only the steps at which the candidate was applied (all steps for vanilla
PPO), and the value targets and the advantages are computed along the whole rollout.

Residual RL baseline (``gate.residual = 1``, with ``p_relax = lambda = 1``): the applied
action is ``clip(pi_0(s) + a)``, where ``a`` is the sampled residual; the rollout and the
policy loss use ``a``.

``actor_params`` of the carry holds the network parameters and the observation
statistics, so that ``evaluate(actor_params, key)`` is self-contained.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, NamedTuple

import flax.linen as nn
import jax
import jax.numpy as jnp
import numpy as np
import optax

from . import kappa as K
from .calf_td3 import Gate
from .calf_td3_ar import StepRecord, fallback_region


@dataclass(frozen=True)
class PPOConfig:
    learning_rate: float = 3e-4
    num_steps: int = 2048
    gamma: float = 0.99
    gae_lambda: float = 0.95
    num_minibatches: int = 32
    update_epochs: int = 10
    clip_coef: float = 0.2
    ent_coef: float = 0.0
    vf_coef: float = 0.5
    max_grad_norm: float = 0.5
    total_steps: int = 1_000_000  # for the learning-rate annealing
    # CALF decision rule (calf_envelope.agents.kappa); nu in reward units
    nu: float = 0.01
    kappa_low: tuple | None = None
    kappa_up: tuple | None = None
    # unused, accepted for a common interface with the off-policy agents
    buffer_size: int = 0
    learning_starts: int = 0


def _ortho(scale):
    return nn.initializers.orthogonal(scale)


class ActorCritic(nn.Module):
    action_dim: int

    @nn.compact
    def __call__(self, obs):
        dense = lambda n, s: nn.Dense(n, kernel_init=_ortho(s), bias_init=nn.initializers.zeros)  # noqa: E731
        v = jnp.tanh(dense(64, np.sqrt(2))(obs))
        v = jnp.tanh(dense(64, np.sqrt(2))(v))
        v = dense(1, 1.0)(v)[..., 0]
        m = jnp.tanh(dense(64, np.sqrt(2))(obs))
        m = jnp.tanh(dense(64, np.sqrt(2))(m))
        mean = dense(self.action_dim, 0.01)(m)
        log_std = self.param("log_std", nn.initializers.zeros, (self.action_dim,))
        return mean, log_std, v


class RMS(NamedTuple):
    mean: jax.Array
    var: jax.Array
    count: jax.Array


def _rms_update(r: RMS, x):
    # single-sample update (gymnasium RunningMeanStd with batch size 1)
    delta = x - r.mean
    tot = r.count + 1.0
    mean = r.mean + delta / tot
    m2 = r.var * r.count + delta**2 * r.count / tot
    return RMS(mean, m2 / tot, tot)


class Rollout(NamedTuple):
    obs: jax.Array
    act: jax.Array
    logp: jax.Array
    rew: jax.Array
    done: jax.Array
    value: jax.Array
    pi_mask: jax.Array


class CarryPPO(NamedTuple):
    actor_params: Any  # dict(net=params, obs_rms=RMS)
    opt: Any
    rollout: Rollout
    ret_rms: RMS
    disc_ret: jax.Array
    env_state: Any
    obs: jax.Array  # raw observation
    best_v: jax.Array  # record Q_dagger_t in reward units
    relax: jax.Array
    lam: jax.Array
    global_step: jax.Array
    n_updates: jax.Array
    key: jax.Array
    kap: K.Kappa


def _logp(mean, std, a):
    return jnp.sum(-0.5 * ((a - mean) / std) ** 2 - jnp.log(std) - 0.5 * jnp.log(2 * jnp.pi), -1)


class CalfPPOAR:
    def __init__(self, env, cfg: PPOConfig = PPOConfig(), horizon: int | None = None):
        self.env, self.cfg = env, cfg
        self.horizon = horizon or env.n_steps
        self.low, self.high = env.action_low, env.action_high
        self.net = ActorCritic(env.action_dim)
        self.n_total_updates = max(cfg.total_steps // cfg.num_steps, 1)

        def lr(count):  # count = optimiser steps; one PPO update = epochs x minibatches steps
            per_update = cfg.update_epochs * cfg.num_minibatches
            # clamped at 0: the runner may overshoot total_steps by less than one chunk
            return cfg.learning_rate * jnp.maximum(1.0 - (count // per_update) / self.n_total_updates, 0.0)

        self.tx = optax.chain(optax.clip_by_global_norm(cfg.max_grad_norm), optax.adam(lr, eps=1e-5))

    def _norm_obs(self, rms: RMS, obs):
        return jnp.clip((obs - rms.mean) / jnp.sqrt(rms.var + 1e-8), -10.0, 10.0)

    def _score(self, params, obs_rms, ret_rms, obs):
        """``sigma_t V(s)`` in reward units."""
        _, _, v = self.net.apply(params, self._norm_obs(obs_rms, obs))
        return v * jnp.sqrt(ret_rms.var + 1e-8)

    def _record0(self, params, obs_rms, ret_rms, env_state, obs, kap):
        v0 = self._score(params, obs_rms, ret_rms, obs)
        return K.record0(kap, K.q_upper(self.env), v0, K.goal_distance(self.env, env_state), K.powers(self.cfg))

    def init(self, key, gate: Gate) -> CarryPPO:
        k_net, k_env, key = jax.random.split(key, 3)
        od, ad, n = self.env.obs_dim, self.env.action_dim, self.cfg.num_steps
        params = self.net.init(k_net, jnp.zeros((od,)))
        obs_rms = RMS(jnp.zeros((od,)), jnp.ones((od,)), jnp.array(1e-4))
        ret_rms = RMS(jnp.zeros(()), jnp.ones(()), jnp.array(1e-4))
        env_state, obs = self.env.reset(k_env)
        kap = K.kappa_init(K.goal_distance(self.env, env_state), self.cfg)
        z = lambda *s: jnp.zeros(s)  # noqa: E731
        return CarryPPO(
            actor_params=dict(net=params, obs_rms=obs_rms),
            opt=self.tx.init(params),
            rollout=Rollout(z(n, od), z(n, ad), z(n), z(n), z(n), z(n), z(n)),
            ret_rms=ret_rms,
            disc_ret=jnp.zeros(()),
            env_state=env_state,
            obs=obs,
            best_v=self._record0(params, obs_rms, ret_rms, env_state, obs, kap),
            relax=gate.p_rel,
            lam=gate.lam,
            global_step=jnp.zeros((), jnp.int32),
            n_updates=jnp.zeros((), jnp.int32),
            key=key,
            kap=kap,
        )

    # --- PPO update over a full rollout ----------------------------------------
    def _update(self, c: CarryPPO, last_obs_n, key) -> CarryPPO:
        cfg, ro = self.cfg, c.rollout
        params = c.actor_params["net"]
        _, _, last_v = self.net.apply(params, last_obs_n)

        # ro.done[t]: the episode ended after step t (truncation counts as termination)
        n = cfg.num_steps

        def gae(carry, t):
            adv_next, v_next = carry
            nonterm = 1.0 - ro.done[t]
            delta = ro.rew[t] + cfg.gamma * v_next * nonterm - ro.value[t]
            adv = delta + cfg.gamma * cfg.gae_lambda * nonterm * adv_next
            return (adv, ro.value[t]), adv

        _, adv = jax.lax.scan(gae, (jnp.zeros(()), last_v), jnp.arange(n - 1, -1, -1))
        adv = adv[::-1]
        ret = adv + ro.value
        mb = n // cfg.num_minibatches

        def loss_fn(p, idx):
            mean, log_std, v = self.net.apply(p, ro.obs[idx])
            std = jnp.exp(log_std)
            m = ro.pi_mask[idx]
            # nominal steps (m = 0) do not enter the policy loss; their actions can lie far in the
            # tails of the Gaussian, where exp(logp - logp_old) overflows and inf * 0 turns the
            # gradient into NaN.  Evaluate those rows at a dummy point with ratio exactly 1 instead.
            on = m[:, None] > 0
            act = jnp.where(on, ro.act[idx], jax.lax.stop_gradient(mean))
            logp = _logp(mean, std, act)
            logp_old = jnp.where(m > 0, ro.logp[idx], jax.lax.stop_gradient(logp))
            ratio = jnp.exp(logp - logp_old)
            a = adv[idx]
            a_mean = jnp.sum(a * m) / jnp.maximum(m.sum(), 1.0)
            a_std = jnp.sqrt(jnp.sum((a - a_mean) ** 2 * m) / jnp.maximum(m.sum() - 1.0, 1.0))
            a = (a - a_mean) / (a_std + 1e-8)
            pg = jnp.maximum(-a * ratio, -a * jnp.clip(ratio, 1 - cfg.clip_coef, 1 + cfg.clip_coef))
            pg_loss = jnp.sum(pg * m) / jnp.maximum(m.sum(), 1.0)
            v_clip = ro.value[idx] + jnp.clip(v - ro.value[idx], -cfg.clip_coef, cfg.clip_coef)
            v_loss = 0.5 * jnp.mean(jnp.maximum((v - ret[idx]) ** 2, (v_clip - ret[idx]) ** 2))
            ent = jnp.mean(jnp.sum(jnp.log(std) + 0.5 * jnp.log(2 * jnp.pi * jnp.e), -1))
            return pg_loss - cfg.ent_coef * ent + cfg.vf_coef * v_loss

        def epoch(carry, k):
            p, opt = carry
            perm = jax.random.permutation(k, n).reshape(cfg.num_minibatches, mb)

            def minibatch(carry, idx):
                p, opt = carry
                g = jax.grad(loss_fn)(p, idx)
                upd, opt = self.tx.update(g, opt, p)
                return (optax.apply_updates(p, upd), opt), None

            (p, opt), _ = jax.lax.scan(minibatch, (p, opt), perm)
            return (p, opt), None

        (params, opt), _ = jax.lax.scan(epoch, (params, c.opt), jax.random.split(key, cfg.update_epochs))
        return c._replace(actor_params=dict(net=params, obs_rms=c.actor_params["obs_rms"]), opt=opt,
                          n_updates=c.n_updates + 1)

    # --- one environment step (Algorithm 1) --------------------------------------
    def _step_ar(self, c: CarryPPO, gate: Gate):
        cfg, env = self.cfg, self.env
        key, k_act, k_u, k_reset = jax.random.split(c.key, 4)
        obs_rms = _rms_update(c.actor_params["obs_rms"], c.obs)
        obs_n = self._norm_obs(obs_rms, c.obs)
        params = c.actor_params["net"]
        mean, log_std, v = self.net.apply(params, obs_n)
        std = jnp.exp(log_std)
        act = mean + std * jax.random.normal(k_act, mean.shape)

        q = v * jnp.sqrt(c.ret_rms.var + 1e-8)  # score in reward units
        q_bar, dist, p = K.q_upper(env), K.goal_distance(env, c.env_state), K.powers(cfg)
        rule = c.lam < 1.0
        in_s0 = (fallback_region(env, c.env_state) | K.outside_reach(c.kap, dist, p)) & rule
        nu = cfg.nu if gate.nu_scale is None else cfg.nu * gate.nu_scale
        improved = q > c.best_v + nu
        plausible = K.plausible(c.kap, q_bar - q, dist, p)
        ce = improved & plausible & ~in_s0
        if gate.no_ce is not None:  # ablation: relaxation only
            ce = ce & ~(gate.no_ce > 0)
        accept = (ce | (jax.random.uniform(k_u) < c.relax)) & ~in_s0
        fb = env.fallback(c.env_state, c.obs)
        executed = jnp.where(accept, act, fb)  # stored: the unclipped sample or the nominal action
        residual = jnp.zeros((), bool) if gate.residual is None else gate.residual > 0
        applied = jnp.clip(jnp.where(residual, fb + act, executed), self.low, self.high)
        env_state, next_obs, reward, trunc, term = env.step(c.env_state, applied)
        done = trunc | term

        # reward normalisation (gymnasium NormalizeReward)
        disc_ret = c.disc_ret * cfg.gamma + reward
        ret_rms = _rms_update(c.ret_rms, disc_ret)
        rew_n = jnp.clip(reward / jnp.sqrt(ret_rms.var + 1e-8), -10.0, 10.0)
        disc_ret = jnp.where(done, 0.0, disc_ret)

        t = c.global_step % cfg.num_steps
        ro = c.rollout
        put = lambda arr, val: arr.at[t].set(val)  # noqa: E731
        ro = Rollout(put(ro.obs, obs_n), put(ro.act, executed), put(ro.logp, _logp(mean, std, executed)),
                     put(ro.rew, rew_n), put(ro.done, done.astype(jnp.float32)), put(ro.value, v),
                     put(ro.pi_mask, accept.astype(jnp.float32)))

        # auto-reset: the next episode starts with its record and a fresh relaxation probability
        reset_state, reset_obs = env.reset(k_reset)
        sel = lambda a, b: jnp.where(done, a, b)  # noqa: E731
        kap_new = K.new_episode(c.kap, K.goal_distance(env, reset_state))
        v_dagger0 = self._record0(params, obs_rms, ret_rms, reset_state, reset_obs, kap_new)
        goal = env.goal_reached(env_state)
        extra = env.in_contaminated_area(env_state)
        rec = StepRecord(reward, accept, accept, extra, goal, done, next_obs, applied,
                         ce, improved & ~plausible & ~in_s0, improved & ~plausible & ~in_s0,
                         c.kap.k_low, c.kap.k_up, q_bar - q, dist)
        c = c._replace(
            actor_params=dict(net=params, obs_rms=obs_rms),
            rollout=ro,
            ret_rms=ret_rms,
            disc_ret=disc_ret,
            env_state=jax.tree.map(sel, reset_state, env_state),
            obs=sel(reset_obs, next_obs),
            best_v=sel(v_dagger0, jnp.where(ce, q, c.best_v)),
            relax=sel(gate.p_rel, c.relax * c.lam),
            key=key,
            kap=jax.tree.map(sel, kap_new, c.kap),
            global_step=c.global_step + 1,
        )
        return c, rec

    def run_steps(self, c: CarryPPO, gate: Gate, n_steps: int):
        """``n_steps`` must be a multiple of the rollout length; one PPO update after each rollout."""
        n = self.cfg.num_steps
        assert n_steps % n == 0, (n_steps, n)

        def rollout(c, _):
            c, rec = jax.lax.scan(lambda cc, _: self._step_ar(cc, gate), c, None, length=n)
            key, k_upd = jax.random.split(c.key)
            c = self._update(c._replace(key=key), self._norm_obs(c.actor_params["obs_rms"], c.obs), k_upd)
            return c, rec

        c, rec = jax.lax.scan(rollout, c, None, length=n_steps // n)
        return c, jax.tree.map(lambda x: x.reshape((n_steps,) + x.shape[2:]), rec)

    def evaluate(self, actor_params, key, n_episodes: int = 10, residual=False):
        """Standalone learner (residual RL: nominal action plus the mean residual)."""
        env = self.env

        def episode(k):
            st, obs = env.reset(k)

            def body(carry, _):
                st, obs, alive = carry
                mean, _, _ = self.net.apply(actor_params["net"], self._norm_obs(actor_params["obs_rms"], obs))
                a = jnp.where(residual, env.fallback(st, obs) + mean, mean)
                st2, obs2, r, trunc, term = env.step(st, jnp.clip(a, self.low, self.high))
                return (st2, obs2, alive & ~(trunc | term)), (r * alive, env.goal_reached(st2) & alive)

            _, (rs, goals) = jax.lax.scan(body, (st, obs, jnp.ones((), bool)), None, length=env.n_steps)
            return rs.sum(), goals.any()

        return jax.vmap(episode)(jax.random.split(key, n_episodes))
