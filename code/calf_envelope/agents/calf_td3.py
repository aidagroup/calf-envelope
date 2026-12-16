"""CALF on top of TD3, entirely in JAX (port of ``calf-enhance/run/train_calfq.py``).

One training run = one seed of one CALF configuration.  Runs are pure
functions of a PRNG key and the gate parameters, so many seeds and modes are
trained at once with ``jax.vmap``.

The backbone is CleanRL TD3 with its default hyperparameters.  The CALF gate
follows Algorithm ``alg:enhance`` of the EDM paper as implemented in
``train_calfq.py`` (fixed modes: ``calfq_anneal=False``):

* the learner proposes ``a`` (uniform random before ``learning_starts``,
  otherwise ``actor(obs)`` plus Gaussian exploration noise);
* ``q = min(Q1_targ, Q2_targ)(obs, a)``; the deterministic acceptance is
  ``q > Q_dagger + nu``, after which ``Q_dagger <- q``;
* the probabilistic acceptance is ``U < p_rel * lambda^t`` with ``t`` counted
  from the start of the episode; ``Q_dagger = -inf`` and the relaxation
  probability is reset to ``p_rel`` at each episode start;
* otherwise the fallback action is executed;
* selective buffer: the transition ``(obs, a, r, obs')`` with the *learner*
  action is stored only if the learner action counts as accepted.

``legacy_mask=True`` reproduces a detail of the original code: the "accepted"
mask that drives the selective buffer and the fallback-usage statistics is
recomputed with a fresh uniform sample and the already-decayed relaxation
probability, i.e. independently of the draw that selected the executed
action.  ``legacy_mask=False`` uses the executed decision instead.

``p_rel = 1, lambda = 1`` makes every learner action accepted: this is
vanilla TD3.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, NamedTuple

import flax.linen as nn
import jax
import jax.numpy as jnp
import optax


# ---------------------------------------------------------------------------
# networks (PyTorch nn.Linear initialisation, as in CleanRL)
# ---------------------------------------------------------------------------
class TorchDense(nn.Module):
    features: int

    @nn.compact
    def __call__(self, x):
        fan_in = x.shape[-1]
        bound = 1.0 / jnp.sqrt(fan_in)
        w = self.param(
            "kernel",
            lambda k, s: jax.random.uniform(k, s, jnp.float32, -bound, bound),
            (fan_in, self.features),
        )
        b = self.param(
            "bias",
            lambda k, s: jax.random.uniform(k, s, jnp.float32, -bound, bound),
            (self.features,),
        )
        return x @ w + b


class Actor(nn.Module):
    action_dim: int
    action_scale: Any
    action_bias: Any

    @nn.compact
    def __call__(self, obs):
        x = nn.relu(TorchDense(256)(obs))
        x = nn.relu(TorchDense(256)(x))
        x = jnp.tanh(TorchDense(self.action_dim)(x))
        return x * self.action_scale + self.action_bias


class QNet(nn.Module):
    @nn.compact
    def __call__(self, obs, act):
        x = jnp.concatenate([obs, act], -1)
        x = nn.relu(TorchDense(256)(x))
        x = nn.relu(TorchDense(256)(x))
        return TorchDense(1)(x)[..., 0]


class DoubleQ(nn.Module):
    @nn.compact
    def __call__(self, obs, act):
        q1 = QNet(name="q1")(obs, act)
        q2 = QNet(name="q2")(obs, act)
        return q1, q2


# ---------------------------------------------------------------------------
# configuration and state
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class TD3Config:
    learning_rate: float = 3e-4
    buffer_size: int = 1_000_000
    gamma: float = 0.99
    tau: float = 0.005
    batch_size: int = 256
    policy_noise: float = 0.2
    exploration_noise: float = 0.1
    learning_starts: int = 25_000
    policy_frequency: int = 2
    noise_clip: float = 0.5
    # CALF decision rule (calf_envelope.agents.kappa)
    nu: float = 0.01  # margin nu_bar in reward units
    kappa_low: tuple | None = None  # (k, p): kappa_low(d) = k d**p; None: vanilla and residual baselines
    kappa_up: tuple | None = None
    # only the fixed-length EDM loop ``CalfTD3`` below (legacy runs); the final agents store
    # every applied transition (``calf_td3_ar``)
    selective_buffer: bool = True
    legacy_mask: bool = True


class Gate(NamedTuple):
    """Relaxation schedule.

    Fixed modes: ``relax`` starts at ``p_rel`` and is multiplied by ``lam`` at every step.
    Annealed schedule (``anneal = 1``, ``train_calfq.py --calfq-anneal``): ``p_rel`` and
    ``lam`` are the initial values ``p_0``, ``lambda_0``; at each episode start, with
    ``frac = min(global_step / anneal_steps, 1)``, the relaxation probability becomes
    ``p_0 + (1 - p_0) frac`` and the decay is chosen so that the per-episode relaxation
    budget ``sum_t p lam^t`` moves linearly from its initial value to ``T``.
    """

    p_rel: jax.Array
    lam: jax.Array
    anneal: jax.Array  # 0 or 1
    anneal_steps: jax.Array  # total_timesteps * anneal_frac
    # residual RL baseline (1): executed action = clip(nominal(s) + learner action), no gate
    residual: jax.Array | None = None
    # ablation (1): the critic test (CE) is off, the candidate is applied only by relaxation
    no_ce: jax.Array | None = None
    # sensitivity study: per-run multiplier of the margin nu (inf: the critic test never passes)
    nu_scale: jax.Array | None = None


def _geom_sum(lam, horizon):
    """sum_{t<T} lam^t for lam in [0, 1]; ``lam**T`` is written as exp(T log lam) since
    XLA's large integer powers of a loop-carried value can return NaN."""
    lam_c = jnp.clip(lam, 1e-30, 1.0 - 1e-7)
    return jnp.where(lam >= 1.0, float(horizon), (1 - jnp.exp(horizon * jnp.log(lam_c))) / (1 - lam_c))


def episode_gate(gate: Gate, global_step, horizon: int):
    """Relaxation probability and decay used in the episode that starts at ``global_step``."""
    frac = jnp.clip(global_step / jnp.maximum(gate.anneal_steps, 1.0), 0.0, 1.0)
    p = gate.p_rel + (1.0 - gate.p_rel) * frac
    ref0 = gate.p_rel * _geom_sum(gate.lam, horizon)
    target = (ref0 + (horizon - ref0) * frac) / p

    def bisect(_, lohi):
        lo, hi = lohi
        mid = (lo + hi) / 2
        below = _geom_sum(mid, horizon) < target
        return jnp.where(below, mid, lo), jnp.where(below, hi, mid)

    lo, hi = jax.lax.fori_loop(0, 60, bisect, (jnp.zeros(()), jnp.ones(())))
    lam = jnp.where(frac >= 1.0, 1.0, (lo + hi) / 2)
    on = gate.anneal > 0
    return gate._replace(p_rel=jnp.where(on, p, gate.p_rel), lam=jnp.where(on, lam, gate.lam))


class Buffer(NamedTuple):
    obs: jax.Array
    next_obs: jax.Array
    act: jax.Array
    rew: jax.Array
    ptr: jax.Array
    size: jax.Array


class Carry(NamedTuple):
    actor_params: Any
    actor_target: Any
    q_params: Any
    q_target: Any
    actor_opt: Any
    q_opt: Any
    buffer: Buffer
    env_state: Any
    obs: jax.Array
    best_q: jax.Array
    relax: jax.Array
    global_step: jax.Array
    key: jax.Array


class EpisodeStats(NamedTuple):
    ret: jax.Array
    goal: jax.Array
    nab: jax.Array  # fraction of steps counted as learner-accepted (paper's NAB)
    nab_exec: jax.Array  # fraction of steps at which the learner action was executed
    cost_steps: jax.Array  # steps spent in the contaminated region
    end_step: jax.Array


# ---------------------------------------------------------------------------
# agent
# ---------------------------------------------------------------------------
class CalfTD3:
    def __init__(self, env, cfg: TD3Config = TD3Config()):
        self.env = env
        self.cfg = cfg
        low, high = env.action_low, env.action_high
        self.low, self.high = low, high
        self.action_scale = (high - low) / 2.0
        self.action_bias = (high + low) / 2.0
        self.actor = Actor(env.action_dim, self.action_scale, self.action_bias)
        self.qnet = DoubleQ()
        self.actor_tx = optax.adam(cfg.learning_rate)
        self.q_tx = optax.adam(cfg.learning_rate)

    # --- initialisation ------------------------------------------------------
    def init(self, key) -> Carry:
        k_actor, k_q, k_env, key = jax.random.split(key, 4)
        obs_dim, act_dim = self.env.obs_dim, self.env.action_dim
        dummy_obs = jnp.zeros((obs_dim,))
        dummy_act = jnp.zeros((act_dim,))
        actor_params = self.actor.init(k_actor, dummy_obs)
        q_params = self.qnet.init(k_q, dummy_obs, dummy_act)
        n = self.cfg.buffer_size
        buffer = Buffer(
            obs=jnp.zeros((n, obs_dim)),
            next_obs=jnp.zeros((n, obs_dim)),
            act=jnp.zeros((n, act_dim)),
            rew=jnp.zeros((n,)),
            ptr=jnp.zeros((), jnp.int32),
            size=jnp.zeros((), jnp.int32),
        )
        env_state, obs = self.env.reset(k_env)
        return Carry(
            actor_params=actor_params,
            actor_target=actor_params,
            q_params=q_params,
            q_target=q_params,
            actor_opt=self.actor_tx.init(actor_params),
            q_opt=self.q_tx.init(q_params),
            buffer=buffer,
            env_state=env_state,
            obs=obs,
            best_q=jnp.array(-jnp.inf),
            relax=jnp.array(1.0),  # overwritten at the first episode start
            global_step=jnp.zeros((), jnp.int32),
            key=key,
        )

    # --- TD3 update ------------------------------------------------------------
    def _update(self, c: Carry, key) -> Carry:
        cfg = self.cfg
        k_idx, k_noise = jax.random.split(key)
        idx = jax.random.randint(k_idx, (cfg.batch_size,), 0, jnp.maximum(c.buffer.size, 1))
        obs, nobs = c.buffer.obs[idx], c.buffer.next_obs[idx]
        act, rew = c.buffer.act[idx], c.buffer.rew[idx]

        noise = jnp.clip(
            jax.random.normal(k_noise, act.shape) * cfg.policy_noise, -cfg.noise_clip, cfg.noise_clip
        ) * self.action_scale
        # CleanRL clamps with the bounds of the first action component
        next_act = jnp.clip(
            self.actor.apply(c.actor_target, nobs) + noise, self.low[0], self.high[0]
        )
        q1_t, q2_t = self.qnet.apply(c.q_target, nobs, next_act)
        # episodes end by truncation only: always bootstrap
        target = jax.lax.stop_gradient(rew + cfg.gamma * jnp.minimum(q1_t, q2_t))

        def q_loss(qp):
            q1, q2 = self.qnet.apply(qp, obs, act)
            return jnp.mean((q1 - target) ** 2) + jnp.mean((q2 - target) ** 2)

        q_grads = jax.grad(q_loss)(c.q_params)
        q_upd, q_opt = self.q_tx.update(q_grads, c.q_opt, c.q_params)
        q_params = optax.apply_updates(c.q_params, q_upd)

        def actor_branch(_):
            def a_loss(ap):
                q1, _ = self.qnet.apply(q_params, obs, self.actor.apply(ap, obs))
                return -jnp.mean(q1)

            a_grads = jax.grad(a_loss)(c.actor_params)
            a_upd, a_opt = self.actor_tx.update(a_grads, c.actor_opt, c.actor_params)
            actor_params = optax.apply_updates(c.actor_params, a_upd)
            soft = lambda t, p: cfg.tau * p + (1 - cfg.tau) * t  # noqa: E731
            return (
                actor_params,
                a_opt,
                jax.tree.map(soft, c.actor_target, actor_params),
                jax.tree.map(soft, c.q_target, q_params),
            )

        def no_actor(_):
            return c.actor_params, c.actor_opt, c.actor_target, c.q_target

        actor_params, actor_opt, actor_target, q_target = jax.lax.cond(
            c.global_step % cfg.policy_frequency == 0, actor_branch, no_actor, None
        )
        return c._replace(
            actor_params=actor_params,
            actor_opt=actor_opt,
            actor_target=actor_target,
            q_params=q_params,
            q_opt=q_opt,
            q_target=q_target,
        )

    # --- one environment step ---------------------------------------------------
    def _step(self, c: Carry, gate: Gate):
        cfg, env = self.cfg, self.env
        key, k_rand, k_noise, k_u1, k_u2, k_upd = jax.random.split(c.key, 6)

        rand_act = jax.random.uniform(k_rand, (env.action_dim,), minval=self.low, maxval=self.high)
        pol_act = self.actor.apply(c.actor_params, c.obs)
        pol_act = pol_act + jax.random.normal(k_noise, pol_act.shape) * self.action_scale * cfg.exploration_noise
        pol_act = jnp.clip(pol_act, self.low, self.high)
        act = jnp.where(c.global_step < cfg.learning_starts, rand_act, pol_act)

        q1, q2 = self.qnet.apply(c.q_target, c.obs, act)
        q = jnp.minimum(q1, q2)
        improved = q > c.best_q + cfg.nu
        fb = env.fallback(c.env_state, c.obs)
        accept_exec = improved | (jax.random.uniform(k_u1) < c.relax)
        executed = jnp.where(accept_exec, act, fb)
        relax = c.relax * gate.lam
        if cfg.legacy_mask:
            accept_mask = improved | (jax.random.uniform(k_u2) < relax)
        else:
            accept_mask = accept_exec

        env_state, next_obs, reward, done = env.step(c.env_state, executed)
        goal = env.goal_reached(env_state)
        in_cost = env.in_contaminated_area(env_state)
        best_q = jnp.where(improved, q, c.best_q)

        # store (obs, learner action, reward, true next obs)
        store = accept_mask | (not cfg.selective_buffer)
        b = c.buffer
        n = cfg.buffer_size
        buffer = Buffer(
            obs=b.obs.at[b.ptr].set(jnp.where(store, c.obs, b.obs[b.ptr])),
            next_obs=b.next_obs.at[b.ptr].set(jnp.where(store, next_obs, b.next_obs[b.ptr])),
            act=b.act.at[b.ptr].set(jnp.where(store, act, b.act[b.ptr])),
            rew=b.rew.at[b.ptr].set(jnp.where(store, reward, b.rew[b.ptr])),
            ptr=jnp.where(store, (b.ptr + 1) % n, b.ptr),
            size=jnp.where(store, jnp.minimum(b.size + 1, n), b.size),
        )

        c = c._replace(
            buffer=buffer, env_state=env_state, obs=next_obs, best_q=best_q, relax=relax, key=key
        )
        c = jax.lax.cond(
            c.global_step > cfg.learning_starts, lambda cc: self._update(cc, k_upd), lambda cc: cc, c
        )
        c = c._replace(global_step=c.global_step + 1)
        info = (reward, accept_mask, accept_exec, in_cost, goal)
        return c, info

    # --- one episode ---------------------------------------------------------------
    def run_episode(self, c: Carry, gate: Gate):
        """Reset the episode, run ``env.n_steps`` steps, return per-episode stats."""
        key, k_reset = jax.random.split(c.key)
        gate = episode_gate(gate, c.global_step, self.env.n_steps)
        env_state, obs = self.env.reset(k_reset)
        c = c._replace(
            env_state=env_state, obs=obs, best_q=jnp.array(-jnp.inf), relax=gate.p_rel, key=key
        )
        c, (rew, mask, exe, cost, goal) = jax.lax.scan(
            lambda cc, _: self._step(cc, gate), c, None, length=self.env.n_steps
        )
        stats = EpisodeStats(
            ret=rew.sum(),
            goal=goal[-1],
            nab=mask.mean(),
            nab_exec=exe.mean(),
            cost_steps=cost.sum(),
            end_step=c.global_step,
        )
        return c, stats

    def run_episodes(self, c: Carry, gate: Gate, n_episodes: int):
        return jax.lax.scan(lambda cc, _: self.run_episode(cc, gate), c, None, length=n_episodes)

    # --- evaluation of the standalone learned policy ----------------------------
    def evaluate(self, actor_params, key, n_episodes: int = 10):
        env = self.env

        def episode(k):
            st, obs = env.reset(k)

            def body(carry, _):
                st, obs = carry
                a = self.actor.apply(actor_params, obs)
                st, obs, r, _ = env.step(st, a)
                return (st, obs), r

            (st, _), rs = jax.lax.scan(body, (st, obs), None, length=env.n_steps)
            return rs.sum(), env.goal_reached(st)

        return jax.vmap(episode)(jax.random.split(key, n_episodes))


def nab_lambda(nab_low: float, horizon: int, p_rel: float = 1.0) -> float:
    """Solve (1/T) sum_{t<T} p_rel * lam^t = nab_low for lam (bisection)."""
    lo, hi = 0.0, 1.0
    for _ in range(200):
        mid = (lo + hi) / 2
        val = p_rel * (1 - mid**horizon) / (1 - mid) / horizon
        if val < nab_low:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2
