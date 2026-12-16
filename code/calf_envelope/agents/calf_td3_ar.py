"""CALF-TD3: the decision rule of the paper (Algorithm 1) on top of CleanRL TD3.

The training loop runs a fixed number of environment steps and resets the environment
whenever an episode ends (terminated or truncated), as CleanRL does:

* ``env.step(state, a)`` returns ``(state, obs, reward, truncated, terminated)``;
* the TD target is ``r + gamma (1 - terminated) min Q'(s', a')`` (truncation bootstraps).

Decision rule at step ``t`` of an episode (Algorithm 1; ``calf_envelope.agents.kappa``):

* candidate ``A~_t``: uniform random before ``learning_starts``, otherwise the actor output
  plus Gaussian exploration noise;
* score ``q_t = min(Q1_targ, Q2_targ)(S_t, A~_t)``;
* in ``S_0^kappa`` (the fallback region of the task, plus the states with
  ``kappa_low(d) > kappa_up(d(S_0))``) the nominal policy acts;
* otherwise the candidate is applied if the critic test (CE)
  ``Q_dagger + nu < q_t <= Q_bar - kappa_low(d(S_t))`` holds (then ``Q_dagger <- q_t``),
  or else with probability ``p_relax lambda^t``; otherwise the nominal policy acts;
* at every episode start the record is
  ``Q_dagger_0 = Q_bar - clip(Q_bar - q(S_0, A_0^0), kappa_low(d(S_0)), kappa_up(d(S_0)))``
  and the relaxation probability restarts at ``p_relax``.

The learner is not modified: every applied transition enters the replay buffer, and the
update is CleanRL's (no target is clipped at ``Q_bar``).

Baselines: vanilla TD3 is ``p_relax = lambda = 1`` (every candidate is applied, no
fallback region).  Residual RL (``gate.residual = 1``, as ``train_td3_residual.py`` of
calfq-td3): no decision rule; the environment receives ``clip(pi_0(s) + a, low, high)``
and the buffer and the critic use the residual ``a`` itself.

Per-step records are returned; ``episode_stats`` turns them into per-episode
statistics on the host.
"""

from __future__ import annotations

from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
import optax

from . import kappa as K
from .calf_td3 import CalfTD3, Gate, TD3Config


class BufferAR(NamedTuple):
    obs: jax.Array
    next_obs: jax.Array
    act: jax.Array
    rew: jax.Array
    term: jax.Array
    ptr: jax.Array
    size: jax.Array


class CarryAR(NamedTuple):
    actor_params: Any
    actor_target: Any
    q_params: Any
    q_target: Any
    actor_opt: Any
    q_opt: Any
    buffer: BufferAR
    env_state: Any
    obs: jax.Array
    best_q: jax.Array  # record Q_dagger_t
    relax: jax.Array  # p_relax lambda^t
    lam: jax.Array
    global_step: jax.Array
    key: jax.Array
    kap: K.Kappa


class StepRecord(NamedTuple):
    reward: jax.Array
    accepted: jax.Array  # candidate applied (critic test or relaxation)
    executed: jax.Array  # same as ``accepted`` (kept for the readers of older runs)
    extra: jax.Array  # task statistic (``env.in_contaminated_area``)
    goal: jax.Array  # goal reached after the step
    done: jax.Array  # episode ended at this step
    next_obs: jax.Array  # observation after the step (before an auto-reset)
    action: jax.Array  # applied action
    crit: jax.Array = 0.0  # candidate accepted by the critic test (CE)
    band_reject: jax.Array = 0.0  # record improved, but the score is implausible (q > Q_bar - kappa_low)
    band_low: jax.Array = 0.0  # same as ``band_reject`` (kept for the readers of older runs)
    k_low: jax.Array = 0.0  # kappa coefficients
    k_up: jax.Array = 0.0
    gap: jax.Array = 0.0  # Q_bar - q_t
    dist: jax.Array = 0.0  # goal distance d(S_t)


def fallback_region(env, st):
    return env.in_fallback_region(st) if hasattr(env, "in_fallback_region") else jnp.zeros((), bool)


class CalfTD3AR(CalfTD3):
    def __init__(self, env, cfg: TD3Config = TD3Config(), horizon: int | None = None):
        super().__init__(env, cfg)
        self.horizon = horizon or env.n_steps

    # --- episode start ----------------------------------------------------------
    def init(self, key, gate: Gate, record: bool = True) -> CarryAR:
        c = super().init(key)
        n, b = self.cfg.buffer_size, c.buffer
        buffer = BufferAR(b.obs, b.next_obs, b.act, b.rew, jnp.zeros((n,)), b.ptr, b.size)
        kap = K.kappa_init(K.goal_distance(self.env, c.env_state), self.cfg)
        c = CarryAR(*c[:6], buffer, c.env_state, c.obs, c.best_q, gate.p_rel, gate.lam, c.global_step, c.key, kap)
        return self._initial_record(c) if record else c

    def _score(self, c: CarryAR, obs, act):
        return jnp.minimum(*self.qnet.apply(c.q_target, obs, act))

    def _record0(self, c: CarryAR, env_state, obs, kap):
        """Starting level of the record of an episode that starts at ``env_state``."""
        q0 = self._score(c, obs, self.env.fallback(env_state, obs))
        return K.record0(kap, self._q_upper(c), q0, K.goal_distance(self.env, env_state), K.powers(self.cfg))

    def _initial_record(self, c: CarryAR) -> CarryAR:
        return c._replace(best_q=self._record0(c, c.env_state, c.obs, c.kap))

    def _episode_start(self, c: CarryAR, done) -> CarryAR:
        """Quantities fixed at an episode start besides the record (SAC: the ceiling)."""
        return c

    def _q_upper(self, c: CarryAR):
        """Ceiling ``Q_bar`` of the score."""
        return K.q_upper(self.env)

    # --- learner ----------------------------------------------------------------
    def _update(self, c: CarryAR, key) -> CarryAR:
        cfg = self.cfg
        k_idx, k_noise = jax.random.split(key)
        idx = jax.random.randint(k_idx, (cfg.batch_size,), 0, jnp.maximum(c.buffer.size, 1))
        b = c.buffer
        obs, nobs, act, rew, term = b.obs[idx], b.next_obs[idx], b.act[idx], b.rew[idx], b.term[idx]
        noise = jnp.clip(
            jax.random.normal(k_noise, act.shape) * cfg.policy_noise, -cfg.noise_clip, cfg.noise_clip
        ) * self.action_scale
        # target policy smoothing, clipped to the action box per component
        next_act = jnp.clip(self.actor.apply(c.actor_target, nobs) + noise, self.low, self.high)
        q1_t, q2_t = self.qnet.apply(c.q_target, nobs, next_act)
        target = jax.lax.stop_gradient(rew + cfg.gamma * (1.0 - term) * jnp.minimum(q1_t, q2_t))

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

    def _propose(self, c: CarryAR, key):
        """Candidate after warm-up: actor output plus Gaussian exploration noise."""
        pol_act = self.actor.apply(c.actor_params, c.obs)
        pol_act = pol_act + jax.random.normal(key, pol_act.shape) * self.action_scale * self.cfg.exploration_noise
        return jnp.clip(pol_act, self.low, self.high)

    # --- one environment step (Algorithm 1) --------------------------------------
    def _step_ar(self, c: CarryAR, gate: Gate):
        cfg, env = self.cfg, self.env
        key, k_rand, k_noise, k_u, k_upd, k_reset = jax.random.split(c.key, 6)

        rand_act = jax.random.uniform(k_rand, (env.action_dim,), minval=self.low, maxval=self.high)
        act = jnp.where(c.global_step < cfg.learning_starts, rand_act, self._propose(c, k_noise))
        q = self._score(c, c.obs, act)
        q_bar, dist, p = self._q_upper(c), K.goal_distance(env, c.env_state), K.powers(cfg)

        # S_0^kappa: the decision rule is off for the baselines (lambda = 1)
        rule = c.lam < 1.0
        in_s0 = (fallback_region(env, c.env_state) | K.outside_reach(c.kap, dist, p)) & rule
        nu = cfg.nu if gate.nu_scale is None else cfg.nu * gate.nu_scale
        improved = q > c.best_q + nu
        plausible = K.plausible(c.kap, q_bar - q, dist, p)
        ce = improved & plausible & ~in_s0
        if gate.no_ce is not None:  # ablation: relaxation only
            ce = ce & ~(gate.no_ce > 0)
        accept = (ce | (jax.random.uniform(k_u) < c.relax)) & ~in_s0
        fb = env.fallback(c.env_state, c.obs)
        executed = jnp.where(accept, act, fb)
        residual = jnp.zeros((), bool) if gate.residual is None else gate.residual > 0
        applied = jnp.where(residual, jnp.clip(fb + act, self.low, self.high), executed)

        env_state, next_obs, reward, trunc, term = env.step(c.env_state, applied)
        done = trunc | term
        goal = env.goal_reached(env_state)
        extra = env.in_contaminated_area(env_state)

        # the learner receives the applied transition (residual RL: the residual itself)
        b, n = c.buffer, cfg.buffer_size
        put = lambda arr, val: arr.at[b.ptr].set(val)  # noqa: E731
        buffer = BufferAR(
            obs=put(b.obs, c.obs),
            next_obs=put(b.next_obs, next_obs),
            act=put(b.act, jnp.where(residual, act, executed)),
            rew=put(b.rew, reward),
            term=put(b.term, term.astype(jnp.float32)),
            ptr=(b.ptr + 1) % n,
            size=jnp.minimum(b.size + 1, n),
        )

        # auto-reset: the next episode starts with its record and a fresh relaxation probability
        reset_state, reset_obs = env.reset(k_reset)
        sel = lambda a, b_: jnp.where(done, a, b_)  # noqa: E731
        kap_new = K.new_episode(c.kap, K.goal_distance(env, reset_state))
        c_new = self._episode_start(c, done)
        q_dagger0 = self._record0(c_new, reset_state, reset_obs, kap_new)
        rec = StepRecord(reward, accept, accept, extra, goal, done, next_obs, applied,
                         ce, improved & ~plausible & ~in_s0, improved & ~plausible & ~in_s0,
                         c.kap.k_low, c.kap.k_up, q_bar - q, dist)
        c = c_new._replace(
            buffer=buffer,
            env_state=jax.tree.map(sel, reset_state, env_state),
            obs=sel(reset_obs, next_obs),
            best_q=sel(q_dagger0, jnp.where(ce, q, c.best_q)),
            relax=sel(gate.p_rel, c.relax * c.lam),
            key=key,
            kap=jax.tree.map(sel, kap_new, c.kap),
        )
        c = jax.lax.cond(c.global_step > cfg.learning_starts, lambda cc: self._update(cc, k_upd), lambda cc: cc, c)
        c = c._replace(global_step=c.global_step + 1)
        return c, rec

    def run_steps(self, c: CarryAR, gate: Gate, n_steps: int):
        return jax.lax.scan(lambda cc, _: self._step_ar(cc, gate), c, None, length=n_steps)

    def evaluate(self, actor_params, key, n_episodes: int = 10, residual=False):
        """Standalone learner (residual RL: nominal action plus the deterministic residual)."""
        env = self.env

        def episode(k):
            st, obs = env.reset(k)

            def body(carry, _):
                st, obs, alive = carry
                a = self.actor.apply(actor_params, obs)
                a = jnp.where(residual, jnp.clip(env.fallback(st, obs) + a, self.low, self.high), a)
                st2, obs2, r, trunc, term = env.step(st, a)
                return (st2, obs2, alive & ~(trunc | term)), (r * alive, env.goal_reached(st2) & alive)

            _, (rs, goals) = jax.lax.scan(body, (st, obs, jnp.ones((), bool)), None, length=env.n_steps)
            return rs.sum(), goals.any()

        return jax.vmap(episode)(jax.random.split(key, n_episodes))


def episode_stats(rec: StepRecord, step0: int = 0):
    """Per-episode statistics of one run from its per-step records (numpy arrays)."""
    done = np.asarray(rec.done)
    ends = np.flatnonzero(done)
    starts = np.concatenate([[0], ends[:-1] + 1])
    out = dict(ret=[], goal=[], nab=[], nab_exec=[], extra=[], length=[], end_step=[], crit=[], band_reject=[], band_low=[], k_low=[], k_up=[])
    for s, e in zip(starts, ends):
        sl = slice(s, e + 1)
        out["ret"].append(rec.reward[sl].sum())
        out["goal"].append(bool(rec.goal[e]))
        out["nab"].append(rec.accepted[sl].mean())
        out["nab_exec"].append(rec.executed[sl].mean())
        out["extra"].append(bool(rec.extra[e]))
        out["length"].append(e + 1 - s)
        out["end_step"].append(step0 + e + 1)
        out["crit"].append(np.mean(rec.crit[sl]))
        out["band_reject"].append(np.mean(rec.band_reject[sl]))
        out["band_low"].append(np.mean(rec.band_low[sl]))
        out["k_low"].append(np.asarray(rec.k_low)[e] if np.ndim(rec.k_low) else 0.0)
        out["k_up"].append(np.asarray(rec.k_up)[e] if np.ndim(rec.k_up) else 0.0)
    return {k: np.array(v) for k, v in out.items()}, (ends[-1] + 1 if len(ends) else 0)
