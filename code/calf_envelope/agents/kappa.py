"""Comparison functions of the CALF decision rule (Section III of the paper).

``kappa_low(d) = k_low d**p_low`` and ``kappa_up(d) = k_up d**p_up`` with ``d`` the goal
distance; the coefficients come from ``scripts/kappa_calibrate.py`` and
``scripts/kappa_choose.py`` and are stored in ``calf_envelope.presets``.  They are
constants, so they are fixed within every episode, as the theory requires.

With ``Q_bar`` the ceiling of the score (``q_upper`` for TD3 and PPO, plus the entropy
bound for SAC):

* critic test (CE):  ``Q_dagger + nu < q <= Q_bar - kappa_low(d(S_t))``
  (the second inequality is ``plausible``);
* starting level of the record:
  ``Q_dagger_0 = Q_bar - clip(Q_bar - q(S_0, A_0^0), kappa_low(d(S_0)), kappa_up(d(S_0)))``
  (``record0``);
* episode region ``S_0^kappa = S_0 U {s : kappa_low(d(s)) > kappa_up(d(S_0))}``
  (``outside_reach``).

Without coefficients (``kappa_low is None``: vanilla and residual baselines) the
functions are ``kappa_low = 0`` and ``kappa_up = inf``.
"""

from __future__ import annotations

from typing import NamedTuple

import jax.numpy as jnp

S_MIN = 1e-3  # states closer to the goal set do not enter the calibration statistics


class Kappa(NamedTuple):
    k_low: jnp.ndarray
    k_up: jnp.ndarray
    s0: jnp.ndarray  # goal distance at the episode start


def goal_distance(env, st):
    if hasattr(env, "kappa_dist"):
        return env.kappa_dist(st)
    return env.goal_dist(st.x)


def q_upper(env) -> float:
    """Bound ``Q_bar_r`` on the return: 0 for non-positive rewards, else the one-time bonus."""
    return float(getattr(env, "q_upper", 0.0))


def powers(cfg):
    """(p_low, p_up) of the agent config."""
    if cfg.kappa_low is None:
        return 2.0, 0.5
    return float(cfg.kappa_low[1]), float(cfg.kappa_up[1])


def kappa_init(s0, cfg) -> Kappa:
    if cfg.kappa_low is None:
        k_low, k_up = jnp.zeros(()), jnp.array(jnp.inf)
    else:
        k_low, k_up = jnp.array(float(cfg.kappa_low[0])), jnp.array(float(cfg.kappa_up[0]))
    return Kappa(k_low, k_up, jnp.asarray(s0, jnp.float32))


def new_episode(kap: Kappa, s0) -> Kappa:
    return kap._replace(s0=jnp.asarray(s0, jnp.float32))


def bounds(kap: Kappa, s, p):
    s = jnp.maximum(s, 0.0)
    return kap.k_low * s ** p[0], kap.k_up * s ** p[1]


def plausible(kap: Kappa, gap, s, p):
    """Upper bound of the test: ``gap = Q_bar - q >= kappa_low(d)``."""
    return gap >= bounds(kap, s, p)[0]


def record0(kap: Kappa, q_bar, q0, s0, p):
    """Starting level of the record from the score ``q0`` of the nominal action at ``S_0``."""
    lo, hi = bounds(kap, s0, p)
    return q_bar - jnp.clip(q_bar - q0, lo, hi)


def outside_reach(kap: Kappa, s, p):
    """``kappa_low(d(s)) > kappa_up(d(S_0))``: the added part of ``S_0^kappa``."""
    return bounds(kap, s, p)[0] > bounds(kap, kap.s0, p)[1]
