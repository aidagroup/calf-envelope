"""Cart-pole swing-up as a goal-reaching task with early termination (auto-reset protocol).

Dynamics, reward and fallback are those of ``calf_envelope.envs.cartpole``
(CALF-wrapper cart-pole).  The episode terminates with success when the
observation enters the goal set of the wrapper (``goal_obs``); there is no
failure.  The fallback region ``S_0`` is a neighbourhood of the goal set:
the normalised goal error ``max_i |obs_i - target_i| / tol_i`` is at most
``1 + s0_radius``.
"""

from __future__ import annotations

from dataclasses import dataclass

import jax
import jax.numpy as jnp

from .cartpole import FORCE_MAG, CartPoleSwingup
from .goal_tasks import GState

TARGET = jnp.array([0.0, 0.0, 1.0, 0.0, 0.0])
TOL = jnp.array([0.3, 0.3, 0.05, 0.05, 0.05])


@dataclass(frozen=True)
class CartPoleGoalTask:
    name: str = "cartpole_g"
    n_steps: int = 1000
    reward_scale: float = 1.0
    s0_radius: float = 1.0  # in units of the goal tolerance
    obs_dim: int = 5
    action_dim: int = 1

    @property
    def base(self):
        return CartPoleSwingup()

    @property
    def action_low(self):
        return jnp.array([-FORCE_MAG])

    @property
    def action_high(self):
        return jnp.array([FORCE_MAG])

    def unscaled_return(self, ret):
        return ret

    def reset(self, key):
        s = self.base.init_state(key)
        f = jnp.zeros((), bool)
        return GState(s, jnp.zeros((), jnp.int32), f, f), CartPoleSwingup.observe(s)

    def _err(self, s):
        return jnp.max(jnp.abs(CartPoleSwingup.observe(s) - TARGET) / TOL)

    def step(self, st: GState, action):
        s = CartPoleSwingup._physics(st.x, action)
        success = self._err(s) < 1.0
        reward = self.reward_scale * CartPoleSwingup.reward(s)
        new = GState(s, st.t + 1, success, st.fail)
        return new, CartPoleSwingup.observe(s), reward, new.t >= self.n_steps, success

    def fallback(self, st: GState, obs):
        return self.base.fallback(None, obs)

    def goal_dist(self, s):
        return jnp.maximum(self._err(s) - 1.0, 0.0)

    def in_fallback_region(self, st: GState):
        return (self.s0_radius > 0) & (self.goal_dist(st.x) <= self.s0_radius)

    def sample_s0(self, key, n):
        r = 1.0 + self.s0_radius
        half = jnp.array([0.3, 0.3, 0.05, 0.05]) * r  # x, x_dot, theta, theta_dot
        xs = jax.random.uniform(key, (4 * n, 4), minval=-half, maxval=half)
        keep = jax.vmap(self._err)(xs) <= r
        return xs[jnp.argsort(~keep)[:n]]

    def reward_range_s0(self, n=20000, seed=0):
        """r^+ - r^- of the per-step reward over S_0 (the reward does not depend on the action)."""
        xs = self.sample_s0(jax.random.PRNGKey(seed), n)
        r = self.reward_scale * jax.vmap(CartPoleSwingup.reward)(xs)
        return float(r.max() - r.min())

    def goal_reached(self, st: GState):
        return st.success

    def in_contaminated_area(self, st: GState):
        return st.fail


def cartpole_goal(**kw):
    return CartPoleGoalTask(**kw)
