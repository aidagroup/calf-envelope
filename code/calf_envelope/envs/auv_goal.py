"""AUV as a goal-reaching task with early termination (auto-reset protocol).

The dynamics, reward and goal set are those of ``calf_envelope.envs.auv`` (EDM /
CALF-wrapper AUV): the episode terminates with success when the vehicle enters
the hole ``|x| <= 0.4, y >= 4`` at the surface.  There is no failure; the flag
``fail`` records whether the vehicle has entered the high-cost (contaminated)
zone during the episode, reported as ``in_contaminated_area``.

The fallback is the PD controller of the CALF-wrapper paper (``kp_y = 0.6``,
target height ``4 + margin``), with configurable gains.  The fallback region
``S_0`` is the lock neighbourhood of the wrapper:
``hypot(max(|x| - 0.4, 0), max(4 - y, 0)) <= s0_radius`` (d* = 0.16).
"""

from __future__ import annotations

from dataclasses import dataclass

import jax
import jax.numpy as jnp

from .auv import AUV, GRAVITY, HOLE_WIDTH, MASS, MAX_F_LAT, MAX_F_LONG, TOP_Y
from .goal_tasks import GState


@dataclass(frozen=True)
class AUVGoalTask:
    name: str = "auv_g"
    n_steps: int = 1500
    reward_scale: float = 1.0
    s0_radius: float = 0.16
    # fallback PD (CALF-wrapper gains by default)
    kp_y: float = 0.6
    kd_y: float = 1.2
    kp_x: float = 1.5
    kd_x: float = 0.8
    y_margin: float = 0.1
    x_gate_y: float = -1.0  # the fallback centres x only above this height (default: always)
    obs_dim: int = 7
    action_dim: int = 2

    @property
    def base(self):
        return AUV()

    @property
    def action_low(self):
        return jnp.array([-MAX_F_LONG, -MAX_F_LAT])

    @property
    def action_high(self):
        return jnp.array([MAX_F_LONG, MAX_F_LAT])

    def unscaled_return(self, ret):
        return ret

    def reset(self, key):
        s = self.base.init_state(key)
        f = jnp.zeros((), bool)
        return GState(s, jnp.zeros((), jnp.int32), f, AUV.in_high_cost_area(s)), AUV.observe(s)

    def step(self, st: GState, action):
        s = AUV._physics(st.x, action)
        success = AUV.in_hole(s)
        s = jnp.where(success, s.at[3:].set(0.0), s)
        reward = self.reward_scale * AUV.reward(s)
        new = GState(s, st.t + 1, success, st.fail | AUV.in_high_cost_area(s))
        return new, AUV.observe(s), reward, new.t >= self.n_steps, success

    def fallback(self, st: GState, obs):
        x, y, c, s, vx, vy = obs[0], obs[1], obs[2], obs[3], obs[4], obs[5]
        fy = GRAVITY * MASS + self.kp_y * (TOP_Y + self.y_margin - y) - self.kd_y * vy
        fx = jnp.where(y > self.x_gate_y, -self.kp_x * x - self.kd_x * vx, -self.kd_x * vx)
        f_long = jnp.clip(c * fx + s * fy, -MAX_F_LONG, MAX_F_LONG)
        f_lat = jnp.clip(-s * fx + c * fy, -MAX_F_LAT, MAX_F_LAT)
        return jnp.array([f_long, f_lat])

    def goal_dist(self, x):
        return jnp.hypot(jnp.maximum(jnp.abs(x[0]) - HOLE_WIDTH / 2, 0.0), jnp.maximum(TOP_Y - x[1], 0.0))

    def in_fallback_region(self, st: GState):
        return (self.s0_radius > 0) & (self.goal_dist(st.x) <= self.s0_radius)

    def sample_s0(self, key, n):
        d = self.s0_radius
        lo = jnp.array([-(HOLE_WIDTH / 2 + d), TOP_Y - d, 0.0, -d, -d, -d])
        hi = jnp.array([HOLE_WIDTH / 2 + d, TOP_Y, 2 * jnp.pi, d, d, d])
        xs = jax.random.uniform(key, (4 * n, 6), minval=lo, maxval=hi)
        keep = jax.vmap(self.goal_dist)(xs) <= d
        return xs[jnp.argsort(~keep)[:n]]

    def reward_range_s0(self, n=20000, seed=0):
        """r^+ - r^- of the per-step reward over S_0 (the reward does not depend on the action)."""
        xs = self.sample_s0(jax.random.PRNGKey(seed), n)
        r = self.reward_scale * jax.vmap(AUV.reward)(xs)
        return float(r.max() - r.min())

    def goal_reached(self, st: GState):
        return st.success

    def in_contaminated_area(self, st: GState):
        return st.fail


def auv_goal(**kw):
    return AUVGoalTask(**kw)
