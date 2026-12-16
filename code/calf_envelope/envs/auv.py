"""Autonomous underwater vehicle (AUV) of the EDM paper, in JAX.

Transcribed from ``calf-enhance`` (``src/envs/underwaterdrone.py``,
``src/controller.py``; registered as ``UnderwaterDrone-v0`` with
``max_episode_steps=1500``).  Semi-implicit Euler with ``dt = 0.02``:
velocities are updated first and the positions use the new velocities.
The reward is evaluated at the state *after* the transition.
The vehicle freezes once its centre enters the hole at the surface
(the goal set ``|x| <= 0.4, y >= 4``); episodes end only by the time limit.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import NamedTuple

import jax
import jax.numpy as jnp

DT = 0.02
MASS = 1.0
INERTIA = 0.1
RADIUS = 0.2
DRAG = 0.05
OFFSET_LAT = 0.2
MAX_F_LONG = 1.0
MAX_F_LAT = 0.5
GRAVITY = 0.5
TOP_Y = 4.0
HOLE_WIDTH = 4.0 * RADIUS
MAX_X = 2.5
SEMIMAJOR = 0.9
SEMIMINOR = 0.6


class AUVState(NamedTuple):
    s: jax.Array  # (x, y, theta, v_x, v_y, omega)
    frozen: jax.Array
    t: jax.Array


@dataclass(frozen=True)
class AUV:
    name: str = "auv"
    n_steps: int = 1500
    obs_dim: int = 7
    action_dim: int = 2
    # initial-state box: x, y, theta, v_x, v_y, omega
    init_low: tuple = (-MAX_X / 2, 0.0, math.pi / 2 - math.pi / 20, -0.2, -0.2, -0.2)
    init_high: tuple = (MAX_X / 2, TOP_Y / 3, math.pi / 2 + math.pi / 20, 0.2, 0.2, 0.2)

    @property
    def action_low(self):
        return jnp.array([-MAX_F_LONG, -MAX_F_LAT])

    @property
    def action_high(self):
        return jnp.array([MAX_F_LONG, MAX_F_LAT])

    # --- helpers -----------------------------------------------------------
    @staticmethod
    def in_hole(s):
        return (s[1] >= TOP_Y) & (jnp.abs(s[0]) <= HOLE_WIDTH / 2)

    @staticmethod
    def in_high_cost_area(s):
        # as in the original code (and eq. (contaminated) of the paper): x enters linearly
        return s[0] / SEMIMAJOR**2 + (s[1] - TOP_Y / 2) ** 2 / SEMIMINOR**2 <= 1.0

    @staticmethod
    def observe(s):
        return jnp.array([s[0], s[1], jnp.cos(s[2]), jnp.sin(s[2]), s[3], s[4], s[5]])

    @classmethod
    def reward(cls, s):
        return (
            -0.25 * (s[1] - TOP_Y) ** 2
            - 0.25 * s[0] ** 2
            - 0.05 * s[3] ** 2
            - 0.05 * s[4] ** 2
            - 0.01 * s[5] ** 2
            - 5.0 * cls.in_high_cost_area(s)
        )

    # --- dynamics ------------------------------------------------------------
    @staticmethod
    def _physics(s, u):
        x, y, th, vx, vy, om = s
        f_long = jnp.clip(u[0], -MAX_F_LONG, MAX_F_LONG)
        f_lat = jnp.clip(u[1], -MAX_F_LAT, MAX_F_LAT)
        c, sn = jnp.cos(th), jnp.sin(th)
        thrust = jnp.array([c * f_long - sn * f_lat, sn * f_long + c * f_lat])
        v = jnp.array([vx, vy])
        speed = jnp.sqrt(vx**2 + vy**2)
        drag_dir = jnp.where(speed > 1e-6, -v / jnp.maximum(speed, 1e-6), 0.0)
        f_net = thrust + DRAG * speed**2 * drag_dir + jnp.array([0.0, -GRAVITY])
        alpha = OFFSET_LAT * f_lat / INERTIA
        vx = vx + f_net[0] / MASS * DT
        vy = vy + f_net[1] / MASS * DT
        om = om + alpha * DT
        x = jnp.clip(x + vx * DT, -MAX_X - 0.01, MAX_X + 0.01)
        y = jnp.clip(y + vy * DT, -0.01, TOP_Y + 0.01)
        th = th + om * DT
        # walls: the velocity component pointing outwards is removed
        vy = jnp.where(y < 0.0, jnp.maximum(vy, 0.0), vy)
        vy = jnp.where(y > TOP_Y, jnp.minimum(vy, 0.0), vy)
        vx = jnp.where(x < -MAX_X, jnp.maximum(vx, 0.0), vx)
        vx = jnp.where(x > MAX_X, jnp.minimum(vx, 0.0), vx)
        return jnp.array([x, y, th, vx, vy, om])

    @staticmethod
    def _freeze(s):
        return s.at[3:].set(0.0)

    def transition(self, state: AUVState, u):
        s, frozen = state.s, state.frozen
        hole_before = self.in_hole(s)
        s_new = self._physics(s, u)
        hole_after = self.in_hole(s_new)
        s_new = jnp.where(hole_after, self._freeze(s_new), s_new)
        # already frozen: nothing happens; in the hole before the step: freeze in place
        s_next = jnp.where(frozen, s, jnp.where(hole_before, self._freeze(s), s_new))
        frozen_next = frozen | hole_before | hole_after
        return AUVState(s_next, frozen_next, state.t + 1)

    # --- episode interface ---------------------------------------------------
    def init_state(self, key):
        low, high = jnp.array(self.init_low), jnp.array(self.init_high)
        return jax.random.uniform(key, (6,), minval=low, maxval=high)

    def reset(self, key):
        s = self.init_state(key)
        state = AUVState(s, jnp.zeros((), bool), jnp.zeros((), jnp.int32))
        return state, self.observe(s)

    def step(self, state: AUVState, action):
        nxt = self.transition(state, action)
        reward = self.reward(nxt.s)
        done = nxt.t >= self.n_steps
        return nxt, self.observe(nxt.s), reward, done

    def goal_reached(self, state: AUVState):
        return self.in_hole(state.s)

    def in_contaminated_area(self, state: AUVState):
        return self.in_high_cost_area(state.s)

    def fallback(self, state: AUVState, obs):
        return self.pd_fallback(obs)

    # --- fallback (nominal) policy: two PD loops, ``UnderwaterDroneNominalController``
    @staticmethod
    def pd_fallback(obs, kp_y=2.0, kd_y=1.2, kp_x=1.5, kd_x=0.8):
        x, y, c, s, vx, vy = obs[0], obs[1], obs[2], obs[3], obs[4], obs[5]
        fy = GRAVITY * MASS + kp_y * (TOP_Y - y) - kd_y * vy
        fx = kp_x * (0.0 - x) - kd_x * vx
        f_long = jnp.clip(c * fx + s * fy, -MAX_F_LONG, MAX_F_LONG)
        f_lat = jnp.clip(-s * fx + c * fy, -MAX_F_LAT, MAX_F_LAT)
        return jnp.array([f_long, f_lat])
