"""Cart-pole swing-up of the CALF-wrapper paper, in JAX.

Transcribed from ``calf-wrapper`` (``src/envs/cartpole.py``, registered as
``CartpoleSwingupEnvLong-v0`` with ``max_episode_steps=1000``) in the
evaluation configuration of ``run/eval.py``: no termination, no state
saturation, ``reward_position_clip = 5``.  Explicit Euler with ``tau = 0.02``.
The reward is evaluated at the state *after* the transition.
``theta = 0`` is the upright position; the initial angle is uniform on the
whole circle.

The fallback policy is ``CartpoleEnergyBasedStabilizingPolicy`` with the
parameters of the ``cartpole`` configuration of ``run/eval.py``: energy
pumping, smoothly blended into a PD stabiliser near the top, plus a velocity
brake.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import NamedTuple

import jax
import jax.numpy as jnp

GRAV = 9.8
M_CART = 1.0
M_POLE = 0.1
TOTAL_MASS = M_CART + M_POLE
LENGTH = 0.5  # half the pole length
PML = M_POLE * LENGTH
TAU = 0.02
FORCE_MAG = 10.0
REWARD_POS_CLIP = 5.0
INERTIA = 4.0 / 3.0 * M_POLE * LENGTH**2


class CartPoleState(NamedTuple):
    s: jax.Array  # (x, x_dot, theta, theta_dot)
    t: jax.Array


def angle_normalize(x):
    return ((x + jnp.pi) % (2 * jnp.pi)) - jnp.pi


@dataclass(frozen=True)
class CartPoleSwingup:
    name: str = "cartpole"
    n_steps: int = 1000
    obs_dim: int = 5
    action_dim: int = 1
    # fallback parameters (run/eval.py, configuration "cartpole")
    pd_coefs: tuple = (77.76, 8.07, 20.72, 11.18)
    gain: float = 2.2
    gain_pos_vel: float = 0.6
    gain_pos: float = 0.8
    swing_position_reference_gain: float = 4.10
    switch_loc: float = 0.82
    blend_width: float = 0.05
    velocity_brake_threshold: float = 4.5
    velocity_brake_position_threshold: float = 0.75

    @property
    def action_low(self):
        return jnp.array([-FORCE_MAG])

    @property
    def action_high(self):
        return jnp.array([FORCE_MAG])

    @staticmethod
    def observe(s):
        return jnp.array([s[0], s[1], jnp.cos(s[2]), jnp.sin(s[2]), s[3]])

    @staticmethod
    def reward(s):
        x = jnp.clip(s[0], -REWARD_POS_CLIP, REWARD_POS_CLIP)
        return -0.5 * angle_normalize(s[2]) ** 2 - 0.5 * x**2 - 0.05 * s[3] ** 2 - 0.05 * s[1] ** 2

    @staticmethod
    def _physics(s, u):
        x, x_dot, th, th_dot = s
        force = jnp.clip(u[0], -FORCE_MAG, FORCE_MAG)
        c, sn = jnp.cos(th), jnp.sin(th)
        temp = (force + PML * th_dot**2 * sn) / TOTAL_MASS
        th_acc = (GRAV * sn - c * temp) / (LENGTH * (4.0 / 3.0 - M_POLE * c**2 / TOTAL_MASS))
        x_acc = temp - PML * th_acc * c / TOTAL_MASS
        return jnp.array([x + TAU * x_dot, x_dot + TAU * x_acc, th + TAU * th_dot, th_dot + TAU * th_acc])

    def init_state(self, key):
        high = jnp.array([1.0, 1.0, jnp.pi, 1.0])
        return jnp.array([0.0, 0.0, jnp.pi, 0.0]) + jax.random.uniform(key, (4,), minval=-high, maxval=high)

    def reset(self, key):
        s = self.init_state(key)
        return CartPoleState(s, jnp.zeros((), jnp.int32)), self.observe(s)

    def step(self, state: CartPoleState, action):
        s = self._physics(state.s, action)
        t = state.t + 1
        return CartPoleState(s, t), self.observe(s), self.reward(s), t >= self.n_steps

    @staticmethod
    def goal_obs(obs):
        """Goal set of ``src/goal_reaching.py``, in observation coordinates."""
        target = jnp.array([0.0, 0.0, 1.0, 0.0, 0.0])
        tol = jnp.array([0.3, 0.3, 0.05, 0.05, 0.05])
        return jnp.all(jnp.abs(obs - target) < tol)

    def goal_reached(self, state: CartPoleState):
        return self.goal_obs(self.observe(state.s))

    def in_contaminated_area(self, state: CartPoleState):
        return jnp.zeros((), bool)

    def fallback(self, state: CartPoleState, obs):
        pos, pos_vel, cos_a, sin_a, ang_vel = obs[0], obs[1], obs[2], obs[3], obs[4]
        angle = jnp.arctan2(sin_a, cos_a)
        energy = 0.5 * INERTIA * ang_vel**2 + PML * GRAV * (cos_a - 1)
        swing_ref = self.swing_position_reference_gain * sin_a
        target_acc = self.gain * (energy * cos_a * ang_vel - self.gain_pos_vel * pos_vel) - self.gain_pos * (
            pos - swing_ref
        )
        energy_action = (
            TOTAL_MASS * target_acc
            - PML * sin_a * ang_vel**2
            + cos_a * PML * (GRAV * sin_a - target_acc) / INERTIA
        )
        k = self.pd_coefs
        pd_action = angle * k[0] + pos * k[1] + ang_vel * k[2] + pos_vel * k[3]
        blend = jnp.clip((cos_a - (self.switch_loc - self.blend_width)) / (2 * self.blend_width), 0.0, 1.0)
        blend = blend**2 * (3 - 2 * blend)
        action = (1 - blend) * energy_action + blend * pd_action
        brake = jnp.where(pos_vel > 0, -FORCE_MAG, FORCE_MAG)
        brake_on = (jnp.abs(pos_vel) > self.velocity_brake_threshold) & (
            jnp.abs(pos) > self.velocity_brake_position_threshold
        )
        action = jnp.where(brake_on, brake, action)
        return jnp.clip(jnp.array([action]), -FORCE_MAG, FORCE_MAG)
