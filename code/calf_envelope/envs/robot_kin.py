"""Kinematic three-wheel robot with the actuator limits of the CALF-wrapper robot.

Same unicycle kinematics as ``ThreeWheelRobot`` (paper's ``3wrobot_kin``),

    dx/dt = v cos(angle),  dy/dt = v sin(angle),  d angle/dt = omega,

but with the limits of ``RobotNavigationConfig`` of ``calf-wrapper``:
forward speed ``v in [0, 0.15]`` (no reverse), ``omega in [-pi, pi]``,
control period ``dt = 0.05``, success radius 0.05.  The initial position is
uniform in ``[-1, 1]^2`` with a uniform heading.  The running cost is the
paper's ``x^2 + 10 y^2 + angle^2`` (angle wrapped to ``[-pi, pi)``).

The nominal policy keeps the structure of the paper's controller (turn
towards the origin, drive straight to it, turn to ``angle = 0``), adapted to
forward motion only.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import jax
import jax.numpy as jnp

from .base import Env, angle_normalize, quadratic_cost


@dataclass(frozen=True)
class ThreeWheelRobotWrapperLimits(Env):
    name: str = "3wrobot_w"
    dt: float = 0.05
    n_steps: int = 500
    n_substeps: int = 10
    state_dim: int = 3
    action_dim: int = 2

    max_speed: float = 0.15
    max_omega: float = math.pi
    weights: tuple = (1.0, 10.0, 1.0)
    # nominal policy
    align_tol: float = 0.05  # heading error below which the robot drives
    pos_tol: float = 0.01  # distance below which the robot only turns to angle 0
    turn_gain: float = 10.0  # omega = turn_gain * heading error (clipped)

    @property
    def action_low(self):
        return jnp.array([0.0, -self.max_omega])

    @property
    def action_high(self):
        return jnp.array([self.max_speed, self.max_omega])

    def dynamics(self, x, u):
        return jnp.array([u[0] * jnp.cos(x[2]), u[0] * jnp.sin(x[2]), u[1]])

    def cost(self, x, u):
        z = jnp.array([x[0], x[1], angle_normalize(x[2])])
        return quadratic_cost(z, jnp.array(self.weights))

    def observe(self, x):
        return jnp.array([x[0], x[1], jnp.cos(x[2]), jnp.sin(x[2])])

    def init_state(self, key):
        return jax.random.uniform(key, (3,), minval=jnp.array([-1.0, -1.0, -jnp.pi]), maxval=jnp.array([1.0, 1.0, jnp.pi]))

    def nominal_action(self, x):
        px, py, angle = x[0], x[1], x[2]
        dist = jnp.hypot(px, py)
        err_drive = angle_normalize(jnp.arctan2(-py, -px) - angle)
        err_final = angle_normalize(-angle)
        at_origin = dist <= self.pos_tol
        err = jnp.where(at_origin, err_final, err_drive)
        omega = jnp.clip(self.turn_gain * err, -self.max_omega, self.max_omega)
        aligned = jnp.abs(err_drive) <= self.align_tol
        # do not overshoot the origin within one control period
        v = jnp.where(~at_origin & aligned, jnp.minimum(self.max_speed, dist / self.dt), 0.0)
        return jnp.array([v, omega])
