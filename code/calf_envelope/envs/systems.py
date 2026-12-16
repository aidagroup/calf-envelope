"""The six benchmark systems of the paper.

Dynamics, parameters, costs, initial conditions, sampling times, action
bounds and nominal policies are transcribed from the legacy code base
``regelum-calf`` (``srccode/system.py``, ``goalagent/env/*``,
``presets/td3_sac_ours/{env,env_spec,calf_agent}``).
The legacy simulator integrates each control period with one CasADi ``rk``
step; here explicit Euler with ``n_substeps`` sub-steps is used instead.
"""

from __future__ import annotations

from dataclasses import dataclass

import math

import jax
import jax.numpy as jnp

from .base import Env, angle_normalize, quadratic_cost


# ---------------------------------------------------------------------------
# Pendulum (Quanser-like rotary pendulum), CALF-Q experiment
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class Pendulum(Env):
    """Pendulum with angle measured from the upright position.

    State ``x = (angle, angle_vel)``; ``angle = 0`` is upright, the pendulum
    starts hanging down.  Legacy: ``PendulumQuanser``,
    ``env/pendulum_quanser_calf.yaml``, ``env_spec/pendulum_quanser_calf.yaml``.
    """

    name: str = "pendulum"
    dt: float = 0.01
    n_steps: int = 1002
    state_dim: int = 2
    action_dim: int = 1

    mass: float = 0.127
    grav: float = 9.81
    length: float = 0.337

    # nominal energy-based swing-up + PD policy
    nom_gain: float = 0.03
    nom_switch_loc: float = math.cos(math.pi / 10)
    nom_switch_vel_loc: float = 0.2
    nom_pd: tuple[float, float] = (0.6, 0.2)

    @property
    def action_low(self):
        return jnp.array([-0.1])

    @property
    def action_high(self):
        return jnp.array([0.1])

    @property
    def inertia(self):
        return self.mass * self.length**2 / 3

    def dynamics(self, x, u):
        acc = (self.grav * self.mass * self.length * jnp.sin(x[0]) / 2 + u[0]) / self.inertia
        return jnp.array([x[1], acc])

    def cost(self, x, u):
        return angle_normalize(x[0]) ** 2 + 0.1 * x[1] ** 2 + 0.001 * u[0] ** 2

    def observe(self, x):
        if self.obs_mode == "calf":
            return x
        return jnp.array([jnp.cos(x[0]), jnp.sin(x[0]), x[1]])

    def init_state(self, key):
        k1, k2 = jax.random.split(key)
        if self.obs_mode == "calf":
            angle = jax.random.uniform(k1, minval=jnp.pi - jnp.pi / 100, maxval=jnp.pi + jnp.pi / 100)
        else:
            angle = jax.random.uniform(k1, minval=-jnp.pi, maxval=jnp.pi)
        vel = jax.random.uniform(k2, minval=-1.0, maxval=1.0)
        return jnp.array([angle, vel])

    def nominal_action(self, x):
        angle, vel = jnp.arctan2(jnp.sin(x[0]), jnp.cos(x[0])), x[1]
        energy = (
            self.mass * self.grav * self.length * (jnp.cos(angle) - 1) / 2
            + 0.5 * self.inertia * vel**2
        )
        u_energy = -self.nom_gain * jnp.sign(vel * energy)
        u_pd = -self.nom_pd[0] * jnp.sin(angle) - self.nom_pd[1] * vel
        swing = (jnp.cos(angle) <= self.nom_switch_loc) | (jnp.abs(vel) > self.nom_switch_vel_loc)
        return jnp.clip(jnp.where(swing, u_energy, u_pd), -0.1, 0.1)[None]

    def goal_reached(self, x):
        return 1 - jnp.cos(x[0]) <= 0.4


# ---------------------------------------------------------------------------
# Inverted pendulum on a cart (swing-up, no termination on pole fall)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class InvertedPendulum(Env):
    """Cart-pole without friction.

    State ``x = (angle, cart_pos, angle_vel, cart_vel)``, ``angle = 0`` is
    upright.  Observation ``(sin, 1 - cos, angle_vel, cart_vel)``.
    Legacy: ``CartPolePG``, ``env/inverted_pendulum_calf.yaml``,
    ``calf_agent/inverted_pendulum_calf.yaml``.
    """

    name: str = "inverted_pendulum"
    dt: float = 0.01
    n_steps: int = 1502
    state_dim: int = 4
    action_dim: int = 1

    m_c: float = 0.1
    m_p: float = 2.0
    grav: float = 9.81
    length: float = 0.5

    nom_upright_gain: tuple[float, float, float, float] = (70.0, 2.0, 20.0, 0.0)
    nom_upswing_gain: float = 3.0
    nom_pid_loc_thr: float = 0.35
    nom_pid_scale_thr: float = 10.0
    nom_clip: float = 1.0

    @property
    def action_low(self):
        return jnp.array([-50.0])

    @property
    def action_high(self):
        return jnp.array([50.0])

    def dynamics(self, x, u):
        m_c, m_p, g, l = self.m_c, self.m_p, self.grav, self.length
        theta, theta_dot, x_dot = x[0], x[2], x[3]
        force = u[0]
        s, c = jnp.sin(theta), jnp.cos(theta)
        theta_acc = (
            (g * s - c * (force + m_p * l * theta_dot**2 * s) / (m_c + m_p))
            / l
            / (4 / 3 - m_p * c**2 / (m_c + m_p))
        )
        x_acc = (force + m_p * l * (theta_dot**2 * s - theta_acc * c)) / (m_c + m_p)
        return jnp.array([theta_dot, x_dot, theta_acc, x_acc])

    def cost(self, x, u):
        return 20 * (1 - jnp.cos(x[0])) + 2 * x[2] ** 2

    def observe(self, x):
        return jnp.array([jnp.sin(x[0]), 1 - jnp.cos(x[0]), x[2], x[3]])

    def init_state(self, key):
        return jnp.array([jnp.pi / 7, 2.0, 0.0, 0.0])

    def nominal_action(self, x):
        sin_t, cos_t = jnp.sin(x[0]), jnp.cos(x[0])
        theta_dot, x_dot = x[2], x[3]
        theta = jnp.arctan2(sin_t, cos_t)
        lbd = (1 - jnp.tanh((theta - self.nom_pid_loc_thr) * self.nom_pid_scale_thr)) / 2
        # the legacy policy does not observe the cart position
        x_clipped = jnp.clip(0.0, -self.nom_clip, self.nom_clip)
        x_dot_clipped = jnp.clip(x_dot, -self.nom_clip, self.nom_clip)
        u_upswing = jnp.where(
            cos_t < 0, jnp.sign(theta_dot), jnp.sign(sin_t)
        ) * self.nom_upswing_gain
        k = jnp.array(self.nom_upright_gain)
        u_upright = k @ jnp.array([theta, x_clipped, theta_dot, x_dot_clipped])
        return jnp.array([(1 - lbd) * u_upswing + lbd * u_upright])


# ---------------------------------------------------------------------------
# Two-tank system
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class TwoTank(Env):
    """Two connected tanks, set point ``(0.4, 0.4)``.

    State ``x = (h1, h2)``.  The CALF observation is ``x - (0.4, 0.4)``.
    Legacy: ``TwoTank``/``TwoTankWithOffset``, ``env/2tank_calf.yaml``,
    ``calf_agent/2tank_calf.yaml``.
    """

    name: str = "2tank"
    dt: float = 0.1
    n_steps: int = 802
    state_dim: int = 2
    action_dim: int = 1

    tau1: float = 18.4
    tau2: float = 24.4
    k1: float = 1.3
    k2: float = 1.0
    k3: float = 0.2
    setpoint: float = 0.4

    nom_p: float = 6.5
    nom_d: float = 2.0

    @property
    def action_low(self):
        return jnp.array([0.0])

    @property
    def action_high(self):
        return jnp.array([1.0])

    def dynamics(self, x, u):
        return jnp.array(
            [
                (-x[0] + self.k1 * u[0]) / self.tau1,
                (-x[1] + self.k2 * x[0] + self.k3 * x[1] ** 2) / self.tau2,
            ]
        )

    def cost(self, x, u):
        return quadratic_cost(x - self.setpoint, jnp.array([10.0, 10.0]))

    def observe(self, x):
        if self.obs_mode == "calf":
            return x - self.setpoint
        return x

    def init_state(self, key):
        return jnp.array([2.0, -2.0])

    def nominal_action(self, x):
        h1, h2 = x[0], x[1]
        p, d, sp = self.nom_p, self.nom_d, self.setpoint
        u = (
            1
            / (1 + d * self.k1 / self.tau1)
            * (
                -p * (h1 - sp)
                + d * h1 / self.tau1
                - p * (h2 - sp)
                - d * (-h1 + self.k2 * h1 + self.k3 * h2**2)
            )
        )
        return u[None]


# ---------------------------------------------------------------------------
# Kinematic three-wheel robot (Brockett integrator)
# ---------------------------------------------------------------------------
def _isclose(a, b, atol):
    # numpy.isclose semantics with the default rtol = 1e-5
    return jnp.abs(a - b) <= atol + 1e-5 * jnp.abs(b)


@dataclass(frozen=True)
class ThreeWheelRobot(Env):
    """Non-holonomic robot, state ``(x, y, angle)``, action ``(v, omega)``.

    Legacy: ``ThreeWheeledRobotKinematic``, ``env/3wrobot_kin_calf.yaml``.
    """

    name: str = "3wrobot_kin"
    dt: float = 0.01
    n_steps: int = 502
    state_dim: int = 3
    action_dim: int = 2

    nom_gain: float = 3.0

    @property
    def action_low(self):
        return jnp.array([-25.0, -5.0])

    @property
    def action_high(self):
        return jnp.array([25.0, 5.0])

    def dynamics(self, x, u):
        return jnp.array([u[0] * jnp.cos(x[2]), u[0] * jnp.sin(x[2]), u[1]])

    def cost(self, x, u):
        return quadratic_cost(x, jnp.array([1.0, 10.0, 1.0]))

    def observe(self, x):
        return x

    def init_state(self, key):
        return jnp.array([5.0, 5.0, 2 * jnp.pi / 3])

    def nominal_action(self, x):
        px, py, angle = x[0], x[1], x[2]
        k = self.nom_gain
        angle_cond = jnp.arctan2(py, px)
        at_origin = _isclose(px, 0.0, 1e-3) & _isclose(py, 0.0, 1e-3)
        aligned = _isclose(angle, angle_cond, 1e-3)
        zero_angle = _isclose(angle, 0.0, 1e-3)

        d = angle - angle_cond
        omega_turn = -k * jnp.sign(d) * jnp.sqrt(jnp.abs(d))
        v_drive = -k * jnp.sqrt(jnp.sqrt(px**2 + py**2))
        omega_final = -k * jnp.sign(angle) * jnp.sqrt(jnp.abs(angle))

        v = jnp.where(~at_origin & aligned, v_drive, 0.0)
        omega = jnp.where(
            ~at_origin & ~aligned,
            omega_turn,
            jnp.where(at_origin & ~zero_angle, omega_final, 0.0),
        )
        return jnp.array([v, omega])


# ---------------------------------------------------------------------------
# Omnidirectional robot (kinematic point)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class Omnibot(Env):
    """Kinematic point ``dx/dt = u``.  Legacy: ``KinematicPoint``."""

    name: str = "omnibot"
    dt: float = 0.01
    n_steps: int = 1002
    state_dim: int = 2
    action_dim: int = 2

    nom_gain: float = 0.5

    @property
    def action_low(self):
        return jnp.array([-10.0, -10.0])

    @property
    def action_high(self):
        return jnp.array([10.0, 10.0])

    def dynamics(self, x, u):
        return u

    def cost(self, x, u):
        return quadratic_cost(x, jnp.array([10.0, 10.0]))

    def observe(self, x):
        return x

    def init_state(self, key):
        return jnp.array([-10.0, -10.0])

    def nominal_action(self, x):
        return -self.nom_gain * x


# ---------------------------------------------------------------------------
# Lunar lander (planar rigid body with two landing supports)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class LunarLander(Env):
    """Planar lander, state ``(x, y, angle, x_dot, y_dot, angle_dot)``.

    The CALF observation is ``x - (0, 1, 0, 0, 0, 0)``.
    Legacy: ``LunarLander``/``LunarLanderWithOffset``,
    ``env/lunar_lander_calfv.yaml``, ``calf_agent/lunar_lander_calfv.yaml``.
    """

    name: str = "lunar_lander"
    dt: float = 0.01
    n_steps: int = 402
    state_dim: int = 6
    action_dim: int = 2

    mass: float = 10.0
    inertia: float = 3.0
    grav: float = 1.625
    a: float = 1.0
    r: float = 1.0

    nom_angle_pd: tuple[float, float] = (80.0, 20.0)
    nom_x_pd: tuple[float, float] = (10.0, 40.0)
    torque_arm: float = 4.0  # torque of the lateral force per unit force (legacy: 4)

    @property
    def action_low(self):
        return jnp.array([-100.0, -50.0])

    @property
    def action_high(self):
        return jnp.array([100.0, 50.0])

    @property
    def alpha(self):
        return jnp.arctan(self.a / self.r)

    @property
    def arm(self):
        return jnp.sqrt(self.a**2 + self.r**2)

    def _supports(self, x):
        theta = x[2]
        c, s = jnp.cos(theta), jnp.sin(theta)
        rot = jnp.array([[c, -s], [s, c]])
        xi = x[:2]
        left = xi + rot @ jnp.array([-self.a, -self.r])
        right = xi + rot @ jnp.array([self.a, -self.r])
        return left, right

    def _pendulum(self, angle, angle_dot):
        g, l = self.grav, self.arm
        px = l * jnp.sin(angle)
        py = l * jnp.cos(angle)
        acc = g / l**2 * px
        return jnp.array(
            [
                angle_dot * py,
                -angle_dot * px,
                -angle_dot,
                py * acc - angle_dot**2 * px,
                -px * acc - angle_dot**2 * py,
                acc,
            ]
        )

    def dynamics(self, x, u):
        theta, theta_dot = x[2], x[5]
        left, right = self._supports(x)
        landed_left = (left[1] <= 0).astype(x.dtype)
        landed_right = (right[1] <= 0).astype(x.dtype)
        landed_vertex = (x[1] <= 0).astype(x.dtype)
        # thrust is cut once either support touches the ground
        landed_supports = ((landed_left + landed_right) > 0).astype(x.dtype)
        f_l = u[0] * (1 - landed_supports)
        f_t = u[1] * (1 - landed_supports)
        frozen = ((landed_left * landed_right + landed_vertex) > 0).astype(x.dtype)
        landed = ((landed_left + landed_right + landed_vertex) > 0).astype(x.dtype)

        c, s = jnp.cos(theta), jnp.sin(theta)
        d_flight = jnp.array(
            [
                x[3],
                x[4],
                theta_dot,
                (f_l * c - f_t * s) / self.mass,
                (f_l * s + f_t * c) / self.mass - self.grav,
                self.torque_arm * f_l / self.inertia,
            ]
        )
        d_right = self._pendulum(-theta - self.alpha, theta_dot)
        d_left = self._pendulum(self.alpha - theta, theta_dot)
        return (1 - frozen) * (
            (1 - landed) * d_flight + landed * (landed_right * d_right + landed_left * d_left)
        )

    def cost(self, x, u):
        z = x - jnp.array([0.0, 1.0, 0.0, 0.0, 0.0, 0.0])
        return quadratic_cost(z, jnp.array([1.0, 0.1, 10.0, 0.1, 0.1, 0.1]))

    def observe(self, x):
        if self.obs_mode == "calf":
            return x - jnp.array([0.0, 1.0, 0.0, 0.0, 0.0, 0.0])
        return x

    def init_state(self, key):
        return jnp.array([3.0, 5.0, 2 * jnp.pi / 3, 0.0, 0.0, 0.0])

    def nominal_action(self, x):
        kp_a, kd_a = self.nom_angle_pd
        kp_x, kd_x = self.nom_x_pd
        fx = -(
            x[2] * kp_a
            + x[5] * kd_a
            - jnp.cos(x[2]) ** 2 * (x[0] * kp_x + x[3] * kd_x)
        )
        return jnp.array([fx, 0.0])


ENVS: dict[str, type[Env]] = {
    "pendulum": Pendulum,
    "inverted_pendulum": InvertedPendulum,
    "2tank": TwoTank,
    "3wrobot_kin": ThreeWheelRobot,
    "omnibot": Omnibot,
    "lunar_lander": LunarLander,
}


def make(name: str, **kwargs) -> Env:
    return ENVS[name](**kwargs)
