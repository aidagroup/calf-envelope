"""Goal-reaching versions of the paper's systems with early termination.

These tasks use the episode protocol of the auto-reset training loop
(``calf_envelope.agents.calf_td3_ar``): ``step`` returns
``(state, obs, reward, truncated, terminated)``.

* The episode terminates with success when the state enters the goal set.
* It terminates with failure when the state leaves a bounded workspace
  (``box``) or, for the lander, when it touches down in a non-upright attitude;
  failure costs ``fail_penalty``.
* The per-step reward is ``-reward_scale * cost(x, u) ** cost_power``, with the
  running cost of the paper's system (``cost_power = 0.5`` turns the quadratic
  cost into a weighted distance, which keeps a useful gradient near the goal).

``goal_reached`` reports success and ``in_contaminated_area`` reports failure
(both are flags of the terminal state, used as episode statistics).
The returned rewards are already scaled; ``unscaled_return`` is the identity.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import NamedTuple

import jax
import jax.numpy as jnp

from .base import Env, EnvState, angle_normalize, quadratic_cost
from .systems import LunarLander, Omnibot, Pendulum, TwoTank


class GState(NamedTuple):
    x: jax.Array
    t: jax.Array
    success: jax.Array
    fail: jax.Array


@dataclass(frozen=True)
class GoalTask:
    env: Env
    init_low: tuple
    init_high: tuple
    box_low: tuple
    box_high: tuple
    name: str = "goal_task"
    n_steps: int = 500
    reward_scale: float = 1.0
    cost_power: float = 1.0
    fail_penalty: float = 50.0
    goal_bonus: float = 0.0
    # fallback region S_0 = {x : goal_dist(x) <= s0_radius} where the nominal policy is
    # deployed unconditionally (0: no fallback region)
    s0_radius: float = 0.0

    @property
    def obs_dim(self):
        return self.env.obs_dim

    @property
    def action_dim(self):
        return self.env.action_dim

    @property
    def action_low(self):
        return self.env.action_low

    @property
    def action_high(self):
        return self.env.action_high

    def unscaled_return(self, ret):
        return ret

    def reset(self, key):
        x = jax.random.uniform(key, (len(self.init_low),), minval=jnp.array(self.init_low), maxval=jnp.array(self.init_high))
        f = jnp.zeros((), bool)
        return GState(x, jnp.zeros((), jnp.int32), f, f), self.env.observe(x)

    def goal(self, x):
        raise NotImplementedError

    def goal_dist(self, x):
        raise NotImplementedError

    @property
    def q_upper(self):
        """Upper bound of the exact action value: the step rewards are non-positive
        apart from the one-time goal bonus (kappa band of the CALF gate)."""
        return max(self.goal_bonus, 0.0)

    def sample_s0(self, key, n):
        """Samples of states in the fallback region S_0 (used to calibrate nu)."""
        raise NotImplementedError

    def in_fallback_region(self, st: GState):
        return (self.s0_radius > 0) & (self.goal_dist(st.x) <= self.s0_radius)

    def reward_range_s0(self, n=20000, seed=0):
        """r^+ - r^- of the per-step reward over S_0 x A (wrapper's rule for nu)."""
        kx, ka = jax.random.split(jax.random.PRNGKey(seed))
        xs = self.sample_s0(kx, n)
        us = jax.random.uniform(ka, (n, self.action_dim), minval=self.action_low, maxval=self.action_high)
        cost = jax.vmap(lambda x, u: self.env.cost(x, self.env.clip_action(u)))(xs, us)
        r = -self.reward_scale * jnp.maximum(cost, 0.0) ** self.cost_power
        return float(r.max() - r.min())

    def terminal(self, x):
        """(terminated, success) for the state after a step."""
        out = jnp.any(x < jnp.array(self.box_low)) | jnp.any(x > jnp.array(self.box_high))
        success = self.goal(x) & ~out
        return out | success, success

    def step(self, st: GState, action):
        res = self.env.step(EnvState(st.x, st.t), action)
        x = res.state.x
        cost = jnp.maximum(-res.reward, 0.0)
        reward = -self.reward_scale * cost**self.cost_power
        term, success = self.terminal(x)
        fail = term & ~success
        reward = reward - self.fail_penalty * fail + self.goal_bonus * success
        new = GState(x, st.t + 1, success, fail)
        return new, res.obs, reward, new.t >= self.n_steps, term

    def fallback(self, st: GState, obs):
        return self.env.clip_action(self.env.nominal_action(st.x))

    def goal_reached(self, st: GState):
        return st.success

    def in_contaminated_area(self, st: GState):
        return st.fail


@dataclass(frozen=True)
class OmnibotGoalTask(GoalTask):
    goal_radius: float = 0.2

    def goal(self, x):
        return jnp.linalg.norm(x) <= self.goal_radius

    def goal_dist(self, x):
        return jnp.maximum(jnp.linalg.norm(x) - self.goal_radius, 0.0)

    def sample_s0(self, key, n):
        k1, k2 = jax.random.split(key)
        rad = (self.goal_radius + self.s0_radius) * jnp.sqrt(jax.random.uniform(k1, (n,)))
        ang = jax.random.uniform(k2, (n,), maxval=2 * jnp.pi)
        return jnp.stack([rad * jnp.cos(ang), rad * jnp.sin(ang)], 1)


@dataclass(frozen=True)
class LanderGoalTask(GoalTask):
    """Lander: the episode ends when the lander comes to rest.

    Thrust is cut once a support touches the ground; the body then tips onto its
    supports.  The dynamics freeze when both supports are on the ground (landing)
    or when the vertex hits the ground (crash).  Success: landed with
    ``|angle| <= max_angle``; failure: crash or leaving the workspace.
    """

    max_angle: float = 0.2
    pad: float = 0.0  # half-width of the landing pad around x = 0 (0: land anywhere)

    def goal(self, x):
        left, right = self.env._supports(x)
        on_pad = (jnp.abs(x[0]) <= self.pad) if self.pad > 0 else True
        return (left[1] <= 0) & (right[1] <= 0) & (x[1] > 0) & (jnp.abs(angle_normalize(x[2])) <= self.max_angle) & on_pad

    s0_tau: float = 0.0  # look-ahead (s) of the height used to define S_0
    # optional flight envelope added to S_0 (0: off): the nominal policy also takes over
    # when the lander is strongly tilted, spins fast or climbs fast
    s0_max_angle: float = 0.0
    s0_max_rate: float = 0.0
    s0_max_climb: float = 0.0

    def in_fallback_region(self, st):
        x = st.x
        inside = super().in_fallback_region(st)
        if self.s0_max_angle > 0:
            inside = inside | (jnp.abs(angle_normalize(x[2])) > self.s0_max_angle)
        if self.s0_max_rate > 0:
            inside = inside | (jnp.abs(x[5]) > self.s0_max_rate)
        if self.s0_max_climb > 0:
            inside = inside | (x[4] > self.s0_max_climb)
        return inside

    s0_brake_acc: float = 0.0  # deceleration available to stop a descent (0: not used)

    def goal_dist(self, x):
        # height of the body above its landed height (the lander may land anywhere),
        # predicted s0_tau seconds ahead when descending, minus the braking distance
        # v^2 / (2 a) needed to stop the descent with the deceleration a = s0_brake_acc
        down = jnp.maximum(-x[4], 0.0)
        brake = down**2 / (2 * self.s0_brake_acc) if self.s0_brake_acc > 0 else 0.0
        return jnp.maximum(x[1] - 1.0 - self.s0_tau * down - brake, 0.0)

    def sample_s0(self, key, n):
        # neighbourhood G(d*) of the goal set, d* = s0_radius: close to the ground, nearly
        # upright and slow (the flight-envelope part of S_0 is not used to calibrate nu)
        d = self.s0_radius
        x_lo, x_hi = (-(self.pad + d), self.pad + d) if self.pad > 0 else (self.init_low[0], self.init_high[0])
        lo = jnp.array([x_lo, 1.0, -(self.max_angle + d), -d, -d, -d])
        hi = jnp.array([x_hi, 1.0 + d, self.max_angle + d, d, d, d])
        return jax.random.uniform(key, (n, 6), minval=lo, maxval=hi)

    def terminal(self, x):
        left, right = self.env._supports(x)
        frozen = ((left[1] <= 0) & (right[1] <= 0)) | (x[1] <= 0)
        out = jnp.any(x < jnp.array(self.box_low)) | jnp.any(x > jnp.array(self.box_high))
        success = self.goal(x) & ~out
        return out | frozen, success


def omnibot_goal(**kw):
    """Kinematic point ``dx/dt = u`` in a bounded workspace."""
    dt = kw.pop("dt", 0.05)
    umax = kw.pop("umax", 5.0)
    gain = kw.pop("nom_gain", 1.0)
    init = kw.pop("init", 5.0)
    box = kw.pop("box", 10.0)

    @dataclass(frozen=True)
    class _Omni(Omnibot):
        @property
        def action_low(self):
            return jnp.array([-umax, -umax])

        @property
        def action_high(self):
            return jnp.array([umax, umax])

    env = _Omni(dt=dt, nom_gain=gain)
    defaults = dict(name="omnibot_g", n_steps=200, reward_scale=0.03, cost_power=1.0, fail_penalty=50.0)
    defaults.update(kw)
    return OmnibotGoalTask(env, (-init, -init), (init, init), (-box, -box), (box, box), **defaults)


def lander_goal(**kw):
    pi = float(jnp.pi)
    ul = kw.pop("umax_l", 100.0)  # lateral force (also produces the torque)
    ut = kw.pop("umax_t", 50.0)  # thrust along the body axis
    # nominal policy: "paper" = attitude/position PD of the paper (no thrust, free fall);
    # "thrust" = the same PD plus a thrust loop on the descent rate that climbs when the
    # lander is tilted close to the ground, so that it lands from any state it is driven to
    nominal = kw.pop("nominal", "paper")
    v_land = kw.pop("v_land", 0.5)  # descent rate near the ground
    k_vy = kw.pop("k_vy", 3.0)
    climb = kw.pop("climb", True)  # nominal "thrust": climb when tilted close to the ground
    y_weight = kw.pop("y_weight", 0.1)  # weight of the altitude in the running cost (paper: 0.1)
    x_weight = kw.pop("x_weight", 1.0)  # weight of the horizontal position (paper: 1; 0: land anywhere)
    v_desc_gain = kw.pop("v_desc_gain", 0.5)  # nominal "thrust": extra descent rate per metre above 2 m
    v_weight = kw.pop("v_weight", 0.1)  # weight of the velocities (vx, vy) in the running cost (paper: 0.1)
    th_weight = kw.pop("th_weight", 10.0)  # weight of the (wrapped) attitude in the running cost (paper: 10)
    u_weight = kw.pop("u_weight", 0.0)  # weight of the squared lateral force, normalised by its bound
    pad = kw.get("pad", 0.0)  # landing pad half-width (task field)
    angle_pd_high = kw.pop("angle_pd_high", None)  # nominal: attitude PD gains above sched_height (None: as below)
    sched_height = kw.pop("sched_height", 2.0)  # height above landing that switches the attitude gains
    pad_hold = kw.pop("pad_hold", 0.0)  # nominal "thrust": hover at this height above landing while off the pad (0: off)

    @dataclass(frozen=True)
    class _Lander(LunarLander):
        @property
        def action_low(self):
            return jnp.array([-ul, -ut])

        @property
        def action_high(self):
            return jnp.array([ul, ut])

        def cost(self, x, u):
            # the paper's cost with the attitude wrapped to [-pi, pi): the lander may spin,
            # and the raw angle would make the cost unbounded
            z = x.at[2].set(angle_normalize(x[2])) - jnp.array([0.0, 1.0, 0.0, 0.0, 0.0, 0.0])
            c = quadratic_cost(z, jnp.array([x_weight, y_weight, th_weight, v_weight, v_weight, 0.1]))
            return c + u_weight * (u[0] / ul) ** 2

        def nominal_action(self, x):
            u = super().nominal_action(x)
            if nominal == "paper":
                return u
            th = angle_normalize(x[2])
            x = x.at[2].set(th)
            u = super().nominal_action(x)
            if angle_pd_high is not None:  # weaker attitude loop high above the ground
                kp, kd = self.nom_angle_pd
                kp_h, kd_h = angle_pd_high
                fx_high = u[0] - (th * (kp_h - kp) + x[5] * (kd_h - kd))
                u = u.at[0].set(jnp.where(x[1] - 1.0 > sched_height, fx_high, u[0]))
            vy_ref = -(v_land + v_desc_gain * jnp.maximum(x[1] - 2.0, 0.0))
            if pad > 0 and pad_hold > 0:  # off the pad: hold the height pad_hold until over the pad
                hold = jnp.clip(pad_hold - (x[1] - 1.0), -v_land, 0.5)
                vy_ref = jnp.where(jnp.abs(x[0]) > 0.5 * pad, jnp.maximum(vy_ref, hold), vy_ref)
            if climb:
                vy_ref = jnp.where((jnp.abs(th) > 0.3) & (x[1] < 3.0), 1.0, vy_ref)  # climb to recover attitude
            c = jnp.cos(th)
            ft = self.mass * (self.grav + k_vy * (vy_ref - x[4])) / jnp.maximum(c, 0.3)
            ft = jnp.where(c > 0.3, ft, 0.0)
            return jnp.array([u[0], jnp.clip(ft, 0.0, ut)])

    env_kw = {k: kw.pop(k) for k in ("torque_arm",) if k in kw}
    for k in ("nom_x_pd", "nom_angle_pd"):
        if k in kw:
            env_kw[k] = tuple(kw.pop(k))
    env = _Lander(**env_kw)
    ang = kw.pop("init_angle", 2 * pi / 3)
    lo = (-5.0, 2.0, -ang, 0.0, 0.0, 0.0)
    hi = (5.0, 6.0, ang, 0.0, 0.0, 0.0)
    box = kw.pop("box", 10.0)
    big = 1e6
    # the attitude is not bounded (the lander may spin; the goal uses the wrapped angle)
    box_lo = (-box, -1.0, -big, -big, -big, -big)
    box_hi = (box, 2 * box, big, big, big, big)
    defaults = dict(name="lander_g", n_steps=600, reward_scale=0.05, cost_power=1.0, fail_penalty=50.0)
    defaults.update(kw)
    return LanderGoalTask(env, lo, hi, box_lo, box_hi, **defaults)


@dataclass(frozen=True)
class TwoTankGoalTask(GoalTask):
    """Two-tank system: reach the set point within ``goal_tol`` in both levels (max norm)."""

    goal_tol: float = 0.05
    s0_level: float = 0.0  # S_0 also contains the states with a level >= s0_level (overflow guard; 0: off)

    def in_fallback_region(self, st):
        inside = super().in_fallback_region(st)
        if self.s0_level > 0:
            inside = inside | jnp.any(st.x >= self.s0_level)
        return inside

    def _err(self, x):
        return jnp.max(jnp.abs(x - self.env.setpoint))

    def goal(self, x):
        return self._err(x) <= self.goal_tol

    def goal_dist(self, x):
        return jnp.maximum(self._err(x) - self.goal_tol, 0.0)

    def sample_s0(self, key, n):
        d = self.goal_tol + self.s0_radius
        sp = self.env.setpoint
        return jax.random.uniform(key, (n, 2), minval=sp - d, maxval=sp + d)


def twotank_goal(**kw):
    """Two-tank system filled from (nearly) empty tanks; the levels must not exceed ``box``."""
    p = kw.pop("nom_p", 6.5)
    d = kw.pop("nom_d", 2.0)
    init = kw.pop("init", (0.0, 0.1))  # both levels uniform in [init[0], init[1]]
    box = kw.pop("box", 2.0)
    fb_umax = kw.pop("fb_umax", 1.0)  # cap of the nominal inflow (a slow but exact fallback when < 1)
    u_weight = kw.pop("u_weight", 0.0)  # weight of the squared inflow in the running cost

    @dataclass(frozen=True)
    class _TwoTank(TwoTank):
        def nominal_action(self, x):
            return jnp.minimum(super().nominal_action(x), fb_umax)

        def cost(self, x, u):
            return super().cost(x, u) + u_weight * jnp.sum(u**2)

    env = _TwoTank(nom_p=p, nom_d=d)
    defaults = dict(name="2tank_g", n_steps=1500, reward_scale=0.1, cost_power=1.0, fail_penalty=50.0)
    defaults.update(kw)
    lo, hi = (init[0], init[0]), (init[1], init[1])
    return TwoTankGoalTask(env, lo, hi, (-0.5, -0.5), (box, box), **defaults)


@dataclass(frozen=True)
class PendulumGoalTask(GoalTask):
    """Swing-up: success when the pendulum is upright and slow (goal set of ``PendulumTask``)."""

    angle_tol: float = 0.1
    vel_tol: float = 0.5

    def _err(self, x):
        return jnp.maximum(jnp.abs(angle_normalize(x[0])) / self.angle_tol, jnp.abs(x[1]) / self.vel_tol)

    def goal(self, x):
        return self._err(x) <= 1.0

    def goal_dist(self, x):
        # distance in units of the angle tolerance (the velocity error is rescaled to it)
        return jnp.maximum(self._err(x) - 1.0, 0.0) * self.angle_tol

    def sample_s0(self, key, n):
        r = 1.0 + self.s0_radius / self.angle_tol
        u = jax.random.uniform(key, (n, 2), minval=-r, maxval=r)
        return u * jnp.array([self.angle_tol, self.vel_tol])


def pendulum_goal(**kw):
    """Pendulum from a random angle and velocity (as ``PendulumTask``); no workspace limit."""
    gain = kw.pop("nom_gain", None)
    obs_mode = kw.pop("obs_mode", "calf")  # "calf": (angle, velocity); otherwise (cos, sin, velocity)
    sys_kw = dict(obs_mode=obs_mode, dt=kw.pop("dt", 0.01))
    env = Pendulum(**sys_kw) if gain is None else Pendulum(nom_gain=gain, **sys_kw)
    defaults = dict(name="pendulum_g", n_steps=1002, reward_scale=0.5, cost_power=1.0, fail_penalty=0.0)
    defaults.update(kw)
    pi = 3.141592653589793
    big = (-1e6, -1e6), (1e6, 1e6)
    return PendulumGoalTask(env, (-pi, -1.0), (pi, 1.0), *big, **defaults)


GOAL_TASKS = {"omnibot_g": omnibot_goal, "lander_g": lander_goal, "2tank_g": twotank_goal, "pendulum_g": pendulum_goal}


def make_goal_task(name: str, **kw):
    return GOAL_TASKS[name](**kw)

