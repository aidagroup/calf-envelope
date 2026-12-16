"""Benchmark tasks for EDM CALF: randomized initial conditions and goal sets.

A task exposes the interface used by ``calf_envelope.agents.calf_td3``:
``reset(key) -> (state, obs)``, ``step(state, a) -> (state, obs, r, done)``,
``fallback(state, obs)``, ``goal_reached(state)``,
``in_contaminated_area(state)``, ``n_steps``, ``obs_dim``, ``action_dim``,
``action_low``/``action_high``.

The systems of the paper (``systems.py``) keep their dynamics, running cost,
CALF observation and nominal policy; only the initial state is randomized and
a goal set is added.  The reward given to the agent is ``reward_scale`` times
the negative running cost, so that per-step rewards are of order one for all
systems (the gate margin ``nu`` and the TD3 hyperparameters are shared);
``unscaled_return`` converts back.  The cart-pole of the CALF-wrapper paper
and the AUV of the EDM paper are used as they are.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import jax
import jax.numpy as jnp

from .auv import AUV
from .base import Env, EnvState, angle_normalize
from .cartpole import CartPoleSwingup
from .goal_tasks import GOAL_TASKS, make_goal_task
from .robot_kin import ThreeWheelRobotWrapperLimits
from .robot_nav import RobotNavCatch
from .systems import LunarLander, Omnibot, Pendulum, ThreeWheelRobot, TwoTank


@dataclass(frozen=True)
class CalfTask:
    env: Env
    init_low: tuple
    init_high: tuple
    reward_scale: float = 1.0

    @property
    def name(self):
        return self.env.name

    @property
    def n_steps(self):
        return self.env.n_steps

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

    def reset(self, key):
        x = jax.random.uniform(key, (len(self.init_low),), minval=jnp.array(self.init_low), maxval=jnp.array(self.init_high))
        return EnvState(x=x, t=jnp.zeros((), jnp.int32)), self.env.observe(x)

    def step(self, state, action):
        res = self.env.step(state, action)
        return res.state, res.obs, self.reward_scale * res.reward, res.done

    def fallback(self, state, obs):
        return self.env.clip_action(self.env.nominal_action(state.x))

    def goal(self, x):
        raise NotImplementedError

    def goal_reached(self, state):
        return self.goal(state.x)

    def in_contaminated_area(self, state):
        return jnp.zeros((), bool)

    def unscaled_return(self, ret):
        return ret / self.reward_scale


class PendulumTask(CalfTask):
    def goal(self, x):
        return (jnp.abs(angle_normalize(x[0])) <= 0.1) & (jnp.abs(x[1]) <= 0.5)


class TwoTankTask(CalfTask):
    def goal(self, x):
        return jnp.all(jnp.abs(x - 0.4) <= 0.15)


class ThreeWheelRobotTask(CalfTask):
    def goal(self, x):
        return jnp.linalg.norm(x[:2]) <= 0.1


class ThreeWheelRobotWTask(CalfTask):
    def goal(self, x):
        return jnp.linalg.norm(x[:2]) <= 0.05  # success radius of the wrapper robot


class OmnibotTask(CalfTask):
    def goal(self, x):
        return jnp.linalg.norm(x) <= 0.1


class LunarLanderTask(CalfTask):
    def goal(self, x):
        # landed on both supports (the lander is then frozen) in an upright attitude
        return (x[1] <= 1.05) & (jnp.abs(x[2]) <= 0.2)


@dataclass(frozen=True)
class ScaledTask:
    """Reward scaling for tasks that already implement the interface (cart-pole, AUV)."""

    base: object
    reward_scale: float = 1.0

    def __getattr__(self, item):
        return getattr(self.base, item)

    def step(self, state, action):
        state, obs, r, done = self.base.step(state, action)
        return state, obs, self.reward_scale * r, done

    def unscaled_return(self, ret):
        return ret / self.reward_scale


@dataclass(frozen=True)
class FixedAR:
    """Fixed-length task in the auto-reset protocol: ``step`` returns
    ``(state, obs, reward, truncated, terminated=False)``; no fallback region."""

    base: object

    def __getattr__(self, item):
        return getattr(self.base, item)

    def step(self, state, action):
        state, obs, r, done = self.base.step(state, action)
        return state, obs, r, done, jnp.zeros((), bool)


def make_task(name: str, **kw):
    if name.endswith("_ar"):  # e.g. pendulum_ar: fixed-length task for the auto-reset runner
        return FixedAR(make_task(name.removesuffix("_ar"), **kw))
    if name == "cartpole_g":
        from .cartpole_goal import cartpole_goal

        return cartpole_goal(**kw)
    if name == "auv_g":
        from .auv_goal import auv_goal

        return auv_goal(**kw)
    if name in GOAL_TASKS:
        return make_goal_task(name, **kw)
    pi = math.pi
    if name == "pendulum":
        return PendulumTask(Pendulum(), (-pi, -1.0), (pi, 1.0), reward_scale=0.5)
    if name == "2tank":
        return TwoTankTask(TwoTank(), (0.0, 0.0), (2.0, 2.0), reward_scale=0.2)
    if name == "3wrobot_kin":
        return ThreeWheelRobotTask(ThreeWheelRobot(), (-5.0, -5.0, -pi), (5.0, 5.0, pi), reward_scale=0.02)
    if name == "3wrobot_w":
        lo, hi = (-1.0, -1.0, -pi), (1.0, 1.0, pi)
        return ThreeWheelRobotWTask(ThreeWheelRobotWrapperLimits(), lo, hi, reward_scale=0.5)
    if name == "omnibot":
        return OmnibotTask(Omnibot(), (-10.0, -10.0), (10.0, 10.0), reward_scale=0.01)
    if name == "lunar_lander":
        lo = (-5.0, 2.0, -2 * pi / 3, 0.0, 0.0, 0.0)
        hi = (5.0, 6.0, 2 * pi / 3, 0.0, 0.0, 0.0)
        return LunarLanderTask(LunarLander(), lo, hi, reward_scale=0.05)
    if name == "cartpole":
        return ScaledTask(CartPoleSwingup(), 1.0)
    if name == "robot_nav":
        return RobotNavCatch()
    if name.startswith("robot_nav_pen"):  # e.g. robot_nav_pen0.01
        return RobotNavCatch(name=name, post_catch_penalty=float(name.removeprefix("robot_nav_pen")))
    if name == "auv":
        return ScaledTask(AUV(), 1.0)
    raise KeyError(name)


# EDM benchmark set; the kinematic robots (3wrobot_kin, 3wrobot_w) are replaced by robot navigation
TASKS = ["pendulum", "2tank", "omnibot", "lunar_lander", "cartpole", "auv"]
