"""Constant-speed robot navigation with a moving target ("catch"), in JAX.

Transcribed from ``calf-wrapper`` (``src/envs/robot_navigation.py``,
``src/envs/robot_navigation_const_speed.py``; registered as
``RobotNavigationConstSpeedCatch-v0``: one moving target of radius 0.05,
``collect_targets=True``, ``max_episode_steps=1000``).

The unicycle robot moves in the unit square at the constant speed 0.15 and
steers with the angular velocity in ``[-pi, pi]`` (``dt = 0.05``).  A target
of radius 0.05 drifts at speed 0.12 with Gaussian velocity noise and bounces
off the walls.  The reward is ``-d - 0.2 |e| / pi`` with the distance ``d``
and heading error ``e`` to the target, plus 50 when the target is caught
(robot within ``max(r, 0.08)`` of its centre); after the catch both terms
are zero.  The episode terminates when the robot reaches the exit
``(0, 0.5)`` (within 0.05).  The fallback policy of ``run/eval.py``
(``RobotNavigationConstSpeedGoalController``) steers straight to the exit
and ignores the target.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import NamedTuple

import jax
import jax.numpy as jnp

SPEED = 0.15
DT = 0.05
MAX_OMEGA = math.pi
GOAL = (0.0, 0.5)
SUCCESS_RADIUS = 0.05
TARGET_RADIUS = 0.05
TARGET_SPEED = 0.12
NOISE_STD = 0.25 * TARGET_SPEED
CAPTURE_EPS = 0.08
TARGET_REWARD = 50.0
HEADING_PENALTY = 0.2
PADDING = 0.005


class NavState(NamedTuple):
    robot: jax.Array  # (x, y, angle)
    target: jax.Array  # (x, y, r); r = 0 once caught
    tvel: jax.Array  # target velocity
    done: jax.Array  # exit reached (episode terminated)
    t: jax.Array
    key: jax.Array


def wrap(a):
    return (a + jnp.pi) % (2 * jnp.pi) - jnp.pi


@dataclass(frozen=True)
class RobotNavCatch:
    name: str = "robot_nav"
    n_steps: int = 1000
    obs_dim: int = 9
    action_dim: int = 1
    reward_scale: float = 1.0
    # not in the original: per-step penalty once the target has been caught, so that
    # reaching the exit (which ends the episode) is rewarded; 0 reproduces the wrapper
    post_catch_penalty: float = 0.0

    def unscaled_return(self, ret):
        return ret / self.reward_scale

    @property
    def action_low(self):
        return jnp.array([-MAX_OMEGA])

    @property
    def action_high(self):
        return jnp.array([MAX_OMEGA])

    @staticmethod
    def observe(st: NavState):
        r = st.robot
        return jnp.concatenate(
            [r[:2], jnp.array([jnp.cos(r[2]), jnp.sin(r[2])]), jnp.array(GOAL), st.target]
        ).astype(jnp.float32)

    def reset(self, key):
        k_x, k_y, k_tx, k_ty, k_dir, key = jax.random.split(key, 6)
        robot = jnp.array(
            [jax.random.uniform(k_x, minval=0.7, maxval=0.9), jax.random.uniform(k_y, minval=0.1, maxval=0.9), jnp.pi]
        )
        # rejection sampling of the target centre, as in ``_is_valid_obstacle``
        n = 64
        tx = jax.random.uniform(k_tx, (n,), minval=0.1 + TARGET_RADIUS, maxval=0.9 - TARGET_RADIUS)
        ty = jax.random.uniform(k_ty, (n,), minval=TARGET_RADIUS, maxval=1.0 - TARGET_RADIUS)
        ok = jnp.hypot(tx - robot[0], ty - robot[1]) >= TARGET_RADIUS + PADDING
        i = jnp.argmax(ok)
        target = jnp.array([tx[i], ty[i], TARGET_RADIUS])
        ang = jax.random.uniform(k_dir, minval=0.0, maxval=2 * jnp.pi)
        tvel = TARGET_SPEED * jnp.array([jnp.cos(ang), jnp.sin(ang)])
        st = NavState(robot, target, tvel, jnp.zeros((), bool), jnp.zeros((), jnp.int32), key)
        return st, self.observe(st)

    @staticmethod
    def _move_target(target, tvel, noise):
        alive = target[2] > 0
        v = tvel + noise
        speed = jnp.linalg.norm(v)
        v = jnp.where(speed > TARGET_SPEED, v / jnp.maximum(speed, 1e-12) * TARGET_SPEED, v)
        pos = target[:2] + v * DT
        r = target[2]
        low, high = pos < r, pos > 1.0 - r
        pos = jnp.where(low, r, jnp.where(high, 1.0 - r, pos))
        v = jnp.where(low | high, -v, v)
        return jnp.where(alive, jnp.concatenate([pos, target[2:]]), target), jnp.where(alive, v, tvel)

    def transition(self, st: NavState, action, noise):
        """One step with the given target-velocity noise; returns (state, reward, terminated)."""
        target, tvel = self._move_target(st.target, st.tvel, noise)
        omega = jnp.clip(action[0], -MAX_OMEGA, MAX_OMEGA)
        x, y, th = st.robot
        pos = jnp.clip(jnp.array([x, y]) + jnp.array([jnp.cos(th), jnp.sin(th)]) * (SPEED * DT), 0.0, 1.0)
        th = wrap(th + omega * DT)
        alive = target[2] > 0
        vec = target[:2] - pos
        dist = jnp.where(alive, jnp.linalg.norm(vec), 0.0)
        err = jnp.where(alive & (vec @ vec >= 1e-12), wrap(jnp.arctan2(vec[1], vec[0]) - th), 0.0)
        goal = jnp.linalg.norm(jnp.array(GOAL) - pos) <= SUCCESS_RADIUS
        caught = alive & (jnp.linalg.norm(pos - target[:2]) <= jnp.maximum(target[2], CAPTURE_EPS))
        reward = -dist - HEADING_PENALTY * jnp.abs(err) / jnp.pi + TARGET_REWARD * caught
        reward = reward - self.post_catch_penalty * (st.target[2] <= 0)
        target = jnp.where(caught, target.at[2].set(0.0), target)
        tvel = jnp.where(caught, 0.0, tvel)
        new = NavState(jnp.concatenate([pos, th[None]]), target, tvel, goal, st.t + 1, st.key)
        return new, reward, goal

    def step(self, st: NavState, action):
        """Step with episode protocol ``(state, obs, reward, truncated, terminated)``."""
        key, k_noise = jax.random.split(st.key)
        noise = NOISE_STD * jax.random.normal(k_noise, (2,))
        new, reward, term = self.transition(st._replace(key=key), action, noise)
        return new, self.observe(new), reward, new.t >= self.n_steps, term

    # --- CALF interface ---------------------------------------------------------
    def fallback(self, st: NavState, obs):
        """``RobotNavigationConstSpeedGoalController``: steer to the exit (obs[4:6])."""
        delta = obs[4:6] - obs[0:2]
        heading = jnp.arctan2(obs[3], obs[2])
        desired = jnp.where(jnp.linalg.norm(delta) < 1e-8, heading, jnp.arctan2(delta[1], delta[0]))
        return jnp.clip(wrap(desired - heading), -MAX_OMEGA, MAX_OMEGA)[None]

    def goal_reached(self, st: NavState):
        return st.done

    # upper bound of the exact action value: non-positive step rewards plus the one-time catch reward
    q_upper = TARGET_REWARD

    def kappa_bonus(self, st: NavState, st2: NavState):
        """The one-time positive part of the reward of the step st -> st2 (the catch)."""
        return TARGET_REWARD * ((st.target[2] > 0) & (st2.target[2] <= 0))

    def kappa_dist(self, st: NavState):
        """Distance of the robot to the exit set."""
        return jnp.maximum(jnp.linalg.norm(jnp.array(GOAL) - st.robot[:2]) - SUCCESS_RADIUS, 0.0)

    def in_contaminated_area(self, st: NavState):
        # used as an extra episode statistic: steps after the target has been caught
        return st.target[2] <= 0
