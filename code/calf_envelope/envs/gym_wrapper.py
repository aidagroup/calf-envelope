"""Gymnasium interface for the Euler environments (numpy in, numpy out)."""

from __future__ import annotations

import gymnasium as gym
import jax
import numpy as np

from .base import Env


class GymEnv(gym.Env):
    """``gymnasium.Env`` around a functional :class:`Env`.

    Episodes end by the time limit only, reported as ``truncated``.
    """

    metadata = {"render_modes": []}

    def __init__(self, env: Env):
        self.env = env
        self.action_space = gym.spaces.Box(
            low=np.asarray(env.action_low, np.float32),
            high=np.asarray(env.action_high, np.float32),
            dtype=np.float32,
        )
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, (env.obs_dim,), np.float32)
        self._step = jax.jit(env.step)
        self._reset = jax.jit(env.reset)
        self._key = jax.random.PRNGKey(0)
        self._state = None

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        if seed is not None:
            self._key = jax.random.PRNGKey(seed)
        self._key, sub = jax.random.split(self._key)
        self._state, obs = self._reset(sub)
        return np.asarray(obs, np.float32), {}

    def step(self, action):
        res = self._step(self._state, np.asarray(action, np.float32).reshape(-1))
        self._state = res.state
        info = {"state": np.asarray(res.state.x)}
        return np.asarray(res.obs, np.float32), float(res.reward), False, bool(res.done), info
