"""gymnax interface for the Euler environments (used by rejax and other JAX RL libraries)."""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
from flax import struct
from gymnax.environments import environment, spaces

from .base import Env, EnvState


@struct.dataclass
class EnvParams(environment.EnvParams):
    max_steps_in_episode: int = 1000


class GymnaxEnv(environment.Environment):
    """Wrap an :class:`Env` as a ``gymnax.environments.Environment``.

    Episodes end only by the time limit; gymnax reports this as ``done``.
    """

    def __init__(self, env: Env):
        super().__init__()
        self.env = env

    @property
    def default_params(self) -> EnvParams:
        return EnvParams(max_steps_in_episode=self.env.n_steps)

    @property
    def name(self) -> str:
        return self.env.name

    def step_env(self, key, state: EnvState, action, params: EnvParams):
        res = self.env.step(state, jnp.asarray(action, dtype=jnp.float32).reshape(-1))
        done = res.state.t >= params.max_steps_in_episode
        return (
            jax.lax.stop_gradient(res.obs.astype(jnp.float32)),
            jax.lax.stop_gradient(res.state),
            res.reward.astype(jnp.float32),
            done,
            {},
        )

    def reset_env(self, key, params: EnvParams):
        state, obs = self.env.reset(key)
        return obs.astype(jnp.float32), state

    def get_obs(self, state: EnvState, params: Any = None, key: Any = None):
        return self.env.observe(state.x).astype(jnp.float32)

    def is_terminal(self, state: EnvState, params: EnvParams):
        return state.t >= params.max_steps_in_episode

    @property
    def num_actions(self) -> int:
        return self.env.action_dim

    def action_space(self, params: EnvParams | None = None):
        return spaces.Box(
            low=self.env.action_low.astype(jnp.float32),
            high=self.env.action_high.astype(jnp.float32),
            shape=(self.env.action_dim,),
            dtype=jnp.float32,
        )

    def observation_space(self, params: EnvParams | None = None):
        return spaces.Box(-jnp.inf, jnp.inf, (self.env.obs_dim,), jnp.float32)

    def state_space(self, params: EnvParams | None = None):
        return spaces.Box(-jnp.inf, jnp.inf, (self.env.state_dim,), jnp.float32)
