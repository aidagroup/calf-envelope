"""Functional JAX environments integrated with the explicit Euler scheme.

Every environment is a continuous-time control system

    dx/dt = f(x, u),

sampled with a zero-order hold of length ``dt``.  Within one control period
the state is propagated by ``n_substeps`` explicit Euler steps of size
``dt / n_substeps``.

The episode protocol reproduces the legacy ``RgEnv``/CasADi simulator of the
paper's code base (``regelum-calf``): the running cost is evaluated at the
state *before* the transition, the reward is its negative, and an episode
contains ``n_steps`` rewards.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp


class EnvState(NamedTuple):
    x: jax.Array  # physical state
    t: jax.Array  # number of control steps taken in the current episode


class StepResult(NamedTuple):
    state: EnvState
    obs: jax.Array
    reward: jax.Array
    done: jax.Array


@dataclass(frozen=True)
class Env:
    """Base class.

    Subclasses define ``dynamics``, ``cost``, ``observe`` and
    ``nominal_action``, together with the class attributes below.
    Instances are hashable so that they can be passed as static arguments
    to ``jax.jit``.
    """

    name: str = "base"
    dt: float = 0.01
    n_steps: int = 1000
    n_substeps: int = 10
    # "calf" is the goal-centred observation used by CALF in the paper,
    # "baseline" is the observation used for TD3/SAC/PPO/... in the paper.
    obs_mode: str = "calf"

    # --- to be specified by subclasses -------------------------------------
    state_dim: int = 0
    action_dim: int = 0

    @property
    def action_low(self) -> jax.Array:
        raise NotImplementedError

    @property
    def action_high(self) -> jax.Array:
        raise NotImplementedError

    def dynamics(self, x: jax.Array, u: jax.Array) -> jax.Array:
        raise NotImplementedError

    def cost(self, x: jax.Array, u: jax.Array) -> jax.Array:
        raise NotImplementedError

    def observe(self, x: jax.Array) -> jax.Array:
        raise NotImplementedError

    def init_state(self, key: jax.Array) -> jax.Array:
        raise NotImplementedError

    def nominal_action(self, x: jax.Array) -> jax.Array:
        """Nominal (stabilizing) policy pi_0 as a function of the state."""
        raise NotImplementedError

    # --- generic machinery -------------------------------------------------
    @property
    def obs_dim(self) -> int:
        return int(self.observe(jnp.zeros(self.state_dim)).shape[0])

    def clip_action(self, u: jax.Array) -> jax.Array:
        return jnp.clip(u, self.action_low, self.action_high)

    def integrate(self, x: jax.Array, u: jax.Array) -> jax.Array:
        """Propagate the state over one control period with explicit Euler."""
        h = self.dt / self.n_substeps

        def body(_, x):
            return x + h * self.dynamics(x, u)

        return jax.lax.fori_loop(0, self.n_substeps, body, x)

    def reset(self, key: jax.Array) -> tuple[EnvState, jax.Array]:
        x = self.init_state(key)
        return EnvState(x=x, t=jnp.zeros((), jnp.int32)), self.observe(x)

    def step(self, state: EnvState, action: jax.Array) -> StepResult:
        """One control step without auto-reset."""
        u = self.clip_action(action)
        reward = -self.cost(state.x, u)
        x_next = self.integrate(state.x, u)
        t_next = state.t + 1
        done = t_next >= self.n_steps
        new_state = EnvState(x=x_next, t=t_next)
        return StepResult(new_state, self.observe(x_next), reward, done)

    def step_autoreset(
        self, key: jax.Array, state: EnvState, action: jax.Array
    ) -> tuple[StepResult, jax.Array]:
        """Step and reset finished episodes.

        Returns the step result whose ``state``/``obs`` already belong to the
        new episode when ``done`` is true, and the terminal observation of the
        finished transition (needed for bootstrapping in off-policy agents).
        """
        res = self.step(state, action)
        reset_state, reset_obs = self.reset(key)
        state = jax.tree.map(
            lambda a, b: jnp.where(res.done, a, b), reset_state, res.state
        )
        obs = jnp.where(res.done, reset_obs, res.obs)
        return StepResult(state, obs, res.reward, res.done), res.obs

    def rollout(self, x0: jax.Array, policy: Any, n_steps: int | None = None):
        """Closed-loop rollout from ``x0`` with ``policy(x) -> u``.

        Returns states (n+1, nx), actions (n, nu) and rewards (n,).
        """
        n_steps = self.n_steps if n_steps is None else n_steps

        def body(x, _):
            u = self.clip_action(policy(x))
            r = -self.cost(x, u)
            x_next = self.integrate(x, u)
            return x_next, (x_next, u, r)

        _, (xs, us, rs) = jax.lax.scan(body, x0, None, length=n_steps)
        xs = jnp.concatenate([x0[None], xs], axis=0)
        return xs, us, rs

    def open_loop(self, x0: jax.Array, actions: jax.Array):
        """Open-loop rollout with a given action sequence (n, nu)."""

        def body(x, u):
            u = self.clip_action(u)
            r = -self.cost(x, u)
            x_next = self.integrate(x, u)
            return x_next, (x_next, r)

        _, (xs, rs) = jax.lax.scan(body, x0, actions)
        return jnp.concatenate([x0[None], xs], axis=0), rs


def angle_normalize(x: jax.Array) -> jax.Array:
    return ((x + jnp.pi) % (2 * jnp.pi)) - jnp.pi


def quadratic_cost(z: jax.Array, weights: jax.Array) -> jax.Array:
    return jnp.sum(weights * z**2)
