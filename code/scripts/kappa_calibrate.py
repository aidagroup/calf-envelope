"""Samples for choosing the kappa band of the CALF critic test, per task.

    uv run python scripts/kappa_calibrate.py --task pendulum [--out results/kappa]

The task and its options are taken from ``calf_envelope.presets``.  With ``c = q_upper``
(upper bound of the exact action value) the band reads
``kappa_low(|x|) <= c - Q(x, a) <= kappa_up(|x|)``, ``|x|`` the distance to the goal set.

* States: mixed rollouts from the initial distribution, uniform random actions with
  probability eps in {0, 0.3, 1} and the nominal action otherwise (auto-reset).
* Lower side: for an exact critic, ``c - Q(x, a) >= cost(x, a)`` (the running cost,
  i.e. minus the reward without the one-time bonus), since the remaining rewards are
  non-positive apart from that bonus.  Sampled over random actions and the nominal one.
* Upper side: the nominal cost-to-go ``c - Q^{pi_0}(x, pi_0(x))`` (discounted,
  until termination), from every sampled state.

Writes ``<out>/<task>.npz`` with (s, cost_min, nominal_gap, in_s0, reached) and a summary of
``k = min / max ratio / s**p`` for p in {0.5, 1, 2}.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from calf_envelope import presets
from calf_envelope.agents import kappa as K
from calf_envelope.envs.tasks import make_task

GAMMA = 0.99


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", choices=presets.TASKS, required=True)
    ap.add_argument("--out", default="results/kappa")
    ap.add_argument("--envs", type=int, default=256)
    ap.add_argument("--steps", type=int, default=800, help="length of the state-collecting rollouts")
    ap.add_argument("--n", type=int, default=6000, help="number of sampled states")
    ap.add_argument("--horizon", type=int, default=1500, help="length of the nominal rollouts")
    ap.add_argument("--actions", type=int, default=16, help="random actions per state for the lower side")
    args = ap.parse_args()

    name = presets.PRESETS[args.task]["env"]
    env = make_task(name, **presets.task_kwargs(args.task))
    c = K.q_upper(env)
    low, high = jnp.asarray(env.action_low), jnp.asarray(env.action_high)
    in_s0 = (lambda st: env.in_fallback_region(st)) if hasattr(env, "in_fallback_region") else (lambda st: jnp.zeros((), bool))

    def collect(key, eps):
        k0, key = jax.random.split(key)
        st, obs = env.reset(k0)

        def body(carry, _):
            st, obs, key = carry
            key, ka, ku, kr = jax.random.split(key, 4)
            a = jnp.where(jax.random.uniform(ku) < eps, jax.random.uniform(ka, low.shape, minval=low, maxval=high),
                          env.fallback(st, obs))
            st2, obs2, _, trunc, term = env.step(st, a)
            rs, ro = env.reset(kr)
            done = trunc | term
            sel = lambda x, y: jnp.where(done, x, y)  # noqa: E731
            return (jax.tree.map(sel, rs, st2), sel(ro, obs2), key), (st, obs)

        _, (sts, obss) = jax.lax.scan(body, (st, obs, key), None, length=args.steps)
        return sts, obss

    key = jax.random.PRNGKey(0)
    pools = []
    for i, eps in enumerate([0.0, 0.3, 1.0]):
        sts, obss = jax.jit(jax.vmap(lambda k: collect(k, eps)))(jax.random.split(jax.random.fold_in(key, i), args.envs))
        flat = jax.tree.map(lambda x: x.reshape((-1,) + x.shape[2:]), (sts, obss))
        idx = jax.random.choice(jax.random.fold_in(key, 10 + i), flat[1].shape[0], (args.n // 3,), replace=False)
        pools.append(jax.tree.map(lambda x: x[idx], flat))
    sts, obss = jax.tree.map(lambda *x: jnp.concatenate(x), *pools)

    def lower(st, obs, k):
        acts = jax.random.uniform(k, (args.actions,) + low.shape, minval=low, maxval=high)
        acts = jnp.concatenate([acts, env.fallback(st, obs)[None]])

        def one(a):
            st2, _, r, _, _ = env.step(st, a)
            bonus = env.kappa_bonus(st, st2) if hasattr(env, "kappa_bonus") else c * env.goal_reached(st2)
            return -(r - bonus)  # running cost (minus the bonus-free reward)

        return jax.vmap(one)(acts).min()

    def nominal(st, obs):
        def body(carry, t):
            st, obs, alive, ret = carry
            st2, obs2, r, _, term = env.step(st, env.fallback(st, obs))
            ret = ret + alive * GAMMA**t * r
            return (st2, obs2, alive & ~term, ret), None

        (_, _, alive, ret), _ = jax.lax.scan(body, (st, obs, jnp.ones((), bool), jnp.zeros(())), jnp.arange(args.horizon))
        return c - ret, ~alive

    keys = jax.random.split(jax.random.fold_in(key, 99), args.n)
    s = jax.jit(jax.vmap(lambda st: K.goal_distance(env, st)))(sts)
    s0 = jax.jit(jax.vmap(in_s0))(sts)
    cost_min = jax.jit(jax.vmap(lower))(sts, obss, keys[: len(s)])
    gap, reached = jax.jit(jax.vmap(nominal))(sts, obss)
    s, s0, cost_min, gap, reached = map(np.asarray, (s, s0, cost_min, gap, reached))

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    np.savez(out / f"{name}.npz", s=s, cost_min=cost_min, nominal_gap=gap, in_s0=s0, reached=reached, c=c)
    m = s > 1e-3
    print(f"{name}: c = {c}, {m.sum()} of {len(s)} states with s > 1e-3, {s0.mean():.2f} in S_0, "
          f"nominal terminates from {reached.mean():.3f}; s in [{s[m].min():.3g}, {s.max():.3g}]")
    for p in (0.5, 1.0, 2.0):
        rl = cost_min[m] / s[m] ** p
        ru = gap[m & ~s0] / s[m & ~s0] ** p
        print(f"  p = {p}: k_low = min cost/s^p = {rl.min():.4g} (q01 {np.quantile(rl, 0.01):.4g}), "
              f"k_up = max gap/s^p outside S_0 = {ru.max():.4g} (q99 {np.quantile(ru, 0.99):.4g}, median {np.median(ru):.4g})")


if __name__ == "__main__":
    main()
