"""Roll out the nominal policy pi_0 alone on each of the seven tasks.

    cd code
    uv run python release/nominal.py --episodes 20            # smoke test: return and goal-reaching rate
    uv run python release/nominal.py --write                  # 500 episodes -> results/final/figures/nominal.json

The tasks and their options come from ``calf_envelope.presets``.  Every episode starts from
the task's initial-state distribution and lasts at most the training episode length; the
return is the sum of the (scaled) rewards until the episode ends, the goal-reaching rate the
fraction of episodes that end in the goal set.  ``--write`` reproduces ``nominal.json`` (the
last row of Table 3 and the dashed lines of Figs. 3 and 6): 500 episodes, key 12345; the
function below is ``nominal_stats`` of the development script ``plot_final.py``, unchanged.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from calf_envelope import presets
from calf_envelope.envs.tasks import make_task


def nominal_stats(env, n=500, seed=12345):
    """Mean return and goal-reaching rate of the nominal policy alone."""
    def episode(key):
        st, obs = env.reset(key)

        def body(carry, _):
            st, obs, alive = carry
            st2, obs2, r, trunc, term = env.step(st, env.fallback(st, obs))
            st2 = jax.tree.map(lambda a, b: jnp.where(alive, a, b), st2, st)
            return (st2, obs2, alive & ~(trunc | term)), r * alive

        (st, _, _), rs = jax.lax.scan(body, (st, obs, jnp.ones((), bool)), None, length=env.n_steps)
        return rs.sum(), env.goal_reached(st)

    ret, goal = jax.jit(jax.vmap(episode))(jax.random.split(jax.random.PRNGKey(seed), n))
    return float(np.mean(ret)), float(np.mean(goal))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=20)
    ap.add_argument("--seed", type=int, default=12345)
    ap.add_argument("--write", action="store_true", help="500 episodes, write results/final/figures/nominal.json")
    ap.add_argument("--tasks", nargs="+", default=presets.TASKS)
    args = ap.parse_args()
    n = 500 if args.write else args.episodes
    noms = {}
    print(f"{'task':10s} {'env':18s} {'T':>5s} {'episodes':>8s} {'return':>10s} {'goal rate':>9s} {'time':>6s}")
    for t in args.tasks:
        env = make_task(presets.PRESETS[t]["env"], **presets.task_kwargs(t))
        t0 = time.time()
        noms[t] = nominal_stats(env, n, args.seed)
        print(f"{t:10s} {presets.PRESETS[t]['env']:18s} {env.n_steps:5d} {n:8d} {noms[t][0]:10.2f} {noms[t][1]:9.2f} "
              f"{time.time() - t0:5.1f}s", flush=True)
    if args.write:
        out = Path("results/final/figures/nominal.json")
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(noms, indent=1))
        print(out)


if __name__ == "__main__":
    main()
