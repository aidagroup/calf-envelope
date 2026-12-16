"""Evaluation of saved learners (``run_final.py --ckpt-every``): goal-reaching rate, reaching time, return.

    uv run python scripts/eval_ckpt.py results/final/FN8_td3_auv [--steps 15000] [--episodes 50]

Every checkpoint ``ckpt_<step>.pkl`` of the run directory is loaded, and every run in it (mode x
seed) is evaluated on ``--episodes`` fresh episodes of length ``--steps`` with learning off.  The
agent acts as in training without exploration noise: the CALF agents with their decision rule
(critic test, relaxation, fallback region) and the frozen critic, the unmodified algorithm with
its deterministic policy, Residual RL with the nominal action plus the deterministic residual.
All agents are evaluated by the same protocol and on the same initial states.  Writes
``eval_ckpt.npz`` to the run directory: arrays ``steps`` (checkpoints) and ``goal``, ``t_goal``,
``ret`` of shape (checkpoints, runs, episodes); ``t_goal`` is the step of goal entry or -1.
"""

from __future__ import annotations

import argparse
import json
import pickle
import re
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from calf_envelope import presets
from calf_envelope.agents import kappa as K
from calf_envelope.agents.calf_ppo_ar import CalfPPOAR, PPOConfig
from calf_envelope.agents.calf_sac_ar import CalfSACAR, SACConfig
from calf_envelope.agents.calf_td3 import TD3Config
from calf_envelope.agents.calf_td3_ar import CalfTD3AR, fallback_region
from calf_envelope.envs.tasks import make_task

AGENTS = {"td3": (TD3Config, CalfTD3AR), "sac": (SACConfig, CalfSACAR), "ppo": (PPOConfig, CalfPPOAR)}


def build(meta, steps):
    """Agent of the run, with an environment whose episodes last ``steps`` steps."""
    task, algo = meta["task"], meta["algo"]
    env = make_task(meta["env"], **dict(meta["env_kw"], n_steps=steps))
    kw = {k: (tuple(v) if isinstance(v, list) else v) for k, v in meta["config"].items()}
    Config, Agent = AGENTS[algo]
    return env, Agent(env, Config(**kw), horizon=meta["horizon"])


def make_eval(env, agent, algo, n_steps):
    cfg, ppo = agent.cfg, algo == "ppo"

    def candidate_and_score(c, obs):
        if ppo:
            obs_n = agent._norm_obs(c.actor_params["obs_rms"], obs)
            mean, _, v = agent.net.apply(c.actor_params["net"], obs_n)
            return mean, v * jnp.sqrt(c.ret_rms.var + 1e-8)
        act = agent.actor.apply(c.actor_params, obs)  # deterministic policy
        return act, agent._score(c, obs, act)

    def record0(c, st, obs, kap):
        if ppo:
            return agent._record0(c.actor_params["net"], c.actor_params["obs_rms"], c.ret_rms, st, obs, kap)
        return agent._record0(c, st, obs, kap)

    def q_upper(c):
        return K.q_upper(env) if ppo else agent._q_upper(c)

    def episode(c, p_rel, lam, residual, no_ce, nu_scale, key):
        k_reset, key = jax.random.split(key)
        st, obs = env.reset(k_reset)
        kap = K.new_episode(c.kap, K.goal_distance(env, st))
        best = record0(c, st, obs, kap)
        p = K.powers(cfg)

        def body(carry, t):
            st, obs, best, relax, alive, ret, t_goal, key = carry
            key, k_u = jax.random.split(key)
            act, q = candidate_and_score(c, obs)
            dist = K.goal_distance(env, st)
            rule = lam < 1.0
            in_s0 = (fallback_region(env, st) | K.outside_reach(kap, dist, p)) & rule
            improved = q > best + cfg.nu * nu_scale
            ce = improved & K.plausible(kap, q_upper(c) - q, dist, p) & ~in_s0 & ~(no_ce > 0)
            accept = (ce | (jax.random.uniform(k_u) < relax)) & ~in_s0
            fb = env.fallback(st, obs)
            applied = jnp.where(residual > 0, fb + act, jnp.where(accept, act, fb))
            applied = jnp.clip(applied, agent.low, agent.high)
            st2, obs2, r, trunc, term = env.step(st, applied)
            goal = env.goal_reached(st2) & alive
            t_goal = jnp.where(goal & (t_goal < 0), t + 1, t_goal)
            keep = lambda a, b: jax.tree.map(lambda x, y: jnp.where(alive, x, y), a, b)  # noqa: E731
            new = (keep(st2, st), jnp.where(alive, obs2, obs), jnp.where(alive & ce, q, best), relax * lam,
                   alive & ~(trunc | term), ret + r * alive, t_goal, key)
            return new, None

        init = (st, obs, best, p_rel, jnp.ones((), bool), jnp.zeros(()), jnp.array(-1), key)
        (st, _, _, _, _, ret, t_goal, _), _ = jax.lax.scan(body, init, jnp.arange(n_steps))
        return t_goal >= 0, t_goal, ret

    return episode


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--steps", type=int, default=None, help="episode length; default: 10 x the training episode length")
    ap.add_argument("--episodes", type=int, default=50)
    ap.add_argument("--every", type=int, default=1, help="evaluate every k-th checkpoint")
    ap.add_argument("--out", default="eval_ckpt.npz")
    ap.add_argument("--modes", nargs="+", default=None, help="evaluate only the runs of these modes")
    ap.add_argument("--nu-scales", type=float, nargs="+", default=None,
                    help="post-hoc sweep: evaluate every selected run once per margin multiplier (inf: no critic test)")
    ap.add_argument("--last", type=int, default=0, help="only the last k checkpoints (0: all)")
    args = ap.parse_args()

    d = Path(args.run)
    meta = json.loads((d / "meta.json").read_text())
    ckpts = sorted(d.glob("ckpt_*.pkl"), key=lambda f: int(re.findall(r"\d+", f.stem)[0]))[:: args.every]
    if args.last:
        ckpts = ckpts[-args.last:]
    env0 = make_task(meta["env"], **meta["env_kw"])
    steps = args.steps or 10 * env0.n_steps
    env, agent = build(meta, steps)
    runs = meta["runs"]
    # index of the trained run behind every evaluated run (post-hoc margin sweep: each run x each scale)
    src = [i for i, r in enumerate(runs) if args.modes is None or r["mode"] in args.modes]
    if args.nu_scales:
        src = [i for i in src for _ in args.nu_scales]
        runs = [dict(runs[i], nu_scale=e) for i, e in zip(src, args.nu_scales * (len(src) // len(args.nu_scales)))]
    else:
        runs = [runs[i] for i in src]
    src = jnp.array(src)
    lam = jnp.array([r["lam"] for r in runs])
    p_rel = jnp.array([r["p_rel"] for r in runs])
    residual = jnp.array([float(r["mode"] == "residual") for r in runs])
    no_ce = jnp.array([float(r["mode"] == "relax_only") for r in runs])
    nu_scale = jnp.array([float(r.get("nu_scale", 1.0)) for r in runs])
    episode = make_eval(env, agent, meta["algo"], steps)
    # same initial states for every run and checkpoint
    keys = jax.random.split(jax.random.PRNGKey(2026), args.episodes)
    per_run = jax.vmap(episode, in_axes=(None, None, None, None, None, None, 0))  # episodes
    all_runs = jax.jit(jax.vmap(per_run, in_axes=(0, 0, 0, 0, 0, 0, None)))  # runs

    out = dict(steps=[], goal=[], t_goal=[], ret=[])
    print(f"{d.name}: {len(ckpts)} checkpoints, {len(runs)} runs, {args.episodes} episodes of {steps} steps", flush=True)
    for f in ckpts:
        try:
            with open(f, "rb") as fh:
                c = pickle.load(fh)
        except Exception as e:  # noqa: BLE001  unreadable checkpoint: skipped and reported
            print(f"skip {f.name}: {type(e).__name__}: {e}", flush=True)
            continue
        carry = jax.tree.map(lambda x: jnp.asarray(x)[src], c["carry"])
        goal, t_goal, ret = all_runs(carry, p_rel, lam, residual, no_ce, nu_scale, keys)
        out["steps"].append(c["steps"])
        for k, v in (("goal", goal), ("t_goal", t_goal), ("ret", ret)):
            out[k].append(np.asarray(v))
        modes = sorted(set(r["mode"] for r in runs), key=[r["mode"] for r in runs].index)
        g = np.asarray(goal)
        keys_ = sorted(set((r["mode"], float(r.get("nu_scale", 1.0))) for r in runs), key=lambda k: (k[0], k[1]))
        rt = np.asarray(ret)
        print(f"{c['steps']:>9d}  " + "  ".join(
            f"{m[:4]}{'' if e == 1.0 else f'@{e:g}'}: grr {g[[i for i, r in enumerate(runs) if (r['mode'], float(r.get('nu_scale', 1.0))) == (m, e)]].mean():.3f}"
            f" ret {rt[[i for i, r in enumerate(runs) if (r['mode'], float(r.get('nu_scale', 1.0))) == (m, e)]].mean():.0f}"
            for m, e in keys_), flush=True)
    np.savez(d / args.out, steps=np.array(out["steps"]), eval_steps=steps, src=np.asarray(src),
             nu_scale=np.asarray(nu_scale), mode=np.array([r["mode"] for r in runs]), seed=np.array([r["seed"] for r in runs]),
             **{k: np.stack(v) for k, v in out.items() if k != "steps"})
    print(d / args.out)


if __name__ == "__main__":
    main()
