"""Representative trajectories of every task for the appendix of the paper.

    JAX_PLATFORMS=cpu uv run --offline python scripts/env_trajectories.py [--seed 1] [--key 7]

For each task, one initial state is drawn, and three agents are rolled out from it with learning
off, exactly as in ``eval_ckpt.py``: the nominal policy pi_0, the unmodified TD3 (deterministic
policy), and the CALF agent of TD3 (mode ``moderate``, decision rule on).  The learners are the
last saved checkpoint of ``results/final/FN8_td3_<task>`` for the given seed.  Writes
``results/final/figures/env_<task>.pdf`` and ``env_trajectories.npz``.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import pickle
import re
from pathlib import Path

import jax
import jax.numpy as jnp
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

import paper_style as PS  # noqa: E402

from calf_envelope.agents import kappa as K  # noqa: E402
from calf_envelope.agents.calf_td3_ar import fallback_region  # noqa: E402

spec = importlib.util.spec_from_file_location("eval_ckpt", Path(__file__).with_name("eval_ckpt.py"))
EC = importlib.util.module_from_spec(spec)
spec.loader.exec_module(EC)

ROOT = Path("results/final")
TASKS = ["pendulum", "cartpole", "2tank", "omnibot", "lander", "auv", "3wrobot"]
DT = {"pendulum": 0.01, "cartpole": 0.02, "2tank": 0.1, "omnibot": 0.01, "lander": 0.01, "auv": 0.02, "3wrobot": 0.05}
COL = {"pi0": PS.C_PI0, "td3": PS.C_UNMOD, "calf": PS.C_CALF}
LS = {"pi0": "--", "td3": "-", "calf": "-"}
LAB = {"pi0": r"Nominal policy $\pi_0$", "td3": "TD3", "calf": "CALF (ours)"}


def rollout(env, agent, c, p_rel, lam, no_ce, key, n_steps):
    """One episode of the evaluation protocol of ``eval_ckpt.py`` that also returns the states."""
    cfg = agent.cfg

    def score(obs):
        act = agent.actor.apply(c.actor_params, obs)
        return act, agent._score(c, obs, act)

    k_reset, key = jax.random.split(key)
    st, obs = env.reset(k_reset)
    kap = K.new_episode(c.kap, K.goal_distance(env, st))
    best = agent._record0(c, st, obs, kap)
    p = K.powers(cfg)

    def body(carry, t):
        st, obs, best, relax, alive, key = carry
        key, k_u = jax.random.split(key)
        act, q = score(obs)
        dist = K.goal_distance(env, st)
        rule = lam < 1.0
        in_s0 = (fallback_region(env, st) | K.outside_reach(kap, dist, p)) & rule
        improved = q > best + cfg.nu
        ce = improved & K.plausible(kap, agent._q_upper(c) - q, dist, p) & ~in_s0 & ~(no_ce > 0)
        accept = (ce | (jax.random.uniform(k_u) < relax)) & ~in_s0
        fb = env.fallback(st, obs)
        applied = jnp.clip(jnp.where(accept, act, fb), agent.low, agent.high)
        st2, obs2, r, trunc, term = env.step(st, applied)
        keep = lambda a, b: jax.tree.map(lambda x, y: jnp.where(alive, x, y), a, b)  # noqa: E731
        new = (keep(st2, st), jnp.where(alive, obs2, obs), jnp.where(alive & ce, q, best), relax * lam,
               alive & ~(trunc | term), key)
        return new, (st2, alive, accept & alive)

    init = (st, obs, best, jnp.asarray(p_rel), jnp.ones((), bool), key)
    _, (sts, alive, acc) = jax.lax.scan(body, init, jnp.arange(n_steps))
    sts = jax.tree.map(lambda a, b: jnp.concatenate([a[None], b]), st, sts)
    return sts, jnp.concatenate([jnp.ones(1, bool), alive]), acc


def states(task, sts):
    """Physical states (T, n) of a rollout; the robot task also returns the target."""
    if task == "3wrobot":
        return np.asarray(sts.robot), np.asarray(sts.target)
    return np.asarray(sts.x), None


def run_task(task, seed, key):
    d = ROOT / f"FN8_td3_{task}"
    meta = json.loads((d / "meta.json").read_text())
    ckpt = max(d.glob("ckpt_*.pkl"), key=lambda f: int(re.findall(r"\d+", f.stem)[0]))
    with open(ckpt, "rb") as fh:
        c = pickle.load(fh)
    env0 = EC.make_task(meta["env"], **meta["env_kw"])
    env, agent = EC.build(meta, env0.n_steps)
    runs = meta["runs"]
    out = {}
    for name, mode, p_rel, lam, no_ce in (("pi0", "moderate", 0.0, 0.5, 1.0), ("td3", "vanilla", None, None, 0.0),
                                          ("calf", "moderate", None, None, 0.0)):
        i = next(j for j, r in enumerate(runs) if r["mode"] == mode and r["seed"] == seed)
        ci = jax.tree.map(lambda x: jnp.asarray(x)[i], c["carry"])
        pr = runs[i]["p_rel"] if p_rel is None else p_rel
        lm = runs[i]["lam"] if lam is None else lam
        f = jax.jit(lambda cc, k: rollout(env, agent, cc, pr, lm, no_ce, k, env0.n_steps))
        sts, alive, acc = f(ci, jax.random.PRNGKey(key))
        x, tgt = states(task, sts)
        n = int(np.asarray(alive).sum())
        out[name] = dict(x=x[:n], tgt=None if tgt is None else tgt[:n], acc=np.asarray(acc)[: n - 1])
    return out, c["steps"], env0


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def plot(task, tr, env):
    dt = DT[task]
    PS.use()
    if task in ("pendulum", "cartpole", "2tank"):
        fig, axes = plt.subplots(2, 1, figsize=(PS.COLUMNWIDTH, 2.7), sharex=True)
    else:
        fig, axes = plt.subplots(1, 1, figsize=(PS.COLUMNWIDTH, 2.7))
        axes = [axes]
    for name in ("pi0", "td3", "calf"):
        x, t = tr[name]["x"], np.arange(len(tr[name]["x"])) * dt
        kw = dict(color=COL[name], lw=PS.LW, ls=LS[name], label=LAB[name])
        if task == "pendulum":
            axes[0].plot(t, wrap(x[:, 0]), **kw)
            axes[1].plot(t, x[:, 1], **kw)
        elif task == "cartpole":
            axes[0].plot(t, wrap(x[:, 2]), **kw)
            axes[1].plot(t, x[:, 0], **kw)
        elif task == "2tank":  # x = (level of the tank fed by the inflow, level of the other tank)
            axes[0].plot(t, x[:, 1], **kw)
            axes[1].plot(t, x[:, 0], **kw)
        elif task in ("omnibot", "lander", "auv"):
            axes[0].plot(x[:, 0], x[:, 1], **kw)
            axes[0].plot(x[-1, 0], x[-1, 1], "o", color=COL[name], ms=3)
        elif task == "3wrobot":
            axes[0].plot(x[:, 0], x[:, 1], **kw)
            tg = tr[name]["tgt"]
            alive = tg[:, 2] > 0
            axes[0].plot(tg[alive, 0], tg[alive, 1], ":", color=COL[name], lw=0.9)
            axes[0].plot(tg[0, 0], tg[0, 1], "x", color="#212529", ms=5)
            if (~alive).any():
                k = np.argmax(~alive)
                axes[0].plot(x[k, 0], x[k, 1], "*", color=COL[name], ms=8)
    if task == "pendulum":
        axes[0].axhspan(-0.1, 0.1, color=PS.C_GOAL, alpha=0.15, lw=0)
        axes[0].set_ylabel("angle [rad]")
        axes[1].set_ylabel("ang. velocity [rad/s]")
    elif task == "cartpole":
        axes[0].axhspan(-0.05, 0.05, color=PS.C_GOAL, alpha=0.15, lw=0)
        axes[0].set_ylabel("pole angle [rad]")
        axes[1].axhspan(-0.3, 0.3, color=PS.C_GOAL, alpha=0.15, lw=0)
        axes[1].set_ylabel("cart position [m]")
    elif task == "2tank":
        for a, lab in zip(axes, ("level $h_1$", "level $h_2$ (inflow)")):
            a.axhspan(0.35, 0.45, color=PS.C_GOAL, alpha=0.15, lw=0)
            a.set_ylabel(lab)
    elif task == "omnibot":
        axes[0].add_patch(plt.Circle((0, 0), 0.2 + 1.0, color="#adb5bd", alpha=0.3, lw=0))
        axes[0].add_patch(plt.Circle((0, 0), 0.2, color=PS.C_GOAL, alpha=0.5, lw=0))
        axes[0].set_aspect("equal")
    elif task == "lander":
        axes[0].axhline(0, color="#868e96", lw=1)
        axes[0].axhline(1, color=PS.C_GOAL, lw=0.9, ls=":")
    elif task == "auv":
        yy = np.linspace(1.4, 2.6, 200)
        xx = 0.81 * (1 - (yy - 2) ** 2 / 0.36)
        axes[0].fill_betweenx(yy, -2.5, xx, color="#8CE99A", alpha=0.45, lw=0)
        axes[0].plot([-0.4, 0.4], [4, 4], color=PS.C_GOAL, lw=4)
        axes[0].set_xlim(-2.5, 2.5)
        axes[0].set_ylim(0, 4.1)
        axes[0].set_aspect("equal")
    elif task == "3wrobot":
        axes[0].add_patch(plt.Circle((0, 0.5), 0.05, color=PS.C_GOAL, alpha=0.6, lw=0))
        axes[0].set_xlim(0, 1)
        axes[0].set_ylim(0, 1)
        axes[0].set_aspect("equal")
    if task in ("omnibot", "lander", "auv", "3wrobot"):
        axes[0].set_xlabel("$x$")
        axes[0].set_ylabel("$y$")
    else:
        axes[-1].set_xlabel("time [s]")
    fig.legend(*axes[0].get_legend_handles_labels(), frameon=False, loc="upper center", ncol=3, columnspacing=1.0,
               handlelength=1.6)
    fig.tight_layout(rect=(0, 0, 1, 0.91))
    return fig


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--key", type=int, default=7)
    ap.add_argument("--tasks", nargs="+", default=TASKS)
    args = ap.parse_args()
    out = ROOT / "figures"
    summary = {}
    for task in args.tasks:
        tr, step, env = run_task(task, args.seed, args.key)
        fig = plot(task, tr, env)
        fig.savefig(out / f"env_{task}.pdf")
        plt.close(fig)
        summary[task] = dict(ckpt=int(step), **{k: dict(len=len(v["x"]), learner_share=float(v["acc"].mean()) if len(v["acc"]) else 0.0)
                                               for k, v in tr.items()})
        print(task, summary[task], flush=True)
    (out / "env_trajectories.json").write_text(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
