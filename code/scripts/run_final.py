"""Final runs of the paper: one task, one learning algorithm, several modes and seeds.

    uv run python scripts/run_final.py --task pendulum --algo td3
    uv run python scripts/run_final.py --task lander --algo sac --alpha tuned   # appendix

Modes: ``vanilla`` (the unmodified algorithm), ``residual`` (residual RL on ``pi_0``),
``conservative`` and ``moderate`` (the decision rule with mean relaxation probability
``f = 0.10`` and ``f = 0.35`` over ``T_ref``).  Everything else is fixed by
``calf_envelope.presets`` and the CleanRL defaults of the agents.

All runs of one call are trained at once under ``jax.vmap``.  Writes to ``--out``
(default ``results/final/<algo>[_alpha]/<task>``): ``meta.json``, ``episodes.npz``
(per-run episode statistics, keys ``<stat>_<run>``), ``eval.jsonl`` (standalone learned
policy after every report) and ``traj_<step>.npz`` (per-step records of one chunk).
"""

from __future__ import annotations

import argparse
import json
import os
import pickle
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from calf_envelope import presets
from calf_envelope.agents.calf_ppo_ar import CalfPPOAR, PPOConfig
from calf_envelope.agents.calf_sac_ar import CalfSACAR, SACConfig
from calf_envelope.agents.calf_td3 import Gate, TD3Config, nab_lambda
from calf_envelope.agents.calf_td3_ar import CalfTD3AR, StepRecord, episode_stats
from calf_envelope.envs.tasks import make_task

MODES = {"vanilla": None, "residual": None, "conservative": 0.10, "moderate": 0.35}
# ablations of the moderate mode: without the critic test (relaxation only) and without relaxation (critic test only)
ABLATIONS = {"relax_only": 0.35, "ce_only": 0.35}
# case study of the relaxation budget f (AUV): two more open modes
EXTRA = {"high": 0.70, "open": 0.95}
STEPS = {"td3": 1_500_000, "sac": 1_500_000, "ppo": 5_000_000}
AGENTS = {"td3": (TD3Config, CalfTD3AR), "sac": (SACConfig, CalfSACAR), "ppo": (PPOConfig, CalfPPOAR)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", choices=presets.TASKS, required=True)
    ap.add_argument("--algo", choices=list(AGENTS), required=True)
    ap.add_argument("--alpha", default=str(presets.SAC_ALPHA), help="SAC temperature, or 'tuned'")
    ap.add_argument("--modes", nargs="+", choices=list(MODES) + list(ABLATIONS) + list(EXTRA), default=list(MODES))
    ap.add_argument("--nu-scales", type=float, nargs="+", default=[1.0], help="multipliers of nu; every mode x seed runs once per value (inf: no critic test)")
    ap.add_argument("--ckpt-every", type=int, default=0, help="save the learner (weights, record state; no buffer, no optimizer) every N steps")
    ap.add_argument("--seeds", type=int, nargs="+", default=list(range(1, 11)))
    ap.add_argument("--total-steps", type=int, default=None, help="default: 1.5M (TD3, SAC), 5M (PPO)")
    # small chunks (e.g. CALF_CHUNK_STEPS=2500) keep the GPU load smooth under CALF_GPU_DUTY < 1
    ap.add_argument("--chunk-steps", type=int, default=int(os.environ.get("CALF_CHUNK_STEPS", 25_000)))
    ap.add_argument("--report-every", type=int, default=25_000)
    ap.add_argument("--traj-every", type=int, default=100_000, help="save the per-step records of one chunk every N steps")
    ap.add_argument("--out", default=None)
    ap.add_argument("--k-low", type=float, default=None, help="override k_low of kappa_low = k_low d**2 (tuning)")
    ap.add_argument("--k-up", type=float, default=None, help="override k_up of kappa_up = k_up d**0.5 (tuning)")
    ap.add_argument("--relax-f", type=float, default=None, help="override the mean relaxation probability f of the CALF modes (tuning)")
    ap.add_argument("--horizon", type=int, default=None, help="override T_ref (tuning)")
    ap.add_argument("--dump-fail", type=int, default=0, help="save the per-step records of up to N failed episodes per run")
    ap.add_argument("--env-kw", nargs="*", default=[], help="override task options, KEY=VALUE (JSON values), e.g. n_steps=3000")
    args = ap.parse_args()

    alpha = None if args.alpha == "tuned" else float(args.alpha)
    total = args.total_steps or STEPS[args.algo]
    pr = presets.PRESETS[args.task]
    env_kw = dict(presets.task_kwargs(args.task), **{k: json.loads(v) for k, v in (o.split("=", 1) for o in args.env_kw)})
    env = make_task(pr["env"], **env_kw)
    horizon = args.horizon or pr["horizon"] or env.n_steps  # T_ref
    if args.relax_f is not None:
        MODES.update({m: args.relax_f for m, f in MODES.items() if f is not None})
        ABLATIONS.update({m: args.relax_f for m in ABLATIONS})
    MODES.update(ABLATIONS)
    MODES.update(EXTRA)
    agent_kw = presets.agent_kwargs(args.task, args.algo, alpha)
    if args.k_low is not None:
        agent_kw["kappa_low"] = (args.k_low, agent_kw["kappa_low"][1])
    if args.k_up is not None:
        agent_kw["kappa_up"] = (args.k_up, agent_kw["kappa_up"][1])
    agent_kw["nu"] = float(pr["nu_eta"]) * env.reward_range_s0() if pr["nu_eta"] else 0.01
    if args.algo == "ppo":
        agent_kw["total_steps"] = total
        n = PPOConfig.num_steps
        args.chunk_steps = max(args.chunk_steps // n, 1) * n  # whole rollouts per chunk
    Config, Agent = AGENTS[args.algo]
    cfg = Config(**agent_kw)
    agent = Agent(env, cfg, horizon=horizon)

    runs = [(m, s) for m in args.modes for _ in args.nu_scales for s in args.seeds]
    nu_scale = [e for _ in args.modes for e in args.nu_scales for _ in args.seeds]
    # vanilla and residual: p_relax = lambda = 1, so every candidate is applied and the rule is off
    p_rel = [0.0 if m == "ce_only" else 1.0 for m, _ in runs]
    no_ce = [float(m == "relax_only") for m, _ in runs]
    lam = [1.0 if MODES[m] is None else nab_lambda(MODES[m], horizon) for m, _ in runs]
    residual = [float(m == "residual") for m, _ in runs]
    n_runs = len(runs)
    gate = Gate(jnp.array(p_rel), jnp.array(lam), jnp.zeros(n_runs), jnp.zeros(n_runs), jnp.array(residual), jnp.array(no_ce), jnp.array(nu_scale))
    keys = jnp.stack([jax.random.PRNGKey(s) for _, s in runs])

    tag = args.algo if args.algo != "sac" else f"sac_{args.alpha}"
    out = Path(args.out or f"results/final/{tag}/{args.task}")
    out.mkdir(parents=True, exist_ok=True)
    meta = dict(task=args.task, algo=args.algo, env=pr["env"], env_kw=env_kw, horizon=horizon,
                total_steps=total, config={k: (list(v) if isinstance(v, tuple) else v) for k, v in cfg.__dict__.items()},
                runs=[dict(mode=m, seed=s, p_rel=p, lam=l, nu_scale=e) for (m, s), p, l, e in zip(runs, p_rel, lam, nu_scale)],
                ckpt_every=args.ckpt_every)
    (out / "meta.json").write_text(json.dumps(meta, indent=2))
    print(f"{args.task} {tag}: nu = {cfg.nu:.4g}, T_ref = {horizon}, kappa_low = {cfg.kappa_low}, "
          f"kappa_up = {cfg.kappa_up}, {n_runs} runs, {total} steps", flush=True)

    carry = jax.jit(jax.vmap(agent.init))(keys, gate)
    chunk = jax.jit(jax.vmap(lambda c, g: agent.run_steps(c, g, args.chunk_steps)), donate_argnums=0)
    evaluate = jax.jit(jax.vmap(lambda p, k, r: agent.evaluate(p, k, 10, residual=r > 0)))

    pending = [None] * n_runs  # records of unfinished episodes, per run
    pending_start = [0] * n_runs
    n_dumped = [0] * n_runs  # failed episodes saved per run (--dump-fail)
    episodes = [dict() for _ in runs]
    duty = float(os.environ.get("CALF_GPU_DUTY", "1"))  # e.g. 0.75 keeps ~25% of the GPU time free
    t0, done = time.time(), 0
    while done < total:
        t_chunk = time.time()
        carry, rec = chunk(carry, gate)
        rec = jax.tree.map(np.asarray, rec)  # blocks until the chunk is computed
        if duty < 1.0:
            time.sleep((1.0 / duty - 1.0) * (time.time() - t_chunk))
        for i in range(n_runs):
            r = jax.tree.map(lambda x: x[i], rec)
            if pending[i] is not None:
                r = jax.tree.map(lambda a, b: np.concatenate([a, b]), pending[i], r)
            st, used = episode_stats(StepRecord(*r), pending_start[i])
            if args.dump_fail and n_dumped[i] < args.dump_fail:  # per-step records of failed episodes
                ends = np.flatnonzero(np.asarray(r[5][:used]))
                for s, e in zip(np.concatenate([[0], ends[:-1] + 1]), ends):
                    if not r[4][e] and n_dumped[i] < args.dump_fail:
                        np.savez_compressed(out / f"fail_{i}_{n_dumped[i]}.npz", end_step=pending_start[i] + e + 1,
                                            mode=runs[i][0], seed=runs[i][1], **{k: np.asarray(v)[s:e + 1] for k, v in r._asdict().items()})
                        n_dumped[i] += 1
            for k, v in st.items():
                episodes[i][k] = np.concatenate([episodes[i].get(k, np.zeros(0, v.dtype)), v])
            pending[i] = jax.tree.map(lambda x: x[used:], r)
            pending_start[i] += used
        done += args.chunk_steps
        if args.traj_every and done // args.traj_every > (done - args.chunk_steps) // args.traj_every:
            np.savez_compressed(out / f"traj_{done}.npz", step0=done - args.chunk_steps, **rec._asdict())
        if args.ckpt_every and done // args.ckpt_every > (done - args.chunk_steps) // args.ckpt_every:
            drop = {"buffer", "rollout", "opt", "actor_opt", "q_opt"}
            keep = carry._replace(**{f: None for f in carry._fields if f in drop})
            tmp = out / f".ckpt_{done}.pkl.tmp"  # atomic: an interrupted write never leaves a ckpt_*.pkl
            with open(tmp, "wb") as f:
                pickle.dump(dict(steps=done, carry=jax.tree.map(np.asarray, keep), carry_type=type(carry).__name__), f)
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp, out / f"ckpt_{done}.pkl")
        if done // args.report_every == (done - args.chunk_steps) // args.report_every and done < total:
            continue
        np.savez(out / "episodes.npz", **{f"{k}_{i}": v for i, ep in enumerate(episodes) for k, v in ep.items()})
        ev_ret, ev_goal = evaluate(carry.actor_params, jax.random.split(jax.random.PRNGKey(done), n_runs), jnp.array(residual))
        with open(out / "eval.jsonl", "a") as f:
            f.write(json.dumps(dict(steps=done, standalone_return=np.asarray(ev_ret).mean(1).tolist(),
                                    standalone_goal=np.asarray(ev_goal).mean(1).tolist())) + "\n")
        summary = []
        for m in args.modes:
            idx = [i for i, r in enumerate(runs) if r[0] == m]
            last = lambda k: np.mean([episodes[i][k][-50:].mean() for i in idx if len(episodes[i].get(k, []))])  # noqa: E731
            summary.append(f"{m[:4]}:{last('ret'):7.1f}/{last('goal'):.2f}/q{last('crit'):.3f}/br{last('band_reject'):.3f}")
        print(f"steps {done / 1e6:5.2f}M {(time.time() - t0) / 60:6.1f} min  ret/goal/ce/implausible (last 50): "
              + " | ".join(summary), flush=True)
    (out / "done").touch()


if __name__ == "__main__":
    main()
