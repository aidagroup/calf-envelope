"""Table bodies of the appendix (Tables 5, 6, 7 of the paper) from the stored runs.

    cd code && uv run python release/appendix_tables.py

* ``appendix_tasks.tex`` (Table 5): dimensions, episode length, ``d*``, ceiling ``Q_bar``
  (TD3/PPO and SAC), ``k_low``, ``k_up`` (TD3/PPO and SAC), ``T_ref``, margin ``nu_bar`` and
  relaxation factor ``lambda`` for ``f = 0.35``; the decision-rule values are read from the
  ``meta.json`` of the runs, the dimensions and ceilings from the environments.
* ``appendix_rejections.tex`` (Table 6): percentage of steps at which the critic band
  rejects a record-improving candidate (``band_reject``), CALF agents (mode ``moderate``).
* ``appendix_shares.tex`` (Table 7): shares of steps accepted by the critic test (``crit``),
  applied by relaxation (``nab - crit``) and taken by pi_0 (``1 - nab``).

Tables 6 and 7 weight every episode by its length (i.e. they are shares of all training
steps of a run) and average over the 10 seeds; this reproduces the computation used for the
paper, which was run as an ad-hoc script and is recorded here.
Writes to ``results/final/figures/``.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from calf_envelope.envs.tasks import make_task

ROOT = Path("results/final")
TASKS = ["pendulum", "cartpole", "2tank", "omnibot", "lander", "auv", "3wrobot"]
TITLE = {"pendulum": "Pendulum", "cartpole": "CartPole", "2tank": "Two-tank", "omnibot": "Omnibot",
         "lander": "Lander", "auv": "AUV", "3wrobot": "Robot"}
LEARNERS = [("td3", "TD3"), ("sac", "SAC"), ("ppo", "PPO")]


def load(algo, task):
    d = ROOT / f"FN8_{algo}_{task}"
    return json.loads((d / "meta.json").read_text()), np.load(d / "episodes.npz")


def calf_shares(algo, task):
    meta, ep = load(algo, task)
    ce, re, p0, rej = [], [], [], []
    for i, r in enumerate(meta["runs"]):
        if r["mode"] != "moderate":
            continue
        w = ep[f"length_{i}"].astype(float)
        w = w / w.sum()
        nab, crit, br = (ep[f"nab_{i}"] * w).sum(), (ep[f"crit_{i}"] * w).sum(), (ep[f"band_reject_{i}"] * w).sum()
        ce.append(crit), re.append(nab - crit), p0.append(1 - nab), rej.append(br)
    return np.mean(ce), np.mean(re), np.mean(p0), 100 * np.mean(rej)


def tex_num(v, sig):
    if v != 0 and abs(v) < 1e-3:
        m, e = f"{v:.{sig - 1}e}".split("e")
        return rf"${float(m):g}\times10^{{{int(e)}}}$"
    return f"{v:.{sig}g}"


def tasks_table():
    rows = []
    for task in TASKS:
        mt, _ = load("td3", task)
        ms, _ = load("sac", task)
        env = make_task(mt["env"], **mt["env_kw"])
        q_bar = float(getattr(env, "q_upper", 0.0))
        h_max = float(np.sum(np.log(np.asarray(env.action_high) - np.asarray(env.action_low))))
        g = ms["config"]["gamma"]
        q_sac = q_bar + g / (1 - g) * ms["config"]["alpha"] * max(h_max, 0.0)  # CalfSACAR._q_upper
        d_star = mt["env_kw"].get("s0_radius")
        lam = next(r["lam"] for r in mt["runs"] if r["mode"] == "moderate")
        c, cs = mt["config"], ms["config"]
        rows.append(" & ".join([
            TITLE[task], str(env.obs_dim), str(env.action_dim), str(env.n_steps),
            "---" if d_star is None else f"{d_star:g}",
            f"{q_bar:g} ({q_sac:.1f})" if q_sac != q_bar else f"{q_bar:g} ({q_sac:g})",
            tex_num(c["kappa_low"][0], 4), f"{c['kappa_up'][0]:.4g} ({cs['kappa_up'][0]:.4g})",
            str(mt["horizon"]), f"{c['nu']:.3g}", f"{lam:.5f}"]) + r" \\")
    return "\n".join(rows)


def main():
    out = ROOT / "figures"
    out.mkdir(parents=True, exist_ok=True)
    rej, shares = [], []
    for algo, title in LEARNERS:
        s = [calf_shares(algo, t) for t in TASKS]
        rej.append(f"{title} & " + " & ".join(f"{x[3]:.1f}" for x in s) + r" \\")
        shares.append(f"{title} & " + " & ".join(f"{x[0]:.2f} / {x[1]:.2f} / {x[2]:.2f}" for x in s) + r" \\")
    tables = {"appendix_tasks.tex": tasks_table(), "appendix_rejections.tex": "\n".join(rej),
              "appendix_shares.tex": "\n".join(shares)}
    for name, body in tables.items():
        (out / name).write_text(body + "\n")
        print(f"--- {name}\n{body}")


if __name__ == "__main__":
    main()
