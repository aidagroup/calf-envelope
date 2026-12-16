"""Post-hoc ablation of the critic test on the saved TD3 learners (results/final/FN8_td3_<task>/eval_nu.npz).

    uv run python scripts/plot_nu_posthoc.py [--paper ../../gfx/final]

Every trained CALF agent (TD3, 10 seeds) is evaluated with its frozen learner and the margin scaled,
nu = eta * nu_rule, eta in {1/16, 1/4, 1, 4, 16, 64, 256, inf}; eta = inf switches the critic test off
(relaxation only).  Figure 1: evaluation return against eta for the seven tasks (mean over the saved
learners from 2e5 steps on, +- standard error over seeds).  Figure 2: AUV, evaluation return of every
saved learner for each eta.  Also writes a LaTeX table body and a JSON summary (paired Wilcoxon test
eta = 1 vs eta = inf over the 10 seeds).
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import matplotlib
import numpy as np
from scipy import stats

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

import paper_style as PS  # noqa: E402

ROOT = Path("results/final")
TASKS = ["pendulum", "cartpole", "2tank", "omnibot", "lander", "auv", "3wrobot"]
TITLE = {"pendulum": "Pendulum", "cartpole": "CartPole", "2tank": "Two-tank", "omnibot": "Omnibot",
         "lander": "Lander", "auv": "AUV", "3wrobot": "Robot"}
ETAS = [0.0625, 0.25, 1.0, 4.0, 16.0, 64.0, 256.0, np.inf]
ETA_LAB = ["1/16", "1/4", "1", "4", "16", "64", "256", r"$\infty$"]
FROM = 2e5
plt.rcParams.update({"font.size": 8, "axes.titlesize": 9, "legend.fontsize": 8})


def per_seed(d, eta, sel):
    """Evaluation return per seed (mean over the selected checkpoints and the episodes)."""
    m = d["nu_scale"] == eta
    return d["ret"][sel][:, m, :].mean(axis=(0, 2)), d["seed"][m]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--paper", default=None)
    args = ap.parse_args()
    out = ROOT / "figures"
    data = {t: np.load(ROOT / f"FN8_td3_{t}" / "eval_nu.npz") for t in TASKS}

    summary, rows = {}, []
    PS.use()
    # one column: three panels in a row; the seventh panel is centred in the bottom row
    fig, axes = plt.subplots(3, 3, figsize=(PS.COLUMNWIDTH, 3.0))
    for k, t in enumerate(TASKS):
        d = data[t]
        sel = d["steps"] >= FROM
        mu, se = [], []
        for e in ETAS:
            r, _ = per_seed(d, e, sel)
            mu.append(r.mean())
            se.append(r.std(ddof=1) / np.sqrt(len(r)))
        mu, se = np.array(mu), np.array(se)
        r1, s1 = per_seed(d, 1.0, sel)
        ri, si = per_seed(d, np.inf, sel)
        assert (s1 == si).all()
        p = float(stats.wilcoxon(r1, ri).pvalue) if np.any(r1 != ri) else 1.0
        grr = float(d["goal"].mean(2).min())
        last = d["steps"] == d["steps"].max()
        tg, gl = d["t_goal"][last][0], d["goal"][last][0]
        reach = {str(e): float(tg[d["nu_scale"] == e][gl[d["nu_scale"] == e]].mean()) for e in (1.0, np.inf)}
        summary[t] = dict(ret=mu.tolist(), se=se.tolist(), eta=[str(e) for e in ETAS], better=int((r1 > ri).sum()),
                          n=len(r1), p=p, diff=float(r1.mean() - ri.mean()), grr_min=grr, reach_last=reach)
        ax = axes.flat[7 if k == 6 else k]  # the last task is centred in the bottom row
        x = np.arange(len(ETAS))
        ax.plot(x, mu, color=PS.C_CALF, marker="o", ms=2.5, lw=PS.LW)
        ax.fill_between(x, mu - se, mu + se, color=PS.C_CALF, alpha=0.2, lw=0)
        ax.axvline(2, color=PS.C_PI0, ls=":", lw=PS.LW_REF)
        shown = [0, 2, 4, 6, 7]  # every other scale is labelled: the panels are narrow
        ax.set_xticks(x)
        ax.set_xticklabels([ETA_LAB[i] if i in shown and k in (3, 5, 6) else "" for i in x], rotation=60, fontsize=6.5)
        ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
        ax.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(3))
        ax.tick_params(axis="y", labelsize=6.5, pad=1.5)
        if k in (3, 5, 6):
            ax.set_xlabel(r"margin scale $\omega$", labelpad=1)
        ax.set_title(TITLE[t], pad=2, fontsize=8)
        rows.append(f"{TITLE[t]} & " + " & ".join(f"{v:.1f}".replace("-", "$-$") for v in mu)
                    + f" & {int((r1 > ri).sum())}/{len(r1)} \\\\")
    axes.flat[6].axis("off")
    axes.flat[8].axis("off")
    fig.supylabel("evaluation return", fontsize=8, x=0.005)
    fig.subplots_adjust(left=0.155, right=0.995, top=0.955, bottom=0.135, hspace=0.42, wspace=0.62)
    fig.savefig(out / "fn8_critic_posthoc.pdf")
    plt.close(fig)

    d = data["auv"]
    fig, ax = plt.subplots(figsize=(3.6, 2.5))
    cmap = plt.get_cmap("viridis")
    for k, e in enumerate(ETAS):
        m = d["nu_scale"] == e
        y = d["ret"][:, m, :].mean(axis=2)
        col = "#E03131" if np.isinf(e) else cmap(k / (len(ETAS) - 1))
        ax.plot(d["steps"], y.mean(1), color=col, lw=1.6 if e in (1.0, np.inf) else 0.9, marker="o", ms=2.5,
                label=rf"$\omega={ETA_LAB[k].strip('$')}$" if not np.isinf(e) else r"$\omega=\infty$ (no test)")
    ax.set_ylim(-1100, -400)
    ax.set_xlabel("environment steps of the saved learner")
    ax.set_ylabel("evaluation return")
    ax.set_title("AUV")
    ax.grid(alpha=0.25, lw=0.6)
    ax.spines[["top", "right"]].set_visible(False)
    ax.ticklabel_format(axis="x", style="sci", scilimits=(0, 0))
    ax.legend(fontsize=6, ncol=2, loc="lower right")
    fig.tight_layout()
    fig.savefig(out / "fn8_critic_posthoc_auv.pdf")
    plt.close(fig)

    (out / "fn8_critic_posthoc.json").write_text(json.dumps(summary, indent=1))
    (out / "fn8_critic_posthoc.tex").write_text("\n".join(rows) + "\n")
    print(json.dumps({t: {k: v for k, v in s.items() if k in ("diff", "better", "p", "grr_min", "reach_last")}
                      for t, s in summary.items()}, indent=1))
    print("\n".join(rows))
    if args.paper:
        for f in ("fn8_critic_posthoc.pdf", "fn8_critic_posthoc_auv.pdf"):
            shutil.copy(out / f, Path(args.paper) / f)


if __name__ == "__main__":
    main()
