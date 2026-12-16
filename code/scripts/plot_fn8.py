"""Figures and tables of the paper from the FN8 campaign (results/final/FN8_*).

    JAX_PLATFORMS=cpu uv run python scripts/plot_fn8.py [--paper ../../gfx/final] [--tex ../../input/final/fn8]

Learning curves (one figure per learner): a row per task; left the training return (rolling mean
over 50 episodes), right the goal-reaching rate on evaluation episodes of the saved learners (10x the
training episode length, learning off, 50 episodes per seed and checkpoint).  Mean +- standard
error over 10 seeds; dashed: the nominal policy alone.  Further: the critic-test ablation and margin
sensitivity (AUV, 3wrobot; TD3), the relaxation-budget case study (AUV; TD3), and LaTeX tables.
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

import paper_style as PS  # noqa: E402

ROOT = Path("results/final")
TASKS = ["pendulum", "cartpole", "2tank", "omnibot", "lander", "auv", "3wrobot"]
TITLE = {"pendulum": "Pendulum", "cartpole": "CartPole", "2tank": "Two-tank", "omnibot": "Omnibot",
         "lander": "Lander", "auv": "AUV", "3wrobot": "Robot"}
LEARNERS = [("td3", "TD3"), ("sac", "SAC"), ("ppo", "PPO")]
MODES = ["vanilla", "residual", "moderate"]
COLOR = {"vanilla": "#F76707", "residual": "#9C36B5", "moderate": "#2BB24C"}
W, LAST = 50, 50
plt.rcParams.update({"font.size": 8, "axes.titlesize": 9, "legend.fontsize": 8})


def label(mode, algo):
    return {"vanilla": algo, "residual": "Residual RL", "moderate": "CALF (ours)"}[mode]


def load(name):
    d = ROOT / name
    meta = json.loads((d / "meta.json").read_text())
    ep = np.load(d / "episodes.npz")
    ev = np.load(d / "eval_ckpt.npz")
    return meta, ep, ev


def groups(meta, key=lambda r: r["mode"]):
    g = {}
    for i, r in enumerate(meta["runs"]):
        g.setdefault(key(r), []).append(i)
    return g


def train_curve(meta, ep, idx, stat="ret", n=200):
    grid = np.linspace(0, meta["total_steps"], n + 1)[1:]
    ys = []
    for i in idx:
        y = pd.Series(ep[f"{stat}_{i}"].astype(float)).rolling(W, min_periods=1).mean().to_numpy()
        ys.append(np.interp(grid, ep[f"end_step_{i}"], y, right=np.nan))
    return grid, np.array(ys)


def band(ax, x, ys, color, lab, ls="-", lw=1.3):
    mu = np.nanmean(ys, 0)
    se = np.nanstd(ys, 0, ddof=1) / np.sqrt(np.maximum(np.sum(~np.isnan(ys), 0), 1)) if len(ys) > 1 else 0 * mu
    ax.plot(x, mu, color=color, lw=lw, ls=ls, label=lab)
    ax.fill_between(x, mu - se, mu + se, color=color, alpha=0.18, lw=0)
    return mu


def style(ax):
    ax.grid(alpha=0.25, lw=0.6)
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(labelsize=7)
    ax.ticklabel_format(axis="x", style="sci", scilimits=(0, 0))
    ax.xaxis.get_offset_text().set_fontsize(7)


def learner_figure(algo, title, noms):
    fig, axes = plt.subplots(len(TASKS), 2, figsize=(7.4, 1.95 * len(TASKS) + 0.5), squeeze=False)
    for r, task in enumerate(TASKS):
        meta, ep, ev = load(f"FN8_{algo}_{task}")
        g = groups(meta)
        his, los = [], []
        for m in MODES:
            x, ys = train_curve(meta, ep, g[m])
            mu = band(axes[r, 0], x, ys, COLOR[m], label(m, title))
            his.append(np.nanmax(mu))
            los.append(np.nanmin(mu[len(mu) // 10:]))
            gr = ev["goal"][:, g[m], :].mean(2).T  # seeds x checkpoints
            band(axes[r, 1], ev["steps"], gr, COLOR[m], label(m, title))
        nom = noms[task][0]
        axes[r, 0].axhline(nom, color="#495057", ls="--", lw=1, label=r"Nominal policy $\pi_0$")
        axes[r, 1].axhline(1.0, color="#495057", ls="--", lw=1)
        hi = max(max(his), nom)
        lo = max(min(los + [nom]), 3 * nom if nom < 0 else nom - 2 * abs(hi - nom))
        axes[r, 0].set_ylim(lo - 0.05 * abs(hi - lo), hi + 0.08 * abs(hi - lo))
        axes[r, 1].set_ylim(-0.05, 1.05)
        for c in range(2):
            style(axes[r, c])
            axes[r, c].set_xlim(0, meta["total_steps"])
        axes[r, 0].set_ylabel(f"{TITLE[task]}\nreturn", fontsize=8)
        axes[r, 1].set_ylabel("goal-reaching rate", fontsize=8)
        if r == 0:
            axes[r, 0].set_title("Training return")
            axes[r, 1].set_title("Goal-reaching rate (evaluation)")
        if r == len(TASKS) - 1:
            for c in range(2):
                axes[r, c].set_xlabel("environment steps")
    h, lab = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=4, bbox_to_anchor=(0.5, 0.0))
    fig.tight_layout(rect=(0, 0.35 / fig.get_figheight(), 1, 1))
    return fig


def combined_figure(noms):
    """All learning curves in one page-wide figure (SciencePlots style): a row per task; for each
    learner, the training return and the goal-reaching rate of the saved learners side by side; the
    three learners are separated by gaps and vertical rules; one legend for all."""
    import matplotlib.lines as mlines
    import scienceplots  # noqa: F401  registers the "science" style

    lab = {"vanilla": "Unmodified algorithm", "residual": "Residual RL", "moderate": "CALF (ours)"}
    xt = {"td3": [0, 0.5, 1.0, 1.5], "sac": [0, 0.5, 1.0, 1.5], "ppo": [0, 2.5, 5.0]}
    with plt.style.context(["science"]):
        PS.use()
        fig = plt.figure(figsize=(PS.TEXTWIDTH, 7.2))
        # outer grid: one block per learner (room for the return tick labels between blocks);
        # inner grid: return and goal-reaching rate side by side with a narrow gap
        outer = fig.add_gridspec(1, len(LEARNERS), left=0.075, right=0.985, top=0.885, bottom=0.055, wspace=0.21)
        axes = np.empty((len(TASKS), 6), dtype=object)
        for k in range(len(LEARNERS)):
            inner = outer[k].subgridspec(len(TASKS), 2, wspace=0.18, hspace=0.1)
            for r in range(len(TASKS)):
                for c in range(2):
                    axes[r, 2 * k + c] = fig.add_subplot(inner[r, c])
                    axes[r, 2 * k + c].set_box_aspect(1)
        his = {t: [] for t in TASKS}  # per task, over all learners: the y-range is shared within a row
        los = {t: [] for t in TASKS}
        for k, (algo, title) in enumerate(LEARNERS):
            for r, task in enumerate(TASKS):
                meta, ep, ev = load(f"FN8_{algo}_{task}")
                g = groups(meta)
                a_ret, a_grr = axes[r, 2 * k], axes[r, 2 * k + 1]
                for m in MODES:
                    x, ys = train_curve(meta, ep, g[m])
                    mu = band(a_ret, x / 1e6, ys, COLOR[m], lab[m], lw=1.05)
                    his[task].append(np.nanmax(mu))
                    los[task].append(np.nanmin(mu[len(mu) // 10:]))
                    band(a_grr, ev["steps"] / 1e6, ev["goal"][:, g[m], :].mean(2).T, COLOR[m], lab[m], lw=1.05)
                nom = noms[task][0]
                a_ret.axhline(nom, color="#495057", ls="--", lw=0.75, label=r"Nominal policy $\pi_0$")
                a_grr.axhline(1.0, color="#495057", ls="--", lw=0.75)
                a_grr.set_ylim(-0.05, 1.05)
                a_grr.set_yticks([0, 0.5, 1])
                a_grr.set_yticklabels(["0", "0.5", "1"])
                for a in (a_ret, a_grr):
                    a.set_xlim(0, meta["total_steps"] / 1e6)
                    a.set_xticks(xt[algo])
                    a.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
                    if r < len(TASKS) - 1:
                        a.set_xticklabels([])
                    else:
                        a.set_xticklabels([f"{v:g}" for v in xt[algo]])
                        last = a.get_xticklabels()[-1]  # keep the last label (almost) inside the box
                        last.set_horizontalalignment("right")
                        last.set_transform(last.get_transform() + matplotlib.transforms.ScaledTranslation(2.5 / 72, 0, fig.dpi_scale_trans))
                        a.set_xlabel(r"steps [$\times10^{6}$]")
                if k == 0:
                    a_ret.set_ylabel(rf"\textbf{{{TITLE[task]}}}")
                if r == 0:
                    a_ret.set_title("Return")
                    a_grr.set_title("Goal-reaching\nrate")
        for r, task in enumerate(TASKS):  # one y-range of the return for the three learners
            nom = noms[task][0]
            hi = max(max(his[task]), nom)
            lo = max(min(los[task] + [nom]), 3 * nom if nom < 0 else nom - 2 * abs(hi - nom))
            ticks = matplotlib.ticker.MaxNLocator(3).tick_values(lo, hi)
            for k in range(len(LEARNERS)):
                a = axes[r, 2 * k]
                a.set_ylim(lo - 0.05 * abs(hi - lo), hi + 0.08 * abs(hi - lo))
                a.set_yticks(ticks)
                a.set_ylim(lo - 0.05 * abs(hi - lo), hi + 0.08 * abs(hi - lo))
        fig.align_ylabels(axes[:, 0])
        fig.canvas.draw()  # square boxes: the final axes positions are known only after a draw
        for k, (_, title) in enumerate(LEARNERS):  # learner name over its pair of columns
            p0, p1 = axes[0, 2 * k].get_position(), axes[0, 2 * k + 1].get_position()
            fig.text((p0.x0 + p1.x1) / 2, p0.y1 + 0.044, rf"\textbf{{{title}}}", ha="center", va="bottom", fontsize=9)
        for k in range(len(LEARNERS) - 1):  # vertical rules between the learners
            # midway between the last panel of one learner and the tick labels of the next one
            rend = fig.canvas.get_renderer()
            left = min(axes[r, 2 * k + 2].get_tightbbox(rend).transformed(fig.transFigure.inverted()).x0
                       for r in range(len(TASKS)))
            x = (axes[0, 2 * k + 1].get_position().x1 + left) / 2
            y0, y1 = axes[-1, 0].get_position().y0 - 0.038, axes[0, 0].get_position().y1 + 0.066
            fig.add_artist(mlines.Line2D([x, x], [y0, y1], color="#adb5bd", lw=0.8, transform=fig.transFigure))
        h, l_ = axes[0, 0].get_legend_handles_labels()
        fig.legend(h, l_, loc="upper center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 1.0))
    return fig

ETAS = [0.0625, 0.25, 1.0, 4.0, 16.0, 64.0, 256.0, np.inf]


def ablation_figure():
    """Margin during training (AUV, TD3, 5 seeds per value): final training return and share of steps
    taken by the learned policy against the margin scale omega (nu = omega * nu_rule)."""
    fig, ax = plt.subplots(figsize=(3.6, 2.5))
    rows = {}
    for task in ["auv", "3wrobot"]:
        meta, ep, ev = load(f"FN8_td3_{task}_nu")
        g = groups(meta, key=lambda r: float(r["nu_scale"]))
        ret, share = [], []
        for eta in ETAS:
            r_ = np.array([ep[f"ret_{i}"][-LAST:].mean() for i in g[eta]])
            s_ = np.array([ep[f"nab_{i}"][-LAST:].mean() for i in g[eta]])
            ret.append((r_.mean(), r_.std(ddof=1) / np.sqrt(len(r_))))
            share.append((s_.mean(), s_.std(ddof=1) / np.sqrt(len(s_))))
        rows[task] = (ret, share)
    ret, share = np.array(rows["auv"][0]), np.array(rows["auv"][1])
    xs = np.arange(len(ETAS))
    ax.errorbar(xs, ret[:, 0], ret[:, 1], color="#2BB24C", marker="o", ms=3, lw=1.3, capsize=2, label="final return")
    ax.set_ylabel("final training return")
    ax2 = ax.twinx()
    ax2.errorbar(xs, share[:, 0], share[:, 1], color="#495057", marker="s", ms=3, lw=1.0, ls="--", capsize=2,
                 label="share of learner steps")
    ax2.set_ylabel("share of learner steps")
    ax2.set_ylim(0, 1.05)
    ax.axvline(2, color="#495057", ls=":", lw=1)
    ax.set_xticks(xs, ["1/16", "1/4", "1", "4", "16", "64", "256", r"$\infty$"], fontsize=7)
    ax.set_xlabel(r"margin scale $\omega$ ($\bar\nu=\omega\,\bar\nu_{\mathrm{rule}}$)")
    ax.set_title("AUV")
    ax.grid(alpha=0.25, lw=0.6)
    ax.spines[["top"]].set_visible(False)
    ax2.spines[["top"]].set_visible(False)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="lower left", fontsize=7)
    fig.tight_layout()
    return fig, rows


CASE = [("conservative", "FN8_td3_auv_case", 0.10, "#1C7ED6"), ("moderate", "FN8_td3_auv", 0.35, "#2BB24C"),
        ("high", "FN8_td3_auv_case", 0.70, "#F59F00")]


def case_figure(noms):
    """Relaxation fraction on the AUV task (TD3), one column: training return and share of pi_0 steps.
    The goal-reaching rate is one for every f and is stated in the caption instead of a panel."""
    PS.use()
    fig, axes = plt.subplots(1, 2, figsize=(PS.COLUMNWIDTH, 2.0))
    col = {0.10: "#1C7ED6", 0.35: PS.C_CALF, 0.70: "#F59F00"}
    out = []
    for mode, name, f, _ in CASE:
        meta, ep, ev = load(name)
        idx = groups(meta)[mode]
        lab = rf"CALF, $f={f:.2f}$"
        x, ys = train_curve(meta, ep, idx)
        band(axes[0], x / 1e6, ys, col[f], lab, lw=PS.LW)
        x, ys = train_curve(meta, ep, idx, stat="nab")
        band(axes[1], x / 1e6, 1 - ys, col[f], lab, lw=PS.LW)
        r_ = np.array([ep[f"ret_{i}"][-LAST:].mean() for i in idx])
        out.append((f, r_.mean(), r_.std(ddof=1) / np.sqrt(len(r_)), ev["goal"][:, idx, :].mean(2).mean(1).min(),
                    1 - np.mean([ep[f"nab_{i}"][-LAST:].mean() for i in idx])))
    meta0, ep0 = load("FN8_td3_auv")[:2]
    x, ys = train_curve(meta0, ep0, groups(meta0)["vanilla"])
    band(axes[0], x / 1e6, ys, PS.C_UNMOD, "TD3", lw=PS.LW)
    axes[0].axhline(noms["auv"][0], color=PS.C_PI0, ls="--", lw=PS.LW_REF, label=r"Nominal policy $\pi_0$")
    axes[0].set_ylim(-3000, -300)
    axes[0].set_title("Return")
    axes[1].set_title(r"Share of steps by $\pi_0$")
    axes[1].set_ylim(0, 1.0)
    for ax in axes:
        ax.set_xlim(0, 1.5)
        ax.set_xticks([0, 0.5, 1.0, 1.5])
        ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
        ax.set_xlabel(r"steps [$\times10^{6}$]")
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.0), columnspacing=1.0, handlelength=1.4, fontsize=7)
    fig.tight_layout(rect=(0, 0, 1, 0.82), w_pad=1.2, pad=0.3)
    return fig, out

def shares_figure():
    """Diagnostic, one column: share of steps at which pi_0 acts in the CALF agents over training, a panel
    per task (three in a row, the seventh centred), a curve per learning algorithm.  The step budgets of
    the algorithms differ, so the x axis is the fraction of the training budget.  Rolling mean over W
    training episodes, mean +- s.e. over seeds."""
    PS.use()
    col = {"td3": "#1C7ED6", "sac": "#E03131", "ppo": "#F59F00"}
    fig, axes = plt.subplots(3, 3, figsize=(PS.COLUMNWIDTH, 3.05))
    for k, task in enumerate(TASKS):
        ax = axes.flat[7 if k == 6 else k]  # the last task is centred in the bottom row
        for algo, title in LEARNERS:
            meta, ep, _ = load(f"FN8_{algo}_{task}")
            x, ys = train_curve(meta, ep, groups(meta)["moderate"], stat="nab")
            band(ax, x / meta["total_steps"], 1 - ys, col[algo], f"CALF, {title}", lw=PS.LW)
        ax.set_xlim(0, 1)
        ax.set_xticks([0, 0.5, 1])
        ax.set_xticklabels(["0", "0.5", "1"] if k in (3, 5, 6) else [], fontsize=6.5)
        ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
        ax.set_ylim(0, 1)
        ax.set_yticks([0, 0.5, 1])
        ax.set_yticklabels(["0", "0.5", "1"] if k in (0, 3, 6) else [], fontsize=6.5)
        ax.set_title(TITLE[task], pad=2, fontsize=8)
        if k in (3, 5, 6):
            ax.set_xlabel("fraction of training", labelpad=1)
    axes.flat[6].axis("off")
    axes.flat[8].axis("off")
    h, lab = axes.flat[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="upper center", ncol=3, bbox_to_anchor=(0.54, 1.0), columnspacing=1.0, handlelength=1.4, fontsize=7)
    fig.supylabel(r"share of steps by $\pi_0$", fontsize=8, x=0.005)
    fig.subplots_adjust(left=0.125, right=0.985, top=0.885, bottom=0.115, hspace=0.42, wspace=0.16)
    return fig


def fmt(x, se=None, nd=1):
    s = f"{x:.{nd}f}".replace("-", "$-$")
    return s if se is None else f"{s}\\,$\\pm$\\,{se:.{nd}f}"


def results_table(noms):
    """Training return over the last 50 episodes (mean +- s.e. over seeds); goal-reaching rate on
    the evaluation episodes of the last saved learner (the end of training).  Within each learner and
    task, the best return and the best goal-reaching rate are set in bold blue (tabbest) and the second best in bold orange (tabsecond)."""
    lines = []
    for algo, title in LEARNERS:
        lines.append(f"\\multicolumn{{8}}{{l}}{{\\emph{{{title}}}}}\\\\")
        stat = {}
        for m in MODES:
            for task in TASKS:
                meta, ep, ev = load(f"FN8_{algo}_{task}")
                idx = groups(meta)[m]
                r_ = np.array([ep[f"ret_{i}"][-LAST:].mean() for i in idx])
                last = int(np.argmax(ev["steps"]))  # goal-reaching rate of the last saved learner
                stat[m, task] = (r_.mean(), r_.std(ddof=1) / np.sqrt(len(r_)), ev["goal"][last][idx].mean())
        for m in MODES:
            cells = []
            for task in TASKS:
                mean, se, gmin = stat[m, task]
                order = sorted(MODES, key=lambda mm: -stat[mm, task][0])
                txt = fmt(mean, se, 0 if abs(mean) >= 100 else 1)
                if m == order[0]:
                    txt = f"{{\\bfseries\\color{{tabbest}} {txt}}}"  # not \\textbf: it fails on a leading math minus in this class
                elif m == order[1]:
                    txt = f"{{\\bfseries\\color{{tabsecond}} {txt}}}"
                # goal-reaching rate: ranked by the displayed value; ties share the mark
                gs = sorted({f"{stat[mm, task][2]:.2f}" for mm in MODES}, reverse=True)
                g = f"{gmin:.2f}"
                if g == gs[0]:
                    g = f"{{\\bfseries\\color{{tabbest}} {g}}}"
                elif g == gs[1]:
                    g = f"{{\\bfseries\\color{{tabsecond}} {g}}}"
                cells.append(f"{txt} ({g})")
            lines.append(f"{label(m, title)} & " + " & ".join(cells) + r" \\")
        lines.append(r"\midrule")
    nom = " & ".join(f"{fmt(noms[t][0], nd=0 if abs(noms[t][0]) >= 100 else 1)} ({noms[t][1]:.2f})" for t in TASKS)
    lines.append(rf"Nominal policy $\policy_0$ & {nom} \\")
    return "\n".join(lines)

GRR_MIN_TIME = 0.1  # below this goal-reaching rate too few episodes reach the goal for a reaching time


def mark(txt, rank):
    return txt if rank > 1 else f"{{\\bfseries\\color{{{('tabbest', 'tabsecond')[rank]}}} {txt}}}"


def reaching_table():
    """Evaluation of the last saved learner: mean steps to the goal over the episodes that reach it,
    and the goal-reaching rate.  No reaching time is given where the rate is below GRR_MIN_TIME.  Within
    each learner and task, the best (shortest) time and the best rate are marked tabbest, the second
    best tabsecond; ties by the displayed value share the mark."""
    lines = []
    for algo, title in LEARNERS:
        stat = {}
        for m in MODES:
            for task in TASKS:
                meta, ep, ev = load(f"FN8_{algo}_{task}")
                idx = groups(meta)[m]
                last = int(np.argmax(ev["steps"]))
                t = ev["t_goal"][last][idx].ravel()
                g = ev["goal"][last][idx].ravel()
                stat[m, task] = (f"{t[g].mean():.0f}" if g.mean() >= GRR_MIN_TIME else None, f"{g.mean():.2f}")
        lines.append(f"\\multicolumn{{8}}{{l}}{{\\emph{{{title}}}}}\\\\")
        for m in MODES:
            cells = []
            for task in TASKS:
                ts = sorted({int(stat[mm, task][0]) for mm in MODES if stat[mm, task][0] is not None})
                gs = sorted({stat[mm, task][1] for mm in MODES}, reverse=True)
                t_, g_ = stat[m, task]
                t_ = "---" if t_ is None else mark(t_, ts.index(int(t_)))
                cells.append(f"{t_} ({mark(g_, gs.index(g_))})")
            lines.append(f"{label(m, title)} & " + " & ".join(cells) + r" \\")
        lines.append(r"\midrule")
    return "\n".join(lines[:-1])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--paper", default=None, help="copy the figures to this directory")
    ap.add_argument("--tex", default=None, help="write the table bodies to this directory")
    args = ap.parse_args()
    out = ROOT / "figures"
    out.mkdir(parents=True, exist_ok=True)
    noms = {k: tuple(v) for k, v in json.loads((out / "nominal.json").read_text()).items()}
    files = []
    for algo, title in LEARNERS:
        fig = learner_figure(algo, title, noms)
        files.append(out / f"fn8_{algo}.pdf")
        fig.savefig(files[-1])
        plt.close(fig)
    fig = combined_figure(noms)
    files.append(out / "fn8_curves.pdf")
    fig.savefig(files[-1])
    plt.close(fig)
    fig, abl = ablation_figure()
    files.append(out / "fn8_ablation_nu.pdf")
    fig.savefig(files[-1])
    plt.close(fig)
    fig, case = case_figure(noms)
    files.append(out / "fn8_case_auv.pdf")
    fig.savefig(files[-1])
    plt.close(fig)
    fig = shares_figure()
    files.append(out / "fn8_shares_pi0.pdf")
    fig.savefig(files[-1])
    plt.close(fig)
    for f in files:
        print(f)
        if args.paper:
            shutil.copy(f, Path(args.paper) / f.name)
    tables = {"fn8_results.tex": results_table(noms), "fn8_reaching.tex": reaching_table()}
    summary = dict(ablation={t: dict(eta=[str(e) for e in ETAS], ret=[list(map(float, r)) for r in v[0]],
                                     share=[list(map(float, s)) for s in v[1]]) for t, v in abl.items()},
                   case=[dict(f=f, ret=float(r), se=float(se), grr_min=float(g), share_pi0=float(s)) for f, r, se, g, s in case])
    (out / "fn8_summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))
    for name, body in tables.items():
        (out / name).write_text(body + "\n")
        if args.tex:
            Path(args.tex).mkdir(parents=True, exist_ok=True)
            (Path(args.tex) / name).write_text(body + "\n")
        print(f"--- {name}\n{body}")


if __name__ == "__main__":
    main()
