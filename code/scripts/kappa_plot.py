"""Calibration samples, the chosen kappa band and (optionally) the trained critic, per task.

    uv run python scripts/kappa_plot.py [--campaign K4] [--step 400000] [--out results/kappa/kappa_bands.pdf]

Blue: one-step running cost (lower side); orange: nominal cost-to-go ``c - Q^{pi_0}`` outside S_0
(grey: inside S_0); lines: ``kappa_low = k s^2`` and ``kappa_up = k s^0.5``; green dots: ``c - Q``
of the critic at the learner proposals recorded in ``traj_<step>.npz`` of the campaign.
"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

import paper_style as PS  # noqa: E402

TASKS = [("pendulum_g", "Pendulum", "pend"), ("cartpole_g", "CartPole", "cart"), ("2tank_g", "Two-tank", "2tank"),
         ("omnibot_g", "Omnibot", "omni"), ("lander_g", "Lander", "lander"), ("auv_g", "AUV", "auv"),
         ("robot_nav_pen0.1", "Robot", "robot_nav_pen0.1")]

ap = argparse.ArgumentParser()
ap.add_argument("--dir", default="results/kappa")
ap.add_argument("--kappas", default="kappas.json")
ap.add_argument("--campaign", default=None)
ap.add_argument("--step", type=int, default=None, help="trajectory file of the campaign (default: last)")
ap.add_argument("--out", default="results/kappa/kappa_bands.pdf")
args = ap.parse_args()
kap = json.loads(Path(args.dir, args.kappas).read_text())



def tex_num(v, sig):
    """Number in LaTeX, with a power of ten for small values."""
    if v != 0 and abs(v) < 1e-2:
        m, e = f"{v:.{sig - 1}e}".split("e")
        return rf"{float(m):g}\times10^{{{int(e)}}}"
    return f"{v:.{sig}g}"


PS.use()
fig, axes = plt.subplots(2, 4, figsize=(PS.TEXTWIDTH, 3.75))
for ax, (task, title, short) in zip(axes.flat, TASKS):
    d = np.load(Path(args.dir, f"{task}.npz"))
    s, lo, up, s0 = d["s"], d["cost_min"], d["nominal_gap"], d["in_s0"]
    m = s > 1e-3
    ax.scatter(s[m], np.maximum(lo[m], 1e-4), s=0.6, alpha=0.25, c="#1C7ED6", rasterized=True, label=r"$-\max_a r(s,a)$")
    ax.scatter(s[m & ~s0], up[m & ~s0], s=0.6, alpha=0.25, c="#F76707", rasterized=True, label=r"cost-to-go of $\pi_0$")
    ax.scatter(s[m & s0], np.maximum(up[m & s0], 1e-4), s=0.6, alpha=0.25, c="#adb5bd", rasterized=True, label=r"cost-to-go of $\pi_0$ in $\mathbb{S}_0$")
    if args.campaign:
        run = Path("results/sweep", f"{args.campaign}_{short}_all")
        files = sorted(run.glob("traj_*.npz"), key=lambda f: int(f.stem.split("_")[1]))
        if args.step:
            files = [f for f in files if f.stem == f"traj_{args.step}"]
        if files:
            t = np.load(files[-1])
            g, ds = t["gap"].ravel(), t["dist"].ravel()
            sel = (ds > 1e-3) & (t["executed"].ravel() > 0)
            idx = np.random.default_rng(0).choice(np.flatnonzero(sel), min(4000, sel.sum()), replace=False)
            ax.scatter(ds[idx], np.maximum(g[idx], 1e-4), s=0.6, alpha=0.3, c=PS.C_CALF, rasterized=True,
                       label=rf"critic $\bar Q-q$ (TD3, {files[-1].stem.split('_')[1][:-3]}k steps)")
    k = kap[task]
    x = np.logspace(np.log10(max(s[m].min(), 1e-3)), np.log10(s.max()), 100)
    ax.plot(x, k["kappa_low"][0] * x ** k["kappa_low"][1], c="#1864AB", lw=PS.LW, label=r"$\hat\kappa_{\mathrm{low}}=k_{\mathrm{low}}d^{2}$")
    ax.plot(x, k["kappa_up"][0] * x ** k["kappa_up"][1], c="#C92A2A", lw=PS.LW, label=r"$\hat\kappa_{\mathrm{up}}=k_{\mathrm{up}}d^{1/2}$")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_title(title + "\n" + rf"\footnotesize $k_{{\mathrm{{low}}}}={tex_num(k['kappa_low'][0], 3)}$, $k_{{\mathrm{{up}}}}={tex_num(k['kappa_up'][0], 4)}$")
    ax.set_xlabel(r"goal distance $d$")
h, lab = axes.flat[0].get_legend_handles_labels()
axes.flat[-1].axis("off")
axes.flat[-1].legend(h, lab, loc="center", markerscale=6, handlelength=1.5, fontsize=7.5)
fig.tight_layout(w_pad=0.6, h_pad=0.6)
fig.savefig(args.out, dpi=150)
fig.savefig(Path(args.out).with_suffix(".png"), dpi=80)
print(args.out)
