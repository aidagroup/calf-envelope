"""Explicit kappa band per task from the samples of ``kappa_calibrate.py``.

    uv run python scripts/kappa_choose.py [--margin 1.0]

Rule (the same for all tasks):
* ``kappa_low(s) = k_low s**2``, ``k_low = min_i cost_i / s_i**2``: the lower envelope of the
  one-step running cost, a lower bound of ``c - Q`` for any exact critic;
* ``kappa_up(s) = k_up s**0.5``, ``k_up = (1 + margin) max_i gap_i / s_i**0.5`` over the
  sampled states outside ``S_0`` (and with ``s >= d_min``): the upper envelope of the
  nominal cost-to-go ``c - Q^{pi_0}`` with a margin.
Writes ``results/kappa/kappas.json``.

``--sac-alpha A``: band of CALF-SAC with a fixed temperature ``A``.  The soft critic is bounded by
``c_soft = c + gamma / (1 - gamma) A max(0, H_max)``, ``H_max = sum log(high - low)`` (maximal entropy
on the action box); the lower side is unchanged (``c_soft - Q_soft >= cost``), the upper side is
calibrated on ``(c_soft - c) + (c - Q^{pi_0})``.  Writes ``kappas_sac.json``.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from calf_envelope import presets

P_LOW, P_UP = 2.0, 0.5
D_MIN = 0.05  # tasks without a fallback region (robot navigation): ignore the states this close to the goal

ap = argparse.ArgumentParser()
ap.add_argument("--margin", type=float, default=1.0)
ap.add_argument("--dir", default="results/kappa")
ap.add_argument("--sac-alpha", type=float, default=None)
args = ap.parse_args()
TASK_OF_ENV = {pr["env"]: t for t, pr in presets.PRESETS.items()}


def entropy_offset(env_name):
    if args.sac_alpha is None:
        return 0.0
    from calf_envelope.envs.tasks import make_task

    env = make_task(env_name, **presets.task_kwargs(TASK_OF_ENV[env_name]))
    h = float(np.sum(np.log(np.asarray(env.action_high) - np.asarray(env.action_low))))
    return 0.99 / 0.01 * args.sac_alpha * max(h, 0.0)

out = {}
for f in sorted(Path(args.dir).glob("*.npz")):
    d = np.load(f)
    s, lo, gap, s0 = d["s"], d["cost_min"], d["nominal_gap"], d["in_s0"]
    off = entropy_offset(f.stem)
    gap = gap + off
    m = s > 1e-3
    k_low = float((lo[m] / s[m] ** P_LOW).min())
    u = m & ~s0 & (s >= (D_MIN if not s0.any() else 0.0))
    k_up = float((1 + args.margin) * (gap[u] / s[u] ** P_UP).max())
    out[f.stem] = dict(c=float(d["c"]) + off, kappa_low=[k_low, P_LOW], kappa_up=[k_up, P_UP],
                       frac_gap_in_band=float(np.mean((gap[u] >= k_low * s[u] ** P_LOW) & (gap[u] <= k_up * s[u] ** P_UP))))
    print(f"{f.stem:18s} c={out[f.stem]['c']:5.1f}  kappa_low = {k_low:.4g} s^2   kappa_up = {k_up:.4g} s^0.5   "
          f"kw: kappa=true kappa_low=[{k_low:.4g},2] kappa_up=[{k_up:.4g},0.5]")
Path(args.dir, "kappas.json" if args.sac_alpha is None else "kappas_sac.json").write_text(json.dumps(out, indent=2))
