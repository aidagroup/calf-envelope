"""Generate one configuration file per experiment of the paper, from the run metadata.

    cd code && uv run python release/make_configs.py [--check-only]

Source of truth: ``results/final/FN8_*/meta.json``, written by ``scripts/run_final.py`` when
each run started, i.e. the values that were really used.  For every run directory this
script writes

* ``../configs/<name>.json``: task, learner, modes, seeds, margin scales, step budget,
  checkpoint interval, reference horizon ``T_ref``, environment options, agent options, and
  the exact command lines of training, evaluation of the saved learners and (TD3 main runs)
  the post-hoc margin evaluation;
* ``../launch/<name>.sh``: a launcher of that configuration (``release/pipeline.py``);

and ``../launch/all.sh`` for every configuration.  Nothing is typed by hand: the command
lines are built from ``meta.json`` and checked against ``calf_envelope.presets`` and the
formulas of ``scripts/run_final.py`` (the reconstructed list of runs, the relaxation
factors ``lambda`` and the margin ``nu`` must equal the recorded ones).  Differences
between the presets and the recorded runs are listed in each file
(``differs_from_presets``) and the recorded value is the one used in the command.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import sys
from pathlib import Path

from calf_envelope import presets
from calf_envelope.agents.calf_td3 import nab_lambda
from calf_envelope.envs.tasks import make_task

HERE = Path(__file__).resolve().parent
CODE = HERE.parent
spec = importlib.util.spec_from_file_location("run_final", CODE / "scripts" / "run_final.py")
RF = importlib.util.module_from_spec(spec)
spec.loader.exec_module(RF)
F_OF_MODE = dict(RF.MODES, **RF.ABLATIONS, **RF.EXTRA)

ETAS = ["0.0625", "0.25", "1", "4", "16", "64", "256", "inf"]  # post-hoc margin scales (eval_nu.npz)

STUDY = {  # run directory -> (study, what of the paper it serves)
    "_case": ("relaxation_fraction", "Fig. 6 (with the moderate mode of FN8_td3_auv)"),
    "_nu": ("margin_during_training", "not in the paper (fn8_ablation_nu.pdf of plot_fn8.py)"),
}


def ordered(xs):
    return list(dict.fromkeys(xs))


def fmt_float(x):
    return "inf" if math.isinf(x) else f"{x:g}"


def config_of(d: Path):
    meta = json.loads((d / "meta.json").read_text())
    task, algo, name = meta["task"], meta["algo"], d.name
    runs = meta["runs"]
    modes = ordered(r["mode"] for r in runs)
    seeds = ordered(r["seed"] for r in runs)
    nus = ordered(float(r.get("nu_scale", 1.0)) for r in runs)
    alpha = meta["config"].get("alpha") if algo == "sac" else None
    study, serves = next(((s, w) for k, (s, w) in STUDY.items() if name.endswith(k)),
                         ("main", "Tables 3, 4; Figs. 3, 5" + (", 4 (post-hoc margin)" if algo == "td3" else "")
                          + (", 6 (moderate mode)" if name == "FN8_td3_auv" else "")
                          + ("; Figs. 7-13 (last checkpoint, seed 1)" if algo == "td3" else "")
                          + "; Tables 6, 7"))

    # --- checks against the presets and the formulas of run_final.py -------------------
    pr = presets.PRESETS[task]
    env = make_task(pr["env"], **presets.task_kwargs(task))
    diffs, errors = {}, []
    if json.loads(json.dumps(presets.task_kwargs(task))) != meta["env_kw"]:
        diffs["env_kw"] = dict(presets=presets.task_kwargs(task), recorded=meta["env_kw"])
    h_preset = pr["horizon"] or env.n_steps
    if h_preset != meta["horizon"]:
        diffs["horizon_T_ref"] = dict(presets=h_preset, recorded=meta["horizon"])
    akw = presets.agent_kwargs(task, algo, alpha if algo == "sac" else presets.SAC_ALPHA)
    for k, v in akw.items():
        v = list(v) if isinstance(v, tuple) else v
        if meta["config"].get(k) != v:
            diffs[f"config.{k}"] = dict(presets=v, recorded=meta["config"].get(k))
    nu = float(pr["nu_eta"]) * env.reward_range_s0() if pr["nu_eta"] else 0.01
    # float32 reductions on CPU and GPU differ in the 7th digit; run_final.py recomputes nu on its device
    if abs(nu - meta["config"]["nu"]) > 1e-6 * max(1.0, abs(nu)):
        errors.append(f"nu: computed {nu} != recorded {meta['config']['nu']}")
    exp = [(m, s, e) for m in modes for e in nus for s in seeds]
    got = [(r["mode"], r["seed"], float(r.get("nu_scale", 1.0))) for r in runs]
    if exp != got:
        errors.append("run list (mode x nu_scale x seed) differs from the recorded one")
    for r in runs:
        f = F_OF_MODE[r["mode"]]
        lam = 1.0 if f is None else nab_lambda(f, meta["horizon"])
        p_rel = 0.0 if r["mode"] == "ce_only" else 1.0
        if abs(lam - r["lam"]) > 1e-12 or p_rel != r["p_rel"]:
            errors.append(f"lambda/p_rel of {r['mode']} seed {r['seed']}: {lam}/{p_rel} vs {r['lam']}/{r['p_rel']}")
            break

    out = f"results/final/{name}"
    train = ["scripts/run_final.py", "--task", task, "--algo", algo]
    if algo == "sac":
        train += ["--alpha", "tuned" if alpha is None else fmt_float(alpha)]
    train += ["--modes", *modes, "--seeds", *map(str, seeds), "--nu-scales", *map(fmt_float, nus),
              "--total-steps", str(meta["total_steps"]), "--ckpt-every", str(meta["ckpt_every"]),
              "--horizon", str(meta["horizon"]), "--out", out]
    for k, v in meta["env_kw"].items():  # only the recorded options that the presets do not already set
        if json.loads(json.dumps(presets.task_kwargs(task).get(k))) != v:
            train += ["--env-kw", f"{k}={json.dumps(v)}"]
    evaluate = ["scripts/eval_ckpt.py", out]
    margin = None
    if study == "main" and algo == "td3":
        margin = ["scripts/eval_ckpt.py", out, "--modes", "moderate", "--nu-scales", *ETAS, "--every", "3",
                  "--out", "eval_nu.npz"]
    cfg = dict(
        name=name, study=study, serves=serves, task=task, algo=algo, sac_alpha=alpha, env=meta["env"],
        modes=modes, seeds=seeds, nu_scales=[fmt_float(e) for e in nus], n_runs=len(runs),
        total_steps=meta["total_steps"], ckpt_every=meta["ckpt_every"], horizon_T_ref=meta["horizon"],
        relaxation_fraction_f={m: F_OF_MODE[m] for m in modes},
        relaxation_factor_lambda={m: next(r["lam"] for r in runs if r["mode"] == m) for m in modes},
        env_kw=meta["env_kw"], agent_config=meta["config"],
        out=out, outputs=dict(train=[f"{out}/meta.json", f"{out}/episodes.npz", f"{out}/eval.jsonl",
                                     f"{out}/ckpt_<step>.pkl", f"{out}/traj_<step>.npz", f"{out}/done"],
                              evaluate=[f"{out}/eval_ckpt.npz"], evaluate_margin=[f"{out}/eval_nu.npz"] if margin else []),
        commands=dict(train=train, evaluate=evaluate, evaluate_margin=margin),
        differs_from_presets=diffs, source=f"{out}/meta.json",
    )
    return cfg, errors


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check-only", action="store_true")
    args = ap.parse_args()
    root = CODE.parent
    dirs = sorted(p for p in (CODE / "results" / "final").glob("FN8_*") if (p / "meta.json").exists())
    all_errors = {}
    names = []
    for d in dirs:
        cfg, errors = config_of(d)
        names.append(cfg["name"])
        if errors:
            all_errors[cfg["name"]] = errors
        print(f"{cfg['name']:22s} {cfg['study']:24s} runs {cfg['n_runs']:3d}  diffs {list(cfg['differs_from_presets']) or '-'}"
              f"  {'ERRORS ' + '; '.join(errors) if errors else 'ok'}")
        if args.check_only:
            continue
        (root / "configs").mkdir(exist_ok=True)
        (root / "configs" / f"{cfg['name']}.json").write_text(json.dumps(cfg, indent=2) + "\n")
        (root / "launch").mkdir(exist_ok=True)
        sh = root / "launch" / f"{cfg['name']}.sh"
        sh.write_text("#!/usr/bin/env bash\n# Generated by code/release/make_configs.py: train -> evaluate saved learners"
                      " -> post-hoc margin evaluation (TD3 main runs).\n# Usage: bash launch/"
                      f"{cfg['name']}.sh [--dry-run] [--gpu N] [--stages ...]\n"
                      'cd "$(dirname "$0")/../code" && exec uv run --no-sync python release/pipeline.py '
                      f'--config {cfg["name"]} "$@"\n')
        sh.chmod(0o755)
    if not args.check_only:
        sh = root / "launch" / "all.sh"
        sh.write_text("#!/usr/bin/env bash\n# Generated by code/release/make_configs.py: every configuration of the paper"
                      f" ({len(names)}), all seeds,\n# then the figures and tables.  Usage: bash launch/all.sh [--dry-run] [--gpu N]\n"
                      'cd "$(dirname "$0")/../code" && exec uv run --no-sync python release/pipeline.py --all "$@"\n')
        sh.chmod(0o755)
    if all_errors:
        sys.exit(f"inconsistent configurations: {all_errors}")


if __name__ == "__main__":
    main()
