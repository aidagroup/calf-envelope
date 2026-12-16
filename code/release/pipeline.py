"""Run the experiments of the paper: train -> evaluate saved learners -> post-hoc margin
evaluation -> figures and tables.

    cd code
    uv run python release/pipeline.py --all --dry-run          # print every command
    uv run python release/pipeline.py --config FN8_td3_auv --gpu 0
    uv run python release/pipeline.py --all --stages evaluate evaluate_margin figures

The configurations are the files ``../configs/<name>.json`` (``release/make_configs.py``).
Each stage calls the unchanged scripts of the paper (``scripts/run_final.py``,
``scripts/eval_ckpt.py``) with the recorded arguments; the figures and tables are made by
``make -C .. artifacts``.  A training stage whose output directory already holds ``done``
is skipped (``--force`` reruns it).  The working directory is ``code/``; the scripts write
to ``code/results`` (a link to ``../data/results`` in this repository).

Python is started as ``$CALF_PY`` (default: ``uv run --no-sync python``, i.e. the environment of README "Installation").
"""

from __future__ import annotations

import argparse
import json
import os
import shlex
import subprocess
import sys
from pathlib import Path

CODE = Path(__file__).resolve().parent.parent
ROOT = CODE.parent
STAGES = ["train", "evaluate", "evaluate_margin", "figures"]


def load(name):
    return json.loads((ROOT / "configs" / f"{name}.json").read_text())


def main():
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--config", nargs="+", help="configuration names (files in configs/)")
    g.add_argument("--all", action="store_true", help="every configuration in configs/")
    ap.add_argument("--stages", nargs="+", choices=STAGES, default=STAGES)
    ap.add_argument("--dry-run", action="store_true", help="print the commands, run nothing")
    ap.add_argument("--gpu", default=None, help="CUDA_VISIBLE_DEVICES for training and evaluation")
    ap.add_argument("--force", action="store_true", help="retrain configurations that are already done")
    args = ap.parse_args()

    names = sorted(p.stem for p in (ROOT / "configs").glob("*.json")) if args.all else args.config
    py = shlex.split(os.environ.get("CALF_PY", "uv run --no-sync python"))
    env = dict(os.environ, XLA_PYTHON_CLIENT_PREALLOCATE="false", TF_CPP_MIN_LOG_LEVEL="3")
    if args.gpu is not None:
        env["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    prefix = (f"CUDA_VISIBLE_DEVICES={args.gpu} " if args.gpu is not None else "")

    def run(cmd, log=None, note=""):
        line = prefix + " ".join(shlex.quote(c) for c in cmd) + (f" > {log} 2>&1" if log else "")
        print(f"{line}{note}", flush=True)
        if args.dry_run or note:
            return
        if log:
            with open(CODE / log, "w") as fh:
                rc = subprocess.call(cmd, cwd=CODE, env=env, stdout=fh, stderr=subprocess.STDOUT)
        else:
            rc = subprocess.call(cmd, cwd=CODE, env=env)
        if rc:
            sys.exit(f"failed ({rc}): {line}")

    print(f"# {len(names)} configurations, stages {' -> '.join(s for s in STAGES if s in args.stages)}"
          f"{' (dry run)' if args.dry_run else ''}; cwd {CODE}", flush=True)
    for name in names:
        cfg = load(name)
        cmds = cfg["commands"]
        print(f"\n# {name}: {cfg['study']}, {cfg['task']} / {cfg['algo']}, modes {' '.join(cfg['modes'])}, "
              f"seeds {cfg['seeds'][0]}-{cfg['seeds'][-1]} ({len(cfg['seeds'])}), {cfg['n_runs']} runs, "
              f"{cfg['total_steps']} steps", flush=True)
        done = (CODE / cfg["out"] / "done").exists()
        if "train" in args.stages:
            note = "   # skipped: done (use --force)" if done and not args.force and not args.dry_run else ""
            run(py + cmds["train"], log=f"{cfg['out']}.log", note=note)
        if "evaluate" in args.stages:
            run(py + cmds["evaluate"], log=f"{cfg['out']}.eval.log")
        if "evaluate_margin" in args.stages and cmds["evaluate_margin"]:
            run(py + cmds["evaluate_margin"], log=f"{cfg['out']}.evalnu.log")
    if "figures" in args.stages:
        print("\n# figures and tables", flush=True)
        run(["make", "-C", "..", "artifacts"])


if __name__ == "__main__":
    main()
