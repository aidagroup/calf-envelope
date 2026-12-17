# CALF: Critic Monotone Envelope for Assisting Reinforcement Learning Agents

Code, data, and reproduction pipeline of the paper

> A. Bolychev, G. Malaniya, and P. Osinenko,
> *Critic Monotone Envelope for Assisting Reinforcement Learning Agents*, submitted to IEEE Access.

CALF (critic as Lyapunov function) is an add-on to a reinforcement learning algorithm.
At every step, the critic of the algorithm decides whether the action of the learned policy or
that of a nominal policy is applied; the algorithm itself is left unchanged.
The agent retains the goal-reaching property of the nominal policy throughout the whole training.

This repository contains

* the implementation in JAX on top of CleanRL-style TD3, SAC, and PPO (`code/calf_envelope/`);
* the seven control tasks of the paper with their nominal policies;
* the raw results of every run reported in the paper and the saved learners (external storage, see [Data](#data));
* one command that rebuilds every figure and table of the paper from the raw results;
* one launcher per experiment that reruns the training from scratch.

## Quick start: every figure and table of the paper

Requirements: Linux x86_64, [uv](https://docs.astral.sh/uv/), `make`, and a TeX installation with
the `newtx` fonts (the figures use LaTeX text; on Ubuntu:
`sudo apt install texlive-latex-extra texlive-fonts-extra cm-super dvipng`).
No GPU is needed.

```bash
git clone https://github.com/aidagroup/calf-envelope
cd calf-envelope
(cd code && uv sync)      # Python environment with the exact versions of uv.lock
make download-paper       # raw results and seven learners, 0.9 GB
make paper                # all figures and tables, about one minute on a CPU
```

The outputs appear in `artifacts/figures/` (PDF) and `artifacts/tables/` (LaTeX table bodies and
JSON summaries).
The repository already contains these files as produced for the paper, so `git diff artifacts/tables`
after `make paper` shows whether the numbers were reproduced.

## What produces what

| command | output in `artifacts/` | in the paper |
|---|---|---|
| `make fig-learning` | `fn8_curves.pdf`, `fn8_shares_pi0.pdf`, `fn8_case_auv.pdf`, `fn8_results.tex`, `fn8_reaching.tex` | Figs. 3, 5, 6; Tables 3, 4 |
| `make fig-margin` | `fn8_critic_posthoc.pdf` | Fig. 4 |
| `make fig-kappa` | `kappa_bands.pdf` | Fig. 14 |
| `make tab-appendix` | `appendix_tasks.tex`, `appendix_rejections.tex`, `appendix_shares.tex` | Tables 5, 6, 7 |
| `make env-figures` | `env_<task>.pdf` | Figs. 7-13 |
| `make artifacts` | everything above except Figs. 7-13 | |
| `make paper` | everything above | |
| `make nominal` | `nominal.json`: the nominal policy alone, 500 episodes per task | last row of Table 3 |
| `make smoke` | prints return and goal-reaching rate of the nominal policy, 20 episodes per task | quick check of the installation |

Figures 1 and 2 are schematic drawings, and Tables 1 and 2 are text.
`MANIFEST.md` lists every group of files, its size, and the figure or table it serves.

## Data

The raw results and the saved learners are kept in a public Yandex Disk folder,
<https://disk.yandex.ru/d/2muiaRRF1syETA>, and are listed with their md5 sums in `DATA_FILES.tsv`
(909 files, 21.4 GiB).

| command | downloads | size | enough for |
|---|---|---|---|
| `make download-results` | `data/results/`: logs and results of every run | 0.5 GB | `make artifacts` |
| `make download-paper` | the above and the last TD3 learner of each task | 0.9 GB | `make paper` |
| `make download` | the above and all saved learners in `checkpoints/` | 22 GB | re-evaluation of the stored learners |

The downloads are made by `tools/download_data.py`, which uses only the Python standard library,
verifies the md5 sum of every file, skips the files already in place, and can be restarted.
Single files and folders can be fetched by prefix:

```bash
python3 tools/download_data.py --list
python3 tools/download_data.py checkpoints/results/final/FN8_sac_auv
```

Each run directory `data/results/final/<run>/` holds `meta.json` (the full configuration),
`episodes.npz` (training episodes), `eval_ckpt.npz` (evaluation of every saved learner),
`eval_nu.npz` (margin study), and the training and evaluation logs.
`data/RUNS.md` and `data/runs.csv` index the runs.

## Repository layout

| path | content |
|---|---|
| `code/calf_envelope/` | the package: agents (`agents/`), tasks and nominal policies (`envs/`), parameters of every task (`presets.py`) |
| `code/scripts/` | training (`run_final.py`), evaluation (`eval_ckpt.py`), plots, calibration of the comparison functions |
| `code/release/` | tools of this release: pipeline, configuration files, appendix tables, nominal policy |
| `configs/` | one file per experiment with the exact command lines (24 files) |
| `launch/` | one launcher per experiment and `launch/all.sh` |
| `data/` | index of the runs; `data/results/` is filled by the download |
| `checkpoints/` | saved learners; filled by the download |
| `artifacts/` | figures and tables of the paper |
| `docs/` | `algorithms/`: the unmodified algorithm, Residual RL, and CALF with references to the code; `environments.md`: the seven tasks |
| `tools/` | download script |

## Where the method is in the code

The decision between the action of the learned policy and that of the nominal policy is in
`code/calf_envelope/agents/` (`calf_td3_ar.py`, `calf_sac_ar.py`, `calf_ppo_ar.py`); the underlying
algorithms are in the same folder.
`docs/algorithms/3-calf.md` goes through the decision rule line by line with references to the
code and to the equations of the paper.
The parameters of every task (ceiling, comparison functions, margin, fallback region, relaxation
factor, reference horizon) are in `code/calf_envelope/presets.py`; Table 5 of the paper is
generated from them.

## Rerunning the experiments

A GPU with CUDA 12 is needed.
Every experiment of the paper has a launcher that trains, evaluates the saved learners, and runs
the margin evaluation:

```bash
bash launch/all.sh --dry-run             # print every command
bash launch/FN8_td3_auv.sh --gpu 0       # one experiment: TD3 on the AUV task, all agents, 10 seeds
bash launch/all.sh --gpu 0               # everything, one experiment after another
make paper                               # figures and tables from the new results
```

The experiments are

* the main study: 21 experiments `FN8_<td3|sac|ppo>_<task>`, each with the unmodified algorithm
  (`vanilla`), Residual RL (`residual`), and CALF (`moderate`, relaxation fraction 0.35), seeds 1-10,
  1.5e6 steps for TD3 and SAC and 5e6 steps for PPO;
* the study of the relaxation factor (Fig. 6): `FN8_td3_auv_case` with relaxation fractions 0.10,
  0.70, and 0.95;
* the study of the margin (Fig. 4): evaluation of the TD3 CALF learners of the main study with the
  margin scaled by factors from 1/16 to 256 and with the critic test switched off.

The launchers call the training and evaluation scripts directly:

```bash
cd code
uv run python scripts/run_final.py --task auv --algo td3 --modes vanilla residual moderate \
    --seeds 1 2 3 4 5 6 7 8 9 10 --nu-scales 1 --total-steps 1500000 --ckpt-every 50000 \
    --horizon 881 --out results/final/FN8_td3_auv
uv run python scripts/eval_ckpt.py results/final/FN8_td3_auv
uv run python scripts/eval_ckpt.py results/final/FN8_td3_auv --modes moderate \
    --nu-scales 0.0625 0.25 1 4 16 64 256 inf --every 3 --out eval_nu.npz
```

An experiment whose output directory contains the file `done` is skipped; `--force` retrains it.
New results are written to `data/results/final/` in place of the downloaded ones.
The stages can be chosen separately, e.g., to evaluate the stored learners after `make download`:

```bash
bash launch/FN8_td3_auv.sh --stages evaluate evaluate_margin
```

The comparison functions (Fig. 14) are calibrated by `scripts/kappa_calibrate.py --task <task>`
and `scripts/kappa_choose.py`; the resulting coefficients are stored in `presets.py`.

## Software and hardware

`uv.lock` pins every package: jax 0.6.2 with the CUDA 12 plugin, flax 0.11.2, optax 0.2.8,
numpy 2.3.1, scipy 1.16.0, matplotlib 3.11.2, pandas 3.0.6, gymnasium 1.4.0, scienceplots 2.2.2;
Python 3.12 or 3.13.
`requirements-pinned.txt` lists the same versions for an installation without uv.
The `Makefile` and the launchers start Python as `uv run --no-sync python` in `code/`; another
interpreter is set by `PY=...` (Makefile) or `CALF_PY=...` (launchers).

Each experiment was trained as one process on one GPU, with all agents and seeds in parallel:
NVIDIA H100 80GB (10 experiments), NVIDIA A100 80GB (11 experiments), and NVIDIA GeForce RTX 3090
(the three lander experiments).
The GPU of each experiment is recorded in `data/results/final/<run>.gpu.txt`, and the wall-clock
time at every report in `<run>.log`.
Figures and tables are computed on a CPU and are reproduced exactly from the stored results.

The computational cost of CALF (Section IV-B of the paper) was measured by `code/scripts/timing_cost.sh`
on the AUV task on an NVIDIA GeForce RTX 3090: each algorithm is trained with and without CALF, 10 seeds
in parallel, two repetitions.
The logs of this measurement, with a wall-clock timestamp on every line, are in `artifacts/timing/`.

## Citation

The paper is under review at IEEE Access; the reference will be added here upon publication.
Until then, please refer to this repository and to the title and authors given above.

## License

MIT, see `LICENSE`.
