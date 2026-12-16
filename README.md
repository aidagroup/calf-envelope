# CALF Envelope

Code, data and reproduction pipeline of the paper *Critic Monotone Envelope for Assisting
Reinforcement Learning Agents* (method name CALF; IEEE Access).

The method sits between a reinforcement-learning algorithm and the environment: at every step
it applies the learner's action if the critic certifies an improvement of a recorded value and
the value is plausible under calibrated comparison functions, or, with a decaying relaxation
probability, without certification; otherwise a problem-specific nominal policy pi_0 acts.
This repository contains a JAX implementation on top of CleanRL-style TD3, SAC and PPO, the
seven goal-reaching tasks of the paper, the logs and results of every run reported in the
paper, and one command per figure and table.

## Layout

| path | content |
|---|---|
| `code/` | the Python package `calf_envelope` (agents, environments, presets), the experiment scripts `code/scripts/`, the release tools `code/release/`, `pyproject.toml`, `uv.lock`, `requirements-pinned.txt`; `code/results` links to `data/results` |
| `configs/` | one file per experiment configuration (24), generated from the recorded run metadata |
| `launch/` | one launcher per configuration and `launch/all.sh` (train -> evaluate -> margin evaluation -> figures) |
| `data/` | the index of the runs (`data/RUNS.md`, `data/runs.csv`) and, after `make download-results`, the stored results in `data/results/`: per run directory `meta.json`, `episodes.npz`, `eval_ckpt.npz`, `eval_nu.npz`, `eval.jsonl`; training, evaluation and GPU logs; calibration data; index `data/RUNS.md` |
| `artifacts/` | the figures (PDF) and table bodies (LaTeX) of the paper as regenerated from `data/` |
| `checkpoints/` | the saved learners (`ckpt_<step>.pkl`, 21 GB); empty in git, filled by `make download` |
| `DATA_FILES.tsv`, `tools/` | the list of the files kept on Yandex Disk (md5, size, path) and the script that downloads them |
| `docs/` | `algorithms/` (three listings: unmodified learner, Residual RL, CALF, with code references and the evaluation protocol), `environments.md` (the seven tasks) |
| `MANIFEST.md` | every file group, its size, the figure or table it serves and the command that regenerates it |

## Data

The raw results of the runs and the saved learners are not stored in git.  They are kept in a
public Yandex Disk folder, https://disk.yandex.ru/d/2muiaRRF1syETA, and are listed with their md5 sums in `DATA_FILES.tsv`.

```bash
make download-results   # data/results/ (0.5 GB): enough for every figure and table except Figs. 7-13
make download           # data/results/ and checkpoints/ (about 22 GB in total)
```

`tools/download_data.py` needs only the Python standard library, verifies every file, skips the
files that are already in place, and can be restarted after an interruption.

## Installation

Linux x86_64, Python 3.12 or 3.13, [uv](https://docs.astral.sh/uv/).  The figures use LaTeX text
(`text.usetex` with the `newtx` fonts), so a TeX installation with `newtx` is needed for plotting.

```bash
cd code
uv sync            # exact versions from uv.lock (resolved against PyPI)
```

`uv.lock` pins every package (jax 0.6.2 with the CUDA 12 plugin, flax 0.11.2, optax 0.2.8, numpy 2.3.1,
scipy 1.16.0, matplotlib 3.11.2, pandas 3.0.6, gymnasium 1.4.0, scienceplots 2.2.2);
`requirements-pinned.txt` lists the same versions for installation without uv.  The figures and
tables need no GPU: run everything with `JAX_PLATFORMS=cpu` (the `Makefile` sets it).
The `Makefile` and the launchers start Python as `uv run --no-sync python` in `code/` (override with `PY=...` or `CALF_PY=...`).

## Reproducing the figures and tables from the stored data

From the repository root:

| command | produces | paper |
|---|---|---|
| `make fig-learning` | `fn8_curves.pdf`, `fn8_shares_pi0.pdf`, `fn8_case_auv.pdf`, `fn8_results.tex`, `fn8_reaching.tex` | Figs. 3, 5, 6; Tables 3, 4 |
| `make fig-margin` | `fn8_critic_posthoc.pdf` | Fig. 4 |
| `make fig-kappa` | `kappa_bands.pdf` | Fig. 14 |
| `make tab-appendix` | `appendix_tasks.tex`, `appendix_rejections.tex`, `appendix_shares.tex` | Tables 5, 6, 7 |
| `make nominal` | `nominal.json` (pi_0 alone, 500 episodes per task) | last row of Table 3, dashed lines of Figs. 3, 6 |
| `make link-checkpoints env-figures` | `env_<task>.pdf` (needs the checkpoints) | Figs. 7-13 |
| `make artifacts` | all of the above except Figs. 7-13, copied to `artifacts/` | |
| `make paper` | `artifacts` and `env-figures` | |

Outputs are written to `data/results/final/figures/` and copied to `artifacts/`.  Figures 1 and 2
are schematic drawings and Tables 1 and 2 are text; they are not data products.

## Rerunning the experiments

Every configuration of the paper has a file in `configs/` with the exact command lines, generated
by `code/release/make_configs.py` from the recorded `meta.json` of the runs and checked against
`calf_envelope/presets.py` and the formulas of `scripts/run_final.py`:

* main study: 21 configurations `FN8_<td3|sac|ppo>_<task>`, modes `vanilla` (unmodified),
  `residual` (Residual RL) and `moderate` (CALF, f = 0.35), seeds 1-10, 1.5e6 steps (TD3, SAC) or
  5e6 steps (PPO);
* relaxation-fraction study (Fig. 6): `FN8_td3_auv_case`, modes `conservative` (f = 0.10), `high`
  (0.70), `open` (0.95), seeds 1-10, together with the `moderate` mode of `FN8_td3_auv`;
* margin study (Fig. 4): post-hoc evaluation of the TD3 CALF learners of the seven main runs with
  the margin scaled by omega in {1/16, ..., 256, inf} (`evaluate_margin` stage, `eval_nu.npz`);
* training-time margin runs `FN8_td3_auv_nu`, `FN8_td3_3wrobot_nu` (5 seeds; not in the paper,
  used by `fn8_ablation_nu.pdf` of `plot_fn8.py`).

```bash
bash launch/all.sh --dry-run                     # print every command (24 trainings, 24 evaluations, 7 margin evaluations)
bash launch/all.sh --gpu 0                       # everything, one configuration after the other
bash launch/FN8_td3_auv.sh --gpu 0               # one configuration
bash launch/FN8_td3_auv.sh --stages evaluate evaluate_margin   # re-evaluate stored checkpoints only
```

Each launcher runs `code/release/pipeline.py`, which calls the unchanged scripts:

```bash
cd code
uv run python scripts/run_final.py --task auv --algo td3 --modes vanilla residual moderate \
    --seeds 1 2 3 4 5 6 7 8 9 10 --nu-scales 1 --total-steps 1500000 --ckpt-every 50000 \
    --horizon 881 --out results/final/FN8_td3_auv                       # train (all 30 runs vmapped)
uv run python scripts/eval_ckpt.py results/final/FN8_td3_auv           # evaluate every saved learner
uv run python scripts/eval_ckpt.py results/final/FN8_td3_auv --modes moderate \
    --nu-scales 0.0625 0.25 1 4 16 64 256 inf --every 3 --out eval_nu.npz   # post-hoc margin study
```

A configuration whose output directory already contains `done` is not retrained (`--force`).
Rerunning writes into `data/results/final/`, i.e. it replaces the stored results.  To re-evaluate
the published learners, run `make download` (it fetches the checkpoints into `checkpoints/` and links them).

The calibration of the comparison functions (`k_low`, `k_up` in `presets.py`, Fig. 14) is made by
`scripts/kappa_calibrate.py --task <task>` (samples, `data/results/kappa/<env>.npz`) and
`scripts/kappa_choose.py` (coefficients, `kappas.json`; `--sac-alpha 0.2` for `kappas_sac.json`).

Bitwise identity of retrained runs is not expected across GPU types and between GPU and CPU (float
reductions differ); see "What was verified" in `MANIFEST.md`.

## Hardware

Every run directory of the main and case studies was trained as one process on one GPU; the GPU was
recorded by `nvidia-smi` at the start of the job into `data/results/final/<run>.gpu.txt` (one GPU
listed per file).  From these files:

* NVIDIA H100 80GB HBM3 (driver 580.178.04): `FN8_ppo_2tank`, `FN8_ppo_omnibot`, `FN8_sac_2tank`,
  `FN8_sac_cartpole`, `FN8_sac_omnibot`, `FN8_td3_auv`, `FN8_td3_auv_case`, `FN8_td3_auv_nu`,
  `FN8_td3_3wrobot_nu`, `FN8_td3_omnibot` (10 runs);
* NVIDIA A100-SXM4-80GB (driver 580.178.04): `FN8_ppo_3wrobot`, `FN8_ppo_auv`, `FN8_ppo_cartpole`,
  `FN8_ppo_pendulum`, `FN8_sac_3wrobot`, `FN8_sac_auv`, `FN8_sac_pendulum`, `FN8_td3_2tank`,
  `FN8_td3_3wrobot`, `FN8_td3_cartpole`, `FN8_td3_pendulum` (11 runs);
* NVIDIA GeForce RTX 3090: `FN8_td3_lander`, `FN8_sac_lander`, `FN8_ppo_lander`.  These runs were launched
  by `scripts/lander_campaign.sh` on a workstation with two RTX 3090 cards; the script writes no GPU file.

The training logs (`<run>.log`) give the wall-clock minutes at every report; the evaluation of the
saved learners (`<run>.eval.log`) ran after training in the same job.

## Citation

See the paper.  The method and the code are described in Sections III-IV and the appendix.

## License

MIT, see `LICENSE`.
