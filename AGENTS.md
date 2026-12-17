# Agent instructions

This repository is the public code and reproduction pipeline of the paper
"Critic Monotone Envelope for Assisting Reinforcement Learning Agents" (method CALF).
Read `README.md` first: it gives every command.

## Map

- `code/calf_envelope/` - the package: `agents/` (TD3, SAC, PPO and the CALF decision rule in
  `calf_*_ar.py`), `envs/` (seven tasks with their nominal policies), `presets.py` (all parameters of every task).
- `code/scripts/` - training (`run_final.py`), evaluation (`eval_ckpt.py`), plots (`plot_fn8.py`,
  `plot_nu_posthoc.py`, `kappa_plot.py`, `env_trajectories.py`), calibration (`kappa_*.py`), timing (`timing_cost.sh`).
- `code/release/` - pipeline over the configurations, generation of `configs/` and of the appendix tables.
- `configs/`, `launch/` - one file and one launcher per experiment.
- `data/results/`, `checkpoints/` - not in git; downloaded from Yandex Disk (`DATA_FILES.tsv`, `tools/download_data.py`).
- `artifacts/` - the figures and tables of the paper as generated; `MANIFEST.md` maps files to figures and tables.
- `docs/` - algorithms with code references, description of the tasks.

## How results become figures and tables

`data/results/final/<run>/` (`meta.json`, `episodes.npz`, `eval_ckpt.npz`, `eval_nu.npz`)
-> scripts in `code/scripts/` and `code/release/` -> `data/results/final/figures/` -> copied to `artifacts/`.
The `Makefile` has one target per figure and table; `make download-paper && make paper` rebuilds all of them
on a CPU.
The table bodies in `artifacts/tables/` are reproduced byte for byte, so `git diff artifacts/tables` is the check.

## Rules

- Python only through `uv` (`cd code && uv sync`); the Makefile runs `uv run --no-sync python` with `JAX_PLATFORMS=cpu`.
- Do not commit anything under `data/results/` or `checkpoints/` except the `.gitkeep` files.
- A change of a file kept on Yandex Disk requires a new upload and a new `DATA_FILES.tsv`
  (`tools/upload_data.py`, maintainers only).
- Training needs a GPU and takes hours per experiment; do not start it unless asked.
  A launcher skips an experiment whose output directory contains `done`.
- The numbers of the paper come from the stored results; do not change `presets.py`, the agents, or the
  plotting scripts without rebuilding `artifacts/` and comparing the tables.
