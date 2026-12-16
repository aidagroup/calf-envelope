# MANIFEST

Sizes as measured in the staging copy (decimal units).  "Make target" commands run from the
repository root; see README for the Python environment.  Paper numbering: figures and tables of
the built manuscript (`main-final.pdf`).

## 1. Paper figures and tables

| paper | file in `artifacts/` | data it needs (under `data/results/`) | regenerate |
|---|---|---|---|
| Fig. 1 | (schematic, TikZ) | none | not a data product |
| Fig. 2 | (schematic, SVG) | none | not a data product |
| Table 1, Table 2 | (text) | none | not data products |
| Table 3 | `tables/fn8_results.tex` | `final/FN8_<algo>_<task>/{meta.json, episodes.npz, eval_ckpt.npz}` (21 runs), `final/figures/nominal.json` | `make fig-learning` |
| Table 4 | `tables/fn8_reaching.tex` | same 21 runs (`eval_ckpt.npz`) | `make fig-learning` |
| Fig. 3 | `figures/fn8_curves.pdf` | same 21 runs, `nominal.json` | `make fig-learning` |
| Fig. 4 | `figures/fn8_critic_posthoc.pdf` (+ `tables/fn8_critic_posthoc.{tex,json}`) | `final/FN8_td3_<task>/eval_nu.npz` (7) | `make fig-margin` |
| Fig. 5 | `figures/fn8_shares_pi0.pdf` | 21 runs (`episodes.npz`, key `nab`) | `make fig-learning` |
| Fig. 6 | `figures/fn8_case_auv.pdf` (+ `tables/fn8_summary.json`) | `final/FN8_td3_auv_case/`, `final/FN8_td3_auv/`, `nominal.json` | `make fig-learning` |
| Figs. 7-13 | `figures/env_<pendulum,cartpole,2tank,omnibot,lander,auv,3wrobot>.pdf` | `final/FN8_td3_<task>/meta.json` + last checkpoint `ckpt_1500000.pkl` of the 7 TD3 runs (342 MB) | `make link-checkpoints env-figures` |
| Fig. 14 | `figures/kappa_bands.pdf` | `kappa/<env>.npz`, `kappa/kappas.json`, `sweep/K4_*_all/traj_400000.npz` | `make fig-kappa` |
| Table 5 | `tables/appendix_tasks.tex` | `final/FN8_{td3,sac}_<task>/meta.json` + environment code | `make tab-appendix` |
| Table 6 | `tables/appendix_rejections.tex` | 21 runs (`episodes.npz`, keys `band_reject`, `length`) | `make tab-appendix` |
| Table 7 | `tables/appendix_shares.tex` | 21 runs (`episodes.npz`, keys `nab`, `crit`, `length`) | `make tab-appendix` |
| (not in the paper) | `figures/fn8_td3.pdf`, `fn8_sac.pdf`, `fn8_ppo.pdf`, `fn8_ablation_nu.pdf`, `fn8_critic_posthoc_auv.pdf` | as above; `FN8_td3_{auv,3wrobot}_nu` | `make fig-learning`, `make fig-margin` |

`make artifacts` runs every row except Figs. 7-13; `make paper` runs all.  Tables 3-7 are table
bodies (rows), included in the manuscript by copy.

## 2. File groups

| group | path | files | size | serves |
|---|---|---|---|---|
| package | `code/calf_envelope/` | 19 | 0.2 MB | everything |
| experiment scripts | `code/scripts/` (`run_final.py`, `eval_ckpt.py`, `plot_fn8.py`, `plot_nu_posthoc.py`, `kappa_calibrate.py`, `kappa_choose.py`, `kappa_plot.py`, `env_trajectories.py`, `paper_style.py`; provenance: `mlcore_final.sh`, `lander_campaign.sh`, the launchers actually used for the runs) | 11 | 0.1 MB | training, evaluation, figures |
| release tools (new) | `code/release/` (`make_configs.py`, `pipeline.py`, `appendix_tables.py`, `nominal.py`, `run_index.py`) | 5 | 40 kB | configs, launchers, Tables 5-7, nominal.json, run index |
| environment | `code/pyproject.toml`, `code/uv.lock`, `code/requirements-pinned.txt` | 3 | 0.2 MB | installation |
| configurations | `configs/FN8_*.json` | 24 | 0.1 MB | training / evaluation commands |
| launchers | `launch/FN8_*.sh`, `launch/all.sh` | 25 | 10 kB | pipeline |
| run data | `data/results/final/FN8_*/{meta.json, eval.jsonl, done, SHA256SUMS}` | 24 dirs | 3.6 MB | all |
| episode statistics | `data/results/final/FN8_*/episodes.npz` | 24 | 488 MB (PPO: 289 MB; largest file 68.5 MB) | Figs. 3, 5, 6; Tables 3, 6, 7 |
| evaluation of saved learners | `data/results/final/FN8_*/eval_ckpt.npz` | 24 | 8.4 MB | Fig. 3, Tables 3, 4, Fig. 6 |
| post-hoc margin evaluation | `data/results/final/FN8_td3_<task>/eval_nu.npz` | 7 | 2.6 MB | Fig. 4 |
| logs (proof of the runs) | `data/results/final/FN8_*.log`, `*.eval.log`, `FN8_td3_lander.evalnu.log`, `*.gpu.txt` | 24 + 24 + 1 + 21 | 0.6 MB | provenance, README "Hardware" |
| nominal policy | `data/results/final/figures/nominal.json` | 1 | <1 kB | Table 3, Figs. 3, 6 |
| calibration | `data/results/kappa/*.npz`, `kappas.json`, `kappas_sac.json` | 9 | 0.6 MB | Fig. 14, presets |
| critic samples for Fig. 14 | `data/results/sweep/K4_*_all/traj_400000.npz` (+ `meta.json` where it exists) | 7 (+6) | 40 MB | Fig. 14 |
| run index | `data/RUNS.md`, `data/runs.csv` | 2 | 30 kB | overview |
| regenerated outputs | `artifacts/figures/`, `artifacts/tables/` | 24 + 8 | 1.9 MB | the paper |
| docs | `README.md`, `MANIFEST.md`, `docs/algorithms/*.md`, `docs/environments.md` | 6 | 50 kB | |
| **light total** (everything except `checkpoints/`) | | | **about 545 MB** | |
| checkpoints | `checkpoints/results/final/FN8_*/ckpt_<step>.pkl` (+ `SHA256SUMS` where they exist) | 620 | **22.42 GB** (TD3 270 files 13.71 GB, SAC 210 files 8.56 GB, PPO 140 files 0.16 GB) | re-evaluation (`eval_ckpt.py`, `eval_nu`), Figs. 7-13 |

Checkpoints per run directory: TD3/SAC main and `FN8_td3_auv_case` 30 (every 5e4 steps, 40-49 MB each);
`FN8_td3_*_nu` 15 (every 1e5 steps, 66 MB each); PPO 20 (every 2.5e5 steps, about 1.1 MB each).  In the
staging copy they are hard links to the original files (no extra disk space).  `SHA256SUMS` lists the
checkpoint hashes of the runs transferred from the cluster (21 run directories; the three lander runs
have none).

Not included: `traj_<step>.npz` per-step records of the three lander runs (2.27 GB; written by
`run_final.py`, not used by any figure or table), the development campaigns (`FN_*`, `FN2`-`FN6`, `F1`-`F9`,
`scripts/old/`, `snapshots/`, `reference/`), and internal documents (`AGENTS.md`, `docs/COMPUTE.md`).

## 3. What was verified (staging copy, CPU, the project's original Python environment)

* `make artifacts` and `make link-checkpoints env-figures` run end to end from the staging copy.
* Table bodies `fn8_results.tex`, `fn8_reaching.tex`, `fn8_critic_posthoc.tex` and `fn8_summary.json`,
  `fn8_critic_posthoc.json` are byte-identical to the originals; every row of Tables 3 and 4 occurs verbatim
  in the manuscript source.
* `appendix_rejections.tex` and `appendix_shares.tex` (Tables 6, 7) equal the manuscript rows verbatim;
  `appendix_tasks.tex` (Table 5) agrees in every value, but the manuscript prints `k_low` with mixed rounding
  (0.534, 1.439, 0.0154, 0.0400, 0.2495, 0.0877) and `d*` as `1.0`; the generated file prints the stored
  coefficients to 4 significant digits.
* Every figure PDF (Figs. 3-14 and the extra figures) renders pixel-identical (100 dpi) to the version in the
  manuscript's `gfx/`; the PDF bytes differ only in embedded metadata.
* `make nominal` reproduces `nominal.json` byte for byte.
* `release/make_configs.py` reconstructs, for all 24 runs, the run list (mode x margin scale x seed), the
  relaxation factors lambda and the margin nu of `meta.json` (nu to 1e-6 relative: float32 differences
  between CPU and GPU); the post-hoc margin arguments reproduce the `src`, `nu_scale` and checkpoint
  steps stored in all seven `eval_nu.npz`.
* `bash launch/all.sh --dry-run` lists 24 trainings, 24 evaluations and 7 margin evaluations, each
  configuration once with its full seed set.
* Re-evaluating the last checkpoint on CPU (`eval_ckpt.py --last 1`) of `FN8_ppo_cartpole` and `FN8_td3_auv`
  gives the same goal-reaching rates as stored at the precision of Table 3 (episode successes identical for
  PPO CartPole, 1497 of 1500 for TD3 AUV); returns of individual episodes differ (GPU vs CPU floating point
  over 10 000-15 000 steps).
* Training was not rerun.

## 4. Open issues before a public release

1. Resolved: `code/uv.lock` is resolved against PyPI (the package versions are those of the original lock,
   plus `scienceplots`), so `uv sync` works on any machine.
2. Resolved: `pyproject.toml` lists `scienceplots` and `scipy`.  The figures also need a LaTeX installation
   with `newtx`.  `jax[cuda12]` installs the CUDA wheels even for CPU-only use.
3. Resolved: `calf_envelope/presets.py` sets the pendulum `horizon=1000`, the value of all pendulum runs and
   of Table 5 (it was 180 in the development tree; the runs passed `--horizon 1000`).
4. Resolved: `LICENSE` (MIT).  There is no citation entry (`CITATION.cff`) yet.
5. Fig. 14 uses critic samples from the development campaign K4 (`results/sweep/K4_*_all`, an earlier agent
   version than the final runs); `K4_lander_all/traj_400000.npz` has no `meta.json` and a newer date
   than the rest: it was regenerated from the final lander run (`FN8_td3_lander`) after the nominal policy
   of the lander was revised.  Regenerating these samples needs the development code.
6. Tables 6 and 7 were computed in the project by an ad-hoc script; `code/release/appendix_tables.py`
   records that computation (verified to reproduce the manuscript rows).  `nominal.json` was written by the
   development script `plot_final.py` (not shipped); `code/release/nominal.py` contains its function unchanged.
7. The three lander runs have no `*.gpu.txt` and no `SHA256SUMS`.
8. `scripts/mlcore_final.sh` mentions the compute cluster by name in comments (no credentials or paths).
9. Resolved: `data/results/` and `checkpoints/` are kept on Yandex Disk and are not in git
   (`DATA_FILES.tsv`, `tools/download_data.py`, `make download`).
10. The run dates in `data/RUNS.md` are file modification times: for the cluster runs they are the time the
   results were copied back, not the training time.
11. `scripts/kappa_plot.py` was changed in the project (axis-label notation) while this staging copy was built;
   the staging copy has the newer version, which reproduces the current `gfx/final/kappa_bands.pdf`.
