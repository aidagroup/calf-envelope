# Figures and tables of the paper from the stored data (CPU only).
#   make download-paper   raw results and the seven learners of Figs. 7-13, enough for make paper
#   make download-results the raw results of every run (0.5 GB), enough for make artifacts
#   make download         raw results and all checkpoints (about 22 GB)
#   make artifacts        every figure and table that needs only data/ (Figs. 3-6, 14; Tables 3-7)
#   make env-figures      Figs. 7-13 (needs the checkpoints: make link-checkpoints first)
#   make paper            both
#   make smoke            nominal policy on each environment (20 episodes)
#   make dry-run          print every command of the full experiment pipeline
# Python is started as $(PY) in code/ (default: the environment of README "Installation").
PY ?= $(or $(CALF_PY),uv run --no-sync python)
RUN = cd code && JAX_PLATFORMS=cpu $(PY)
FIG = data/results/final/figures

.PHONY: paper artifacts fig-learning fig-margin fig-kappa tab-appendix env-figures collect smoke nominal \
        configs index dry-run link-checkpoints unlink-checkpoints download download-results download-paper

# Data of the paper from Yandex Disk (DATA_FILES.tsv): raw results (0.5 GB) and checkpoints (21 GB).
download:
	python3 tools/download_data.py
	$(MAKE) link-checkpoints

download-results:
	python3 tools/download_data.py data/results

# Raw results and the last TD3 learner of each task, which is all that Figs. 7-13 need.
ENV_TASKS = pendulum cartpole 2tank omnibot lander auv 3wrobot
download-paper:
	python3 tools/download_data.py data/results \
	  $(foreach t,$(ENV_TASKS),checkpoints/results/final/FN8_td3_$(t)/ckpt_1500000.pkl)
	$(MAKE) link-checkpoints

paper: artifacts env-figures

artifacts: fig-learning fig-margin fig-kappa tab-appendix collect

# Fig. 3 (fn8_curves), Fig. 5 (fn8_shares_pi0), Fig. 6 (fn8_case_auv), Tables 3 and 4 (fn8_results, fn8_reaching)
fig-learning:
	$(RUN) scripts/plot_fn8.py

# Fig. 4 (fn8_critic_posthoc)
fig-margin:
	$(RUN) scripts/plot_nu_posthoc.py

# Fig. 14 (kappa_bands): calibration samples, chosen bands, TD3 critic of the campaign K4 at 400k steps
fig-kappa:
	$(RUN) scripts/kappa_plot.py --campaign K4 --step 400000 --out results/final/figures/kappa_bands.pdf

# Tables 5, 6, 7 (appendix_tasks, appendix_rejections, appendix_shares)
tab-appendix:
	$(RUN) release/appendix_tables.py

# Figs. 7-13 (env_<task>): rollouts of the last TD3 checkpoint, seed 1
env-figures:
	$(RUN) scripts/env_trajectories.py
	mkdir -p artifacts/figures && cp $(FIG)/env_*.pdf $(FIG)/env_trajectories.json artifacts/figures/

collect:
	mkdir -p artifacts/figures artifacts/tables
	cp $(FIG)/fn8_curves.pdf $(FIG)/fn8_critic_posthoc.pdf $(FIG)/fn8_shares_pi0.pdf $(FIG)/fn8_case_auv.pdf \
	   $(FIG)/kappa_bands.pdf artifacts/figures/
	cp $(FIG)/fn8_td3.pdf $(FIG)/fn8_sac.pdf $(FIG)/fn8_ppo.pdf $(FIG)/fn8_ablation_nu.pdf $(FIG)/fn8_critic_posthoc_auv.pdf \
	   artifacts/figures/
	cp $(FIG)/fn8_results.tex $(FIG)/fn8_reaching.tex $(FIG)/appendix_tasks.tex $(FIG)/appendix_rejections.tex \
	   $(FIG)/appendix_shares.tex $(FIG)/fn8_critic_posthoc.tex artifacts/tables/
	cp $(FIG)/fn8_summary.json $(FIG)/fn8_critic_posthoc.json artifacts/tables/

smoke:
	$(RUN) release/nominal.py --episodes 20

# last row of Table 3 (500 episodes per task) -> data/results/final/figures/nominal.json
nominal:
	$(RUN) release/nominal.py --write

configs:
	$(RUN) release/make_configs.py

index:
	$(RUN) release/run_index.py

dry-run:
	$(RUN) release/pipeline.py --all --dry-run

# The checkpoints live in checkpoints/results/final/<run>/ (large-file release); the evaluation
# scripts expect them next to the run data.  These targets add / remove symbolic links.
link-checkpoints:
	for d in checkpoints/results/final/FN8_*; do r=$$(basename $$d); \
	  for f in $$d/ckpt_*.pkl; do ln -sf ../../../../$$f data/results/final/$$r/; done; done

unlink-checkpoints:
	find data/results/final -maxdepth 2 -name 'ckpt_*.pkl' -type l -delete
