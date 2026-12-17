#!/usr/bin/env bash
# Wall-clock cost of CALF against the unmodified algorithm on the AUV task: for every learning algorithm,
# the same run with the mode "vanilla" only and with the mode "moderate" (CALF) only, 10 seeds, two
# repetitions, alternating.  Every log line is prefixed with a wall-clock timestamp.
cd "$(dirname "$0")/.."
export TF_CPP_MIN_LOG_LEVEL=3 CUDA_VISIBLE_DEVICES=${GPU:-1} PATH=$HOME/.local/bin:$PATH
out=results/timing; mkdir -p $out
nvidia-smi --query-gpu=index,name,utilization.gpu,memory.used --format=csv > $out/gpu_before.txt
for rep in 1 2; do
  for algo in td3 sac ppo; do
    steps=200000; [ "$algo" = ppo ] && steps=1250000
    for mode in vanilla moderate; do
      tag=${algo}_${mode}_r${rep}
      uv run --offline --no-sync python -u scripts/run_final.py --task auv --algo $algo --modes $mode \
        --total-steps $steps --out $out/$tag 2>&1 | while IFS= read -r l; do echo "$(date +%s.%N) $l"; done > $out/$tag.log
    done
  done
done
touch $out/done
