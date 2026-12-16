#!/usr/bin/env bash
# FN8 lander campaign with the revised nominal policy (k_vy = 1, x PD (3, 15)), T_ref = 320,
# recalibrated kappa_up.  Train, then evaluate the saved learners.
#   bash scripts/lander_campaign.sh <algo> [<algo> ...]
cd "$(dirname "$0")/.."
export TF_CPP_MIN_LOG_LEVEL=3
for algo in "$@"; do
  ck=50000; [ "$algo" = ppo ] && ck=250000
  out=results/final/FN8_${algo}_lander
  uv run --offline --no-sync python scripts/run_final.py --task lander --algo "$algo" --ckpt-every $ck --modes vanilla residual moderate \
    --out "$out" > "$out.log" 2>&1 || exit 1
  uv run --offline --no-sync python scripts/eval_ckpt.py "$out" > "$out.eval.log" 2>&1 || exit 1
  touch "$out/done"
done
