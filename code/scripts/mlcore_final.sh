#!/usr/bin/env bash
# One MLCore job of the final campaign = one task x one learning algorithm, all modes and
# seeds vmapped in one process (scripts/run_final.py).
#   bash scripts/mlcore_final.sh <name> <task> <algo> [alpha|tuned] [extra run_final.py options]
# e.g. bash scripts/mlcore_final.sh FN2_td3_auv_L3000 auv td3 0.2 --modes moderate --env-kw n_steps=3000 --total-steps 200000
# Writes results/final/<name>/ and results/<name>.tar.gz (without traj_*.npz and ckpt_*.pkl).
# With --ckpt-every, scripts/eval_ckpt.py runs on the checkpoints after training (eval_ckpt.npz).
set -u
cd "$(dirname "$0")/.."
export XLA_PYTHON_CLIENT_PREALLOCATE=false TF_CPP_MIN_LOG_LEVEL=3 UV_FROZEN=1
name=$1 task=$2 algo=$3 alpha=${4:-0.2}
shift $(( $# < 4 ? $# : 4 ))
out=results/final/$name
mkdir -p "$out"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv > "$out.gpu.txt" 2>&1
uv run python scripts/run_final.py --task "$task" --algo "$algo" --alpha "$alpha" \
  --out "$out" ${TOTAL_STEPS:+--total-steps "$TOTAL_STEPS"} "$@" 2>&1 | tee "$out.log"
rc=${PIPESTATUS[0]}
# evaluation of the saved learners (run_final.py --ckpt-every): long episodes, learning off
if [ "$rc" = 0 ] && ls "$out"/ckpt_*.pkl >/dev/null 2>&1; then
  uv run python scripts/eval_ckpt.py "$out" 2>&1 | tee "$out.eval.log"
  rc=${PIPESTATUS[0]}
fi
# checkpoints stay on the compute side (too large to deliver); the archive carries eval_ckpt.npz
tar czf "results/$name.tar.gz" --exclude='traj_*' --exclude='ckpt_*' -C results/final "$name" "$name.log" "$name.gpu.txt" $( [ -e "$out.eval.log" ] && echo "$name.eval.log")
echo "exit $rc, archive results/$name.tar.gz"
exit "$rc"
