#!/usr/bin/env bash
# Tree-EDGE ALFWorld v3.2 Clean Baseline-Aligned Launcher (GPUs 0-3 ONLY, zero NVML probe).
set -euo pipefail

TOTAL_EPOCHS="${TOTAL_EPOCHS:-150}"
RUN_TAG="${RUN_TAG:-v1}"
RUN_ROOT="${RUN_ROOT:-/home/zehao/runs/tree-edge}"
RUN_NAME="${RUN_NAME:-tree-edge-alfworld-1.5b-${RUN_TAG}}"
RUN_DIR="${RUN_ROOT}/${RUN_NAME}"
REPO_DIR="${REPO_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
mkdir -p "$RUN_ROOT"
if ! mkdir -- "$RUN_DIR"; then
  echo "Could not reserve $RUN_DIR; check the parent directory or choose a fresh RUN_TAG" >&2
  exit 3
fi

URLS=""
for p in $(seq 29811 29826); do
  if [[ -n "$URLS" ]]; then URLS="${URLS},"; fi
  URLS="${URLS}http://127.0.0.1:${p}"
done

cd "$REPO_DIR"

setsid nohup env \
  RUN_NAME="$RUN_NAME" \
  RUN_DIR="$RUN_DIR" \
  CUDA_VISIBLE_DEVICES="0,1,2,3" \
  N_GPUS="4" \
  RAY_DASHBOARD_PORT="8265" \
  ALFWORLD_SERVER_URLS="$URLS" \
  TRAIN_BATCH_SIZE="16" \
  VAL_BATCH_SIZE="134" \
  EVAL_DATASET="eval_out_of_distribution" \
  TOTAL_EPOCHS="$TOTAL_EPOCHS" \
  LR="2e-5" \
  REPLACE_MIN_EXPOSURES="15" \
  VAL_BEFORE_TRAIN="False" \
  ENFORCE_EAGER="False" \
  EDGE_EMBED_URL="http://127.0.0.1:29700" \
  EDGE_EMBED_CLIENT="alfworld-phase-tree-v3.2-1.5b-4x3090" \
  ENABLE_GRADIENT_DIAGNOSTICS="1" \
  GRADIENT_DIAGNOSTIC_STEPS="1,10,20,30,50,100,150" \
  GRADIENT_DIAGNOSTIC_FULL_MB0="1" \
  T75_ACTOR_ENTROPY_INTERVAL="5" \
  T75_SKIP_DEAD_ROWS="1" \
  T79_KEEP_VLLM_AWAKE="1" \
  T063_REFLECTOR_AUDIT="1" \
  T062_HTTP_PROXY="http://127.0.0.1:7890" \
  WANDB_HTTP_PROXY="http://127.0.0.1:7890" \
  WANDB_HTTPS_PROXY="http://127.0.0.1:7890" \
  WANDB_BASE_URL="https://api.wandb.ai" \
  WANDB_MODE="online" \
  WANDB_DIR="$RUN_DIR" \
  WANDB_NAME="$RUN_NAME" \
  bash examples/grpo_trainer/run_alfworld_phase_tree_1.5b.sh \
  "$@" \
  > "$RUN_DIR/train.log" 2>&1 < /dev/null &

PID=$!
echo "$PID" > "$RUN_DIR/launcher.pid"
echo "LAUNCHED_ALFWORLD_V32_PID=$PID RUN_DIR=$RUN_DIR"
