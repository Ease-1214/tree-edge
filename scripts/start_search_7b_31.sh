#!/usr/bin/env bash
# Tree-EDGE Search 7B v3.2 Clean Baseline-Aligned Launcher on 2xA40 (GPUs 2,3 ONLY).
set -euo pipefail

for g in 2 3; do
  used=$(nvidia-smi --id="$g" --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' ')
  if (( used > 500 )); then
    echo "ABORT: GPU $g on 31 is busy (${used} MiB used)!" >&2
    exit 3
  fi
done

export PATH="/home/zehao/.conda/envs/tree-edge/bin:$PATH"
RUN_TAG="${RUN_TAG:-v1}"
RUN_ROOT="${RUN_ROOT:-/home/zehao/runs/tree-edge}"
RUN_NAME="${RUN_NAME:-tree-edge-search-7b-${RUN_TAG}}"
RUN_DIR="${RUN_ROOT}/${RUN_NAME}"
mkdir -p "$RUN_ROOT"
if ! mkdir -- "$RUN_DIR"; then
  echo "Could not reserve $RUN_DIR; check the parent directory or choose a fresh RUN_TAG" >&2
  exit 3
fi

RAY_RUN_HASH="$(printf '%s' "$RUN_NAME" | sha1sum | cut -c1-8)"
rm -rf "/dev/shm/t79v32-${RAY_RUN_HASH}"
REPO_DIR="${REPO_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
cd "$REPO_DIR"

setsid nohup env \
  PATH="/home/zehao/.conda/envs/tree-edge/bin:$PATH" \
  GPU_PROFILE=2xa40 \
  CUDA_VISIBLE_DEVICES=2,3 \
  PERF_GPUS=2 \
  PERF_FSDP_SIZE=1 \
  TENSOR_MODEL_PARALLEL_SIZE=1 \
  PERF_VLLM_UTIL=0.45 \
  PERF_PPO_TOKENS=12288 \
  PERF_LOGPROB_TOKENS=24576 \
  PERF_VLLM_BATCHED_TOKENS=12288 \
  PPO_MICRO_BSZ=2 \
  LOGPROB_MICRO_BSZ=4 \
  MAX_NUM_SEQS=256 \
  MODEL_PATH=/home/zehao/Tree-GRPO/model/Qwen2.5-7B-Instruct \
  T79_ROOT="$RUN_ROOT" \
  T79_RUN_DIR="$RUN_DIR" \
  PERF_STEPS="${PERF_STEPS:-200}" \
  SAVE_FREQ="${SAVE_FREQ:-5}" \
  ACTOR_LR=2e-5 \
  LR_WARMUP_STYLE=constant \
  EDGE_DISTILL_COEF=0.20 \
  EVICTION_PROTECT_RECENT_STEPS=15 \
  EVICTION_MIN_EXPOSURES=10 \
  REPLACE_MIN_EXPOSURES=15 \
  RAY_TMPDIR="/dev/shm/t79v32-${RAY_RUN_HASH}" \
  TRITON_LIBCUDA_PATH=/home/zehao/echo-collab/T073/cuda-driver-link \
  SEARCH_URL=http://127.0.0.1:29661/retrieve \
  EDGE_EMBED_URL=http://127.0.0.1:29700 \
  EDGE_EMBED_CLIENT=t79v3.2-7b-31-2xa40 \
  TASK_SIM_THRESHOLD=0.35 \
  STEP_SIM_THRESHOLD=0.25 \
  DEDUP_MAX_MINIBATCHES=0 \
  DEDUP_EXPANDED_BATCH_SIZE=512 \
  EXPERIENCE_RETRIEVAL_SERVICE_URL="" \
  ENABLE_GRADIENT_DIAGNOSTICS=1 \
  GRADIENT_DIAGNOSTIC_STEPS=1,10,20,30,50,100,150,200 \
  GRADIENT_DIAGNOSTIC_FULL_MB0="1" \
  T75_ACTOR_ENTROPY_INTERVAL=5 \
  T75_SKIP_DEAD_ROWS=1 \
  T79_KEEP_VLLM_AWAKE=1 \
  T79_NO_SHARD_FLAT_LORA=1 \
  USE_LIGER=True \
  SKIP_REFLECTOR_LIVE_PREFLIGHT=1 \
  T72_WANDB_STARTUP_HEARTBEAT=0 \
  T062_HTTP_PROXY=http://127.0.0.1:29791 \
  WANDB_HTTP_PROXY=http://127.0.0.1:29791 \
  WANDB_HTTPS_PROXY=http://127.0.0.1:29791 \
  WANDB_BASE_URL=https://api.wandb.ai \
  WANDB_MODE=online \
  WANDB_RUN_GROUP=tree-edge-v1 \
  WANDB_NAME="$RUN_NAME" \
  bash examples/grpo_trainer/run_t79.sh "$@" \
  > "$RUN_DIR/launcher_2xa40.log" 2>&1 < /dev/null &

PID=$!
echo "$PID" > "$RUN_DIR/launcher.pid"
echo "LAUNCHED_7B_V32_2XA40_PID=$PID RUN_DIR=$RUN_DIR"
