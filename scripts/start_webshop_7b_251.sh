#!/usr/bin/env bash
# Tree-EDGE WebShop 7B (unified-v1): 100% unified hyperparams (binary 0/1, lr=2e-5, constant, kl=0.001, opsd=0.20, sft=0.05)
# Hardware: 251 GPUs 2,5,6,7 (4x RTX 3090 24GB), vLLM TP=2 + FSDP ZeRO-3 (fsdp_size=4) + CPU offload + layered_summon.
# Eval: community-aligned uniform random 128 goals from 0..499 (via patched http_webshop_env.py), max_prompt=4096/512.
set -euo pipefail

REPO_DIR="${REPO_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
RUN_TAG="${RUN_TAG:-v1}"
RUN_ROOT="${RUN_ROOT:-/home/zehao/runs/tree-edge}"
RUN_NAME="${RUN_NAME:-tree-edge-webshop-7b-${RUN_TAG}}"
RUN_DIR="${RUN_ROOT}/${RUN_NAME}"
DATA_DIR="/home/zehao/data/verl-agent/${RUN_NAME}/text"
RUN_HASH="$(printf '%s' "$RUN_NAME" | sha1sum | cut -c1-8)"

# Safety check: never touch occupied GPUs 0,1,3,4; verify 2,5,6,7 are idle
for g in 2 5 6 7; do
  used=$(nvidia-smi --id="$g" --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' ')
  if (( used > 500 )); then
    echo "ABORT: GPU $g on 251 is busy (${used} MiB used)!" >&2
    exit 3
  fi
done

mkdir -p "$RUN_ROOT"
if ! mkdir -- "$RUN_DIR"; then
  echo "Could not reserve $RUN_DIR; check the parent directory or choose a fresh RUN_TAG" >&2
  exit 3
fi
mkdir -p "$DATA_DIR" "${RUN_DIR}/vllm_cache"
echo "$$" > "${RUN_DIR}/launcher.pid"

REFLECTOR_ENV_FILE="${REFLECTOR_ENV_FILE:-/home/zehao/echo-collab/T079/.edge_reflector_ws.env}"
if [[ -f "$REFLECTOR_ENV_FILE" ]]; then
  set -a
  # shellcheck disable=SC1090
  source "$REFLECTOR_ENV_FILE"
  set +a
fi
: "${EXPERIENCE_UPDATE_BASE_URL:?EXPERIENCE_UPDATE_BASE_URL must be set (check $REFLECTOR_ENV_FILE)}"
: "${EXPERIENCE_UPDATE_MODEL:?EXPERIENCE_UPDATE_MODEL must be set (check $REFLECTOR_ENV_FILE)}"
: "${EXPERIENCE_UPDATE_API_KEY:?EXPERIENCE_UPDATE_API_KEY must be set (check $REFLECTOR_ENV_FILE)}"

export PATH="/home/zehao/.conda/envs/tree-edge/bin:$PATH"
export CC="/home/zehao/.conda/envs/tree-edge/bin/gcc"
# GPUs 2,5,6,7 on 251 (4x3090; avoids occupied GPUs 0,1,3,4)
export CUDA_VISIBLE_DEVICES=2,5,6,7
# Cross-NUMA 3090 PCIe safe NCCL (GPU2=NUMA0, GPUs 5,6,7=NUMA1); required for FSDP ZeRO-3 + vLLM TP=2
unset VERL_DIST_BACKEND
export NCCL_P2P_DISABLE=1
export NCCL_IB_DISABLE=1
export NCCL_SHM_DISABLE=0
export NCCL_SOCKET_IFNAME=lo
export GLOO_SOCKET_IFNAME=lo
export PYTHONPATH="${REPO_DIR}${PYTHONPATH:+:$PYTHONPATH}"
export VLLM_ENABLE_V1_MULTIPROCESSING=0
export VLLM_CACHE_ROOT="${RUN_DIR}/vllm_cache"
export TRITON_LIBCUDA_PATH="/usr/lib/x86_64-linux-gnu"
export TOKENIZERS_PARALLELISM=true
# 7B on 4x3090: disable flat-noshard (use FSDP ZeRO-3); keep vLLM awake ONLY during multi_turn_loop (end_rollout_session sleeps it before FSDP update -> 6x faster, 0 extra peak VRAM)
export T79_NO_SHARD_FLAT_LORA=0
export T79_CPU_SHARD_ACTOR=1
export T79_KEEP_VLLM_AWAKE=1
# Cap dynamic-bsz actor micro-batches to <=2 rows/GPU + Astra split-backward (only 1 7B autograd graph in VRAM at once, <1.9e-8 grad parity)
export T79_ACTOR_MAX_ROWS_PER_MICRO=2
export WEBSHOP_SPLIT_BACKWARD=1
# NOTE: Do NOT set PYTORCH_CUDA_ALLOC_CONF (expandable_segments or max_split_size_mb) with vLLM v1 CuMemAllocator + FSDP CPU offload!
export T063_REFLECTOR_AUDIT=1
export T75_ACTOR_ENTROPY_INTERVAL=5
export T75_SKIP_DEAD_ROWS=1
export EDGE_EMBED_URL="http://127.0.0.1:29700"
export EDGE_EMBED_CLIENT="webshop-phase-tree-unified-7b-4x3090-251"
export WEBSHOP_HTTP_URL="http://127.0.0.1:29671"
export WEBSHOP_SERVER_URLS="http://127.0.0.1:29671,http://127.0.0.1:29672,http://127.0.0.1:29673,http://127.0.0.1:29674"
export ENABLE_GRADIENT_DIAGNOSTICS=1
export GRADIENT_DIAGNOSTIC_STEPS="1,6,7,10,15,20,30,50,100,150"
export GRADIENT_DIAGNOSTIC_FULL_MB0=1
export TREE_EDGE_METRICS_JSONL="${RUN_DIR}/step_metrics.jsonl"
export TMPDIR="/tmp/ws-${RUN_HASH}"
export RAY_TMPDIR="/dev/shm/ws-${RUN_HASH}/ray"

unset RAY_ADDRESS MASTER_PORT http_proxy https_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY all_proxy
export T062_HTTP_PROXY="http://127.0.0.1:29790"
export WANDB_HTTP_PROXY="http://127.0.0.1:29791"
export WANDB_HTTPS_PROXY="http://127.0.0.1:29791"
export WANDB_BASE_URL="https://api.wandb.ai"
export WANDB_MODE="online"
export WANDB_DIR="${RUN_DIR}"
export WANDB_NAME="${RUN_NAME}"

mkdir -p "$RAY_TMPDIR" "$TMPDIR"
chmod 700 "$RAY_TMPDIR"

for p in 29671 29672 29673 29674; do
  curl -sf --max-time 5 "http://127.0.0.1:${p}/health" >/dev/null || {
    echo "[FATAL] webshop_server_v2 port $p unhealthy" >&2
    exit 1
  }
done
curl -sf --max-time 5 "${EDGE_EMBED_URL}/health" >/dev/null || {
  echo "[FATAL] embedding server :29700 unhealthy" >&2
  exit 1
}
curl -sf --max-time 10 "http://127.0.0.1:29663/healthz" >/dev/null || {
  echo "[FATAL] reflector gateway :29663/healthz unhealthy" >&2
  exit 1
}

cd "$REPO_DIR"

python3 - "$DATA_DIR" 16 128 <<'PY'
import os, sys
import datasets

out_dir, n_train, n_val = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
os.makedirs(out_dir, exist_ok=True)
for split, fname, n in (("train", "train.parquet", n_train), ("test", "test.parquet", n_val)):
    rows = [
        {
            "data_source": "text",
            "prompt": [{"role": "user", "content": ""}],
            "ability": "agent",
            "extra_info": {"split": split, "index": idx},
        }
        for idx in range(n)
    ]
    datasets.Dataset.from_list(rows).to_parquet(os.path.join(out_dir, fname))
print(f"[prepare-offline] wrote {n_train} train + {n_val} val rows to {out_dir}")
PY

exec python3 -m verl.trainer.main_ppo \
  +ray_init.dashboard_port=8266 \
  algorithm.adv_estimator=grpo \
  data.train_files="${DATA_DIR}/train.parquet" \
  data.val_files="${DATA_DIR}/test.parquet" \
  data.train_batch_size=16 \
  data.val_batch_size=128 \
  data.max_prompt_length=4096 \
  data.max_response_length=512 \
  data.filter_overlong_prompts=True \
  data.truncation=left \
  data.return_raw_chat=True \
  actor_rollout_ref.model.path=/home/zehao/GlobalRAG/model/Qwen2.5-7B-Instruct \
  actor_rollout_ref.model.init_seed=0 \
  actor_rollout_ref.model.lora_rank=64 \
  actor_rollout_ref.model.lora_alpha=128 \
  'actor_rollout_ref.model.target_modules=[q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj]' \
  actor_rollout_ref.model.lora_adapter_dtype=fp32 \
  actor_rollout_ref.model.use_remove_padding=True \
  actor_rollout_ref.model.use_liger=True \
  actor_rollout_ref.model.enable_gradient_checkpointing=True \
  'actor_rollout_ref.actor.checkpoint.contents=[lora_adapter]' \
  actor_rollout_ref.actor.optim.lr=2e-5 \
  actor_rollout_ref.actor.optim.warmup_style=constant \
  actor_rollout_ref.actor.optim.lr_warmup_steps=-1 \
  actor_rollout_ref.actor.optim.lr_warmup_steps_ratio=0.1 \
  actor_rollout_ref.actor.ppo_mini_batch_size=128 \
  actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=1 \
  actor_rollout_ref.actor.use_dynamic_bsz=True \
  actor_rollout_ref.actor.ppo_max_token_len_per_gpu=4608 \
  actor_rollout_ref.actor.response_only_logits=True \
  actor_rollout_ref.actor.entropy_coeff=0 \
  actor_rollout_ref.actor.use_kl_loss=True \
  actor_rollout_ref.actor.kl_loss_coef=0.001 \
  actor_rollout_ref.actor.kl_loss_type=low_var_kl \
  actor_rollout_ref.actor.fsdp_config.fsdp_size=4 \
  actor_rollout_ref.actor.fsdp_config.model_dtype=bfloat16 \
  actor_rollout_ref.actor.fsdp_config.param_offload=True \
  actor_rollout_ref.actor.fsdp_config.optimizer_offload=True \
  actor_rollout_ref.ref.fsdp_config.param_offload=True \
  actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=2 \
  actor_rollout_ref.ref.log_prob_use_dynamic_bsz=True \
  actor_rollout_ref.ref.log_prob_max_token_len_per_gpu=32768 \
  actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=2 \
  actor_rollout_ref.rollout.log_prob_use_dynamic_bsz=True \
  actor_rollout_ref.rollout.log_prob_max_token_len_per_gpu=32768 \
  actor_rollout_ref.rollout.tensor_model_parallel_size=2 \
  actor_rollout_ref.rollout.name=vllm \
  actor_rollout_ref.rollout.load_format=safetensors \
  actor_rollout_ref.rollout.layered_summon=True \
  actor_rollout_ref.rollout.gpu_memory_utilization=0.62 \
  actor_rollout_ref.rollout.enable_chunked_prefill=True \
  actor_rollout_ref.rollout.max_num_batched_tokens=4608 \
  actor_rollout_ref.rollout.enforce_eager=False \
  actor_rollout_ref.rollout.free_cache_engine=True \
  actor_rollout_ref.rollout.val_kwargs.temperature=0.4 \
  actor_rollout_ref.rollout.val_kwargs.do_sample=True \
  actor_rollout_ref.actor.use_invalid_action_penalty=True \
  actor_rollout_ref.actor.invalid_action_penalty_coef=0.1 \
  actor_rollout_ref.actor.edge_distillation.enable=True \
  actor_rollout_ref.actor.edge_distillation.token_selection=teacher_topk \
  actor_rollout_ref.actor.edge_distillation.top_k=20 \
  actor_rollout_ref.actor.edge_distillation.coef=0.20 \
  actor_rollout_ref.actor.edge_distillation.token_kl_clip=2.0 \
  actor_rollout_ref.actor.edge_distillation.path_tier=2 \
  actor_rollout_ref.actor.edge_distillation.normalization=active_kd_tokens \
  actor_rollout_ref.actor.success_sft.enable=True \
  actor_rollout_ref.actor.success_sft.coef=0.05 \
  actor_rollout_ref.actor.success_sft.experience_only=False \
  algorithm.use_kl_in_reward=False \
  env.env_name=Webshop \
  env.webshop.use_small=True \
  env.webshop.human_goals=False \
  env.seed=0 \
  env.max_steps=15 \
  env.history_length=2 \
  env.rollout.n=1 \
  env.use_experience_memory=True \
  env.experience_memory.retrieval_mode=embedding \
  env.experience_memory.embedding_model_path=/home/zehao/Qwen3-Embedding-0.6B \
  env.experience_memory.load_initial_experiences=False \
  env.experience_memory.inject_memory_in_val=False \
  env.experience_memory.similarity_threshold=0.35 \
  env.experience_memory.step_similarity_threshold=0.35 \
  env.experience_memory.top_k=6 \
  env.experience_memory.task_specific_top_k=6 \
  env.experience_memory.enable_experience_evolution=True \
  env.experience_memory.enable_dynamic_management=True \
  env.experience_memory.update_frequency=5 \
  env.experience_memory.max_new_experiences=6 \
  env.experience_memory.max_new_task_experiences=2 \
  env.experience_memory.max_new_step_experiences=4 \
  env.experience_memory.max_completion_tokens=4096 \
  env.experience_memory.experience_update_base_url="${EXPERIENCE_UPDATE_BASE_URL}" \
  env.experience_memory.experience_update_model="${EXPERIENCE_UPDATE_MODEL}" \
  env.experience_memory.management.retrieval_alpha=0.5 \
  env.experience_memory.management.retrieval_ucb_c=0.15 \
  env.experience_memory.management.eviction_utility_threshold=null \
  env.experience_memory.management.eviction_min_exposures=10 \
  env.experience_memory.management.replace_min_exposures=15 \
  env.experience_memory.management.eviction_negative_windows=4 \
  env.experience_memory.management.eviction_logic=or \
  env.experience_memory.management.eviction_protect_recent_steps=15 \
  env.experience_memory.management.eviction_max_task_experiences=200 \
  env.experience_memory.management.eviction_max_step_experiences=200 \
  env.tree_experience.enable=True \
  env.tree_experience.mode=webshop_phase \
  'env.tree_experience.webshop_server_urls=[http://127.0.0.1:29671,http://127.0.0.1:29672,http://127.0.0.1:29673,http://127.0.0.1:29674]' \
  env.tree_experience.webshop_reward_mode=binary \
  env.tree_experience.sft_reward_threshold=0.0 \
  env.tree_experience.opsd_min_delta=0.0 \
  env.tree_experience.opsd_min_right_value=0.0 \
  env.tree_experience.conditional_natural.enable=True \
  env.tree_experience.conditional_natural.natural_rollouts=4 \
  env.tree_experience.conditional_natural.max_trigger_pass=3 \
  env.tree_experience.max_leaves_per_question=16 \
  env.tree_experience.max_fork_depth=4 \
  env.tree_experience.allow_noexp_fork=True \
  env.tree_experience.task_top_k=6 \
  env.tree_experience.step_top_k=6 \
  env.tree_experience.task_inject_k=1 \
  env.tree_experience.step_inject_k=1 \
  env.tree_experience.opsd_max_steps_per_phase=0 \
  env.tree_experience.opsd_skip_phase1=False \
  env.tree_experience.sft_length_normalize=True \
  env.tree_experience.sft_difficulty_weighting=True \
  env.tree_experience.utility_update_interval=5 \
  env.tree_experience.utility_ema_beta=0.15 \
  env.tree_experience.utility_ema_min_full_samples=5 \
  env.tree_experience.protect_recent_steps=15 \
  env.tree_experience.reflector_include_positive_rescues=True \
  env.tree_experience.reflector_zero_success_quota=0 \
  env.tree_experience.dedup_shared_prefix=True \
  env.tree_experience.dedup_batching=node_mixed \
  env.tree_experience.dedup_max_minibatches=0 \
  env.tree_experience.dedup_expanded_batch_size=128 \
  env.tree_experience.consolidate_kd_first_mb=True \
  trainer.critic_warmup=0 \
  'trainer.logger=[console,wandb]' \
  trainer.project_name=tree-edge-webshop \
  trainer.experiment_name="${RUN_NAME}" \
  trainer.default_local_dir="${RUN_DIR}/checkpoints" \
  trainer.n_gpus_per_node=4 \
  trainer.nnodes=1 \
  trainer.save_freq=5 \
  trainer.test_freq=10 \
  trainer.total_epochs=150 \
  trainer.val_before_train=False \
  "$@"

