#!/usr/bin/env bash
# Ready-to-run ALFWorld Phase-Tree 1.5B LoRA training launcher (T079-v2 faithful extension).
# Locked user decisions & calibrated defaults (all overridable via env vars or extra Hydra args):
#   - Batch size: 16 (strictly aligned with verl-agent / GiGPO / EDGE, 2 GPUs)
#   - Natural probing: 4 plain rollouts, trigger tree when pass <= 3
#   - Natural Phase-Tree depth: max_fork_depth=4, max_leaves_per_question=16 (recursive quota;
#     2-phase tasks stay <=4 leaves, 3-phase tasks <=8 leaves, 4-phase pick_two can reach D4)
#   - Experience scope: Task experience (T) persists across ENTIRE trajectory;
#     Step experience (S) persists across ENTIRE current phase (replaced on next milestone)
#   - Calibrated retrieval (Qwen3-Embedding-0.6B via shared service :29700):
#     Task >= 0.35, Step >= 0.35, no Top-2K cap, UCB (alpha=0.5, c=0.15), task_inject_k=1, step_inject_k=1
#   - Unified bank evolution: beta=0.15, ema_min_full=5, dual-track scale-free eviction
#     (W=50 upper_2se<0 OR u<0 & 4 active neg windows), min_exposures=10, protect_recent_steps=15, max=200/200
#   - Full-Phase OPSD (uniform across D1..D4, no D1 skip): token_selection=teacher_topk, top_k=20,
#     coef=0.20, normalization=active_kd_tokens, opsd_max_steps_per_phase=0, opsd_skip_phase1=False, token_kl_clip=2.0
#   - Success-SFT: coef=0.05, experience-stripped + length-normalized + difficulty-weighted
#   - Optimization: constant LR after 10% warmup, KL anchor 0.001,
#     entropy_coeff=0, use_dynamic_bsz=True, response_only_logits=True
set -euo pipefail

export PATH="/home/zehao/.conda/envs/tree-edge-alfworld/bin:$PATH"
export CC="${CC:-/home/zehao/.conda/envs/tree-edge-alfworld/bin/gcc}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-2,3}"
export VERL_DIST_BACKEND=gloo
export VERL_MAX_NVML_DEVICES=4
export GLOO_SOCKET_IFNAME=lo
export VLLM_ENABLE_V1_MULTIPROCESSING=0
export TRITON_LIBCUDA_PATH=/usr/lib/x86_64-linux-gnu
export T79_NO_SHARD_FLAT_LORA=1
export TOKENIZERS_PARALLELISM=true
export T79_CPU_SHARD_ACTOR=1
export T063_REFLECTOR_AUDIT="${T063_REFLECTOR_AUDIT:-1}"
export T75_ACTOR_ENTROPY_INTERVAL="${T75_ACTOR_ENTROPY_INTERVAL:-5}"
export ENABLE_GRADIENT_DIAGNOSTICS="${ENABLE_GRADIENT_DIAGNOSTICS:-1}"
export GRADIENT_DIAGNOSTIC_STEPS="${GRADIENT_DIAGNOSTIC_STEPS:-1,6,7,10,15,20,30,50,100,150}"
export GRADIENT_DIAGNOSTIC_FULL_MB0="${GRADIENT_DIAGNOSTIC_FULL_MB0:-1}"
export ALFWORLD_DATA="${ALFWORLD_DATA:-/home/zehao/.cache/alfworld}"
export ALFWORLD_SERVER_URLS="${ALFWORLD_SERVER_URLS:-http://127.0.0.1:29801,http://127.0.0.1:29802,http://127.0.0.1:29803,http://127.0.0.1:29804}"
export EDGE_EMBED_URL="${EDGE_EMBED_URL:-http://127.0.0.1:29700}"
export EDGE_REFLECTOR_PROMPT="${EDGE_REFLECTOR_PROMPT:-alfworld_v3}"

# Load Reflector API credentials (gateway on 251 via localhost SSH tunnel) and fail fast if unset.
REFLECTOR_ENV_FILE="${REFLECTOR_ENV_FILE:-$HOME/.edge_reflector.env}"
if [[ -f "$REFLECTOR_ENV_FILE" ]]; then
    set -a
    # shellcheck disable=SC1090
    source "$REFLECTOR_ENV_FILE"
    set +a
fi
: "${EXPERIENCE_UPDATE_BASE_URL:?EXPERIENCE_UPDATE_BASE_URL must be set (check $REFLECTOR_ENV_FILE)}"
: "${EXPERIENCE_UPDATE_MODEL:?EXPERIENCE_UPDATE_MODEL must be set (check $REFLECTOR_ENV_FILE)}"
: "${EXPERIENCE_UPDATE_API_KEY:?EXPERIENCE_UPDATE_API_KEY must be set (check $REFLECTOR_ENV_FILE)}"

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd -P)"
RUN_NAME="${RUN_NAME:-alfworld-phase-tree-1.5b-pilot}"
RUN_DIR="${RUN_DIR:-/home/zehao/echo-collab/T079/${RUN_NAME}}"
TRAIN_BATCH_SIZE="${TRAIN_BATCH_SIZE:-16}"
VAL_BATCH_SIZE="${VAL_BATCH_SIZE:-134}"
EVAL_DATASET="${EVAL_DATASET:-eval_out_of_distribution}"
N_GPUS="${N_GPUS:-2}"
TOTAL_EPOCHS="${TOTAL_EPOCHS:-30}"
LR="${LR:-2e-5}"
DATA_DIR="${DATA_DIR:-$HOME/data/verl-agent/${RUN_NAME}/text}"
RUN_HASH="$(printf '%s' "$RUN_NAME" | sha1sum | cut -c1-8)"

export TMPDIR="/tmp/alf-${RUN_HASH}"
export RAY_TMPDIR="/dev/shm/alf-${RUN_HASH}"
mkdir -p "$RAY_TMPDIR" "$TMPDIR" "$RUN_DIR" "$DATA_DIR" "${RUN_DIR}/vllm_cache" "${RUN_DIR}/pyguard"
chmod 700 "$RAY_TMPDIR"
export VLLM_CACHE_ROOT="${RUN_DIR}/vllm_cache"
export TREE_EDGE_METRICS_JSONL="${TREE_EDGE_METRICS_JSONL:-${RUN_DIR}/step_metrics.jsonl}"
cat << 'PYGUARD' > "${RUN_DIR}/pyguard/sitecustomize.py"
import importlib
import os

limit = int(os.environ.get("VERL_MAX_NVML_DEVICES", "4"))

def guarded_handle(original):
    def get(index):
        if not 0 <= int(index) < limit:
            raise ValueError("Physical GPU index outside this job's NVML range")
        return original(index)
    return get

for name in ("pynvml", "vllm.third_party.pynvml"):
    try:
        nvml = importlib.import_module(name)
    except ModuleNotFoundError:
        continue
    for fn in ("nvmlDeviceGetCount", "nvmlDeviceGetCount_v2"):
        if hasattr(nvml, fn):
            setattr(nvml, fn, lambda: limit)
    for fn in ("nvmlDeviceGetHandleByIndex", "nvmlDeviceGetHandleByIndex_v2"):
        if hasattr(nvml, fn):
            setattr(nvml, fn, guarded_handle(getattr(nvml, fn)))
PYGUARD
export PYTHONPATH="${RUN_DIR}/pyguard:${REPO_ROOT}${PYTHONPATH:+:$PYTHONPATH}"

unset RAY_ADDRESS http_proxy https_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY all_proxy

# Preflight health checks for shared embedding service & ALFWorld server pool
if [[ "${SKIP_PREFLIGHT:-0}" != "1" ]]; then
    curl -sf --max-time 5 "${EDGE_EMBED_URL}/health" >/dev/null || {
        echo "[FATAL] Embedding server unreachable at ${EDGE_EMBED_URL}/health" >&2
        exit 1
    }
    IFS=',' read -ra _ALF_URLS <<< "$ALFWORLD_SERVER_URLS"
    for _u in "${_ALF_URLS[@]}"; do
        curl -sf --max-time 5 "${_u}/health" >/dev/null || {
            echo "[FATAL] ALFWorld server unreachable at ${_u}/health (run start_alfworld_pool.sh first)" >&2
            exit 1
        }
    done
fi

cd "$REPO_ROOT"
python3 - "$REPO_ROOT" <<'PYROOT'
from importlib.util import find_spec
from pathlib import Path
import sys
root = Path(sys.argv[1]).resolve()
for name in ("agent_system.tree.core", "agent_system.tree.alfworld_phase_runner", "agent_system.memory.alfworld_reflector_v3"):
    actual = Path(find_spec(name).origin).resolve()
    if actual != root.joinpath(*name.split(".")).with_suffix(".py"):
        raise SystemExit(f"Wrong module source for {name}: {actual}")
    print(f"[module] {name} = {actual}")
PYROOT

# Generate offline text-mode index parquets matching examples/data_preprocess/prepare.py schema
# (zero Hugging Face network dependency; train_data_size=TRAIN_BATCH_SIZE -> 1 step per epoch).
python3 - "$DATA_DIR" "$TRAIN_BATCH_SIZE" "$VAL_BATCH_SIZE" <<'PY'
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

python3 -m verl.trainer.main_ppo \
    +ray_init.dashboard_port="${RAY_DASHBOARD_PORT:-8265}" \
    algorithm.adv_estimator=grpo \
    data.train_files="$DATA_DIR/train.parquet" \
    data.val_files="$DATA_DIR/test.parquet" \
    data.train_batch_size="$TRAIN_BATCH_SIZE" \
    data.val_batch_size="$VAL_BATCH_SIZE" \
    data.max_prompt_length=2048 \
    data.max_response_length=512 \
    data.filter_overlong_prompts=True \
    data.truncation='left' \
    data.return_raw_chat=True \
    actor_rollout_ref.model.path=/home/zehao/model/Qwen2.5-1.5B-Instruct \
    actor_rollout_ref.model.init_seed=0 \
    actor_rollout_ref.model.lora_rank=64 \
    actor_rollout_ref.model.lora_alpha=128 \
    'actor_rollout_ref.model.target_modules=[q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj]' \
    actor_rollout_ref.model.lora_adapter_dtype=fp32 \
    actor_rollout_ref.model.use_remove_padding=True \
    actor_rollout_ref.model.use_liger=True \
    actor_rollout_ref.model.enable_gradient_checkpointing=True \
    actor_rollout_ref.actor.checkpoint.contents='[lora_adapter]' \
    actor_rollout_ref.actor.optim.lr="$LR" \
    actor_rollout_ref.actor.optim.warmup_style=constant \
    actor_rollout_ref.actor.optim.lr_warmup_steps=-1 \
    actor_rollout_ref.actor.optim.lr_warmup_steps_ratio=0.1 \
    actor_rollout_ref.actor.ppo_mini_batch_size=128 \
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=4 \
    actor_rollout_ref.actor.use_dynamic_bsz=True \
    actor_rollout_ref.actor.ppo_max_token_len_per_gpu=12288 \
    actor_rollout_ref.actor.response_only_logits=True \
    actor_rollout_ref.actor.entropy_coeff=0 \
    actor_rollout_ref.actor.use_kl_loss=True \
    actor_rollout_ref.actor.kl_loss_coef=0.001 \
    actor_rollout_ref.actor.kl_loss_type=low_var_kl \
    actor_rollout_ref.actor.fsdp_config.fsdp_size=1 \
    actor_rollout_ref.actor.fsdp_config.model_dtype=bfloat16 \
    actor_rollout_ref.actor.fsdp_config.param_offload=False \
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=False \
    actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=4 \
    actor_rollout_ref.ref.log_prob_max_token_len_per_gpu=32768 \
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=4 \
    actor_rollout_ref.rollout.log_prob_max_token_len_per_gpu=32768 \
    actor_rollout_ref.rollout.tensor_model_parallel_size=1 \
    actor_rollout_ref.rollout.name=vllm \
    actor_rollout_ref.rollout.load_format=safetensors \
    actor_rollout_ref.rollout.gpu_memory_utilization=0.55 \
    actor_rollout_ref.rollout.enable_chunked_prefill=False \
    actor_rollout_ref.rollout.enforce_eager="${ENFORCE_EAGER:-False}" \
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
    env.env_name=alfworld/AlfredTWEnv \
    env.alfworld.eval_dataset="$EVAL_DATASET" \
    env.seed=0 \
    env.max_steps=50 \
    env.history_length=2 \
    env.rollout.n=1 \
    env.use_experience_memory=True \
    env.experience_memory.retrieval_mode=embedding \
    env.experience_memory.embedding_model_path=/home/zehao/echo-collab/T065/Qwen3-Embedding-0.6B \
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
    "env.experience_memory.experience_update_base_url='${EXPERIENCE_UPDATE_BASE_URL}'" \
    env.experience_memory.experience_update_model="$EXPERIENCE_UPDATE_MODEL" \
    env.experience_memory.management.retrieval_alpha=0.5 \
    env.experience_memory.management.retrieval_ucb_c=0.15 \
    env.experience_memory.management.eviction_utility_threshold=null \
    env.experience_memory.management.eviction_min_exposures=10 \
    env.experience_memory.management.replace_min_exposures=${REPLACE_MIN_EXPOSURES:-15} \
    env.experience_memory.management.eviction_negative_windows=4 \
    env.experience_memory.management.eviction_logic=or \
    env.experience_memory.management.eviction_protect_recent_steps=15 \
    env.experience_memory.management.eviction_max_task_experiences=200 \
    env.experience_memory.management.eviction_max_step_experiences=200 \
    env.tree_experience.enable=True \
    env.tree_experience.mode=alfworld_phase \
    "env.tree_experience.alfworld_server_urls=[${ALFWORLD_SERVER_URLS}]" \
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
    env.tree_experience.branch_return_gamma=1.0 \
    env.tree_experience.utility_update_interval=5 \
    env.tree_experience.utility_ema_beta=0.15 \
    env.tree_experience.utility_ema_min_full_samples=5 \
    env.tree_experience.protect_recent_steps=15 \
    env.tree_experience.reflector_include_positive_rescues=True \
    env.tree_experience.reflector_zero_success_quota=0 \
    env.tree_experience.dedup_shared_prefix=True \
    env.tree_experience.dedup_batching=node_mixed \
    env.tree_experience.dedup_max_minibatches=0 \
    env.tree_experience.dedup_expanded_batch_size=512 \
    env.tree_experience.consolidate_kd_first_mb=True \
    trainer.critic_warmup=0 \
    trainer.logger='[console,wandb]' \
    trainer.project_name='tree-edge-alfworld' \
    trainer.experiment_name="$RUN_NAME" \
    trainer.default_local_dir="$RUN_DIR/checkpoints" \
    trainer.n_gpus_per_node="$N_GPUS" \
    trainer.nnodes=1 \
    trainer.save_freq=10 \
    trainer.test_freq=10 \
    trainer.total_epochs="$TOTAL_EPOCHS" \
    trainer.val_before_train="${VAL_BEFORE_TRAIN:-False}" \
    "$@"
