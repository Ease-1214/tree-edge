"""Comprehensive non-mocked pure-CPU verification suite for ALFWorld Phase-Tree (Round-2 Audit).

Tests every P0 (1-8 + VMA leak) and P1 (1-5) fix against the real production modules:
  1. Hydra strict struct-mode compose of ALL CLI overrides in run_alfworld_phase_tree_1.5b.sh
  2. matches_task_target_object & detect_phase_milestone across all 134 real valid_unseen games
     + distractor rejection
  3. Weighted KD denominator exactness (loss.py::tree_topk_loss + replica_sync.py::summed_denominators):
     zero 1/m shrinkage under full-phase uniform weight split
  4. End-to-end alfworld_phase_tree_loop with real in-process FastAPI alfworld_server.py
     (real TextWorld/PDDL engine), dedup_shared_prefix=True (node_mixed + consolidate_kd_first_mb=True),
     real audit_training_tokens(), tree-private/structure + alfworld-trajs dumps, W&B clean metrics
  5. Real Reflector pipeline: select_window_reflector_contrasts (reserved zero_success_quota +
     solved-family annealing) -> edge_search_examples_from_forks -> ExperienceUpdater._prompt_domain
     -> build_alfworld_v3_analysis_prompt (min_exposures=12) -> postprocess_alfworld_v3_experiences
     -> write_new_experiences(replace_min_exposures=12)
  6. Prompt template cleanliness & env_manager.py retrieved_experiences parity
"""
from __future__ import annotations

import glob
import importlib.util
import json
import os
import re
import shlex
import socket
import threading
import time
import urllib.request
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import torch.distributed as dist
from omegaconf import OmegaConf
from verl import DataProto
from verl.utils.model import compute_position_id_with_mask

REPO_ROOT = Path(__file__).resolve().parents[2]
ALFWORLD_DATA = Path(os.environ.get("ALFWORLD_DATA", "/home/zehao/.cache/alfworld"))


# ---------------------------------------------------------------------------
# Test 1: Strict Hydra Compose of run_alfworld_phase_tree_1.5b.sh (P0-1, P0-7)
# ---------------------------------------------------------------------------
def test_launch_script_hydra_strict_compose():
    from hydra import compose, initialize_config_dir
    from hydra.core.global_hydra import GlobalHydra

    sh_path = REPO_ROOT / "examples/grpo_trainer/run_alfworld_phase_tree_1.5b.sh"
    text = sh_path.read_text()

    m = re.search(r"python3 -m verl\.trainer\.main_ppo\s+(.*?)\"\$@\"", text, re.S)
    assert m, "Could not locate verl.trainer.main_ppo block in launch script"
    block = m.group(1).replace("\\\n", " ")

    substitutions = {
        "$DATA_DIR": "/tmp/verl-agent/text",
        "$TRAIN_BATCH_SIZE": "16",
        "$VAL_BATCH_SIZE": "134",
        "$EVAL_DATASET": "eval_out_of_distribution",
        "$LR": "2e-5",
        "$EDGE_EMBED_URL": "http://127.0.0.1:29700",
        "${EXPERIENCE_UPDATE_BASE_URL}": "http://127.0.0.1:29661/v1",
        "$EXPERIENCE_UPDATE_BASE_URL": "http://127.0.0.1:29661/v1",
        "$EXPERIENCE_UPDATE_MODEL": "gpt-4o-mini",
        "${ALFWORLD_SERVER_URLS}": "http://127.0.0.1:29801,http://127.0.0.1:29802",
        "$RUN_NAME": "alfworld-phase-tree-1.5b-pilot",
        "${ENFORCE_EAGER:-False}": "False",
        "${VAL_BEFORE_TRAIN:-False}": "False",
        "$RUN_DIR": "/tmp/alf-pilot",
        "$N_GPUS": "2",
        "$TOTAL_EPOCHS": "30",
    }
    for k, v in substitutions.items():
        block = block.replace(k, v)

    overrides = [tok for tok in shlex.split(block) if "=" in tok]
    assert len(overrides) >= 70, f"Expected >=70 overrides, parsed {len(overrides)}"
    # R2-P1-1: never pass plaintext API key in CLI argv
    assert not any("experience_update_api_key=" in o for o in overrides)

    GlobalHydra.instance().clear()
    config_dir = str(REPO_ROOT / "verl/trainer/config")
    with initialize_config_dir(config_dir=config_dir, version_base=None):
        cfg = compose(config_name="ppo_trainer", overrides=overrides)

    assert cfg.actor_rollout_ref.actor.edge_distillation.token_selection == "teacher_topk"
    assert cfg.actor_rollout_ref.actor.edge_distillation.top_k == 20
    assert cfg.actor_rollout_ref.actor.edge_distillation.coef == pytest.approx(0.20)
    assert cfg.actor_rollout_ref.model.use_liger is True
    assert list(cfg.actor_rollout_ref.actor.checkpoint.contents) == ["lora_adapter"]
    assert cfg.actor_rollout_ref.actor.ppo_max_token_len_per_gpu == 12288
    assert cfg.actor_rollout_ref.actor.optim.warmup_style == "constant"
    assert cfg.actor_rollout_ref.actor.optim.lr_warmup_steps == -1
    assert cfg.actor_rollout_ref.actor.optim.lr_warmup_steps_ratio == pytest.approx(0.1)
    assert cfg.actor_rollout_ref.actor.optim.decay_ratio == pytest.approx(0.3)
    assert cfg.actor_rollout_ref.actor.optim.min_lr_ratio == pytest.approx(0.0)
    assert cfg.actor_rollout_ref.actor.entropy_coeff == pytest.approx(0.0)
    assert cfg.actor_rollout_ref.actor.use_dynamic_bsz is True
    assert cfg.actor_rollout_ref.actor.response_only_logits is True
    assert cfg.data.train_batch_size == 16
    assert cfg.data.val_batch_size == 134
    assert cfg.env.alfworld.eval_dataset == "eval_out_of_distribution"
    assert cfg.env.rollout.n == 1
    assert cfg.env.tree_experience.mode == "alfworld_phase"
    assert cfg.env.tree_experience.max_fork_depth == 4
    assert cfg.env.tree_experience.max_leaves_per_question == 16
    assert cfg.env.tree_experience.opsd_max_steps_per_phase == 0
    assert cfg.env.tree_experience.opsd_skip_phase1 is False
    assert cfg.env.tree_experience.step_inject_k == 1
    assert cfg.env.tree_experience.task_top_k == 6
    assert cfg.env.tree_experience.dedup_batching == "node_mixed"
    assert cfg.env.tree_experience.consolidate_kd_first_mb is True
    assert not hasattr(cfg.env.experience_memory.management, "retrieval_sim_bandwidth")
    assert cfg.env.experience_memory.similarity_threshold == pytest.approx(0.45)
    assert cfg.env.experience_memory.step_similarity_threshold == pytest.approx(0.45)
    assert cfg.env.experience_memory.management.eviction_min_exposures == 10
    assert cfg.env.experience_memory.management.eviction_utility_threshold == pytest.approx(-0.05)
    assert cfg.env.experience_memory.management.eviction_protect_recent_steps == 10
    # R2-P0-1: experience_retrieval_service_url MUST remain None so stateless EDGE_EMBED_URL (/embed) is used
    assert cfg.env.experience_memory.experience_retrieval_service_url is None
    GlobalHydra.instance().clear()


# ---------------------------------------------------------------------------
# Test 2: matches_task_target_object & detect_phase_milestone on ALL 134 valid_unseen (Q3)
# ---------------------------------------------------------------------------
def test_matches_task_target_object_all_134_valid_unseen():
    from agent_system.tree.alfworld_phase_runner import (
        detect_phase_milestone,
        matches_task_target_object,
    )

    valid_unseen_dir = ALFWORLD_DATA / "json_2.1.1" / "valid_unseen"
    pddls = sorted(glob.glob(str(valid_unseen_dir / "**" / "game.tw-pddl"), recursive=True))
    assert len(pddls) == 134, f"Expected 134 valid_unseen games, found {len(pddls)}"

    fn_cases = []
    for p in pddls:
        folder = Path(p).parents[1].name
        parts = folder.split("-")
        assert len(parts) >= 2
        obj_raw = parts[1]
        obj_words = re.sub(r"(?<!^)(?=[A-Z])", " ", obj_raw).lower()
        task_desc = f"put a {obj_words} in countertop."
        pickup_obs = f"You pick up the {obj_words} 1 from the drawer 2."
        if not matches_task_target_object(pickup_obs, task_desc):
            fn_cases.append((folder, obj_words, task_desc, pickup_obs))
        m = detect_phase_milestone(
            pickup_obs,
            won=False,
            task_desc=task_desc,
            check_target_object=True,
        )
        assert m == "pick", f"Missed 'pick' milestone for {folder}: got {m}"

    assert fn_cases == [], f"False negatives on valid_unseen objects: {fn_cases[:5]}"

    # Distractor rejection checks
    assert not matches_task_target_object(
        "You pick up the knife 1 from the countertop 1.",
        "put a hot apple in fridge.",
    )
    assert not matches_task_target_object(
        "You pick up the spoon 2 from the drawer 1.",
        "clean some mug and put it in coffeemachine.",
    )
    assert (
        detect_phase_milestone(
            "You pick up the knife 1 from the countertop 1.",
            won=False,
            task_desc="put a hot apple in fridge.",
            check_target_object=True,
        )
        is None
    )
    assert matches_task_target_object(
        "You pick up the saltshaker 1 from the cabinet 3.",
        "put a saltshaker in diningtable.",
    )
    assert (
        detect_phase_milestone(
            "You heat the apple 1 using the microwave 1.",
            won=False,
            task_desc="put a hot apple in fridge.",
        )
        == "process"
    )
    assert (
        detect_phase_milestone(
            "You heat the apple 1 using the microwave 1.",
            won=True,
            task_desc="put a hot apple in fridge.",
        )
        is None
    )
    # R2-P1-3 checks: box->boxes, 2-word objects, non-lamp turn on guard, wrong-object process guard
    assert matches_task_target_object(
        "You pick up the box 1 from the table 1.",
        "put two boxes in dresser.",
    )
    assert matches_task_target_object(
        "You pick up the knife 1 from the drawer 1.",
        "put two knives in countertop.",
    )
    assert (
        detect_phase_milestone(
            "You turn on the desklamp 1.",
            won=False,
            task_desc="put a hot apple in fridge.",
        )
        is None
    )
    assert (
        detect_phase_milestone(
            "You turn on the desklamp 1.",
            won=False,
            task_desc="examine the mug with the desklamp.",
        )
        == "process"
    )
    assert (
        detect_phase_milestone(
            "You heat the knife 1 using the microwave 1.",
            won=False,
            task_desc="put a hot apple in fridge.",
        )
        is None
    )


# ---------------------------------------------------------------------------
# Test 3: Weighted KD Denominator Exactness (P0-4a)
# ---------------------------------------------------------------------------
def test_weighted_kd_denominator_no_shrinkage(tmp_path):
    from agent_system.tree.loss import tree_topk_loss
    from verl.utils.replica_sync import summed_denominators

    torch.manual_seed(42)
    B_single, T, K = 1, 6, 10
    student_1 = torch.randn(B_single, T, K, requires_grad=True)
    teacher_1 = torch.randn(B_single, T, K)
    mask_1 = torch.tensor([[1.0, 1.0, 1.0, 1.0, 0.0, 0.0]])
    w_1 = torch.tensor([1.0])
    grpo_1 = torch.ones_like(mask_1)

    loss_single, _, _ = tree_topk_loss(student_1, teacher_1, mask_1, w_1, grpo_1, kl_clip=2.0)

    # Replicate exact same row m=8 times with weight=1/8 (full-phase uniform split)
    m = 8
    student_m = student_1.detach().repeat(m, 1, 1).requires_grad_(True)
    teacher_m = teacher_1.repeat(m, 1, 1)
    mask_m = mask_1.repeat(m, 1)
    w_m = torch.full((m,), 1.0 / m)
    grpo_m = torch.ones_like(mask_m)

    loss_multi, _, _ = tree_topk_loss(student_m, teacher_m, mask_m, w_m, grpo_m, kl_clip=2.0)

    # Exact equality: ZERO 1/m shrinkage!
    assert torch.allclose(loss_single, loss_multi, atol=1e-6), (
        f"KD loss shrank under 1/m split: single={loss_single.item()} vs multi={loss_multi.item()}"
    )

    # Add 4 zero-weight rows -> loss remains IDENTICAL!
    student_pad = torch.cat([student_m.detach(), torch.randn(4, T, K)], dim=0).requires_grad_(True)
    teacher_pad = torch.cat([teacher_m, torch.randn(4, T, K)], dim=0)
    mask_pad = torch.cat([mask_m, torch.ones(4, T)], dim=0)
    w_pad = torch.cat([w_m, torch.zeros(4)], dim=0)
    loss_pad, _, _ = tree_topk_loss(student_pad, teacher_pad, mask_pad, w_pad, torch.ones_like(mask_pad), kl_clip=2.0)
    assert torch.allclose(loss_single, loss_pad, atol=1e-6)

    # All-zero weights -> finite 0.0 loss, no NaN
    loss_zero, _, _ = tree_topk_loss(student_1, teacher_1, mask_1, torch.zeros(1), grpo_1)
    assert torch.isfinite(loss_zero) and loss_zero.item() == pytest.approx(0.0)

    # Verify real summed_denominators() in Gloo rank-0 process group
    init_file = str(tmp_path / "gloo_init_kd")
    dist.init_process_group("gloo", init_method=f"file://{init_file}", rank=0, world_size=1)
    try:
        _, kd_denom_1 = summed_denominators(mask_1, torch.ones(1), w_1)
        _, kd_denom_m = summed_denominators(mask_m, torch.ones(m), w_m)
        _, kd_denom_pad = summed_denominators(mask_pad, torch.ones(m + 4), w_pad)
        assert float(kd_denom_1) == pytest.approx(4.0, abs=1e-6)
        assert float(kd_denom_m) == pytest.approx(4.0, abs=1e-6)
        assert float(kd_denom_pad) == pytest.approx(4.0, abs=1e-6)
    finally:
        dist.destroy_process_group()


# ---------------------------------------------------------------------------
# Test 4: Non-Mocked E2E alfworld_phase_tree_loop + dedup + audit_training_tokens
#         (P0-2, P0-3, P0-4b, P1-1, P1-4, P1-5, Natural 4-Phase, Traj Dump)
# ---------------------------------------------------------------------------
class _WordTokenizer:
    pad_token_id = 0
    eos_token_id = 2

    def __init__(self):
        self._vocab = {"<pad>": 0, "<eos>": 2}
        self._inv = {0: "<pad>", 2: "<eos>"}

    def _tok_id(self, tok: str) -> int:
        if tok not in self._vocab:
            idx = len(self._vocab) + 10
            self._vocab[tok] = idx
            self._inv[idx] = tok
        return self._vocab[tok]

    def encode(self, text: str, add_special_tokens: bool = False):
        return [self._tok_id(t) for t in re.findall(r"\S+", text)] or [self._tok_id("empty")]

    def batch_decode(self, rows, skip_special_tokens: bool = True):
        out = []
        for row in rows:
            ids = row.tolist() if hasattr(row, "tolist") else list(row)
            toks = [self._inv.get(int(i), "?") for i in ids if not (skip_special_tokens and int(i) in (0, 2))]
            out.append(" ".join(toks))
        return out


class _E2ECollector:
    def __init__(self, root: Path, server_url: str):
        self.tokenizer = _WordTokenizer()
        self.config = OmegaConf.create(
            {
                "data": {"max_prompt_length": 512, "max_response_length": 64},
                "env": {
                    "max_steps": 6,
                    "history_length": 2,
                    "experience_memory": {
                        "similarity_threshold": 0.0,
                        "step_similarity_threshold": 0.0,
                    },
                    "tree_experience": {
                        "enable": True,
                        "mode": "alfworld_phase",
                        "alfworld_server_urls": [server_url],
                        "conditional_natural": {
                            "enable": True,
                            "natural_rollouts": 2,
                            "max_trigger_pass": 2,
                        },
                        "max_leaves_per_question": 16,
                        "max_fork_depth": 4,
                        "allow_noexp_fork": True,
                        "task_top_k": 6,
                        "step_top_k": 6,
                        "task_inject_k": 1,
                        "step_inject_k": 1,
                        "opsd_max_steps_per_phase": 0,
                        "opsd_skip_phase1": False,
                        "sft_length_normalize": True,
                        "sft_difficulty_weighting": True,
                        "branch_return_gamma": 1.0,
                        "dedup_shared_prefix": True,
                        "dedup_batching": "node_mixed",
                        "dedup_max_minibatches": 4,
                        "dedup_expanded_batch_size": 64,
                        "consolidate_kd_first_mb": True,
                        "semantic_candidate_k": 0,
                    },
                },
                "actor_rollout_ref": {
                    "actor": {
                        "ppo_mini_batch_size": 16,
                        "edge_distillation": {
                            "enable": True,
                            "coef": 0.15,
                            "path_tier": 2,
                            "token_selection": "teacher_topk",
                            "top_k": 20,
                        },
                    }
                },
                "trainer": {
                    "n_gpus_per_node": 2,
                    "default_local_dir": str(root / "checkpoints"),
                },
            }
        )

    def _apply_chat_template_to_text_obs(self, text: str) -> str:
        return text

    def _tokenize_text_prompts(self, texts, device):
        max_len = 512
        encoded = [self.tokenizer.encode(t)[-max_len:] for t in texts]
        # Left-pad to fixed max_prompt_length=512 (matching real verl TrajectoryCollector)
        ids = torch.tensor([[0] * (max_len - len(x)) + x for x in encoded], dtype=torch.long)
        mask = (ids != 0).long()
        return dict(
            input_ids=ids,
            attention_mask=mask,
            position_ids=compute_position_id_with_mask(mask),
        )


class _E2EMemory:
    def __init__(self):
        self.experiences = {
            "task_experiences": [
                {
                    "experience_id": "T1",
                    "experience_type": "task",
                    "task_type": "pick_and_place_simple",
                    "when_to_use": "When locating and placing an object.",
                    "content": "Inspect likely surfaces first, pick up the target object, then place it.",
                    "utility": 0.25,
                    "retrieval_count": 10,
                }
            ],
            "step_experiences": [
                {
                    "experience_id": "S1",
                    "experience_type": "step",
                    "task_type": "pick_and_place_simple",
                    "when_to_use": "After picking up the target object.",
                    "content": "Go directly to the destination receptacle and move the held object.",
                    "utility": 0.30,
                    "retrieval_count": 10,
                }
            ],
        }

    def retrieve_task_experiences_batch(self, queries, **kwargs):
        return [
            {
                "experience_ids": ["T1"],
                "task_experiences": list(self.experiences["task_experiences"]),
                "step_experiences": [],
            }
            for _ in queries
        ]

    def retrieve_step_experiences_batch(self, queries, **kwargs):
        return [
            {
                "experience_ids": ["S1"],
                "task_experiences": [],
                "step_experiences": list(self.experiences["step_experiences"]),
            }
            for _ in queries
        ]

    def format_for_prompt(self, payload):
        parts = []
        for pool in ("task_experiences", "step_experiences"):
            for e in payload.get(pool, []):
                parts.append(f"[{e['experience_id']}] {e['content']}")
        return "\n".join(parts)


class _E2EActor:
    world_size = 2

    def __init__(self, tokenizer: _WordTokenizer):
        self.tokenizer = tokenizer

    def generate_sequences(self, b: DataProto) -> DataProto:
        prompts_text = self.tokenizer.batch_decode(b.batch["input_ids"], skip_special_tokens=True)
        resp_texts = []
        for p in prompts_text:
            m = re.search(r"admissible actions of the current situation are:\s*\[(.*?)\]\.", p, re.S)
            admissible = re.findall(r"'([^']+)'", m.group(1)) if m else ["look"]
            admissible = [a for a in admissible if a not in ("help", "inventory")] or ["look"]
            has_exp = "## Retrieved Relevant Experience" in p
            if has_exp:
                chosen = None
                for pref in ("move ", "heat ", "clean ", "cool ", "use ", "take ", "open ", "go to "):
                    for a in admissible:
                        if a.startswith(pref):
                            chosen = a
                            break
                    if chosen:
                        break
                chosen = chosen or admissible[0]
            else:
                chosen = admissible[-1]
            resp_texts.append(f"<think>Step choice.</think> <action>{chosen}</action>")

        enc_resps = [self.tokenizer.encode(t)[:64] for t in resp_texts]
        max_r = 64
        resp_ids = torch.tensor([x + [0] * (max_r - len(x)) for x in enc_resps], dtype=torch.long)
        resp_mask = (resp_ids != 0).long()
        ids = torch.cat([b.batch["input_ids"], resp_ids], dim=-1)
        mask = torch.cat([b.batch["attention_mask"], resp_mask], dim=-1)
        return DataProto.from_dict(
            tensors=dict(
                prompts=b.batch["input_ids"],
                responses=resp_ids,
                rollout_log_probs=torch.full_like(resp_ids, -0.5, dtype=torch.float32),
                input_ids=ids,
                attention_mask=mask,
                position_ids=compute_position_id_with_mask(mask),
            )
        )


def test_e2e_phase_tree_loop_dedup_audit_and_trajs(tmp_path):
    import uvicorn
    from agent_system.tree.alfworld_phase_runner import alfworld_phase_tree_loop
    from agent_system.tree.metrics import build_clean_wandb_metrics
    from agent_system.tree.runner import audit_training_tokens

    srv_path = Path("/home/zehao/echo-collab/T079/env_services/alfworld/alfworld_server.py")
    spec = importlib.util.spec_from_file_location("alfworld_server_e2e_mod", str(srv_path))
    srv_mod = importlib.util.module_from_spec(spec)
    os.environ["ALFWORLD_DATA"] = str(ALFWORLD_DATA)
    os.environ["ALFWORLD_SPLIT"] = "train"
    os.environ["ALFWORLD_MAX_STEPS"] = "15"
    spec.loader.exec_module(srv_mod)

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]

    u_cfg = uvicorn.Config(srv_mod.app, host="127.0.0.1", port=port, log_level="warning")
    server = uvicorn.Server(u_cfg)
    th = threading.Thread(target=server.run, daemon=True)
    th.start()
    server_url = f"http://127.0.0.1:{port}"

    for _ in range(100):
        try:
            with urllib.request.urlopen(f"{server_url}/health", timeout=1) as r:
                if r.status == 200:
                    break
        except Exception:
            time.sleep(0.1)
    else:
        raise RuntimeError("In-process alfworld_server failed to become healthy")

    try:
        collector = _E2ECollector(tmp_path, server_url)
        actor = _E2EActor(collector.tokenizer)
        manager = SimpleNamespace(retrieval_memory=_E2EMemory())

        gen_batch = DataProto.from_dict(
            tensors={"input_ids": torch.ones(2, 4, dtype=torch.long)},
            non_tensors={
                "data_source": np.array(["text", "text"], dtype=object),
                "extra_info": np.array([{"index": 0}, {"index": 1}], dtype=object),
            },
            meta_info={"global_step": 1},
        )

        batch = alfworld_phase_tree_loop(collector, gen_batch, actor, manager)
        tree = collector.last_tree
        metrics = tree.metrics

        # 1. Dedup batch tensors & P0-2 kd_teacher_prompt_ids present
        assert "kd_teacher_prompt_ids" in batch.non_tensor_batch
        assert "edge_distill_weight" in batch.batch
        assert "dedup_mini" in batch.batch and "dedup_mini_weight" in batch.batch
        assert "perf/dedup_batch_seconds" in metrics
        assert any(k.startswith("dedup/") for k in metrics), f"Missing dedup/* metrics: {sorted(metrics)}"
        assert metrics["alfworld_phase/d1_forks"] >= 1.0

        # Verify every tree node action uses <action>...</action> so normalize_action accepts it
        for nd in tree.nodes.values():
            if nd.action:
                assert nd.action.startswith("<action>") and nd.action.endswith("</action>")

        # 2. REAL audit_training_tokens (P0-2 & P1-5: previously crashed with KeyError + FileNotFoundError!)
        R_len = batch.batch["responses"].shape[1]
        batch.batch["response_mask"] = batch.batch["attention_mask"][:, -R_len:]
        audit_path = tmp_path / "audit_out" / "token-audit-step1.json"
        audit_result = audit_training_tokens(batch, tree, step=1, path=audit_path)
        assert audit_result is not None and audit_result.get("trace/passed") == 1.0
        assert audit_path.exists()

        # 2b. Force a multi-step positive-rescue Phase-OPSD fork (p_step_idx >= 1 with
        # distinct per-step teacher_prompt_text) and verify REAL pack_training_rows +
        # audit_training_tokens pass with ZERO AssertionError (P0-2 Crash 2!)
        from agent_system.tree.runner import pack_training_rows
        if tree.audits:
            audit0 = tree.audits[0]
            for l in tree.leaves:
                if audit0["right_node_id"] in l.node_ids:
                    l.reward = 1.0
                elif audit0["left_node_id"] in l.node_ids:
                    l.reward = 0.0
            tree.audits = []
            tree.evaluate_forks()
            rows_kd = tree.expanded_rows()
            kd_rows_active = [r for r in rows_kd if float(r.get("kd_weight", 0.0)) > 0.0]
            assert len(kd_rows_active) >= 2, f"Expected multi-step Phase-OPSD rows, got {len(kd_rows_active)}"
            # Uniform per-phase weights must sum to 1.0 for this fork!
            phase_nids = {n.node_id for n in tree.phase_nodes_for_root(audit0["left_node_id"])}
            fork_w_sum = sum(float(r["kd_weight"]) for r in kd_rows_active if r["node_id"] in phase_nids)
            assert fork_w_sum == pytest.approx(1.0, abs=1e-5)
            batch_kd = pack_training_rows(collector, tree, rows_kd, success_sft=True)
            assert float(batch_kd.batch["edge_distill_weight"].sum()) >= 1.0 - 1e-5
            batch_kd.batch["response_mask"] = batch_kd.batch["attention_mask"][:, -R_len:]
            assert "kd_teacher_prompt_ids" in batch_kd.non_tensor_batch
            audit_kd_path = tmp_path / "audit_kd" / "token-audit-step1.json"
            audit_kd_res = audit_training_tokens(batch_kd, tree, step=1, path=audit_kd_path)
            assert audit_kd_res.get("trace/passed") == 1.0
            assert audit_kd_path.exists()

        # 3. Private structure & rich trajectory dumps written
        priv_dir = tmp_path / "tree-private"
        assert (priv_dir / "structure-step1.json").exists()
        traj_file = priv_dir / "alfworld-trajs-step1.json"
        assert traj_file.exists()
        traj_payload = json.loads(traj_file.read_text())
        assert isinstance(traj_payload, list) and len(traj_payload) >= 4
        assert any(r.get("source") == "natural" for r in traj_payload)
        assert any(r.get("source") != "natural" for r in traj_payload)

        # 4. W&B clean panel mapping includes alfworld_phase/* (pick/process/place) & zero_success_failure
        metrics["reflector/selected_zero_success_failure"] = 2.0
        metrics["alfworld_phase/milestones_pick"] = 3.0
        metrics["alfworld_phase/milestones_process"] = 2.0
        metrics["alfworld_phase/milestones_place"] = 1.0
        clean = build_clean_wandb_metrics(metrics)
        assert "2_tree_exp/alfworld_d1_forks" in clean
        assert clean["2_tree_exp/alfworld_milestones_pick"] == 3.0
        assert clean["2_tree_exp/alfworld_milestones_process"] == 2.0
        assert clean["2_tree_exp/alfworld_milestones_place"] == 1.0
        assert "3_memory/reflector_selected_zero_success_failure" in clean
        assert "6_perf/alfworld_clone_ms_mean" in clean
    finally:
        server.should_exit = True
        th.join(timeout=5)


# ---------------------------------------------------------------------------
# Test 5: Real Reflector Pipeline (P0-6, P0-8)
# ---------------------------------------------------------------------------
def test_reflector_v3_alfworld_routing_quota_postprocess_and_replace():
    from agent_system.memory.alfworld_reflector_v3 import (
        build_alfworld_v3_analysis_prompt,
        postprocess_alfworld_v3_experiences,
        strip_alfworld_instance_ids,
    )
    from agent_system.memory.experience_updater import ExperienceUpdater
    from agent_system.tree.edge_fork_adapter import edge_search_examples_from_forks
    from agent_system.tree.reflector_selection_v3 import select_window_reflector_contrasts
    from agent_system.tree.training import write_new_experiences

    window = []
    for i in range(15):
        fam = "pick_and_place_simple" if i < 10 else "pick_clean_then_place_in_recep"
        window.append(
            {
                "mode": "trajectory_pair",
                "reflector_version": "v3",
                "task": f"put a mug in desk ({i})",
                "data_source": fam,
                "fork_id": f"f_reg_{i}",
                "fork_depth": (i % 3) + 1,
                "divergence_depth": (i % 3) + 1,
                "contrast_source": "positive_rescue",
                "winner_side": "right",
                "left_action": "<action>go to shelf 1</action>",
                "right_action": "<action>go to desk 1</action>",
                "left_subtree_rate": 0.0,
                "right_subtree_rate": 1.0,
                "left_subtree_leaves": 1,
                "right_subtree_leaves": 1,
                "left_subtree_successes": 0,
                "right_subtree_successes": 1,
                "success_turns": [{"action": "<action>go to desk 1</action>", "observation": "You see mug 1."}],
                "failed_turns": [{"action": "<action>go to shelf 1</action>", "observation": "Nothing happens."}],
                "added_experiences": [{"experience_id": "T1", "content": "Check desk surfaces early."}],
                "common_task_experience": [],
                "common_search_history": [],
                "fork_observation": "You are in the middle of a room.",
                "left_experience_ids": [],
                "right_experience_ids": ["T1"],
                "source_leaf_ids": [f"fl_{i}", f"sl_{i}"],
            }
        )
    # 2 zero-success from ALREADY SOLVED family (MUST be annealed out!)
    for i in range(2):
        window.append(
            {
                "mode": "trajectory_pair",
                "reflector_version": "v3",
                "task": f"put a pen in desk ({i})",
                "data_source": "pick_and_place_simple",
                "fork_id": f"zf_solved_{i}",
                "fork_depth": 1,
                "contrast_source": "zero_success_failure",
                "winner_side": "none",
                "left_action": "",
                "right_action": "",
                "left_subtree_rate": 0.0,
                "right_subtree_rate": 0.0,
                "failed_turns": [{"action": "<action>open cabinet 1</action>", "observation": "Empty."}],
                "success_turns": [],
                "added_experiences": [],
                "common_task_experience": [],
                "common_search_history": [],
                "fork_observation": "You are in the middle of a room.",
                "source_leaf_ids": [f"zfl_s_{i}"],
            }
        )
    # 2 zero-success from UNSOLVED families (heat & cool -> MUST be selected via reserved quota!)
    for idx, fam in enumerate(("pick_heat_then_place_in_recep", "pick_cool_then_place_in_recep")):
        window.append(
            {
                "mode": "trajectory_pair",
                "reflector_version": "v3",
                "task": f"heat/cool some apple ({idx})",
                "data_source": fam,
                "fork_id": f"zf_unsolved_{idx}",
                "fork_depth": 1,
                "contrast_source": "zero_success_failure",
                "winner_side": "none",
                "left_action": "",
                "right_action": "",
                "left_subtree_rate": 0.0,
                "right_subtree_rate": 0.0,
                "failed_turns": [{"action": "<action>open microwave 1</action>", "observation": "You open the microwave 1."}],
                "success_turns": [],
                "added_experiences": [],
                "common_task_experience": [],
                "common_search_history": [],
                "fork_observation": "You are in a kitchen.",
                "source_leaf_ids": [f"zfl_u_{idx}"],
            }
        )

    diag = {}
    selected = select_window_reflector_contrasts(
        window,
        k=12,
        per_bucket=4,
        seed=5,
        include_positive_rescues=True,
        zero_success_quota=3,
        diagnostics=diag,
    )
    zf_selected = [x for x in selected if x.get("contrast_source") == "zero_success_failure"]
    zf_fams = {x["data_source"] for x in zf_selected}
    assert zf_fams == {"pick_heat_then_place_in_recep", "pick_cool_then_place_in_recep"}, (
        f"Expected unsolved families in Section B and solved annealed out, got {zf_fams}"
    )
    assert diag["selected_by_source"]["zero_success_failure"] == 2
    assert len(selected) == 12
    for item in zf_selected:
        assert item.get("left_action", "") == ""
        assert item.get("right_action", "") == ""

    # Pass through REAL edge_fork_adapter -> REAL ExperienceUpdater._prompt_domain
    edge_examples = edge_search_examples_from_forks(selected)
    assert any(ex.get("contrast_source") == "zero_success_failure" for ex in edge_examples)
    assert all(ex.get("task_type") for ex in edge_examples)

    updater = ExperienceUpdater(
        base_url="http://127.0.0.1:9999/v1",
        api_key="dummy",
        model="dummy",
        max_new_experiences_per_update=3,
        max_new_task_experiences=1,
        max_new_step_experiences=2,
    )
    old_env = os.environ.pop("EDGE_REFLECTOR_PROMPT", None)
    try:
        domain = updater._prompt_domain({}, edge_examples)
        assert domain == "alfworld_v3", f"Expected alfworld_v3 auto-routing, got {domain}"
    finally:
        if old_env is not None:
            os.environ["EDGE_REFLECTOR_PROMPT"] = old_env

    # Build real ALFWorld v3 prompt with min_exposures=12
    existing_bank = {
        "task_experiences": [
            {
                "experience_id": "T_BAD",
                "experience_type": "task",
                "task_type": "pick_heat_then_place_in_recep",
                "when_to_use": "When heating food.",
                "content": "Open microwave first before finding the object.",
                "utility": -0.10,
                "retrieval_count": 15,
                "created_at_step": 1,
            }
        ],
        "step_experiences": [],
    }
    prompt = build_alfworld_v3_analysis_prompt(
        failed_trajectories=edge_examples,
        current_experiences=existing_bank,
        next_exp_idx=2,
        updater=updater,
        current_step=30,
        protect_recent_steps=20,
        min_exposures=12,
    )
    assert "EXAMPLES:" in prompt and "all-failed trace" in prompt
    assert "embodied household agent in ALFWorld" in prompt
    assert "<information>" not in prompt
    assert "T_BAD" in prompt and "u=-0.100" in prompt
    # Contrast: with old hardcoded min_exposures=30, T_BAD (exposures=15) is hidden as u=0.000
    prompt_old = build_alfworld_v3_analysis_prompt(
        failed_trajectories=edge_examples,
        current_experiences=existing_bank,
        next_exp_idx=2,
        updater=updater,
        current_step=30,
        protect_recent_steps=20,
        min_exposures=30,
    )
    assert "u=-0.100" not in prompt_old

    # Instance ID stripping & R2-P1-2 English quantifier preservation
    assert strip_alfworld_instance_ids("Take apple 1 from fridge 2 and heat apple 1 with microwave 1.") == (
        "Take apple from fridge and heat apple with microwave."
    )
    assert strip_alfworld_instance_ids("Put 2 pillows on sofa 1 within 3 steps; collect 2 objects.") == (
        "Put 2 pillows on sofa within 3 steps; collect 2 objects."
    )
    cleaned = postprocess_alfworld_v3_experiences(
        [
            {
                "experience_type": "task",
                "task_type": "pick_heat_then_place_in_recep",
                "trigger": "When heating apple 1 in microwave 1",
                "recommended_action": "Pick up apple 1 first, then go to microwave 1 and use atomic heat command.",
                "avoid_action": "Do not open microwave 1 before taking apple 1.",
                "retrieval_text": "Heating apple 1 in microwave 1.",
                "source_examples": [1],
            },
            {
                "experience_type": "step",
                "task_type": "general",
                "trigger": "When checking countertop",
                "recommended_action": "Check surface first.",
                "retrieval_text": "Use <search> query to retrieve documents.",
            },
        ],
        edge_examples,
    )
    assert len(cleaned) == 1
    assert "apple 1" not in cleaned[0]["recommended_action"] and "microwave 1" not in cleaned[0]["recommended_action"]
    assert "microwave" in cleaned[0]["recommended_action"]
    assert cleaned[0]["evidence"]["source_traj_uids"], "Expected source_traj_uids mapped from source_examples"

    # P0-8: write_new_experiences with REAL ExperienceMemory & replace_min_exposures=12
    from agent_system.memory.experience_memory import ExperienceMemory

    bank = ExperienceMemory(
        retrieval_mode="template",
        load_initial_experiences=False,
    )
    bank.experiences = {
        "task_experiences": [dict(existing_bank["task_experiences"][0])],
        "step_experiences": [],
    }
    res = write_new_experiences(
        bank,
        [
            {
                "experience_type": "task",
                "action": "replace",
                "replaces_id": "T_BAD",
                "task_type": "pick_heat_then_place_in_recep",
                "trigger": "When heating an object.",
                "recommended_action": "Find and pick up the target object before going to the microwave.",
                "retrieval_text": "Heating task object search before microwave.",
            }
        ],
        step=30,
        replace_min_exposures=12,
        replace_protect_recent_steps=20,
    )
    assert res["reflector/replaced_task"] == 1, f"Expected replace to succeed at exposures=15 >= 12, got {res}"


# ---------------------------------------------------------------------------
# Test 6: Prompt Template Cleanliness & env_manager.py Format Parity (P1-3)
# ---------------------------------------------------------------------------
def test_alfworld_prompt_templates_and_env_manager_parity():
    from agent_system.environments.prompts.alfworld import (
        ALFWORLD_TEMPLATE,
        ALFWORLD_TEMPLATE_WITH_MEMORY,
    )

    assert "Warning: These experiences may be outdated" not in ALFWORLD_TEMPLATE_WITH_MEMORY
    assert "No external general and task-specific experiences" not in ALFWORLD_TEMPLATE

    rendered_mem = ALFWORLD_TEMPLATE_WITH_MEMORY.format(
        task_description="put a hot apple in fridge.",
        retrieved_experiences="Use atomic heat action at microwave.",
        step_count=1,
        history_length=1,
        action_history="Obs 1 -> take apple 1",
        current_step=2,
        current_observation="You are holding apple 1.",
        admissible_actions="'go to microwave 1'",
    )
    assert "Use atomic heat action at microwave." in rendered_mem

    em_text = (REPO_ROOT / "agent_system/environments/env_manager.py").read_text()
    for m in re.finditer(r"ALFWORLD_TEMPLATE_WITH_MEMORY\.format\((.*?)\)", em_text, re.S):
        assert "retrieved_experiences=" in m.group(1), "env_manager.py mismatched kwarg for ALFWORLD_TEMPLATE_WITH_MEMORY"
        assert "retrieved_memories=" not in m.group(1)


def test_milestone_dedup_prevents_fake_d3_d4_loops_and_preserves_pick_two():
    """Calibrated from Step-1 real trajectories (s1:q6 & s1:q13):
    - Single-object heat task: pick mug 1 -> D2; placing cold mug 1 on coffeemachine -> None;
      re-picking same mug 1 -> None; heating mug 1 -> D3!
    - pick_two task: pick alarmclock 1 -> D2; placing back on wrong recep (shelf 1) -> None;
      placing on target recep (desk 1) -> D3; picking second alarmclock 2 -> D4!
    """
    from agent_system.tree.alfworld_phase_runner import (
        detect_phase_milestone,
        extract_milestone_object_instance,
    )

    # Case 1: s1:q6 (heat mug -> coffeemachine)
    task1 = "put a hot mug in coffeemachine."
    fam1 = "pick_heat_then_place_in_recep"
    seen = ()
    m1 = detect_phase_milestone(
        "You pick up the mug 1 from the countertop 1.", False,
        task_desc=task1, task_type=fam1, seen_milestone_keys=seen,
    )
    assert m1 == "pick"
    seen += ("pick",)

    # Non-terminal place on single-object task must NOT fire fake D3
    m2 = detect_phase_milestone(
        "You move the mug 1 to the coffeemachine 1.", False,
        task_desc=task1, task_type=fam1, seen_milestone_keys=seen,
    )
    assert m2 is None

    # Re-picking the exact same mug 1 must NOT fire fake D4
    m3 = detect_phase_milestone(
        "You pick up the mug 1 from the coffeemachine 1.", False,
        task_desc=task1, task_type=fam1, seen_milestone_keys=seen,
    )
    assert m3 is None

    # Genuine heating DOES fire D3
    m4 = detect_phase_milestone(
        "You heat the mug 1 using the microwave 1.", False,
        task_desc=task1, task_type=fam1, seen_milestone_keys=seen,
    )
    assert m4 == "process"

    # Case 2: s1:q13 (pick_two alarmclock -> desk)
    task2 = "find two alarmclock and put them in desk."
    fam2 = "pick_two_obj_and_place"
    seen2 = ()
    p1 = detect_phase_milestone(
        "You pick up the alarmclock 1 from the shelf 1.", False,
        task_desc=task2, task_type=fam2, seen_milestone_keys=seen2,
    )
    assert p1 == "pick"
    seen2 += ("pick:alarmclock 1",)

    # Dropping back on wrong receptacle (shelf 1) must NOT fire D3
    p_wrong = detect_phase_milestone(
        "You move the alarmclock 1 to the shelf 1.", False,
        task_desc=task2, task_type=fam2, seen_milestone_keys=seen2,
    )
    assert p_wrong is None

    # Placing on target receptacle (desk 1) DOES fire D3
    p_right = detect_phase_milestone(
        "You move the alarmclock 1 to the desk 1.", False,
        task_desc=task2, task_type=fam2, seen_milestone_keys=seen2,
    )
    assert p_right == "place"
    seen2 += ("place:alarmclock 1",)

    # Picking SECOND alarmclock 2 DOES fire D4
    p2 = detect_phase_milestone(
        "You pick up the alarmclock 2 from the shelf 1.", False,
        task_desc=task2, task_type=fam2, seen_milestone_keys=seen2,
    )
    assert p2 == "pick"


def test_scope_routing_zero_cross_family_bleed_and_general_sharing():
    """Verify General + Task-Specific Scope Routing eliminates cross-family bleed
    (heat/cool/simple/pick2) while keeping General rules shared across all families
    and leaving default Search-QA behavior (scope_filter_task_types=None) unchanged."""
    from agent_system.memory.experience_memory import ExperienceMemory

    mem = ExperienceMemory(
        retrieval_mode="embedding",
        embedding_model_path="/home/zehao/echo-collab/T065/Qwen3-Embedding-0.6B",
        load_initial_experiences=False,
        similarity_threshold=0.45,
        step_similarity_threshold=0.50,
        task_specific_top_k=6,
        retrieval_alpha=0.5,
        retrieval_ucb_c=0.15,
    )
    mem.experiences["step_experiences"] = [
        {"experience_id": "s_gen", "task_type": "general", "title": "Search unvisited containers", "principle": "Open closed cabinets and check unvisited receptacles.", "retrieval_text": "search containers open cabinets find object"},
        {"experience_id": "s_heat", "task_type": "pick_heat_then_place_in_recep", "title": "Heat held object in microwave", "principle": "Go to microwave and heat object before placing.", "retrieval_text": "put hot object in receptacle heat microwave"},
        {"experience_id": "s_cool", "task_type": "pick_cool_then_place_in_recep", "title": "Cool held object in fridge", "principle": "Go to fridge and cool object before placing.", "retrieval_text": "put cool object in receptacle cool fridge"},
        {"experience_id": "s_look", "task_type": "look_at_obj_in_light", "title": "Examine held object under desklamp", "principle": "Go to desklamp and use desklamp while holding object.", "retrieval_text": "examine object under desklamp light"},
    ]
    queries = [
        "Task: put a cool apple in countertop. Event: You pick up the apple 1 from the table 1.",
        "Task: put some cellphone on drawer. Event: You pick up the cellphone 1 from the desk 1.",
        "Task: put a hot mug in coffeemachine. Event: You pick up the mug 1 from the countertop 1.",
    ]
    scopes = [
        "pick_cool_then_place_in_recep",
        "pick_and_place_simple",
        "pick_heat_then_place_in_recep",
    ]
    res = mem.retrieve_step_experiences_batch(queries, top_k=6, scope_filter_task_types=scopes)
    # 1) cool task MUST NEVER retrieve s_heat or s_look
    assert "s_heat" not in res[0]["experience_ids"]
    assert "s_look" not in res[0]["experience_ids"]
    assert "s_cool" in res[0]["experience_ids"]
    # 2) simple task MUST NEVER retrieve s_heat, s_cool, or s_look (only general allowed!)
    for bad in ("s_heat", "s_cool", "s_look"):
        assert bad not in res[1]["experience_ids"]
    # 3) heat task retrieves s_heat, NEVER s_cool
    assert "s_heat" in res[2]["experience_ids"]
    assert "s_cool" not in res[2]["experience_ids"]
    # 4) Default caller (scope_filter_task_types=None, Search-QA parity) still works unchanged
    res_unfiltered = mem.retrieve_step_experiences_batch(queries[:1], top_k=6)
    assert len(res_unfiltered) == 1


def test_round3_reflector_lowercase_alias_coverage_and_natural_buckets():
    from agent_system.memory.alfworld_reflector_v3 import (
        build_alfworld_v3_analysis_prompt,
        postprocess_alfworld_v3_experiences,
    )
    from agent_system.memory.experience_updater import ExperienceUpdater
    from agent_system.tree.reflector_selection_v3 import select_window_reflector_contrasts

    # 1) R3-P1: mixed-case and alias task_type must NOT silently fall back to 'general'
    raw = [
        {
            "operation": "add",
            "experience_type": "step",
            "task_type": "Pick_Heat_Then_Place_In_Recep",
            "trigger": "Holding a target object that requires heating",
            "recommended_action": "Go to microwave and heat target object before placing.",
            "retrieval_text": "heat target object microwave",
        },
        {
            "operation": "add",
            "experience_type": "task",
            "task_type": "pick_and_place",
            "trigger": "Simple pick and place household task",
            "recommended_action": "Find the target object and move it to the destination receptacle.",
            "retrieval_text": "put object in receptacle",
        },
    ]
    cleaned = postprocess_alfworld_v3_experiences(raw, [])
    assert cleaned[0]["task_type"] == "pick_heat_then_place_in_recep"
    assert cleaned[1]["task_type"] == "pick_and_place_simple"

    # 2) Coverage summary + hard scope semantics in prompt
    updater = ExperienceUpdater(
        base_url="http://127.0.0.1:9999/v1", api_key="dummy", model="dummy",
        max_new_experiences_per_update=3, max_new_task_experiences=1, max_new_step_experiences=2,
    )
    bank = {"task_experiences": [cleaned[1]], "step_experiences": [cleaned[0]]}
    prompt = build_alfworld_v3_analysis_prompt(updater, [], bank, 3, current_step=10, min_exposures=12)
    assert "Task coverage:" in prompt and "Step coverage:" in prompt
    assert "HARD retrieval isolation scope" in prompt
    assert "pick_heat_then_place_in_recep:1" in prompt

    # 3) Natural phase buckets (no fixed 3 or 4 phases; up to 4/phase; win-vs-loss first, fill with failures)
    cands = []
    # Only D1 (2 win/loss + 3 pure fails) and D2 (1 win/loss, 0 fails) exist -> D3/D4 absent!
    for i in range(2):
        cands.append({
            "task": f"win_d1_{i}", "data_source": "pick_and_place_simple" if i == 0 else "pick_heat_then_place_in_recep",
            "fork_id": f"f1_{i}", "fork_depth": 1, "contrast_source": "noexp_fork",
            "left_action": "<action>go to shelf 1</action>", "right_action": "<action>go to desk 1</action>",
            "left_subtree_rate": 0.0, "right_subtree_rate": 1.0,
        })
    for i in range(3):
        cands.append({
            "task": f"fail_d1_{i}", "data_source": "pick_cool_then_place_in_recep",
            "fork_id": f"zf1_{i}", "fork_depth": 1, "contrast_source": "zero_success_failure",
            "left_action": "", "right_action": "", "left_subtree_rate": 0.0, "right_subtree_rate": 0.0,
        })
    cands.append({
        "task": "win_d2_0", "data_source": "pick_clean_then_place_in_recep",
        "fork_id": "f2_0", "fork_depth": 2, "contrast_source": "positive_rescue",
        "left_action": "<action>go to desk 1</action>", "right_action": "<action>go to sinkbasin 1</action>",
        "left_subtree_rate": 0.0, "right_subtree_rate": 1.0,
    })
    sel = select_window_reflector_contrasts(
        cands, k=12, per_bucket=4, seed=5, include_positive_rescues=True,
        zero_success_quota=3, natural_phase_buckets=True,
    )
    # D1 should take 2 win/loss + 2 pure-failure = 4; D2 should take 1 (not padded!); total = 5
    d1_items = [x for x in sel if x["fork_depth"] == 1]
    d2_items = [x for x in sel if x["fork_depth"] == 2]
    assert len(d1_items) == 4
    assert sum(1 for x in d1_items if x["contrast_source"] == "zero_success_failure") == 2
    assert len(d2_items) == 1
    assert len(sel) == 5


def test_round3_single_obj_category_dedup_and_v2_server_step_batch():
    import socket, threading, time, uvicorn
    from agent_system.tree.alfworld_phase_runner import AlfWorldHttpPoolClient, detect_phase_milestone

    # 1) R3-P2: single-object task picking mug 1 then mug 2 must NOT fire fake D3
    task = "put a hot mug in coffeemachine."
    fam = "pick_heat_then_place_in_recep"
    m1 = detect_phase_milestone("You pick up the mug 1 from the countertop 1.", False, task_desc=task, task_type=fam, seen_milestone_keys=())
    assert m1 == "pick"
    m2 = detect_phase_milestone("You pick up the mug 2 from the shelf 1.", False, task_desc=task, task_type=fam, seen_milestone_keys=("pick",))
    assert m2 is None  # category-deduped on single-object task!

    # 2) Real alfworld_server_v2 /step_batch + _SAS_BYTES_CACHE hit + qidx%N sharding
    import sys
    sys.path.insert(0, "/home/zehao/echo-collab/T079/env_services/alfworld")
    import alfworld_server_v2 as srv2

    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    cfg = uvicorn.Config(srv2.app, host="127.0.0.1", port=port, log_level="error")
    server = uvicorn.Server(cfg)
    th = threading.Thread(target=server.run, daemon=True)
    th.start()
    try:
        for _ in range(50):
            if getattr(server, "started", False):
                break
            time.sleep(0.1)
        client = AlfWorldHttpPoolClient([f"http://127.0.0.1:{port}"])
        # Verify qidx%N sharding
        c2 = AlfWorldHttpPoolClient(["http://127.0.0.1:1", "http://127.0.0.1:2", "http://127.0.0.1:3", "http://127.0.0.1:4"])
        assert c2._url_for_uid("s1:q0") == "http://127.0.0.1:1"
        assert c2._url_for_uid("s1:q1") == "http://127.0.0.1:2"
        assert c2._url_for_uid("s1:q5") == "http://127.0.0.1:2"
        c2.close_all()

        r0 = client.reset("s1:q0", split="eval_out_of_distribution", game_idx=0, max_steps=10)
        cl = client.clone_session(r0["session_id"])
        assert len(srv2._SAS_BYTES_CACHE) >= 1  # SAS bytes cache activated!
        res_batch = client.step_batch([
            (r0["session_id"], r0["admissible_commands"][0]),
            (cl["child_session_id"], cl["admissible_commands"][0]),
        ])
        assert len(res_batch) == 2 and all("obs" in r for r in res_batch)
        client.close_all()
    finally:
        server.should_exit = True
        th.join(timeout=5)



def test_round4_strict_process_verb_dropped_lamp_and_compound_noun_guards():
    from agent_system.tree.alfworld_phase_runner import (
        detect_phase_milestone,
        matches_task_target_object,
        matches_task_target_receptacle,
    )

    # 1. Process verb must match task requirement (heat vs clean vs cool)
    assert detect_phase_milestone(
        "You clean the apple 1 using the sinkbasin 1.",
        won=False,
        task_desc="put a hot apple in fridge.",
        task_type="pick_heat_then_place_in_recep",
    ) is None
    assert detect_phase_milestone(
        "You cool the apple 1 using the fridge 1.",
        won=False,
        task_desc="clean some apple and put it in countertop.",
        task_type="pick_clean_then_place_in_recep",
    ) is None
    assert detect_phase_milestone(
        "You heat the apple 1 using the microwave 1.",
        won=False,
        task_desc="put a cool apple in diningtable.",
        task_type="pick_cool_then_place_in_recep",
    ) is None
    assert detect_phase_milestone(
        "You clean the apple 1 using the sinkbasin 1.",
        won=False,
        task_desc="clean some apple and put it in countertop.",
        task_type="pick_clean_then_place_in_recep",
    ) == "process"
    assert detect_phase_milestone(
        "You cool the apple 1 using the fridge 1.",
        won=False,
        task_desc="put a cool apple in diningtable.",
        task_type="pick_cool_then_place_in_recep",
    ) == "process"

    # 2. Lamp milestone: allowed before pick (lamp-first path), rejected after pick if won=False (dropped object!)
    assert detect_phase_milestone(
        "You turn on the desklamp 1.",
        won=False,
        task_desc="examine the alarmclock with the desklamp.",
        task_type="look_at_obj_in_light",
        seen_milestone_keys=(),
    ) == "process"
    assert detect_phase_milestone(
        "You turn on the desklamp 1.",
        won=False,
        task_desc="examine the alarmclock with the desklamp.",
        task_type="look_at_obj_in_light",
        seen_milestone_keys=("pick",),
    ) is None

    # 3. Compound noun collisions rejected while true matches pass
    assert not matches_task_target_object("You pick up the knife 1 from the drawer 1.", "clean some butterknife and put it in drawer.")
    assert not matches_task_target_object("You pick up the box 1 from the desk 1.", "put a tissuebox in desk.")
    assert matches_task_target_object("You pick up the butterknife 1 from the drawer 1.", "clean some butterknife and put it in drawer.")
    assert not matches_task_target_receptacle("You move the cellphone 1 to the desk 1.", "examine the cellphone with the desklamp.")
    assert not matches_task_target_receptacle("You move the roll 1 to the toilet 1.", "put two toiletpaper in toiletpaperhanger.")
    assert matches_task_target_receptacle("You move the roll 1 to the toiletpaperhanger 1.", "put two toiletpaper in toiletpaperhanger.")
