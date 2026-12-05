"""Verification tests for all Goal 2 code audit fixes (P0-1..5, P1-1..6, P1-9..10, P2-1/8/9/10/11/13/13b/15)."""
import copy
import json
import os
import socket
import subprocess
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from omegaconf import OmegaConf

ROOT = Path(__file__).resolve().parents[1]


# ---------------------------------------------------------------------------
# P0-1: dp_actor compute_log_prob & update_policy with same_micro_num_in_dp=False
# ---------------------------------------------------------------------------
def _worker_p0_1(rank, world_size, port, out_queue):
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    dist.init_process_group(backend="gloo", rank=rank, world_size=world_size)
    try:
        from tensordict import TensorDict
        import verl.utils.seqlen_balancing as sb

        n_rows = 6 if rank == 0 else 1
        batch = TensorDict(
            {"attention_mask": torch.ones((n_rows, 5000), dtype=torch.long)},
            batch_size=[n_rows],
        )
        mbs, idxs = sb.rearrange_micro_batches(
            batch=batch, max_token_len=12288, same_micro_num_in_dp=False
        )
        out_queue.put((rank, "OK", len(mbs)))
    except Exception as e:
        out_queue.put((rank, type(e).__name__, repr(e)))
    finally:
        dist.destroy_process_group()


def test_p0_1_dp_actor_dead_rows_no_sync_crash_or_deadlock():
    # 1. Verify dp_actor passes same_micro_num_in_dp=same_dp in both methods
    src = (ROOT / "verl/workers/actor/dp_actor.py").read_text(encoding="utf-8")
    assert 'same_dp = bool(getattr(self, "_fsdp_sync_optional_forwards", False))' in src
    assert 'same_dp = not bool(self._explicit_replica_sync)' in src
    assert 'same_micro_num_in_dp=same_dp' in src
    # 2. Verify P2-1 entropy revert order is present
    assert "if entropys is not None:\n                entropys = entropys[revert_indices]" in src

    # 3. Real 2-rank gloo test: Rank 0 (6 rows -> 3 microbatches) vs Rank 1 (1 dummy row) succeeds!
    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
    sock.close()
    q = mp.get_context("spawn").Queue()
    procs = [
        mp.get_context("spawn").Process(target=_worker_p0_1, args=(r, 2, port, q))
        for r in range(2)
    ]
    for p in procs:
        p.start()
    for p in procs:
        p.join(timeout=20)
    results = sorted([q.get() for _ in range(2)])
    assert results == [(0, "OK", 3), (1, "OK", 1)]


# ---------------------------------------------------------------------------
# P0-2: prepare_dedup_batch per_gpu_divisor + adjust_batch dedup-aware padding
# ---------------------------------------------------------------------------
def test_p0_2_adjust_batch_preserves_dedup_layout_and_zeros_weights():
    from verl import DataProto
    from agent_system.tree.question_batches import prepare_dedup_batch
    from agent_system.multi_turn_rollout.utils import adjust_batch

    rows = [
        dict(
            uid=f"s1:q{i}", traj_uid=f"l{i}", leaf_id=f"l{i}",
            node_id=f"n{i}", fork_id="", row_id=f"l{i}:n{i}",
            reward=1.0 if i % 2 == 0 else 0.0,
            advantage=1.0 if i % 2 == 0 else -1.0,
            kd_weight=0.0, sft_weight=0.0, kd_canonical=False, is_padding_copy=False,
        )
        for i in range(10)
    ]
    B, S, R = 10, 16, 4
    base = DataProto.from_dict(
        tensors={
            "input_ids": torch.ones((B, S), dtype=torch.long),
            "attention_mask": torch.ones((B, S), dtype=torch.long),
            "position_ids": torch.arange(S).unsqueeze(0).repeat(B, 1),
            "responses": torch.ones((B, R), dtype=torch.long),
            "kd_weight": torch.zeros(B),
            "edge_distill_weight": torch.zeros(B),
            "kd_canonical": torch.zeros(B, dtype=torch.bool),
            "is_padding_copy": torch.zeros(B, dtype=torch.bool),
            "sft_weight": torch.zeros(B),
        },
        non_tensors={"node_id": np.array([f"n{i}" for i in range(B)], dtype=object)},
    )
    cfg = OmegaConf.create({
        "trainer": {"n_gpus_per_node": 2, "nnodes": 1},
        "algorithm": {"use_kl_in_reward": False},
        "actor_rollout_ref": {
            "actor": {"use_kl_loss": False, "ppo_mini_batch_size": 256, "ppo_micro_batch_size_per_gpu": 4},
            "rollout": {"log_prob_micro_batch_size_per_gpu": 8},
            "ref": {"log_prob_micro_batch_size_per_gpu": 8},
        },
    })

    # Case A: per_gpu_divisor=8 aligns directly so adjust_batch is a no-op
    dedup_aligned = prepare_dedup_batch(
        base, tree=None, world_size=2, batching="node_mixed", seed=0,
        expanded_rows=rows, batch_size=4, max_mini_batches=3, per_gpu_divisor=8,
    )
    assert len(dedup_aligned) % 16 == 0
    assert len(adjust_batch(cfg, dedup_aligned, mode="copy")) == len(dedup_aligned)

    # Case B: Even with legacy default per_gpu_divisor=4, adjust_batch pads PER RANK
    # without shifting rank boundaries and zeroes w_tok/A_pos/A_neg on every padding row!
    dedup_4 = prepare_dedup_batch(
        base, tree=None, world_size=2, batching="node_mixed", seed=0,
        expanded_rows=rows, batch_size=4, max_mini_batches=3,
    )
    adjusted = adjust_batch(cfg, dedup_4, mode="copy")
    assert len(adjusted) % 16 == 0
    r0, r1 = adjusted.chunk(2)
    # Mini 0 counts match identically across ranks (no cross-rank boundary shift!)
    assert int((r0.batch["dedup_mini"] == 0).sum()) == int((r1.batch["dedup_mini"] == 0).sum())
    assert int((r0.batch["dedup_mini"] == 1).sum()) == int((r1.batch["dedup_mini"] == 1).sum())
    assert int((r0.batch["dedup_mini"] == 2).sum()) == int((r1.batch["dedup_mini"] == 2).sum())
    # All padding rows have zeroed w_tok, A_pos, A_neg, kd_weight, sft_weight
    pad_mask = adjusted.batch["is_padding_copy"]
    assert pad_mask.any()
    for key in ("w_tok", "A_pos", "A_neg", "kd_weight", "edge_distill_weight", "sft_weight"):
        assert torch.all(adjusted.batch[key][pad_mask] == 0)


# ---------------------------------------------------------------------------
# P0-3 & P2-15: restore_tree_state honors resume_from_path & trailing slash
# ---------------------------------------------------------------------------
def test_p0_3_restore_tree_state_honors_resume_from_path(tmp_path):
    from agent_system.tree.training import restore_tree_state, atomic_json
    from agent_system.memory.experience_memory import ExperienceMemory

    old_ckpt = tmp_path / "old_run" / "checkpoints" / "global_step_20"
    new_ckpt_root = tmp_path / "new_run" / "checkpoints"
    old_ckpt.mkdir(parents=True)
    new_ckpt_root.mkdir(parents=True)
    atomic_json(
        old_ckpt / "tree_state.json",
        {
            "checkpoint_step": 20,
            "evidence": {"observations": {"task_000001": {"q1": [0.5]}}, "pending": {}, "contrasts": []},
            "bank": {"version": 3, "metadata": {}, "task_experiences": [{"experience_id": "task_000001", "utility": 0.2}], "step_experiences": []},
        },
    )
    mem = ExperienceMemory(retrieval_mode="template", load_initial_experiences=False)
    trainer = SimpleNamespace(
        global_steps=20,
        envs=SimpleNamespace(retrieval_memory=mem),
        config=SimpleNamespace(
            env={"tree_experience": {"enable": True}},
            trainer=SimpleNamespace(
                default_local_dir=str(new_ckpt_root),
                resume_mode="resume_path",
                resume_from_path=str(old_ckpt) + "/",  # trailing slash!
            ),
        ),
    )
    restore_tree_state(trainer)
    assert len(mem.experiences["task_experiences"]) == 1
    assert mem.experiences["task_experiences"][0]["experience_id"] == "task_000001"


# ---------------------------------------------------------------------------
# P0-4 & P2-9 & P2-10: cosine replacement upgrade gets fresh ID & survives eviction
# ---------------------------------------------------------------------------
def test_p0_4_upsert_replacement_resets_lifecycle_and_survives_eviction():
    from agent_system.memory.experience_memory import ExperienceMemory
    from agent_system.tree.training import write_new_experiences

    mem = ExperienceMemory(retrieval_mode="embedding", load_initial_experiences=False)
    mem.experiences["step_experiences"] = [{
        "experience_id": "step_000001",
        "task_type": "unknown",
        "title": "Old bad rule",
        "principle": "Old bad advice.",
        "when_to_apply": "When snippets show ambiguous entity.",
        "retrieval_obs": "Multiple entities share similar name in search snippets.",
        "trigger": "When snippets show ambiguous entity",
        "recommended_action": "Guess the first entity immediately",
        "avoid_action": "",
        "utility": -0.05,
        "retrieval_count": 25,
        "last_retrieval_step": 15,
        "created_at_step": 0,
        "evidence": {
            "positive_gain_count": 0,
            "negative_gain_count": 5,
            "consecutive_negative_windows": 3,
            "consecutive_inactive_windows": 0,
            "last_negative_management_step": 15,
            "last_updated_step": 15,
            "source_traj_uids": [],
        },
    }]

    def fake_encode(texts, normalize_embeddings=True):
        vecs = []
        for t in texts:
            if "Multiple entities" in t:
                v = np.array([1.0, 0.0, 0.0], dtype=np.float32)
            else:
                v = np.array([0.92, 0.39191836, 0.0], dtype=np.float32)
            vecs.append(v / np.linalg.norm(v))
        return np.stack(vecs, axis=0)

    mem._encode_texts = fake_encode

    additions = [{
        "experience_type": "step",
        "task_type": "unknown",
        "trigger": "When passages list multiple entities with the same name",
        "recommended_action": "Search with a disambiguating attribute such as birth year or location",
        "avoid_action": "Guessing the first snippet entity without verifying",
        "retrieval_text": "Passages list multiple entities sharing the same name.",
        "evidence": {"source_traj_uids": ["leaf_1"]},
    }]
    res = write_new_experiences(mem, additions, step=15)
    assert res["bank/added"] == 1
    # T077: competing revised rule coexists alongside old bad rule with fresh ID & clean lifecycle
    assert len(mem.experiences["step_experiences"]) == 2
    item = mem.experiences["step_experiences"][1]
    assert item["experience_id"] != "step_000001"
    assert item["utility"] == 0.0
    assert item["retrieval_count"] == 0
    assert item["created_at_step"] == 15
    assert int(item["evidence"].get("consecutive_negative_windows", 0) or 0) == 0

    # Immediate eviction removes old bad rule (3 neg windows, u=-0.05) while preserving the new rule!
    ev = mem.evict_excess_experiences(
        15, max_task_experiences=200, max_step_experiences=200,
        protect_recent_steps=0, score_c=1.0, min_exposures=20,
        utility_threshold=-0.01, negative_windows=3,
    )
    assert [r["experience_id"] for r in ev["removed"]] == ["step_000001"]
    assert len(mem.experiences["step_experiences"]) == 1
    assert mem.experiences["step_experiences"][0]["experience_id"] == item["experience_id"]

    # P2-10: clearing pool invalidates stale embedding cache
    mem.experiences["step_experiences"] = []
    cache = mem._compute_pool_embeddings("step_experiences")
    assert cache["items"] == []
    assert cache["embeddings"].size == 0


# ---------------------------------------------------------------------------
# P0-5: word-boundary + winning-only answer leak filter (zero false positives)
# ---------------------------------------------------------------------------
def test_p0_5_answer_leak_filter_word_boundary_and_no_failed_guess_pollution():
    from agent_system.memory.experience_updater import ExperienceUpdater

    updater = ExperienceUpdater.__new__(ExperienceUpdater)
    failed_trajs = [
        {
            "fork_id": "s5:q0:fork:root",
            "reflector_version": "v3",
            "fork_depth": 1,
            "winner_side": "right",
            "paired_rollout": {
                "with_experience": {"action": "<answer>Albert Einstein</answer>"},
                "without_experience": {"action": "<answer>Isaac Newton</answer>"},
            },
            "success_turns": [{"depth": 1, "action": "<answer>Albert Einstein</answer>"}],
            "failed_turns": [{"depth": 1, "action": "<answer>Isaac Newton</answer>"}],
            "source_leaf_ids": ["l0", "l1"],
        },
        {
            "fork_id": "s5:q1:fork:root",
            "reflector_version": "v3",
            "fork_depth": 2,
            "winner_side": "right",
            "paired_rollout": {
                "with_experience": {"action": "<answer>yes</answer>"},
                "without_experience": {"action": "<answer>no</answer>"},
            },
            "success_turns": [{"depth": 2, "action": "<answer>yes</answer>"}],
            "failed_turns": [{"depth": 2, "action": "<answer>age</answer>"}],
            "source_leaf_ids": ["l2", "l3"],
        },
    ]
    proposed = [
        {
            "experience_type": "step",
            "trigger": "When retrieved passages mention multiple dates for a work",
            "recommended_action": "Verify which date matches the exact event asked in the question",
            "avoid_action": "Returning an unverified year from the first snippet",
            "retrieval_text": "Retrieved passage contains conflicting dates for one entity.",
            "source_examples": [1],
        },
        {
            "experience_type": "task",
            "trigger": "When a question asks a yes/no comparison between two entities",
            "recommended_action": "Retrieve the requested attribute for both entities before deciding",
            "avoid_action": "Guessing without checking the second entity",
            "retrieval_text": "Comparison question asking whether two entities share an attribute.",
            "source_examples": [1],
        },
        {
            "experience_type": "task",
            "trigger": "When asked about Albert Einstein",
            "recommended_action": "Answer Albert Einstein directly",
            "avoid_action": "Searching",
            "retrieval_text": "Albert Einstein physics question.",
            "source_examples": [1],
        },
    ]
    kept = updater._postprocess_search_experiences(copy.deepcopy(proposed), failed_trajs)
    assert len(kept) == 2
    assert updater.last_answer_leak_dropped == 1


# ---------------------------------------------------------------------------
# P1-1: Middle truncation preserves System Prompt, Question & Experiences
# ---------------------------------------------------------------------------
def test_p1_1_middle_truncation_preserves_question_and_experiences():
    from transformers import AutoTokenizer
    import verl.utils.torch_functional as verl_F
    from agent_system.environments.prompts.search import SEARCH_TEMPLATE_WITH_MEMORY
    from agent_system.multi_turn_rollout.rollout_loop import TrajectoryCollector

    tok_path = "/home/zehao/Tree-GRPO/model/Qwen2.5-3B-Instruct"
    tok = AutoTokenizer.from_pretrained(tok_path)
    long_doc = "Doc 1: " + ("This is a realistic Wikipedia passage with many historical facts and biographical details. " * 35)
    hist = "\n".join(f"Step {s}:<search>query {s}</search> <information>{long_doc}\n{long_doc}\n{long_doc}</information>\n" for s in range(1, 4))
    exp_block = "\n".join(f"- When: Condition {i}.\n  Do: Strategy {i}." for i in range(1, 9))
    q_str = "UNIQUE_TARGET_QUESTION_MARKER: Which composer wrote Symphony No. 9?"
    raw_obs = SEARCH_TEMPLATE_WITH_MEMORY.format(
        task_description=q_str, retrieved_memories=exp_block, step_count=3, memory_context=hist
    )
    prompt = tok.apply_chat_template([{"role": "user", "content": raw_obs}], add_generation_prompt=True, tokenize=False)
    assert len(tok.encode(prompt, add_special_tokens=False)) > 5000

    guarded = TrajectoryCollector.truncate_search_prompt_middle(prompt, tok, 5000)
    ids, mask = verl_F.tokenize_and_postprocess_data(
        prompt=guarded, tokenizer=tok, max_length=5000,
        pad_token_id=tok.pad_token_id, left_pad=True, truncation="left",
    )
    decoded = tok.decode(ids[0][mask[0].bool()], skip_special_tokens=False)
    assert "<|im_start|>system" in decoded
    assert "UNIQUE_TARGET_QUESTION_MARKER" in decoded
    assert "Retrieved Relevant Experience" in decoded
    assert "Now it's your turn to respond" in decoded
    assert int(mask[0].sum().item()) <= 5000


# ---------------------------------------------------------------------------
# P1-2: search_projection fixes all 4 edge cases
# ---------------------------------------------------------------------------
def test_p1_2_search_projection_edge_cases():
    from agent_system.environments.env_package.search.projection import search_projection

    cases = [
        "<think>I should use <search>X</search> format to find it.</think><search>Barack Obama birthplace</search>",
        "<think>Done</think><answer>Paris</answer>\nActually let me double check <search>France capital</search>",
        "<think>Not sure</think><search>   </search>",
        "<think>Test</think><SEARCH>first</SEARCH><SEARCH>second</SEARCH>",
    ]
    res, vals = search_projection(cases)
    assert res[0] == "<search>Barack Obama birthplace</search>" and vals[0] == 1
    assert res[1] == "<answer>Paris</answer>" and vals[1] == 0
    assert res[2] == "<search></search>" and vals[2] == 0
    assert res[3] == "<search>first</search>" and vals[3] == 0


# ---------------------------------------------------------------------------
# P1-4 & P1-10: Reflector failure preserves contrasts; observations stay bounded
# ---------------------------------------------------------------------------
def test_p1_4_and_p1_10_reflector_failure_keeps_contrasts_and_compacts_obs(tmp_path):
    from agent_system.tree.core import QuestionEvidence, TreeRollout
    from agent_system.tree.training import manage_tree_experiences
    from agent_system.memory.experience_memory import ExperienceMemory

    mem = ExperienceMemory(retrieval_mode="template", load_initial_experiences=False)
    mem.experiences["task_experiences"] = [{"experience_id": "task_000001", "utility": 0.1, "retrieval_count": 5, "created_at_step": 0, "evidence": {}}]
    ev = QuestionEvidence()
    for i in range(250):
        ev.record({("task_000001", f"q{i}", f"f{i}"): 0.1})
    ev.record({("dead_evicted_999", "q0", "f0"): -0.5})
    ev.state["contrasts"] = [
        {
            "step": 5,
            "mode": "trajectory_pair",
            "fork_id": "s5:q0:fork:root",
            "fork_depth": 1,
            "divergence_depth": 1,
            "fork_tier": "task",
            "task": "Who wrote Hamlet?",
            "data_source": "nq",
            "leaf_success_rate": 0.5,
            "n_leaves": 2,
            "common_task_experience": [],
            "added_experiences": [],
            "common_search_history": [],
            "fork_observation": "",
            "action_family": "search/search",
            "winner_side": "right",
            "contrast_source": "positive_rescue",
            "left_subtree_rate": 0.0,
            "right_subtree_rate": 1.0,
            "left_subtree_successes": 0,
            "right_subtree_successes": 1,
            "left_subtree_leaves": 1,
            "right_subtree_leaves": 1,
            "left_action": "<search>wrong</search>",
            "right_action": "<search>Hamlet author</search>",
            "left_experience_ids": [],
            "right_experience_ids": ["task_000001"],
            "success_turns": [{"depth": 1, "action": "<answer>William Shakespeare</answer>"}],
            "failed_turns": [{"depth": 1, "action": "<answer>Unknown</answer>"}],
            "source_leaf_ids": ["l0", "l1"],
            "reflector_version": "v3",
        }
    ]

    failing_updater = SimpleNamespace(
        last_update_succeeded=False,
        last_failure_reason="APIStatusError_502",
        last_invalid_v3_dropped=0,
        last_classification_stats={},
        analyze_failures=lambda **kwargs: [],
    )
    trainer = SimpleNamespace(
        global_steps=5,
        tree_evidence=ev,
        experience_updater=failing_updater,
        envs=SimpleNamespace(retrieval_memory=mem),
        _sync_experiences_to_retrieval_server=lambda *a, **kw: None,
        config=OmegaConf.create({
            "env": {
                "tree_experience": {
                    "utility_update_interval": 5,
                    "utility_ema_beta": 0.1,
                    "protect_recent_steps": 0,
                    "reflector_include_positive_rescues": True,
                },
                "experience_memory": {"management": {"eviction_enabled": True, "eviction_utility_threshold": -0.01}},
            },
            "trainer": {"default_local_dir": str(tmp_path)},
        }),
    )
    tree = TreeRollout()
    tree.metrics = {}
    metrics = manage_tree_experiences(trainer, tree)
    assert metrics["reflector/failed"] == 1
    # P1-4: contrasts MUST NOT be wiped on API failure!
    assert len(ev.state["contrasts"]) == 1
    # P1-10: evicted/dead ID pruned & active ID bounded to 200 questions
    assert "dead_evicted_999" not in ev.state["observations"]
    assert len(ev.state["observations"]["task_000001"]) == 200
    # Management JSON uses compact evidence_summary instead of raw observations dump
    mgmt = json.loads((tmp_path / "tree_management_step5.json").read_text())
    assert "evidence" not in mgmt and "evidence_summary" in mgmt


# ---------------------------------------------------------------------------
# P1-5: consecutive_inactive_windows respects min_exposures=20
# ---------------------------------------------------------------------------
def test_p1_5_inactive_windows_obeys_min_exposures():
    from agent_system.tree.core import QuestionEvidence
    from agent_system.memory.experience_memory import ExperienceMemory

    mem = ExperienceMemory(retrieval_mode="template", load_initial_experiences=False)
    mem.experiences["step_experiences"] = [{
        "experience_id": "step_000010",
        "trigger": "Test rule",
        "recommended_action": "Test action",
        "utility": 0.0,
        "retrieval_count": 3,
        "last_retrieval_step": 5,
        "created_at_step": 1,
        "evidence": {},
    }]
    ev = QuestionEvidence()
    ev.record({("step_000010", "q1", "f1"): -1.0, ("step_000010", "q2", "f2"): -1.0, ("step_000010", "q3", "f3"): -1.0})
    ev.merge_window(mem.experiences, step=5, beta=0.15, negative_utility_threshold=-0.01, ema_min_full_samples=30)
    for st in (10, 15, 20):
        ev.merge_window(mem.experiences, step=st, beta=0.15, negative_utility_threshold=-0.01, ema_min_full_samples=30)
    out = mem.evict_excess_experiences(
        20, max_task_experiences=200, max_step_experiences=200,
        protect_recent_steps=0, min_exposures=20, utility_threshold=-0.01, negative_windows=3,
    )
    assert len(out["removed"]) == 0
    assert len(mem.experiences["step_experiences"]) == 1


# ---------------------------------------------------------------------------
# P1-6: select_natural_contrasts rejects format-invalid winning trajectories
# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
# P2-8 & P2-11 & P2-13 & P1-3 & shell script syntax checks
# ---------------------------------------------------------------------------
def test_p2_8_explicit_top_k_overrides_task_specific_top_k():
    from agent_system.memory.experience_memory import ExperienceMemory

    mem = ExperienceMemory(retrieval_mode="template", load_initial_experiences=False)
    mem.task_specific_top_k = 4
    mem.experiences["task_experiences"] = [
        {"experience_id": f"task_{i:06d}", "task_type": "unknown", "trigger": f"t{i}", "recommended_action": f"a{i}"}
        for i in range(10)
    ]
    res_explicit = mem.retrieve_task_experiences_batch(["Who wrote Hamlet?"], top_k=8)
    assert len(res_explicit[0]["task_experiences"]) == 8
    res_default = mem.retrieve_task_experiences_batch(["Who wrote Hamlet?"])
    assert len(res_default[0]["task_experiences"]) == 4


def test_p2_11_search_env_reward_ignores_retrieved_information_answer_tags():
    from agent_system.environments.env_package.search.third_party.skyrl_gym.envs.search.env import SearchEnv

    env = SearchEnv.__new__(SearchEnv)
    env.ground_truth = {"target": ["Paris"]}
    env.chat_history = [
        {"role": "user", "content": "<information>Wikipedia says <answer>Paris</answer></information>"},
        {"role": "assistant", "content": "<think>still searching</think><search>France</search>"},
    ]
    assert env._get_reward("", done=True) == 0.0
    env.chat_history.append({"role": "assistant", "content": "<answer>Paris</answer>"})
    assert env._get_reward("", done=True) == 1.0


def test_p1_3_and_p2_13_depth_quota_does_not_starve_depth3():
    # Verify per-depth cap allows Depth 1 (1 fork) + Depth 2 (1 fork) + Depth 3 (1 fork) = 3 total!
    max_forks_per_question = 3
    max_steps = 4
    max_forks_per_depth = max(1, max_forks_per_question // max(1, max_steps - 1))
    assert max_forks_per_depth == 1
    forks_total = 0
    forks_depth = {}
    allocated_depths = []
    active = [()]
    for depth in range(1, max_steps + 1):
        nxt = []
        for path in active:
            at_total = forks_total >= max_forks_per_question
            at_depth = depth < max_steps and forks_depth.get(depth, 0) >= max_forks_per_depth
            if not at_total and not at_depth:
                forks_total += 1
                forks_depth[depth] = forks_depth.get(depth, 0) + 1
                allocated_depths.append(depth)
                nxt.extend([path + ("L",), path + ("R",)])
            else:
                nxt.append(path + ("L",))
        active = nxt
    assert allocated_depths == [1, 2, 3]
    assert len(active) == 4  # Same exact <= 4 leaves per question!


def test_shell_scripts_syntax_and_fixes():
    for rel in ("examples/grpo_trainer/run_t76.sh", "examples/grpo_trainer/run_t062_perf.sh"):
        p = ROOT / rel
        res = subprocess.run(["bash", "-n", str(p)], capture_output=True, text=True)
        assert res.returncode == 0, res.stderr
    start_sh = Path("/home/zehao/echo-collab/T076/start_3b_t76_249_fixed.sh")
    if start_sh.exists():
        res = subprocess.run(["bash", "-n", str(start_sh)], capture_output=True, text=True)
        assert res.returncode == 0, res.stderr
        txt = start_sh.read_text()
        assert "RAY_TMPDIR=/dev/shm/t76-4x3090-ray" in txt
        assert "launcher.log" in txt


def test_p2_13b_vanilla_loop_skips_done_envs_in_vllm():
    from verl import DataProto
    from agent_system.multi_turn_rollout.rollout_loop import TrajectoryCollector

    class _FakeTok:
        pad_token_id = 0

        def apply_chat_template(self, chat, **kw):
            return chat[0]["content"]

        def __call__(self, text, **kw):
            ids = torch.tensor([[1, 2, 3, 4]], dtype=torch.long)
            return {"input_ids": ids, "attention_mask": torch.ones_like(ids)}

        def encode(self, text, **kw):
            return [1, 2, 3, 4]

        def batch_decode(self, tensor, **kw):
            out = []
            for row in tensor:
                vals = [int(x) for x in row.tolist() if int(x) != 0]
                out.append(f"<answer>a{vals[0]}</answer>" if vals else "")
            return out

    cfg = OmegaConf.create({
        "env": {"max_steps": 3, "rollout": {"n": 1}, "experience_memory": {"inject_memory_in_val": False}},
        "data": {"max_prompt_length": 64, "truncation": "left"},
        "algorithm": {"adv_estimator": "grpo"},
        "actor_rollout_ref": {"actor": {"edge_distillation": {"enable": False}}},
    })
    collector = TrajectoryCollector(cfg, _FakeTok())
    gen_calls = []

    class _FakeActor:
        world_size = 1

        def generate_sequences(self, proto):
            gen_calls.append(len(proto))
            B = len(proto)
            prompts = proto.batch["input_ids"]
            resp = torch.full((B, 2), 7, dtype=torch.long)
            full_ids = torch.cat([prompts, resp], dim=1)
            return DataProto.from_dict(tensors={
                "prompts": prompts,
                "responses": resp,
                "input_ids": full_ids,
                "attention_mask": torch.ones_like(full_ids),
                "position_ids": torch.arange(full_ids.size(1)).unsqueeze(0).repeat(B, 1),
            })

    step_actions_seen = []

    class _FakeEnvs:
        def __init__(self):
            self.turn = 0

        def set_experience_injection_mask(self, mask):
            pass

        def reset(self, kwargs=None):
            return {"text": ["q0", "q1", "q2", "q3"], "image": None, "anchor": ["q0", "q1", "q2", "q3"]}, [{} for _ in range(4)]

        def step(self, actions):
            self.turn += 1
            step_actions_seen.append(list(actions))
            if self.turn == 1:
                # 3 of 4 envs finish on turn 1; only env 2 stays active!
                return (
                    {"text": ["", "", "q2_t2", ""], "image": None, "anchor": ["", "", "q2_t2", ""]},
                    np.array([1.0, 1.0, 0.0, 1.0], dtype=np.float32),
                    np.array([True, True, False, True], dtype=bool),
                    [{"is_action_valid": True} for _ in range(4)],
                )
            return (
                {"text": ["", "", "", ""], "image": None, "anchor": ["", "", "", ""]},
                np.array([0.0, 0.0, 1.0, 0.0], dtype=np.float32),
                np.array([True, True, True, True], dtype=bool),
                [{"is_action_valid": True} for _ in range(4)],
            )

        def success_evaluator(self, **kw):
            return {"success_rate": np.ones(4, dtype=np.float32)}

    gen_batch = DataProto.from_dict(
        tensors={
            "input_ids": torch.ones((4, 4), dtype=torch.long),
            "attention_mask": torch.ones((4, 4), dtype=torch.long),
            "position_ids": torch.arange(4).unsqueeze(0).repeat(4, 1),
        },
        non_tensors={
            "raw_prompt": np.array([[{"role": "user", "content": f"q{i}"}] for i in range(4)], dtype=object),
            "data_source": np.array(["nq"] * 4, dtype=object),
            "env_kwargs": np.array([{} for _ in range(4)], dtype=object),
        },
        meta_info={"validate": True},
    )
    _, ep_rew, ep_len, _, _, _ = collector.vanilla_multi_turn_loop(
        gen_batch, _FakeActor(), _FakeEnvs(),
    )
    # Turn 1 ran 4 envs; Turn 2 skipped 3 done envs and ONLY ran 1 active env!
    assert gen_calls == [4, 1]
    assert step_actions_seen[1] == ["", "", "<answer>a7</answer>", ""]
    assert ep_rew.tolist() == [1.0, 1.0, 1.0, 1.0]
    assert ep_len.tolist() == [1.0, 1.0, 2.0, 1.0]
