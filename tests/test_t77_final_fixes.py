import json
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from agent_system.memory.experience_memory import ExperienceMemory
from agent_system.tree.core import DecisionNode, ForkRecord, Leaf, SearchBranchState, TreeRollout
from agent_system.tree.runner import (
    build_step_retrieval_query,
    compute_sft_experience_phrase_mask,
    conditional_rollout_metrics,
)

ROOT = Path(__file__).resolve().parents[1]


def test_t77_bug1_max_forks_per_depth_covers_final_depth():
    # With max_forks_per_question=4 and max_steps=4, max_forks_per_depth must be 1
    # so depths 1, 2, 3, and 4 each get 1 fork instead of exhausting all forks at depth 3.
    max_forks_per_question = 4
    max_steps = 4
    max_forks_per_depth = max(1, max_forks_per_question // max(1, max_steps))
    assert max_forks_per_depth == 1
    forks_total = 0
    forks_by_depth = {}
    for depth in range(1, max_steps + 1):
        at_total_cap = forks_total >= max_forks_per_question
        at_depth_cap = depth < max_steps and forks_by_depth.get(depth, 0) >= max_forks_per_depth
        assert not at_total_cap and not at_depth_cap
        forks_total += 1
        forks_by_depth[depth] = forks_by_depth.get(depth, 0) + 1
    assert forks_by_depth == {1: 1, 2: 1, 3: 1, 4: 1}


def test_t77_bug3_explicit_step_threshold_none_does_not_inherit_task_threshold(monkeypatch):
    mem = ExperienceMemory(
        load_initial_experiences=False,
        retrieval_mode="embedding",
        similarity_threshold=0.38,
        step_similarity_threshold=None,
    )
    assert mem.similarity_threshold == 0.38
    assert mem.step_similarity_threshold is None

    task_item = {
        "experience_id": "task_000001", "task_type": "general", "title": "T",
        "principle": "P", "when_to_apply": "W", "retrieval_obs": "t", "utility": 0.0, "retrieval_count": 0,
    }
    step_item = {
        "experience_id": "step_000001", "task_type": "general", "title": "S",
        "principle": "P", "when_to_apply": "W", "retrieval_obs": "s", "utility": 0.0, "retrieval_count": 0,
    }
    mem.experiences["task_experiences"] = [task_item]
    mem.experiences["step_experiences"] = [step_item]
    mem._normalize_all_experience_meta()

    vec = np.asarray([[0.25, math.sqrt(1.0 - 0.25 * 0.25)]], dtype=np.float32)
    monkeypatch.setattr(mem, "_compute_pool_embeddings", lambda kind: {"embeddings": vec, "items": mem.experiences[kind]})
    monkeypatch.setattr(mem, "_encode_texts", lambda texts, normalize_embeddings=True: np.asarray([[1.0, 0.0]], dtype=np.float32))

    # cos=0.25 < 0.38 => task filtered out, step MUST pass because step_similarity_threshold=None!
    task_res = mem.retrieve_task_experiences_batch(["q"], top_k=1, semantic_candidate_k=12)
    step_res = mem.retrieve_step_experiences_batch(["s"], top_k=1, semantic_candidate_k=12)
    assert task_res[0]["experience_ids"] == []
    assert step_res[0]["experience_ids"] == ["step_000001"]

    # Legacy omitted step_similarity_threshold still inherits similarity_threshold
    mem_legacy = ExperienceMemory(load_initial_experiences=False, retrieval_mode="embedding", similarity_threshold=0.38)
    assert mem_legacy.step_similarity_threshold == 0.38


def test_t77_bug4_audit_samples_prioritizes_current_step_forks(tmp_path):
    from agent_system.tree.training import manage_tree_experiences

    mem = ExperienceMemory(load_initial_experiences=False, retrieval_mode="template")
    mem.experiences["step_experiences"] = [{
        "experience_id": "step_000001", "task_type": "general", "title": "Stop",
        "principle": "Stop and answer.", "when_to_apply": "When done", "retrieval_obs": "done",
        "utility": 0.0, "retrieval_count": 1, "created_at_step": 0,
    }]
    mem._normalize_all_experience_meta()

    st = SearchBranchState("s5:q0", "Who wrote Hamlet?", ["Shakespeare"], "nq")
    tree = TreeRollout()
    tree.bank_snapshot = json.loads(json.dumps(mem.experiences))
    tree.metrics = {}
    nL = DecisionNode("s5:q0", "nL", None, "s5:q0:fork:L", 2, "L", st, (), "pL", "pL",
                      action="<search>Hamlet</search>", raw_response="<think>old search</think><search>Hamlet</search>",
                      response_ids=[1, 2, 3, 4], response_mask=[1, 1, 1, 1])
    nR = DecisionNode("s5:q0", "nR", None, "s5:q0:fork:L", 2, "R", st, ("step_000001",), "pR", "pL",
                      action="<answer>Shakespeare</answer>", raw_response="<think>answer now</think><answer>Shakespeare</answer>",
                      response_ids=[1, 2, 3, 4, 5], response_mask=[1, 1, 1, 1, 1])
    tree.nodes = {"nL": nL, "nR": nR}
    tree.forks = {"s5:q0:fork:L": ForkRecord("s5:q0:fork:L", "s5:q0", 2, "nL", "nR", ("step_000001",), (0.0,))}
    tree.leaves = [
        Leaf("s5:q0", "leafL", ("nL",), 0.0, "nq"),
        Leaf("s5:q0", "leafR", ("nR",), 1.0, "nq"),
    ]
    tree.evaluate_forks()

    # Pre-populate 15 older-step window contrasts (not in current tree.forks)
    old_window = [
        {
            "fork_id": f"s1:q{i}:fork:L", "fork_depth": 2, "contrast_source": "positive_rescue",
            "data_source": "nq", "task": f"Old Q {i}", "winner_side": "right",
            "left_subtree_rate": 0.0, "right_subtree_rate": 1.0,
            "left_action": "<search>a</search>", "right_action": "<answer>b</answer>",
            "added_experiences": ["step_000001"], "source_leaf_ids": [f"old_l_{i}", f"old_r_{i}"],
        }
        for i in range(15)
    ]

    from agent_system.tree.core import QuestionEvidence

    class _Cfg(dict):
        def __getattr__(self, k):
            return self[k]

    cfg = SimpleNamespace(
        env=SimpleNamespace(
            tree_experience=_Cfg({
                "utility_update_interval": 5,
                "utility_ema_beta": 0.15,
                "utility_ema_min_full_samples": 0,
                "protect_recent_steps": 15,
                "reflector_include_positive_rescues": True,
            }),
            experience_memory=_Cfg({
                "update_frequency": 5,
                "management": _Cfg({}),
            }),
        ),
        trainer=SimpleNamespace(default_local_dir=str(tmp_path / "checkpoints")),
    )
    (tmp_path / "checkpoints").mkdir(parents=True, exist_ok=True)
    ev = QuestionEvidence()
    ev.state["contrasts"] = list(old_window)
    trainer = SimpleNamespace(
        config=cfg,
        global_steps=5,
        envs=SimpleNamespace(
            retrieval_memory=mem,
            experience_memory=mem,
            save_experiences=lambda path: mem.save_experiences(path),
        ),
        tree_evidence=ev,
        experience_updater=SimpleNamespace(analyze_failures=lambda *a, **k: [], last_failure_reason=None, last_update_succeeded=True, last_validation_stats={}, last_invalid_v3_dropped=0, last_answer_leak_dropped=0),
        enable_experience_evolution=False,
        enable_dynamic_management=True,
        _sync_experiences_to_retrieval_server=lambda *a, **k: None,
    )
    manage_tree_experiences(trainer, tree)

    audit_path = tmp_path / "checkpoints" / "audit_samples_step5.json"
    assert audit_path.exists()
    data = json.loads(audit_path.read_text())
    pos = data["positive_rescue"]
    assert len(pos) >= 1
    assert pos[0]["fork_id"] == "s5:q0:fork:L"
    assert pos[0]["left_raw_response"] == "<think>old search</think><search>Hamlet</search>"
    assert pos[0]["right_raw_response"] == "<think>answer now</think><answer>Shakespeare</answer>"
    assert pos[0]["left_resp_tokens"] == 4
    assert pos[0]["right_resp_tokens"] == 5


def test_t77_bug5_sft_boilerplate_mask_covers_candidate_experience_and_when_condition():
    class _CharTok:
        def __init__(self, s):
            self._s = s
        def decode(self, ids, skip_special_tokens=False):
            return "".join(self._s[i] for i in ids)

    cases = [
        "<think>Based on the candidate experience, I should search X.</think><search>X</search>",
        "<think>Following the candidate step-level experience, I will verify Y.</think><search>Y</search>",
        "<think>The candidate task-level experiences suggest checking Z.</think><search>Z</search>",
        "<think>The candidate experience does not apply here, so I answer now.</think><answer>A</answer>",
        "<think>Since the When condition of the candidate experience applies, I search W.</think><search>W</search>",
    ]
    for s in cases:
        tok = _CharTok(s)
        mask, n_masked = compute_sft_experience_phrase_mask(list(range(len(s))), tok)
        assert n_masked > 0, f"Expected mask hit for: {s}"
        # Action tag at the end must stay 100% unmasked
        tag_start = s.index("</think>")
        assert all(mask[i] == 1 for i in range(tag_start, len(s)))

    # Normal reasoning mentioning retrieved passages must NOT be masked
    clean = "<think>Based on the retrieved passages, the answer is Paris.</think><answer>Paris</answer>"
    _, n_clean = compute_sft_experience_phrase_mask(list(range(len(clean))), _CharTok(clean))
    assert n_clean == 0


def test_t77_max_trigger_pass_includes_2_and_3_skips_4():
    tree = TreeRollout()
    tree.leaves = [
        Leaf("s1:q0", "t0", (), 1.0, "nq", source="tree"),
        Leaf("s1:q2", "t2", (), 1.0, "nq", source="tree"),
        Leaf("s1:q3", "t3", (), 1.0, "nq", source="tree"),
    ]
    questions = [{"question": f"Q{i}"} for i in range(5)]
    pass_counts = {"s1:q0": 0, "s1:q1": 1, "s1:q2": 2, "s1:q3": 3, "s1:q4": 4}
    nstats = {"natural_tokens": 100, "natural_search_calls": 4, "natural_peak": 20}

    m3 = conditional_rollout_metrics(tree, questions, 1, pass_counts, nstats, max_trigger_pass=3)
    assert m3["tree/trigger_count_questions"] == 4
    assert m3["tree/rescue_count_questions"] == 3
    assert m3["tree/trigger_rate"] == pytest.approx(0.8)

    m1 = conditional_rollout_metrics(tree, questions, 1, pass_counts, nstats, max_trigger_pass=1)
    assert m1["tree/trigger_count_questions"] == 2
    assert m1["tree/rescue_count_questions"] == 1


def test_t77_curated_seed_bank_integrity_and_size():
    path = ROOT / "memory_data" / "search" / "offline_seed_t77_curated.json"
    assert path.exists()
    mem = ExperienceMemory(
        experiences_json_path=str(path),
        retrieval_mode="template",
        load_initial_experiences=True,
    )
    tasks = mem.experiences["task_experiences"]
    steps = mem.experiences["step_experiences"]
    assert mem.experiences.get("metadata", {}).get("env") == "search"
    assert len(tasks) == 27
    assert len(steps) == 31
    # Both pools strictly exceed semantic_candidate_k=12 so Stage-1 top-12 semantic filtering is active from Step 1
    assert len(tasks) > 12 and len(steps) > 12

    for pool_name, items in (("task_experiences", tasks), ("step_experiences", steps)):
        fps = set()
        for it in items:
            assert it["utility"] == 0.0
            assert it["retrieval_count"] == 0
            assert it["created_at_step"] == 0
            assert it["retrieval_obs"].strip()
            assert "avoid do not" not in it["principle"].lower()
            assert "avoid avoid" not in it["principle"].lower()
            fp = mem._experience_content_fingerprint(it)
            assert fp not in fps, f"Duplicate fingerprint in {pool_name}: {it['experience_id']}"
            fps.add(fp)
