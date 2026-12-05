from agent_system.memory.experience_memory import ExperienceMemory
from agent_system.memory.experience_updater import ExperienceUpdater
from agent_system.tree.question_batches import node_mixed_plan
from agent_system.tree.reflector_selection_v3 import select_window_reflector_contrasts
from agent_system.tree.training import write_new_experiences


def test_v32_search_4x3_12_selection():
    cands = [
        {
            "fork_id": f"f_{d}_{i}",
            "fork_depth": d,
            "data_source": "nq",
            "task": f"question {d} {i}?",
            "left_action": f"<search>query left {d} {i}</search>",
            "right_action": f"<search>completely different right {d} {i}</search>",
            "left_subtree_rate": 0.0,
            "right_subtree_rate": 1.0,
            "winner_side": "right",
            "contrast_source": "positive_rescue",
        }
        for d in (1, 2, 3)
        for i in range(6)
    ]
    sel = select_window_reflector_contrasts(cands, k=12, per_bucket=4, seed=42, include_positive_rescues=True)
    assert len(sel) == 12
    assert sum(1 for x in sel if x["fork_depth"] == 1) == 4
    assert sum(1 for x in sel if x["fork_depth"] == 2) == 4
    assert sum(1 for x in sel if x["fork_depth"] == 3) == 4


def test_v32_search_surface_clean_and_no_answer_leak():
    u = ExperienceUpdater.__new__(ExperienceUpdater)
    trajs = [{"fork_id": "f1", "fork_depth": 1, "reflector_version": "v3", "winner_side": "right", "success_turns": [{"action": "<answer> Nikola Tesla </answer>"}]}]
    kept = u._postprocess_search_experiences([
        {
            "action": "add",
            "experience_type": "task",
            "task_type": "direct_retrieval",
            "trigger": "In Example 2, multi-clause entity lookup.",
            "recommended_action": "<think>plan</think>Search the primary entity and disambiguating year.",
            "avoid_action": "Over-constraining first query",
            "retrieval_text": "Entity lookup with year.",
            "source_examples": [1],
        }
    ], trajs)
    assert len(kept) == 1
    assert "Example 2" not in kept[0]["trigger"]
    assert "<think>" not in kept[0]["recommended_action"]


def test_v32_search_unqualified_replace_downgrades_to_add():
    mem = ExperienceMemory(retrieval_mode="template", load_initial_experiences=False)
    mem.upsert_experience_groups(step_experiences=[{
        "title": "Old",
        "when_to_apply": "Old",
        "principle": "Old",
        "task_type": "general",
        "utility": -0.001,
        "retrieval_count": 12,
        "created_at_step": 5,
    }])
    oid = mem.experiences["step_experiences"][0]["experience_id"]
    m = write_new_experiences(
        mem,
        [{"action": "replace", "replaces_id": oid, "experience_type": "step", "task_type": "general", "trigger": "New", "recommended_action": "New"}],
        step=30,
        replace_min_exposures=30,
        replace_utility_threshold=-0.005,
    )
    assert len(mem.experiences["step_experiences"]) == 2
    assert m["reflector/replace_fallback_to_add"] == 1


def test_v32_search_bounded_batches_512():
    rows = [{"uid": f"q{i//8}", "node_id": f"n{i}", "advantage": 0.5, "kd_weight": 0.0} for i in range(600)]
    plan = node_mixed_plan(rows, [256] * 600, world_size=2, batch_size=512, seed=1, max_mini_batches=0)
    assert len(plan) == 2
    assert sum(len(rk) for mb in plan for rk in mb) == 600
