"""Unit tests verifying all 4 ALFWorld Leg 1 fixes:
1. Sub-phase milestone scope isolation (`pick` vs `process` vs `place`) 鈥?0% cross-subphase bleed.
2. Section B solved-family annealing under `natural_phase_buckets=True` 鈥?0% false "0% family" backfill.
3. Causal-horizon Step pairing (`_paired_leaves`) 鈥?rescues tied `1v1`/`0v0` local wins & rejects slow-winner luck, plus `D>=2` single-phase trajectory slicing (`format_alfworld_v3_contrast`).
4. Semantic near-duplicate guard in `ExperienceMemory.upsert_experience_groups`.
"""
from types import SimpleNamespace
import os

from agent_system.memory.alfworld_reflector_v3 import (
    format_alfworld_v3_contrast,
    infer_alfworld_step_phase_scope,
    postprocess_alfworld_v3_experiences,
)
from agent_system.memory.experience_memory import ExperienceMemory
from agent_system.tree.alfworld_phase_runner import AlfWorldBranchState, build_alfworld_step_scope
from agent_system.tree.reflector_selection_v3 import _paired_leaves, select_window_reflector_contrasts


def test_1_subphase_scope_isolation_zero_misrouting():
    os.environ["EDGE_EMBED_URL"] = "http://127.0.0.1:29700"
    mem = ExperienceMemory(
        retrieval_mode="embedding",
        load_initial_experiences=False,
        similarity_threshold=0.40,
        step_similarity_threshold=0.40,
    )
    mem.experiences["step_experiences"] = [
        {
            "experience_id": "s_heat_pick",
            "task_type": "pick_heat_then_place_in_recep",
            "phase_scope": "pick",
            "trigger": "Holding an unheated target object",
            "recommended_action": "Go to microwave and heat target object with microwave.",
            "retrieval_text": "After picking up the target object for a hot task before heating",
        },
        {
            "experience_id": "s_heat_proc",
            "task_type": "pick_heat_then_place_in_recep",
            "phase_scope": "process",
            "trigger": "Confirmed heating of carried target object",
            "recommended_action": "Go directly to destination receptacle and move target there.",
            "retrieval_text": "After heating the target object with microwave placement remains",
        },
        {
            "experience_id": "s_p2_place",
            "task_type": "pick_two_obj_and_place",
            "phase_scope": "place",
            "trigger": "First matching object has been placed in destination",
            "recommended_action": "Leave first object in destination and search unchecked containers for second object.",
            "retrieval_text": "After placing first matching object in destination second object required",
        },
        {
            "experience_id": "s_p2_pick",
            "task_type": "pick_two_obj_and_place",
            "phase_scope": "pick",
            "trigger": "Holding a matching target object ready for placement",
            "recommended_action": "Carry held target directly to destination receptacle and move it there.",
            "retrieval_text": "After picking up a matching target object for two-object placement",
        },
    ]

    st_d2_heat = AlfWorldBranchState(
        uid="q0", question="put a hot apple in fridge.", data_source="pick_heat_then_place_in_recep",
        game_index=0, split="train", session_id="s0", current_obs="You pick up the apple 1.",
        last_milestone="You pick up the apple 1 from the countertop 1.", last_milestone_type="pick",
    )
    st_d3_heat = AlfWorldBranchState(
        uid="q0", question="put a hot apple in fridge.", data_source="pick_heat_then_place_in_recep",
        game_index=0, split="train", session_id="s0", current_obs="You heat the apple 1 using the microwave 1.",
        last_milestone="You heat the apple 1 using the microwave 1.", last_milestone_type="process",
    )
    st_d4_p2 = AlfWorldBranchState(
        uid="q1", question="find two statue and put them in sidetable.", data_source="pick_two_obj_and_place",
        game_index=1, split="train", session_id="s1", current_obs="You pick up the statue 2.",
        last_milestone="You pick up the statue 2 from the shelf 1.", last_milestone_type="pick",
    )

    scopes = [
        build_alfworld_step_scope(st_d2_heat),
        build_alfworld_step_scope(st_d3_heat),
        build_alfworld_step_scope(st_d4_p2),
    ]
    assert scopes == [
        "pick_heat_then_place_in_recep@pick",
        "pick_heat_then_place_in_recep@process",
        "pick_two_obj_and_place@pick",
    ]
    queries = [
        "Task: put a hot apple in fridge. Event: You pick up the apple 1. Observation: You pick up the apple 1.",
        "Task: put a hot apple in fridge. Event: You heat the apple 1 using the microwave 1. Observation: heated.",
        "Task: find two statue and put them in sidetable. Event: You pick up the statue 2. Observation: holding statue 2.",
    ]
    res = mem.retrieve_step_experiences_batch(queries, top_k=6, scope_filter_task_types=scopes)
    assert "s_heat_pick" in res[0]["experience_ids"] and "s_heat_proc" not in res[0]["experience_ids"]
    assert "s_heat_proc" in res[1]["experience_ids"] and "s_heat_pick" not in res[1]["experience_ids"]
    assert "s_p2_pick" in res[2]["experience_ids"] and "s_p2_place" not in res[2]["experience_ids"]


def test_2_section_b_never_backfills_already_solved_families():
    cands = [
        {
            "task": "cool apple 1", "data_source": "pick_cool_then_place_in_recep",
            "fork_id": "f1", "fork_depth": 1, "contrast_source": "positive_rescue",
            "left_action": "<action>go to shelf 1</action>", "right_action": "<action>go to fridge 1</action>",
            "left_subtree_rate": 0.0, "right_subtree_rate": 1.0,
        },
        {
            "task": "cool mug hard", "data_source": "pick_cool_then_place_in_recep",
            "fork_id": "zf_solved", "fork_depth": 1, "contrast_source": "zero_success_failure",
            "left_action": "", "right_action": "", "left_subtree_rate": 0.0, "right_subtree_rate": 0.0,
        },
    ]
    sel = select_window_reflector_contrasts(
        cands, k=12, per_bucket=4, seed=0, include_positive_rescues=True, natural_phase_buckets=True
    )
    assert len(sel) == 1
    assert all(x["contrast_source"] != "zero_success_failure" for x in sel)


def test_3_causal_horizon_step_pairing_and_phase_slice():
    nodes = {
        "L2": SimpleNamespace(valid=True, depth=2, new_experience_ids=[]),
        "L2_b": SimpleNamespace(valid=True, depth=2, new_experience_ids=[]),
        "L2_c": SimpleNamespace(valid=True, depth=2, new_experience_ids=[]),
        "L2_d": SimpleNamespace(valid=True, depth=2, new_experience_ids=[]),
        "R2": SimpleNamespace(valid=True, depth=2, new_experience_ids=["step_1"]),
        "D3_L": SimpleNamespace(valid=True, depth=3, new_experience_ids=[]),
        "D3_R": SimpleNamespace(valid=True, depth=3, new_experience_ids=[]),
    }

    def _phase_nodes(root_id):
        return [nodes["L2"], nodes["L2_b"], nodes["L2_c"], nodes["L2_d"]] if root_id == "L2" else [nodes["R2"]]

    tree = SimpleNamespace(nodes=nodes, phase_nodes_for_root=_phase_nodes, opsd_min_delta=0.0, opsd_min_right_value=0.0)
    # 1v1 tie where R solved D2 in 1 step while L took 4 steps -> rescued!
    leaves_tie = {
        "ll": SimpleNamespace(leaf_id="ll", reward=1.0, node_ids=("L2", "L2_b", "L2_c", "L2_d", "D3_L")),
        "lr": SimpleNamespace(leaf_id="lr", reward=1.0, node_ids=("R2", "D3_R")),
    }
    audit_tie = {
        "left_node_id": "L2", "right_node_id": "R2",
        "left_leaf_ids": ["ll"], "right_leaf_ids": ["lr"],
        "left_mean": 1.0, "right_mean": 1.0, "new_experience_ids": ["step_1"],
    }
    res_tie = _paired_leaves(tree, audit_tie, leaves_tie, include_positive_rescues=True)
    assert res_tie is not None and res_tie[3] == "right"

    # Slow R (4 steps) vs fast L (1 step) where R won downstream by luck -> pure-phase awards L!
    def _phase_nodes_slow_r(root_id):
        return [nodes["L2"]] if root_id == "L2" else [nodes["R2"], nodes["L2_b"], nodes["L2_c"], nodes["L2_d"]]

    tree_slow = SimpleNamespace(nodes=nodes, phase_nodes_for_root=_phase_nodes_slow_r, opsd_min_delta=0.0, opsd_min_right_value=0.0)
    leaves_luck = {
        "ll": SimpleNamespace(leaf_id="ll", reward=0.0, node_ids=("L2", "D3_L")),
        "lr": SimpleNamespace(leaf_id="lr", reward=1.0, node_ids=("R2", "L2_b", "L2_c", "L2_d", "D3_R")),
    }
    audit_luck = {
        "left_node_id": "L2", "right_node_id": "R2",
        "left_leaf_ids": ["ll"], "right_leaf_ids": ["lr"],
        "left_mean": 0.0, "right_mean": 1.0, "new_experience_ids": ["step_1"],
    }
    res_pure_l = _paired_leaves(tree_slow, audit_luck, leaves_luck, include_positive_rescues=True)
    assert res_pure_l is not None and res_pure_l[3] == "left"

    # Both completed phase within 1 step of each other (1 vs 2 steps) -> current phase is a tie (None), even if R won downstream!
    def _phase_nodes_tie_step(root_id):
        return [nodes["L2"]] if root_id == "L2" else [nodes["R2"], nodes["L2_b"]]

    tree_tie_step = SimpleNamespace(nodes=nodes, phase_nodes_for_root=_phase_nodes_tie_step, opsd_min_delta=0.0, opsd_min_right_value=0.0)
    assert _paired_leaves(tree_tie_step, audit_luck, leaves_luck, include_positive_rescues=True) is None

    # D>=2 phase slicing hides D3 move spoiler from D2 step contrast
    traj = {
        "task": "clean kettle and put in stoveburner.",
        "task_type": "pick_clean_then_place_in_recep",
        "fork_depth": 2,
        "anchor_obs": "You pick up the kettle 3 from the countertop 1.",
        "left_action": "<action>go to stoveburner 1</action>",
        "right_action": "<action>go to sinkbasin 1</action>",
        "left_subtree_rate": 0.0, "right_subtree_rate": 1.0,
        "success_turns": [
            {"depth": 1, "action": "<action>take kettle 3 from countertop 1</action>", "observation": "You pick up the kettle 3."},
            {"depth": 2, "action": "<action>go to sinkbasin 1</action>", "observation": "You arrive at sinkbasin 1."},
            {"depth": 2, "action": "<action>clean kettle 3 with sinkbasin 1</action>", "observation": "You clean the kettle 3."},
            {"depth": 3, "action": "<action>move kettle 3 to stoveburner 1</action>", "observation": "You move the kettle 3."},
        ],
        "failed_turns": [
            {"depth": 2, "action": "<action>go to stoveburner 1</action>", "observation": "You arrive at stoveburner 1."},
        ],
    }
    fmt = format_alfworld_v3_contrast(1, traj, {})
    assert "phase_scope=pick" in fmt
    assert "clean kettle 3 with sinkbasin 1" in fmt
    assert "History before fork:" in fmt and "move kettle 3 to stoveburner 1" in fmt

    # Postprocessor binds phase_scope deterministically from anchor_obs and strips instance IDs without sentence chopping
    cleaned = postprocess_alfworld_v3_experiences([{
        "action": "add", "experience_type": "step", "task_type": "pick_clean_then_place_in_recep",
        "trigger": "Target kettle 3 has been picked up, cleaning not confirmed.",
        "recommended_action": "Go to sinkbasin 1 and execute clean <target> with sinkbasin. After confirmed cleaning, go to destination and move <target> to <receptacle>.",
        "retrieval_text": "holding uncleaned target object",
        "source_examples": [1],
    }], [traj])
    assert cleaned[0]["phase_scope"] == "pick"
    assert "kettle 3" not in cleaned[0]["trigger"] and "sinkbasin 1" not in cleaned[0]["recommended_action"]
    assert "After confirmed cleaning, go to destination and move <target> to <receptacle>." in cleaned[0]["recommended_action"]


def test_4_semantic_near_duplicate_guard():
    from agent_system.tree.training import write_new_experiences

    os.environ["EDGE_EMBED_URL"] = "http://127.0.0.1:29700"
    mem = ExperienceMemory(
        retrieval_mode="embedding",
        load_initial_experiences=False,
    )
    r1 = {
        "action": "add",
        "experience_type": "task",
        "task_type": "pick_cool_then_place_in_recep",
        "trigger": "The goal requires cooling an exact object type and placing it in a specified receptacle.",
        "recommended_action": "Find and take an exact match, go to fridge, cool with fridge, then move to destination.",
        "retrieval_text": "cooling a target object with fridge and placing it in destination receptacle",
    }
    r2_clone = {
        "action": "add",
        "experience_type": "task",
        "task_type": "pick_cool_then_place_in_recep",
        "trigger": "When the task requires cooling a named object type and placing that object in a receptacle.",
        "recommended_action": "Search for an exact match, keep it held, cool it with fridge, and move it to the destination.",
        "retrieval_text": "cooling a requested object type in fridge and moving it to target receptacle",
    }
    r3_distinct = {
        "action": "add",
        "experience_type": "task",
        "task_type": "pick_cool_then_place_in_recep",
        "trigger": "Searching kitchen receptacles for a drinkware target when distractors are nearby.",
        "recommended_action": "Check countertop, cabinet, sinkbasin, and diningtable first; distinguish mug from cup and pan from pot.",
        "retrieval_text": "kitchen receptacle search priority and mug vs cup disambiguation",
    }
    write_new_experiences(mem, [r1], 5)
    assert len(mem.experiences["task_experiences"]) == 1
    write_new_experiences(mem, [r2_clone], 10)
    assert len(mem.experiences["task_experiences"]) == 1
    write_new_experiences(mem, [r3_distinct], 15)
    assert len(mem.experiences["task_experiences"]) == 2

    # End-to-end roundtrip: postprocess -> write_new_experiences preserves phase_scope on step rules
    step_raw = postprocess_alfworld_v3_experiences([{
        "action": "add",
        "experience_type": "step",
        "task_type": "pick_heat_then_place_in_recep",
        "phase_scope": "process",
        "trigger": "Heating confirmed on held target object",
        "recommended_action": "Carry heated target directly to destination receptacle and move it there.",
        "retrieval_text": "confirmed heating on carried target object",
    }], [])
    write_new_experiences(mem, step_raw, 20)
    assert mem.experiences["step_experiences"][0].get("phase_scope") == "process"

