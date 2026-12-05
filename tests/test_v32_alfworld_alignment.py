import pytest
from agent_system.memory.alfworld_reflector_v3 import (
    format_alfworld_v3_contrast,
    postprocess_alfworld_v3_experiences,
)
from agent_system.memory.experience_memory import ExperienceMemory
from agent_system.tree.alfworld_phase_runner import (
    matches_task_target_object,
    matches_task_target_receptacle,
)
from agent_system.tree.question_batches import node_mixed_plan
from agent_system.tree.training import write_new_experiences


def test_v32_alfworld_slicing_and_tag_stripping():
    traj = {
        "task": "put a clean egg in microwave.",
        "task_type": "pick_clean_then_place_in_recep",
        "fork_depth": 2,
        "left_subtree_rate": 0.0,
        "right_subtree_rate": 1.0,
        "winner_side": "right",
        "left_action": "<think>go</think><action>go to microwave 1</action>",
        "right_action": "<think>clean</think><action>clean egg 2 with sinkbasin 1</action>",
        "anchor_obs": "You pick up the egg 2 from the fridge 1.",
        "success_turns": [
            {"step": 1, "depth": 1, "action": "<action>go to countertop 1</action>", "obs": "Nothing"},
            {"step": 2, "depth": 1, "action": "<action>open fridge 1</action>", "obs": "egg 2"},
            {"step": 3, "depth": 1, "action": "<action>take egg 2 from fridge 1</action>", "obs": "You pick up the egg 2"},
            {"step": 4, "depth": 2, "action": "<think>wash</think><action>clean egg 2 with sinkbasin 1</action>", "obs": "You clean the egg 2"},
            {"step": 5, "depth": 3, "action": "<action>move egg 2 to microwave 1</action>", "obs": "You move the egg 2"},
        ],
        "failed_turns": [
            {"step": 4, "depth": 2, "action": "<action>move egg 2 to microwave 1</action>", "obs": "Nothing happens"},
        ],
    }
    rendered = format_alfworld_v3_contrast(1, traj, {})
    assert "go to countertop 1" not in rendered  # more than 2 steps before fork excluded
    assert "open fridge 1" in rendered and "take egg 2 from fridge 1" in rendered  # last 2 pre-fork steps kept
    assert "clean egg 2 with sinkbasin 1" in rendered  # current phase kept without <action>/<think>
    assert "move egg 2 to microwave 1" in rendered  # full post-fork trajectory to episode end kept!
    assert "<action>" not in rendered and "<think>" not in rendered


def test_v32_no_false_positive_appliance_drop_and_surface_clean():
    raw = [
        {
            "action": "add",
            "experience_type": "step",
            "task_type": "pick_clean_then_place_in_recep",
            "trigger": "The uncleaned target is held and the goal names microwave 1 as its destination.",
            "recommended_action": "In Contrast #1, execute <action>clean <target> with sinkbasin 1</action>. The destination microwave 1 does not supply cleaning.",
            "avoid_action": "Treating the destination microwave as the cleaning appliance",
            "retrieval_text": "Uncleaned target held when destination is microwave.",
            "source_examples": [1],
        }
    ]
    trajs = [{"fork_depth": 2, "anchor_obs": "You pick up the egg 2", "source_leaf_ids": ["l1"]}]
    kept = postprocess_alfworld_v3_experiences(raw, trajs)
    assert len(kept) == 1
    assert "<action>" not in kept[0]["recommended_action"]
    assert "Contrast #1" not in kept[0]["recommended_action"]
    assert "sinkbasin 1" not in kept[0]["recommended_action"]
    assert kept[0]["phase_scope"] == "pick"


def test_v32_fail_open_goal_role_matching():
    assert matches_task_target_object("You pick up the mug 1 from the cabinet 2.", "put a clean mug in microwave.")
    assert not matches_task_target_object("You pick up the microwave 1.", "put a clean mug in microwave.")
    # Unrecognized custom phrasing must fail-open to whole-task word match, never blanket False
    assert matches_task_target_object("You pick up the mug 1.", "custom goal involving a mug somewhere")
    assert matches_task_target_receptacle("You move the mug 1 to the coffeemaker 1.", "custom goal coffeemaker")


def test_v32_unqualified_replace_downgrades_to_add():
    mem = ExperienceMemory(retrieval_mode="template", load_initial_experiences=False)
    mem.upsert_experience_groups(step_experiences=[{
        "title": "Old rule",
        "when_to_apply": "Old trigger",
        "principle": "Old action",
        "task_type": "general",
        "utility": 0.02,
        "retrieval_count": 5,
        "created_at_step": 5,
    }])
    old_id = mem.experiences["step_experiences"][0]["experience_id"]
    metrics = write_new_experiences(
        mem,
        [{
            "action": "replace",
            "replaces_id": old_id,
            "experience_type": "step",
            "task_type": "general",
            "trigger": "Sharper trigger",
            "recommended_action": "Sharper action",
            "evidence": {"source_traj_uids": ["u1"]},
        }],
        step=25,
        replace_min_exposures=10,
        replace_utility_threshold=-0.005,
    )
    assert len(mem.experiences["step_experiences"]) == 2
    assert metrics["reflector/replace_fallback_to_add"] == 1


def test_v32_bounded_node_batches_uncapped():
    rows = [{"uid": f"q{i//4}", "node_id": f"n{i}", "advantage": 1.0, "kd_weight": 1.0 if i < 4 else 0.0} for i in range(20)]
    plan = node_mixed_plan(rows, [100] * 20, world_size=2, batch_size=8, seed=0, max_mini_batches=0)
    assert sum(len(rk) for mb in plan for rk in mb) == 20


def test_v32_audit_two_distinct_fallbacks_on_same_protected_card():
    from agent_system.memory.experience_memory import ExperienceMemory
    from agent_system.tree.training import write_new_experiences

    mem = ExperienceMemory(retrieval_mode="template", load_initial_experiences=False)
    write_new_experiences(
        mem,
        [{"experience_type": "step", "task_type": "general", "trigger": "init rule", "recommended_action": "do init", "action": "add"}],
        step=1,
    )
    old_id = mem.experiences["step_experiences"][0]["experience_id"]
    stats = write_new_experiences(
        mem,
        [
            {"experience_type": "step", "task_type": "general", "trigger": "variant alpha", "recommended_action": "do alpha", "action": "replace", "replaces_id": old_id},
            {"experience_type": "step", "task_type": "general", "trigger": "variant beta", "recommended_action": "do beta", "action": "replace", "replaces_id": old_id},
        ],
        step=4,
        replace_min_exposures=15,
        replace_protect_recent_steps=10,
    )
    assert len(mem.experiences["step_experiences"]) == 3
    assert stats["bank/added"] == 2
    assert stats["reflector/replace_fallback_to_add"] == 2
    assert stats["reflector/skipped_invalid_replace"] == 0

    # Also verify genuine duplicate replace on an eligible negative card only replaces once
    mem2 = ExperienceMemory(retrieval_mode="template", load_initial_experiences=False)
    write_new_experiences(
        mem2,
        [{"experience_type": "step", "task_type": "general", "trigger": "bad old", "recommended_action": "do bad", "action": "add"}],
        step=1,
    )
    bad_id = mem2.experiences["step_experiences"][0]["experience_id"]
    mem2.experiences["step_experiences"][0].update(utility=-0.05, retrieval_count=35)
    stats2 = write_new_experiences(
        mem2,
        [
            {"experience_type": "step", "task_type": "general", "trigger": "good fix 1", "recommended_action": "do fix 1", "action": "replace", "replaces_id": bad_id},
            {"experience_type": "step", "task_type": "general", "trigger": "good fix 2", "recommended_action": "do fix 2", "action": "replace", "replaces_id": bad_id},
        ],
        step=25,
        replace_min_exposures=15,
        replace_protect_recent_steps=10,
    )
    assert len(mem2.experiences["step_experiences"]) == 1
    assert stats2["bank/replaced"] == 1
    assert stats2["reflector/skipped_invalid_replace"] == 1


def test_v32_audit_replace_exposure_and_protection_boundaries():
    from agent_system.memory.experience_memory import ExperienceMemory
    from agent_system.tree.training import write_new_experiences

    req_exp = 30 if "t79" in __file__ else 15
    prot = 15 if "t79" in __file__ else 10

    # 1 exposure below threshold -> downgraded to add, old card preserved
    mem = ExperienceMemory(retrieval_mode="template", load_initial_experiences=False)
    write_new_experiences(
        mem,
        [{"experience_type": "step", "task_type": "general", "trigger": "old card", "recommended_action": "act old", "action": "add"}],
        step=1,
    )
    oid = mem.experiences["step_experiences"][0]["experience_id"]
    mem.experiences["step_experiences"][0].update(utility=-0.02, retrieval_count=req_exp - 1)
    st_below = write_new_experiences(
        mem,
        [{"experience_type": "step", "task_type": "general", "trigger": "new card", "recommended_action": "act new", "action": "replace", "replaces_id": oid}],
        step=1 + prot,
        replace_min_exposures=req_exp,
        replace_protect_recent_steps=prot,
    )
    assert st_below["bank/replaced"] == 0
    assert st_below["bank/added"] == 1
    assert len(mem.experiences["step_experiences"]) == 2

    # 1 step before protection expires -> downgraded to add, old card preserved
    mem_p = ExperienceMemory(retrieval_mode="template", load_initial_experiences=False)
    write_new_experiences(
        mem_p,
        [{"experience_type": "step", "task_type": "general", "trigger": "old card p", "recommended_action": "act old p", "action": "add"}],
        step=1,
    )
    oid_p = mem_p.experiences["step_experiences"][0]["experience_id"]
    mem_p.experiences["step_experiences"][0].update(utility=-0.02, retrieval_count=req_exp)
    st_prot = write_new_experiences(
        mem_p,
        [{"experience_type": "step", "task_type": "general", "trigger": "new card p", "recommended_action": "act new p", "action": "replace", "replaces_id": oid_p}],
        step=prot,
        replace_min_exposures=req_exp,
        replace_protect_recent_steps=prot,
    )
    assert st_prot["bank/replaced"] == 0
    assert st_prot["bank/added"] == 1

    # Exactly at exposure & protection boundary -> replaces old card
    mem_ok = ExperienceMemory(retrieval_mode="template", load_initial_experiences=False)
    write_new_experiences(
        mem_ok,
        [{"experience_type": "step", "task_type": "general", "trigger": "old card ok", "recommended_action": "act old ok", "action": "add"}],
        step=1,
    )
    oid_ok = mem_ok.experiences["step_experiences"][0]["experience_id"]
    mem_ok.experiences["step_experiences"][0].update(utility=-0.02, retrieval_count=req_exp)
    st_ok = write_new_experiences(
        mem_ok,
        [{"experience_type": "step", "task_type": "general", "trigger": "new card ok", "recommended_action": "act new ok", "action": "replace", "replaces_id": oid_ok}],
        step=1 + prot,
        replace_min_exposures=req_exp,
        replace_protect_recent_steps=prot,
    )
    assert st_ok["bank/replaced"] == 1
    assert len(mem_ok.experiences["step_experiences"]) == 1


def test_v32_audit_alfworld_lamp_milestone_checks_target_lamp():
    import ast, re, typing
    from pathlib import Path

    runner_path = Path(__file__).resolve().parents[1] / "agent_system/tree/alfworld_phase_runner.py"
    tree = ast.parse(runner_path.read_text(encoding="utf-8"))
    wanted = {
        "PICK_MILESTONE_PREFIXES", "PROCESS_MILESTONE_PREFIXES", "PLACE_MILESTONE_PREFIXES",
        "ALL_MILESTONE_GROUPS", "_OBJ_EXTRACT_RE", "_DEST_RECEP_RE", "_TURN_ON_RE",
        "_parse_task_goal_roles", "_word_boundary_token_match", "_norm_token",
        "extract_milestone_object_instance", "matches_task_target_object",
        "matches_task_target_receptacle", "detect_phase_milestone",
    }
    selected = []
    for n in tree.body:
        label = getattr(n, "name", None)
        if isinstance(n, ast.Assign) and isinstance(n.targets[0], ast.Name):
            label = n.targets[0].id
        if label in wanted:
            selected.append(n)
    ns = {**vars(typing), "re": re}
    exec(compile(ast.Module(selected, type_ignores=[]), str(runner_path), "exec"), ns)
    det = ns["detect_phase_milestone"]

    for obj, goal in [
        ("clock", "look at clock under the desklamp"),
        ("pen", "examine the pen with the desklamp"),
    ]:
        # Correct lamp -> process milestone
        assert det("You turn on the desklamp 1.", False, task_desc=goal, task_type="look_at_obj_in_light") == "process"
        # Wrong lamp (floorlamp) -> None
        assert det("You turn on the floorlamp 1.", False, task_desc=goal, task_type="look_at_obj_in_light") is None
        # Correct object -> pick milestone; wrong object -> None
        assert det(f"You pick up the {obj} 1 from the desk 1.", False, task_desc=goal, task_type="look_at_obj_in_light") == "pick"
        assert det("You pick up the apple 1 from the desk 1.", False, task_desc=goal, task_type="look_at_obj_in_light") is None
        # Terminal won=True -> None (episode already succeeded)
        assert det("You turn on the desklamp 1.", True, task_desc=goal, task_type="look_at_obj_in_light") is None
