from agent_system.memory.experience_memory import ExperienceMemory
from agent_system.memory.webshop_reflector_v3 import (
    format_webshop_v3_example,
    postprocess_webshop_v3_experiences,
)
from agent_system.tree.training import write_new_experiences
from agent_system.tree.webshop_phase_runner import detect_webshop_phase_transition


def test_v32_webshop_four_stage_transitions():
    seen = ("init:s0",)
    # Stage D1 -> D2: init -> search_results triggers D2 candidate selection!
    t_d2 = detect_webshop_phase_transition("init", "search_results", "http://x/search_results/s0/red+shirt/1", "search[red shirt]", False, seen)
    assert t_d2 == ("search_results", "search_results:red shirt")
    seen = seen + (t_d2[1],)
    # Stage D2 -> D3: opening first item_page triggers D3 option verification!
    t_d3 = detect_webshop_phase_transition("search_results", "item_page", "http://x/item_page/s0/b012345678", "click[b012345678]", False, seen)
    assert t_d3 == ("item_page", "item_page:b012345678")
    seen = seen + (t_d3[1],)
    # Staying on same item_page does not re-fork
    assert detect_webshop_phase_transition("item_page", "item_page", "http://x/item_page/s0/b012345678", "click[large]", False, seen) is None
    # Stage D3 -> D4: backtracking from item_page to search_results via click[< prev] triggers D4 recovery!
    t_d4 = detect_webshop_phase_transition("item_page", "search_results", "http://x/search_results/s0/red+shirt/1", "click[< prev]", False, seen)
    assert t_d4 == ("search_results", "backtrack_results:1:search_results:red shirt")
    # Backtracking directly to init via back to search also triggers D4 recovery!
    t_d4_init = detect_webshop_phase_transition("item_page", "init", "http://x/init", "click[back to search]", False, seen)
    assert t_d4_init == ("init", "backtrack_init:1")


def test_v32_webshop_reflector_clean_and_no_scope_drop():
    traj = {
        "task": "Buy a countertop microwave under $120",
        "task_type": "item_page",
        "fork_depth": 2,
        "left_subtree_rate": 0.25,
        "right_subtree_rate": 1.0,
        "winner_side": "right",
        "left_action": "<think>buy</think><action>click[buy now]</action>",
        "right_action": "<think>size</think><action>click[black]</action>",
        "anchor_obs": "Item page",
        "success_turns": [{"step": i, "action": f"<action>click[opt{i}]</action>", "obs": "ok"} for i in range(1, 15)],
        "failed_turns": [{"step": 1, "action": "<action>click[buy now]</action>", "obs": "done"}],
    }
    rendered = format_webshop_v3_example(1, traj, {})
    assert "<action>" not in rendered and "<think>" not in rendered
    assert "Step 14:" in rendered  # full trajectory up to 15 steps preserved without skipping middle!

    raw = [
        {
            "action": "add",
            "experience_type": "step",
            "task_type": "general",
            "trigger": "Shopping for a countertop microwave or mini fridge with b09abc1234.",
            "recommended_action": "In Example 1, verify <action>click[description]</action> before click[buy now].",
            "avoid_action": "Buying b09abc1234 unverified",
            "retrieval_text": "Countertop appliance verification.",
            "source_examples": [1],
        },
        {
            "action": "add",
            "experience_type": "task",
            "task_type": "item_page",
            "trigger": "Goal lists multiple options.",
            "recommended_action": "Use search[...] with core nouns and verify options on item_page.",
            "source_examples": [1],
        },
    ]
    kept = postprocess_webshop_v3_experiences(raw, [{"fork_id": "f1", "source_leaf_ids": ["l1"]}])
    assert len(kept) == 2  # neither kitchen product noun nor mismatched task_type is dropped!
    assert "<product>" in kept[0]["trigger"]
    assert "<action>" not in kept[0]["recommended_action"]
    assert "Example 1" not in kept[0]["recommended_action"]
    assert kept[1]["task_type"] == "general"


def test_v32_webshop_unqualified_replace_downgrades_to_add():
    mem = ExperienceMemory(retrieval_mode="template", load_initial_experiences=False)
    mem.upsert_experience_groups(task_experiences=[{
        "title": "Old",
        "when_to_apply": "Old",
        "principle": "Old",
        "task_type": "init",
        "utility": 0.0,
        "retrieval_count": 2,
        "created_at_step": 5,
    }])
    oid = mem.experiences["task_experiences"][0]["experience_id"]
    m = write_new_experiences(
        mem,
        [{"action": "replace", "replaces_id": oid, "experience_type": "task", "task_type": "init", "trigger": "New", "recommended_action": "New"}],
        step=20,
        replace_min_exposures=10,
    )
    assert len(mem.experiences["task_experiences"]) == 2
    assert m["reflector/replace_fallback_to_add"] == 1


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


def test_v32_audit_webshop_zero_margin_continuous_requires_strict_positive():
    from types import SimpleNamespace as NS
    from agent_system.tree import reflector_selection_v3 as select

    t = NS(
        nodes={i: NS(depth=2, new_experience_ids=(), valid=True) for i in ["L", "R"]},
        opsd_min_delta=0.0,
        opsd_min_right_value=0.0,
        sft_reward_threshold=0.0,
    )
    leaves = {
        i: NS(leaf_id=i, node_ids=(i[0],), reward=v)
        for i, v in [("R1", 1.0), ("L1", 1.0), ("L2", 0.3), ("R2", 1.0)]
    }
    audit = dict(left_node_id="L", right_node_id="R", left_leaf_ids=["L1", "L2"], right_leaf_ids=["R1", "R2"], new_experience_ids=[])
    pair = select._paired_leaves(t, audit, leaves)
    assert pair is not None
    assert [x.reward for x in pair[0]] == [1.0, 0.3]
