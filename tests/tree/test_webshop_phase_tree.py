"""Zero-mock unit & integration tests for WebShop Phase-Tree (all 3 legs + live HTTP server)."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from agent_system.tree.core import DecisionNode, ForkRecord, Leaf, TreeRollout
from agent_system.tree.webshop_phase_runner import (
    WebShopBranchState,
    WebShopHttpPoolClient,
    build_webshop_prompt,
    detect_webshop_phase_transition,
    extract_webshop_task,
    format_webshop_obs,
    parse_webshop_page_dedup_key,
)
from agent_system.tree.reflector_selection_v3 import _paired_leaves, select_window_reflector_contrasts
from agent_system.memory.webshop_reflector_v3 import (
    WEBSHOP_TASK_TYPES,
    build_webshop_v3_analysis_prompt,
    postprocess_webshop_v3_experiences,
    strip_webshop_asins,
)
from agent_system.memory.experience_updater import ExperienceUpdater
from agent_system.environments.prompts.webshop import (
    WEBSHOP_TEMPLATE,
    WEBSHOP_TEMPLATE_NO_HIS,
    WEBSHOP_TEMPLATE_WITH_MEMORY,
)


def test_1_zero_boilerplate_bank_free_prompts():
    assert "Retrieved Relevant Experience" not in WEBSHOP_TEMPLATE
    assert "Retrieved Relevant Experience" not in WEBSHOP_TEMPLATE_NO_HIS
    assert "No external general" not in WEBSHOP_TEMPLATE
    assert "Apply these tips silently" in WEBSHOP_TEMPLATE_WITH_MEMORY


def test_2_page_phase_transition_and_dedup():
    seen = ("init:s0",)
    t1 = detect_webshop_phase_transition("init", "search_results", "http://127.0.0.1:3000/search_results/s0/red+shoes/1", "search[red shoes]", False, seen)
    assert t1 == ("search_results", "search_results:red shoes")
    seen = seen + (t1[1],)
    t2 = detect_webshop_phase_transition("search_results", "item_page", "http://127.0.0.1:3000/item_page/s0/b078gwrc1j", "click[b078gwrc1j]", False, seen)
    assert t2 == ("item_page", "item_page:b078gwrc1j")
    seen = seen + (t2[1],)
    assert detect_webshop_phase_transition("item_page", "item_page", "http://127.0.0.1:3000/item_page/s0/b078gwrc1j", "click[size 9]", False, seen) is None
    t3 = detect_webshop_phase_transition("item_page", "search_results", "http://127.0.0.1:3000/search_results/s0/red+shoes/1", "click[< prev]", False, seen)
    assert t3 == ("search_results", "backtrack_results:1:search_results:red shoes")
    seen = seen + (t3[1],)
    t_pag = detect_webshop_phase_transition("search_results", "search_results", "http://127.0.0.1:3000/search_results/s0/red+shoes/2", "click[next >]", False, seen)
    assert t_pag is None
    assert detect_webshop_phase_transition("item_page", "done", "http://127.0.0.1:3000/done", "click[buy now]", True, seen) is None

def test_3_continuous_reward_sft_and_opsd_gating():
    tree = TreeRollout(
        sft_difficulty_weighting=True,
        sft_length_normalize=True,
        opsd_max_steps_per_phase=0,
        sft_reward_threshold=0.999,
        opsd_min_delta=0.15,
        opsd_min_right_value=0.50,
    )
    st = WebShopBranchState(uid="q0", question="buy red shoe", goal_idx=500, session_id="s0", current_obs="obs", available_actions={"has_search_bar": True, "clickables": []})

    def _add_node(nid, parent, fork_id, branch, act, exp_ids=(), teacher=""):
        tree.nodes[nid] = DecisionNode(
            uid="q0", node_id=nid, parent_id=parent, fork_id=fork_id, depth=1, branch=branch,
            state_before=st, new_experience_ids=exp_ids,
            actual_prompt_text="p_act", noexp_prompt_text="p_no",
            action=act, valid=True, source="tree",
            phase_root_node_id=nid, phase_step_index=0, teacher_prompt_text=teacher,
        )

    # Fork 1: partial noise 0.25 -> 0.33 (delta=0.08 < 0.15 AND r_mean=0.33 < 0.50) -> MUST NOT gate OPSD or SFT!
    _add_node("nL1", None, "f1", "L", "<action>search[a]</action>")
    _add_node("nR1", None, "f1", "R", "<action>search[b]</action>", exp_ids=("task_1",), teacher="p_t")
    tree.forks["f1"] = ForkRecord("f1", "q0", 1, "nL1", "nR1", ("task_1",), (0.0,))
    tree.leaves.append(Leaf("q0", "lL1", ("nL1",), 0.25, "init", "tree"))
    tree.leaves.append(Leaf("q0", "lR1", ("nR1",), 0.33, "init", "tree"))

    # Fork 2: real rescue 0.67 -> 1.00 (delta=0.33 >= 0.15 AND r_mean=1.00 >= 0.50) -> MUST gate OPSD AND SFT ONLY on 1.00!
    _add_node("nL2", None, "f2", "L", "<action>click[b01]</action>")
    _add_node("nR2", None, "f2", "R", "<action>click[b02]</action>", exp_ids=("step_1",), teacher="p_t")
    tree.forks["f2"] = ForkRecord("f2", "q0", 2, "nL2", "nR2", ("step_1",), (0.0,))
    tree.leaves.append(Leaf("q0", "lL2", ("nL2",), 0.67, "search_results", "tree"))
    tree.leaves.append(Leaf("q0", "lR2", ("nR2",), 1.00, "search_results", "tree"))

    audits = {a["fork_id"]: a for a in tree.evaluate_forks()}
    assert audits["f1"]["gate"] is False, f"f1 should not gate: {audits['f1']}"
    assert audits["f2"]["gate"] is True, f"f2 should gate: {audits['f2']}"

    rows = {r["node_id"]: r for r in tree.expanded_rows()}
    assert rows["nL1"]["sft_weight"] == 0.0
    assert rows["nR1"]["sft_weight"] == 0.0
    assert rows["nL2"]["sft_weight"] == 0.0, "0.67 partial purchase must NOT get SFT weight!"
    assert rows["nR2"]["sft_weight"] > 0.0, "1.00 exact purchase MUST get SFT weight!"
    assert rows["nL2"]["kd_weight"] > 0.0, "Gated fork f2 MUST get OPSD weight on student L phase!"
    assert rows["nL1"]["kd_weight"] == 0.0

    # Paired leaves for continuous 1.00 vs 0.67 contrast!
    leaf_map = {l.leaf_id: l for l in tree.leaves}
    pair = _paired_leaves(tree, audits["f2"], leaf_map, include_positive_rescues=True)
    assert pair is not None and pair[0][0].leaf_id == "lR2" and pair[0][1].leaf_id == "lL2", pair


def test_4_webshop_reflector_v3_hygiene_and_domain_routing():
    assert strip_webshop_asins("Click b078gwrc1j then buy now") == "Click <product> then buy now"
    raw = [
        {
            "action": "add", "experience_type": "step", "task_type": "item_page",
            "trigger": "On item page for b078gwrc1j missing required size",
            "recommended_action": "Click < prev to inspect another candidate instead of buying b078gwrc1j",
            "avoid_action": "Clicking buy now before selecting size",
            "retrieval_text": "item page missing required size option",
        },
        {
            "action": "add", "experience_type": "step", "task_type": "general",
            "trigger": "Bad cross-domain leak",
            "recommended_action": "Use <search>query</search> or heat with microwave",
        },
    ]
    cleaned = postprocess_webshop_v3_experiences(raw, [])
    assert len(cleaned) == 1, cleaned
    assert "b078gwrc1j" not in cleaned[0]["recommended_action"].lower()
    assert cleaned[0]["task_type"] == "item_page"

    # Ensure ExperienceUpdater routes webshop_v3 BEFORE alfworld_v3 even though actions have <action>!
    upd = ExperienceUpdater.__new__(ExperienceUpdater)
    dom = upd._prompt_domain({}, [{"task_type": "search_results", "left_action": "<action>click[b01]</action>", "right_action": "<action>click[b02]</action>"}])
    assert dom == "webshop_v3", f"Expected webshop_v3, got {dom}"


def test_5_live_http_webshop_v2_pool_and_clone():
    pool = WebShopHttpPoolClient(server_urls=["http://127.0.0.1:29671", "http://127.0.0.1:29672", "http://127.0.0.1:29673", "http://127.0.0.1:29674"])
    try:
        res = pool.reset_batch([{"qidx": 0, "goal_idx": 500}, {"qidx": 1, "goal_idx": 501}])
        assert len(res) == 2 and res[0]["page_name"] == "init"
        s0, s1 = res[0]["session_id"], res[1]["session_id"]
        st = pool.step_batch([(s0, "search[shoes]"), (s1, "search[shirt]")])
        assert st[0]["page_name"] == "search_results" and st[1]["page_name"] == "search_results"
        cl = pool.clone_session(s0)
        assert cl["page_name"] == "search_results"
        # Independent divergence after clone
        c_sid = cl["child_session_id"]
        div = pool.step_batch([(s0, "click[next >]"), (c_sid, "click[back to search]")])
        assert div[0]["page_name"] == "search_results"
        assert div[1]["page_name"] == "init"
    finally:
        pool.close_all()




def test_6_continuous_paired_leaves_rejects_noise():
    from types import SimpleNamespace
    from agent_system.tree.reflector_selection_v3 import _paired_leaves
    tree = SimpleNamespace(
        nodes={"L": SimpleNamespace(valid=True, depth=3), "R": SimpleNamespace(valid=True, depth=3)},
        opsd_min_delta=0.15,
        opsd_min_right_value=0.50,
    )
    leaves_noise = {
        "l1": SimpleNamespace(leaf_id="l1", reward=0.0, node_ids=("L",)),
        "l2": SimpleNamespace(leaf_id="l2", reward=0.25, node_ids=("L",)),
        "r1": SimpleNamespace(leaf_id="r1", reward=0.10, node_ids=("R",)),
        "r2": SimpleNamespace(leaf_id="r2", reward=0.20, node_ids=("R",)),
    }
    audit_noise = {
        "left_node_id": "L", "right_node_id": "R",
        "left_leaf_ids": ["l1", "l2"], "right_leaf_ids": ["r1", "r2"],
        "left_mean": 0.125, "right_mean": 0.150, "new_experience_ids": ["S1"],
    }
    assert _paired_leaves(tree, audit_noise, leaves_noise, include_positive_rescues=True) is None

    leaves_low = {
        "l1": SimpleNamespace(leaf_id="l1", reward=0.0, node_ids=("L",)),
        "r1": SimpleNamespace(leaf_id="r1", reward=0.30, node_ids=("R",)),
    }
    audit_low = {
        "left_node_id": "L", "right_node_id": "R",
        "left_leaf_ids": ["l1"], "right_leaf_ids": ["r1"],
        "left_mean": 0.0, "right_mean": 0.30, "new_experience_ids": ["S1"],
    }
    assert _paired_leaves(tree, audit_low, leaves_low, include_positive_rescues=True) is None

    leaves_ok = {
        "l1": SimpleNamespace(leaf_id="l1", reward=0.50, node_ids=("L",)),
        "r1": SimpleNamespace(leaf_id="r1", reward=0.85, node_ids=("R",)),
    }
    audit_ok = {
        "left_node_id": "L", "right_node_id": "R",
        "left_leaf_ids": ["l1"], "right_leaf_ids": ["r1"],
        "left_mean": 0.50, "right_mean": 0.85, "new_experience_ids": ["S1"],
    }
    pair = _paired_leaves(tree, audit_ok, leaves_ok, include_positive_rescues=True)
    assert pair is not None and pair[0][0].reward == 0.85 and pair[0][1].reward == 0.50

    # D1 subtree with 1/8 exact 1.0 win (r_mean=0.125, r_max=1.0) MUST pass when min_delta=0.05!
    tree_d1 = SimpleNamespace(
        nodes={"L": SimpleNamespace(valid=True, depth=1), "R": SimpleNamespace(valid=True, depth=1)},
        opsd_min_delta=0.05,
        opsd_min_right_value=0.50,
    )
    leaves_d1 = {
        **{f"l{i}": SimpleNamespace(leaf_id=f"l{i}", reward=0.0, node_ids=("L",)) for i in range(8)},
        "r0": SimpleNamespace(leaf_id="r0", reward=1.0, node_ids=("R",)),
        **{f"r{i}": SimpleNamespace(leaf_id=f"r{i}", reward=0.25 if i == 1 else 0.0, node_ids=("R",)) for i in range(1, 8)},
    }
    audit_d1 = {
        "left_node_id": "L", "right_node_id": "R",
        "left_leaf_ids": [f"l{i}" for i in range(8)],
        "right_leaf_ids": [f"r{i}" for i in range(8)],
        "left_mean": 0.0, "right_mean": 1.25 / 8.0, "new_experience_ids": ["T1"],
    }
    pair_d1 = _paired_leaves(tree_d1, audit_d1, leaves_d1, include_positive_rescues=True)
    assert pair_d1 is not None and pair_d1[0][0].reward == 1.0 and pair_d1[0][1].reward == 0.0


def test_7_webshop_search_action_dedup():
    from agent_system.tree.reflector_selection_v3 import _action_difference
    assert _action_difference(
        "<action>search[red running shoes men]</action>",
        "<action>search[blue dress boots women]</action>",
    ) is not None
    assert _action_difference(
        "<action>search[mens waterproof running shoes]</action>",
        "<action>search[mens waterproof running shoes!]</action>",
    ) is None


def test_8_clone_batch_and_deterministic_val():
    import sys
    sys.path.insert(0, "/home/zehao/echo-collab/T079/env_services/webshop")
    from http_webshop_env import build_http_webshop_envs
    urls = [f"http://127.0.0.1:{p}" for p in (29671, 29672, 29673, 29674)]
    pool = WebShopHttpPoolClient(server_urls=urls)
    try:
        res = pool.reset_batch([{"qidx": i, "goal_idx": 500 + i} for i in range(4)])
        sids = [r["session_id"] for r in res]
        clones = pool.clone_batch(sids)
        assert len(clones) == 4
        assert len({c["child_session_id"] for c in clones}) == 4
    finally:
        pool.close_all()

    val = build_http_webshop_envs(seed=1000, env_num=8, group_n=1, is_train=False, server_urls=urls)
    try:
        obs1, _ = val.reset()
        obs2, _ = val.reset()
        assert obs1 == obs2, "Validation goals MUST be deterministic across resets!"
    finally:
        val.close()




def test_9_p1_2_no_inverted_pair_and_convex_threshold():
    from types import SimpleNamespace
    from agent_system.tree.reflector_selection_v3 import _paired_leaves
    tree = SimpleNamespace(
        nodes={"L": SimpleNamespace(valid=True, depth=3), "R": SimpleNamespace(valid=True, depth=3)},
        opsd_min_delta=0.10,
        opsd_min_right_value=0.999,
    )
    leaves = {
        "l1": SimpleNamespace(leaf_id="l1", reward=0.75, node_ids=("L",)),
        "l2": SimpleNamespace(leaf_id="l2", reward=0.0, node_ids=("L",)),
        "r1": SimpleNamespace(leaf_id="r1", reward=1.0, node_ids=("R",)),
        "r2": SimpleNamespace(leaf_id="r2", reward=0.55, node_ids=("R",)),
    }
    audit = {
        "left_node_id": "L", "right_node_id": "R",
        "left_leaf_ids": ["l1", "l2"], "right_leaf_ids": ["r1", "r2"],
        "left_mean": 0.375, "right_mean": 0.775, "new_experience_ids": ["S1"],
    }
    pair = _paired_leaves(tree, audit, leaves, include_positive_rescues=True)
    assert pair is not None
    w, l = pair[0]
    assert w.reward - l.reward >= 0.10 and w.reward >= 0.999


def test_10_p1_3_preserve_depth_buckets_keeps_d4():
    from agent_system.tree.reflector_selection_v3 import _stratified_random_bucket_select
    cands = [
        {"fork_id": "q0:d3", "question_key": ("item_page", "q0"), "uid": "s1:q0", "fork_depth": 3},
        {"fork_id": "q0:d4", "question_key": ("search_results", "q0"), "uid": "s1:q0", "fork_depth": 4},
    ]
    sel, _ = _stratified_random_bucket_select(
        cands, k=10, per_bucket=4, seed=0, dedup_across_depths=False, preserve_depth_buckets=True
    )
    depths = sorted(c["fork_depth"] for c in sel)
    assert depths == [3, 4], f"Expected both D3 and D4 preserved, got {depths}"


def test_11_p1_6_reflector_step_init_coerce_price_strip_and_provenance():
    from agent_system.memory.webshop_reflector_v3 import postprocess_webshop_v3_experiences
    raw = [
        {
            "action": "add", "experience_type": "step", "task_type": "init",
            "trigger": "Item costs $43.87 over budget for b078gwrc1j",
            "recommended_action": "Backtrack instead of buying $43.87 item",
            "avoid_action": "Ignoring price cap",
            "source_examples": [1],
        },
        {
            "action": "add", "experience_type": "step", "task_type": "item_page",
            "trigger": "Cross-domain ALFWorld leak",
            "recommended_action": "Issue <search>mug</search> and <answer>shelf</answer>",
        },
    ]
    trajs = [{"fork_id": "s5:q0:f1:d3", "uid": "s5:q0"}]
    cleaned = postprocess_webshop_v3_experiences(raw, trajs)
    assert len(cleaned) == 1, cleaned
    assert cleaned[0]["task_type"] == "general", cleaned[0]
    assert "b078gwrc1j" not in cleaned[0]["trigger"] and "<product>" in cleaned[0]["trigger"] and "$43.87" in cleaned[0]["trigger"]
    assert cleaned[0]["evidence"]["source_traj_uids"] == ["s5:q0:f1:d3"]


def test_12_p1_1_url_first_dedup_and_p2_4_projection_order():
    from agent_system.tree.webshop_phase_runner import parse_webshop_page_dedup_key
    from agent_system.environments.env_package.webshop.projection import webshop_projection
    k1 = parse_webshop_page_dedup_key("search_results", "http://127.0.0.1:3000/search_results/s1/red+shoes/1", "search[red  shoes!]")
    k2 = parse_webshop_page_dedup_key("search_results", "http://127.0.0.1:3000/search_results/s1/red+shoes/2", "click[next >]")
    assert k1 == k2 == "search_results:red shoes", (k1, k2)
    acts, valids = webshop_projection(["<think>ok</think></action>click[buy now]<action>"])
    assert valids[0] == 0, "Malformed reversed </action>...<action> must be invalid!"


def test_13_p1_4_val_task_score_key_and_p1_7_clone_url_sid():
    from verl.trainer.ppo.ray_trainer import RayPPOTrainer
    assert RayPPOTrainer._is_success_rate_key("webshop_task_score")
    assert RayPPOTrainer._is_success_rate_key("success_rate")
    pool = WebShopHttpPoolClient(server_urls=["http://127.0.0.1:29671"])
    try:
        r0 = pool.reset_batch([{"qidx": 0, "goal_idx": 500}])[0]
        psid = r0["session_id"]
        cl = pool.clone_batch([psid])[0]
        assert cl["child_session_id"] in cl["current_url"] and cl["current_url"].endswith("/" + cl["child_session_id"])
    finally:
        pool.close_all()



def test_14_binary_prompt_and_task_scope_guard():
    upd = ExperienceUpdater.__new__(ExperienceUpdater)
    upd.max_new_task_experiences = 1
    upd.max_new_step_experiences = 2
    upd.max_new_experiences = 3
    prompt = build_webshop_v3_analysis_prompt(
        upd,
        failed_trajectories=[
            {
                "task": "Find red shoes size 9 under 50 dollars",
                "task_type": "item_page",
                "fork_depth": 3,
                "left_subtree_rate": 0.0,
                "right_subtree_rate": 1.0,
                "winner_side": "right",
                "left_action": "<action>click[buy now]</action>",
                "right_action": "<action>click[< prev]</action>",
                "anchor_obs": "size: 8, 10 | color: red",
            }
        ],
        current_experiences={"task_experiences": [], "step_experiences": []},
        next_exp_idx=1,
        current_step=10,
        protect_recent_steps=20,
        min_exposures=10,
    )
    assert "Exact purchase requirement" in prompt
    assert "Continuous reward" not in prompt
    assert "budgets are independent" in prompt
    assert "stay visible on later pages" in prompt
    assert "subtree_score=1.00" in prompt

if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print(f"PASS: {name}")
    print("ALL_WEBSHOP_TESTS_PASSED")



def test_15_step_zero_result_initial_search_preserves_step_type():
    from agent_system.memory.webshop_reflector_v3 import postprocess_webshop_v3_experiences
    raw = [
        {
            "action": "add",
            "experience_type": "step",
            "task_type": "search_results",
            "trigger": "When the initial search returns zero results on the results page",
            "recommended_action": "Issue a broader `search[...]` query dropping secondary adjectives.",
            "avoid_action": "Repeating the identical over-specific query",
            "source_examples": [1],
        }
    ]
    cleaned = postprocess_webshop_v3_experiences(raw, [{"fork_id": "s5:q0:f1:d2", "uid": "s5:q0"}])
    assert len(cleaned) == 1
    assert cleaned[0]["experience_type"] == "step", cleaned[0]
    assert cleaned[0]["task_type"] == "search_results", cleaned[0]
