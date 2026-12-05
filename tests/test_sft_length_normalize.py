import pytest
from hydra import compose, initialize_config_dir
from hydra.core.global_hydra import GlobalHydra
from agent_system.tree.core import DecisionNode, Leaf, SearchBranchState, TreeRollout


def _make_node(nid, uid, valid=True):
    st = SearchBranchState(uid=uid, question="q?", ground_truth="a", data_source="nq")
    return DecisionNode(
        uid=uid,
        node_id=nid,
        parent_id=None,
        fork_id="",
        depth=1,
        branch="N",
        state_before=st,
        new_experience_ids=(),
        actual_prompt_text="p",
        noexp_prompt_text="p",
        valid=valid,
    )


def test_sft_length_normalize_balances_short_and_long_winning_trajectories():
    tree = TreeRollout(sft_difficulty_weighting=True, sft_length_normalize=True)
    for nid, valid in [("n0", True), ("n1", True), ("n2", True), ("n3", False), ("n4", True)]:
        tree.nodes[nid] = _make_node(nid, "q1", valid=valid)
    tree.leaves = [
        Leaf(uid="q1", leaf_id="L_nat_fail", node_ids=("n0",), reward=0, data_source="nq", source="natural"),
        Leaf(uid="q1", leaf_id="L_win_1", node_ids=("n1",), reward=1, data_source="nq", source="tree"),
        Leaf(uid="q1", leaf_id="L_win_3", node_ids=("n2", "n3", "n4"), reward=1, data_source="nq", source="tree"),
    ]
    rows = tree.expanded_rows()
    by_leaf = {}
    for r in rows:
        by_leaf.setdefault(r["leaf_id"], []).append(r)

    assert sum(r["sft_weight"] for r in by_leaf["L_win_1"]) == pytest.approx(0.5)
    assert sum(r["sft_weight"] for r in by_leaf["L_win_3"]) == pytest.approx(0.5)
    w_map = {r["node_id"]: r["sft_weight"] for r in by_leaf["L_win_3"]}
    assert w_map["n3"] == pytest.approx(0.0)
    assert w_map["n2"] == pytest.approx(0.25)
    assert w_map["n4"] == pytest.approx(0.25)


def test_sft_length_normalize_disabled_keeps_unnormalized_per_step_weight():
    tree = TreeRollout(sft_difficulty_weighting=True, sft_length_normalize=False)
    for nid in ("n0", "n1", "n2"):
        tree.nodes[nid] = _make_node(nid, "q1", valid=True)
    tree.leaves = [
        Leaf(uid="q1", leaf_id="L_nat_fail", node_ids=("n0",), reward=0, data_source="nq", source="natural"),
        Leaf(uid="q1", leaf_id="L_win_2", node_ids=("n1", "n2"), reward=1, data_source="nq", source="tree"),
    ]
    rows = tree.expanded_rows()
    w = [r["sft_weight"] for r in rows if r["leaf_id"] == "L_win_2"]
    assert w == [pytest.approx(1.0), pytest.approx(1.0)]


def test_hydra_strict_compose_search_unified_config():
    GlobalHydra.instance().clear()
    with initialize_config_dir(
        config_dir="/home/zehao/echo-collab/T079/tree-edge-t79-v3.2/verl/trainer/config",
        version_base=None,
    ):
        cfg = compose(
            config_name="ppo_trainer",
            overrides=[
                "actor_rollout_ref.actor.optim.lr=2e-5",
                "actor_rollout_ref.actor.invalid_action_penalty_coef=0.1",
                "env.tree_experience.task_top_k=6",
                "env.tree_experience.step_top_k=6",
                "env.tree_experience.task_inject_k=1",
                "env.tree_experience.step_inject_k=1",
                "env.tree_experience.sft_length_normalize=True",
                "env.tree_experience.sft_difficulty_weighting=True",
                "+env.tree_experience.semantic_candidate_k=6",
                "env.experience_memory.top_k=6",
                "env.experience_memory.task_specific_top_k=6",
                "env.experience_memory.similarity_threshold=0.35",
                "env.experience_memory.step_similarity_threshold=0.25",
                "env.experience_memory.max_new_experiences=6",
                "env.experience_memory.max_new_task_experiences=2",
                "env.experience_memory.max_new_step_experiences=4",
                "env.experience_memory.management.retrieval_alpha=0.5",
                "env.experience_memory.management.retrieval_ucb_c=0.15",
                "env.tree_experience.utility_ema_min_full_samples=5",
                "env.experience_memory.management.eviction_utility_threshold=null",
                "env.experience_memory.management.eviction_min_exposures=10",
                "env.experience_memory.management.eviction_negative_windows=4",
                "env.experience_memory.management.eviction_logic=or",
                "env.experience_memory.management.eviction_protect_recent_steps=15",
                "env.tree_experience.protect_recent_steps=15",
            ],
        )
    assert cfg.env.tree_experience.sft_length_normalize is True
    assert not hasattr(cfg.env.experience_memory.management, "retrieval_sim_bandwidth")
    assert cfg.env.experience_memory.similarity_threshold == pytest.approx(0.35)
    assert cfg.env.experience_memory.step_similarity_threshold == pytest.approx(0.25)
    assert cfg.actor_rollout_ref.actor.optim.lr == pytest.approx(2e-5)
    assert cfg.actor_rollout_ref.actor.invalid_action_penalty_coef == pytest.approx(0.1)
    GlobalHydra.instance().clear()
