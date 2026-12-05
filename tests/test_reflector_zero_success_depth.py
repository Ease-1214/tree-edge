from types import SimpleNamespace
from agent_system.tree.reflector_selection_v3 import (
    select_reflector_forks,
    select_window_reflector_contrasts,
)


def _make_node(nid, uid, depth, state0):
    return SimpleNamespace(
        node_id=nid, uid=uid, depth=depth, action="look", raw_response="look",
        branch="natural", obs="obs", observation="obs", next_observation="obs", observation_after="obs", state_before=state0, state_after=state0, valid_action=True, new_experience_ids=[], response_ids=[1], response_mask=[1],
    )


def test_natural_zero_success_leaf_gets_phase_depth_1_and_anneals():
    state0 = SimpleNamespace(question="put hot apple in fridge", data_source="pick_heat", history=[], last_observation="obs0", task_memory={})
    nodes = {f"n_{t}": _make_node(f"n_{t}", "q0", t, state0) for t in range(1, 51)}
    leaf = SimpleNamespace(leaf_id="s1:q0:natural:0:leaf", uid="q0", data_source="pick_heat", reward=0.0, node_ids=list(nodes.keys()))
    tree = SimpleNamespace(nodes=nodes, leaves=[leaf], audits=[], bank_snapshot={}, sft_reward_threshold=0.0)

    ex = select_reflector_forks(tree, k=12, preserve_depth_buckets=True, zero_success_quota=0)
    assert len(ex) == 1
    assert ex[0]["contrast_source"] == "zero_success_failure"
    assert ex[0]["fork_depth"] == 1

    cold = select_window_reflector_contrasts(ex, k=12, per_bucket=4, natural_phase_buckets=True, zero_success_quota=0)
    assert len(cold) == 1 and cold[0]["contrast_source"] == "zero_success_failure"

    wins = [
        {
            "fork_id": f"f{i}", "fork_depth": 1, "left_action": "<action>go to desk 1</action>", "right_action": "<action>go to table 1</action>",
            "left_subtree_rate": 0.0, "right_subtree_rate": 1.0, "contrast_source": "noexp_fork",
            "data_source": "pick_heat", "task": f"task_{i}",
        }
        for i in range(4)
    ]
    mature = select_window_reflector_contrasts(wins + ex, k=12, per_bucket=4, natural_phase_buckets=True, zero_success_quota=0)
    assert len(mature) == 4
    assert all(x["contrast_source"] != "zero_success_failure" for x in mature)


def test_tree_zero_success_leaf_uses_actual_audit_fork_depth():
    state0 = SimpleNamespace(question="put cool mug in shelf", data_source="pick_cool", history=[], last_observation="obs0", task_memory={})
    nodes = {
        "n1": _make_node("n1", "q1", 1, state0),
        "n2": _make_node("n2", "q1", 2, state0),
        "n_tail": _make_node("n_tail", "q1", 35, state0),
    }
    leaf = SimpleNamespace(leaf_id="s1:q1:tree:leaf1", uid="q1", data_source="pick_cool", reward=0.0, node_ids=["n1", "n2", "n_tail"])
    audits = [{"fork_id": "q1:f2", "left_node_id": "n2", "right_node_id": "n2", "left_rewards": [0.0], "right_rewards": [0.0], "left_leaf_ids": [leaf.leaf_id], "right_leaf_ids": [leaf.leaf_id]}]
    tree = SimpleNamespace(nodes=nodes, leaves=[leaf], audits=audits, bank_snapshot={}, sft_reward_threshold=0.0)

    ex = select_reflector_forks(tree, k=12, preserve_depth_buckets=True, zero_success_quota=0)
    assert len(ex) == 1
    assert ex[0]["fork_depth"] == 2
