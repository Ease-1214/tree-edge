"""B3 batch: end-to-end phase-level selection, evidence adapter, and prompt regression tests (ALFWorld)."""
from agent_system.memory.alfworld_reflector_v3 import build_alfworld_v3_analysis_prompt
from agent_system.memory.experience_updater import ExperienceUpdater
from agent_system.memory.phase_reflector_evidence import format_phase_example
from agent_system.tree.edge_fork_adapter import edge_search_examples_from_forks
from agent_system.tree.reflector_selection_v3 import (
    select_reflector_forks,
    select_window_reflector_contrasts,
)


class _DummyState:
    def __init__(self, question, data_source, obs, history=None, task_ids=None, admissible=None, milestone="pick"):
        self.question = question
        self.data_source = data_source
        self.last_observation = obs
        self.history = list(history or [])
        self.task_memory = {"experience_ids": list(task_ids or [])}
        self.admissible_actions = admissible
        self.last_milestone_type = milestone


class _DummyNode:
    def __init__(self, nid, uid, depth, action, obs_after, state_before, branch="L", step=1, new_exp_ids=None, parent_id=None, valid=True):
        self.node_id = nid
        self.uid = uid
        self.depth = depth
        self.branch = branch
        self.step = step
        self.action = action
        self.observation_after = obs_after
        self.observation = obs_after
        self.state_before = state_before
        self.new_experience_ids = list(new_exp_ids or [])
        self.parent_id = parent_id
        self.valid = valid
        self.raw_response = f"<think>step</think>{action}"
        self.response_ids = [1, 2, 3]
        self.response_mask = [1, 1, 1]


class _DummyLeaf:
    def __init__(self, leaf_id, uid, data_source, node_ids, reward):
        self.leaf_id = leaf_id
        self.uid = uid
        self.data_source = data_source
        self.node_ids = list(node_ids)
        self.reward = float(reward)


class _DummyPhaseTree:
    def __init__(self, nodes, leaves, audits, phase_chains, bank_snapshot=None):
        self.nodes = {n.node_id: n for n in nodes}
        self.leaves = list(leaves)
        self.audits = list(audits)
        self._phase_chains = phase_chains
        self.bank_snapshot = bank_snapshot or {
            "task_experiences": [
                {"experience_id": "task_1", "trigger": "heat task", "recommended_action": "locate target then heat", "avoid_action": "wandering"}
            ],
            "step_experiences": [
                {"experience_id": "step_1", "trigger": "holding target", "recommended_action": "go directly to microwave", "avoid_action": "dropping target"}
            ],
        }
        self.opsd_min_delta = 0.0
        self.opsd_min_right_value = 0.0
        self.sft_reward_threshold = 0.0

    def phase_nodes_for_root(self, root_id):
        return [self.nodes[nid] for nid in self._phase_chains[root_id]]


def _make_updater():
    u = ExperienceUpdater.__new__(ExperienceUpdater)
    u.max_new_experiences_per_update = 3
    u.max_new_experiences = 3
    u.max_new_task_experiences = 1
    u.max_new_step_experiences = 2
    return u


def _build_d2_phase_tree(
    *,
    l_completed: bool,
    r_completed: bool,
    l_steps: int,
    r_steps: int,
    l_reward: float,
    r_reward: float,
    added_exp_ids=("step_1",),
):
    q = "heat some apple and put it in countertop"
    ds = "pick_heat_then_place_in_recep"
    uid = "q1"
    s0 = _DummyState(q, ds, "You are in the middle of a room.", task_ids=[], milestone="")
    s_fork = _DummyState(
        q, ds, "You pick up the apple 1 from the fridge 1.",
        history=[("<action>go to fridge 1</action>", "The fridge 1 is open."), ("<action>take apple 1 from fridge 1</action>", "You pick up the apple 1 from the fridge 1.")],
        task_ids=["task_1"],
        admissible=["go to microwave 1", "go to countertop 1"],
        milestone="pick",
    )
    n_pre = _DummyNode("n_pre", uid, 1, "<action>take apple 1 from fridge 1</action>", s_fork.last_observation, s0, branch="R", step=1, new_exp_ids=["task_1"])

    nodes = [n_pre]
    l_chain = []
    prev = "n_pre"
    for i in range(l_steps):
        nid = f"l_{i}"
        act = "<action>go to countertop 1</action>" if i == 0 else f"<action>examine countertop {i}</action>"
        obs = "You heat the apple 1 using the microwave 1." if (l_completed and i == l_steps - 1) else f"Nothing happens L{i}."
        nodes.append(_DummyNode(nid, uid, 2, act, obs, s_fork, branch="L", step=2 + i, new_exp_ids=[], parent_id=prev))
        l_chain.append(nid)
        prev = nid
    l_leaf_nodes = ["n_pre"] + l_chain
    if l_completed:
        nid = "l_post"
        nodes.append(_DummyNode(nid, uid, 3, "<action>move apple 1 to countertop 1</action>", "You move the apple 1 to the countertop 1.", s_fork, branch="L", step=2 + l_steps, parent_id=prev))
        l_leaf_nodes.append(nid)

    r_chain = []
    prev = "n_pre"
    for i in range(r_steps):
        nid = f"r_{i}"
        act = "<action>go to microwave 1</action>" if i == 0 else "<action>heat apple 1 with microwave 1</action>"
        obs = "You heat the apple 1 using the microwave 1." if (r_completed and i == r_steps - 1) else f"Nothing happens R{i}."
        nodes.append(_DummyNode(nid, uid, 2, act, obs, s_fork, branch="R", step=2 + i, new_exp_ids=(list(added_exp_ids) if i == 0 else []), parent_id=prev))
        r_chain.append(nid)
        prev = nid
    r_leaf_nodes = ["n_pre"] + r_chain
    if r_completed:
        nid = "r_post"
        nodes.append(_DummyNode(nid, uid, 3, "<action>move apple 1 to countertop 1</action>", "You move the apple 1 to the countertop 1.", s_fork, branch="R", step=2 + r_steps, parent_id=prev))
        r_leaf_nodes.append(nid)

    leaves = [
        _DummyLeaf("leaf_l", uid, ds, l_leaf_nodes, l_reward),
        _DummyLeaf("leaf_r", uid, ds, r_leaf_nodes, r_reward),
    ]
    audits = [{
        "fork_id": "f_d2",
        "left_node_id": l_chain[0],
        "right_node_id": r_chain[0],
        "left_leaf_ids": ["leaf_l"],
        "right_leaf_ids": ["leaf_r"],
        "left_rewards": [l_reward],
        "right_rewards": [r_reward],
        "left_mean": l_reward,
        "right_mean": r_reward,
        "new_experience_ids": list(added_exp_ids),
    }]
    return _DummyPhaseTree(nodes, leaves, audits, {l_chain[0]: l_chain, r_chain[0]: r_chain})


def _run_full_pipeline(tree):
    forks = select_reflector_forks(tree, k=16, include_positive_rescues=True, preserve_depth_buckets=True)
    selected = select_window_reflector_contrasts(
        forks, k=16, per_bucket=4, include_positive_rescues=True, natural_phase_buckets=True
    )
    examples = edge_search_examples_from_forks(selected)
    prompt = build_alfworld_v3_analysis_prompt(_make_updater(), examples, tree.bank_snapshot, 1) if examples else ""
    return forks, selected, examples, prompt


def test_case1_l_fail_r_pass_both_terminal_fail():
    tree = _build_d2_phase_tree(l_completed=False, r_completed=True, l_steps=4, r_steps=2, l_reward=0.0, r_reward=0.0)
    _, _, examples, prompt = _run_full_pipeline(tree)
    paired = [e for e in examples if e["contrast_source"] != "zero_success_failure"]
    assert len(paired) == 1
    ex = paired[0]
    assert ex["winner_side"] == "right"
    assert ex["comparison_criterion"] == "local_phase"
    assert ex["effect"] == "helped"
    assert ex["contrast_source"] == "positive_rescue"
    assert ex["delta"] == 0.0 and ex["terminal_delta"] == 0.0
    assert ex["terminal_effect"] == "neutral"
    assert ex["phase_comparison"]["left_phase_completed"] is False
    assert ex["phase_comparison"]["right_phase_completed"] is True
    assert "Current phase outcome (PRIMARY)" in prompt
    assert "Better branch under the stated criterion: RIGHT" in prompt
    assert "Added experience effect (under local_phase): helped" in prompt
    assert "supplementary context only" in prompt


def test_case2_l_pass_r_fail_both_terminal_succeed():
    fork_item = {
        "fork_id": "f_c2", "task": "heat apple", "data_source": "pick_heat_then_place_in_recep",
        "fork_depth": 2, "fork_observation": "You pick up the apple 1 from the fridge 1.",
        "left_action": "<action>go to microwave 1</action>", "right_action": "<action>go to countertop 1</action>",
        "left_subtree_rate": 1.0, "right_subtree_rate": 1.0, "winner_side": "left",
        "right_experience_ids": ["step_1"],
        "added_experiences": [{"experience_id": "step_1", "recommended_action": "bad advice"}],
        "phase_comparison": {
            "criterion": "local_phase", "left_phase_completed": True, "right_phase_completed": False,
            "left_phase_steps": 2, "right_phase_steps": 5, "winner_side": "left",
            "left_terminal_subtree_value": 1.0, "right_terminal_subtree_value": 1.0, "terminal_delta": 0.0,
        },
        "success_turns": [{"depth": 2, "action": "<action>go to microwave 1</action>", "observation": "obs L"}],
        "failed_turns": [{"depth": 2, "action": "<action>go to countertop 1</action>", "observation": "obs R"}],
    }
    selected = select_window_reflector_contrasts([fork_item], k=16, per_bucket=4, include_positive_rescues=True, natural_phase_buckets=True)
    examples = edge_search_examples_from_forks(selected)
    assert len(examples) == 1
    assert examples[0]["winner_side"] == "left"
    assert examples[0]["effect"] == "harmed"
    assert examples[0]["contrast_source"] == "interference"
    prompt = build_alfworld_v3_analysis_prompt(_make_updater(), examples, {}, 1)
    assert "Better branch under the stated criterion: LEFT" in prompt
    assert "Added experience effect (under local_phase): harmed" in prompt


def test_case3_r_wins_phase_but_lower_terminal_reward():
    tree = _build_d2_phase_tree(l_completed=True, r_completed=True, l_steps=5, r_steps=2, l_reward=1.0, r_reward=0.0)
    _, _, examples, prompt = _run_full_pipeline(tree)
    assert len(examples) == 1
    ex = examples[0]
    assert ex["winner_side"] == "right"
    assert ex["effect"] == "helped"
    assert ex["delta"] == -1.0 and ex["terminal_delta"] == -1.0
    assert ex["terminal_effect"] == "harmed"
    assert "Better branch under the stated criterion: RIGHT" in prompt
    assert "Added experience effect (under local_phase): helped" in prompt
    assert "LEFT terminal subtree value=1.0000; RIGHT terminal subtree value=0.0000" in prompt


def test_case4_both_phase_pass_r_two_steps_fewer():
    tree = _build_d2_phase_tree(l_completed=True, r_completed=True, l_steps=4, r_steps=2, l_reward=1.0, r_reward=1.0)
    _, _, examples, _ = _run_full_pipeline(tree)
    assert len(examples) == 1
    assert examples[0]["winner_side"] == "right"
    assert examples[0]["effect"] == "helped"


def test_case5_both_phase_pass_r_one_step_fewer_excluded():
    tree = _build_d2_phase_tree(l_completed=True, r_completed=True, l_steps=3, r_steps=2, l_reward=1.0, r_reward=1.0)
    forks, selected, examples, _ = _run_full_pipeline(tree)
    assert forks == [] and selected == [] and examples == []


def test_case6_both_phase_fail_excluded_from_regular_contrasts():
    tree = _build_d2_phase_tree(l_completed=False, r_completed=False, l_steps=4, r_steps=2, l_reward=0.0, r_reward=0.0)
    forks, selected, examples, _ = _run_full_pipeline(tree)
    paired_forks = [f for f in forks if f.get("contrast_source") != "zero_success_failure"]
    paired_examples = [e for e in examples if e.get("contrast_source") != "zero_success_failure"]
    assert paired_forks == [] and paired_examples == []


def test_case7_noexp_fork_not_attributed_to_experience():
    tree = _build_d2_phase_tree(
        l_completed=False, r_completed=True, l_steps=4, r_steps=2, l_reward=0.0, r_reward=0.0, added_exp_ids=()
    )
    _, _, examples, prompt = _run_full_pipeline(tree)
    paired = [e for e in examples if e["contrast_source"] != "zero_success_failure"]
    assert len(paired) == 1
    assert paired[0]["contrast_source"] == "noexp_fork"
    assert paired[0]["effect"] == "none"
    assert paired[0]["terminal_effect"] == "none"
    assert "none (no experience added at this fork)" in prompt


def test_case8_missing_phase_comparison_not_fabricated():
    legacy_fork = {
        "fork_id": "legacy_d2", "task": "heat apple", "data_source": "pick_heat_then_place_in_recep",
        "fork_depth": 2, "fork_observation": "You pick up the apple 1 from the fridge 1.",
        "left_action": "<action>go to countertop 1</action>", "right_action": "<action>go to microwave 1</action>",
        "left_subtree_rate": 0.0, "right_subtree_rate": 1.0, "winner_side": "right",
        "right_experience_ids": ["step_1"],
        "added_experiences": [{"experience_id": "step_1", "recommended_action": "go microwave"}],
        "success_turns": [{"depth": 2, "action": "<action>go to microwave 1</action>", "observation": "obs R"}],
        "failed_turns": [{"depth": 2, "action": "<action>go to countertop 1</action>", "observation": "obs L"}],
    }
    ex = edge_search_examples_from_forks([legacy_fork])[0]
    assert ex["phase_comparison"] == {}
    assert ex["comparison_criterion"] is None
    rendered = format_phase_example(1, ex, {}, domain="alfworld")
    assert '"criterion":"not_recorded"' in rendered
    assert "Missing local phase metadata" in rendered
    assert "left_phase_completed" not in rendered


def test_case9_d1_terminal_comparison_unchanged():
    q = "put a mug in desk"
    ds = "pick_and_place_simple"
    uid = "q_d1"
    s0 = _DummyState(q, ds, "You are in the middle of a room.", admissible=["go to desk 1", "go to shelf 1"], milestone="")
    nl = _DummyNode("nl", uid, 1, "<action>go to desk 1</action>", "At desk 1.", s0, branch="L", step=1, new_exp_ids=[])
    nr = _DummyNode("nr", uid, 1, "<action>go to shelf 1</action>", "At shelf 1.", s0, branch="R", step=1, new_exp_ids=["task_1"])
    leaves = [_DummyLeaf("ll", uid, ds, ["nl"], 0.0), _DummyLeaf("lr", uid, ds, ["nr"], 1.0)]
    audits = [{
        "fork_id": "f_d1", "left_node_id": "nl", "right_node_id": "nr",
        "left_leaf_ids": ["ll"], "right_leaf_ids": ["lr"],
        "left_rewards": [0.0], "right_rewards": [1.0],
        "left_mean": 0.0, "right_mean": 1.0, "new_experience_ids": ["task_1"],
    }]
    tree = _DummyPhaseTree([nl, nr], leaves, audits, {"nl": ["nl"], "nr": ["nr"]})
    _, _, examples, prompt = _run_full_pipeline(tree)
    assert len(examples) == 1
    assert examples[0]["comparison_criterion"] == "terminal_subtree_value"
    assert examples[0]["winner_side"] == "right"
    assert examples[0]["effect"] == "helped"
    assert "terminal_subtree_value" in prompt
