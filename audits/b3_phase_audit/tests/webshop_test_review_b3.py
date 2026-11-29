"""B3 batch: verify WebShop remains strictly terminal_subtree_value with noexp attribution guard."""
from agent_system.memory.experience_updater import ExperienceUpdater
from agent_system.memory.webshop_reflector_v3 import build_webshop_v3_analysis_prompt
from agent_system.tree.edge_fork_adapter import edge_search_examples_from_forks
from agent_system.tree.reflector_selection_v3 import (
    select_reflector_forks,
    select_window_reflector_contrasts,
)


class _WSState:
    def __init__(self, question, data_source, obs, page_name="search_results", actions=None):
        self.question = question
        self.data_source = data_source
        self.last_observation = obs
        self.history = []
        self.task_memory = {"experience_ids": []}
        self.available_actions = actions or ["click[b01]", "click[b02]"]
        self.page_name = page_name


class _WSNode:
    def __init__(self, nid, uid, depth, action, obs_after, state_before, branch="L", step=1, new_exp_ids=None, parent_id=None):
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
        self.valid = True
        self.raw_response = f"<think>ws</think>{action}"
        self.response_ids = [1, 2]
        self.response_mask = [1, 1]


class _WSLeaf:
    def __init__(self, leaf_id, uid, data_source, node_ids, reward):
        self.leaf_id = leaf_id
        self.uid = uid
        self.data_source = data_source
        self.node_ids = list(node_ids)
        self.reward = float(reward)


class _WSTree:
    def __init__(self, nodes, leaves, audits):
        self.nodes = {n.node_id: n for n in nodes}
        self.leaves = list(leaves)
        self.audits = list(audits)
        self.bank_snapshot = {
            "task_experiences": [],
            "step_experiences": [
                {"experience_id": "ws_s1", "trigger": "on search results", "recommended_action": "check price and size", "avoid_action": "blind click"}
            ],
        }
        self.opsd_min_delta = 0.0
        self.opsd_min_right_value = 0.0
        self.sft_reward_threshold = 0.0


def test_case10_webshop_terminal_comparison_and_no_page_entry_phase_win():
    q = "Find a red shirt under $30"
    s0 = _WSState(q, "search_results", "Search results page [b01] [b02]", page_name="search_results")
    nl = _WSNode("nl", "u1", 2, "<action>click[b01]</action>", "Item page 1", s0, branch="L", step=2)
    nr = _WSNode("nr", "u1", 2, "<action>click[b02]</action>", "Item page 2", s0, branch="R", step=2, new_exp_ids=["ws_s1"])
    nr_next = _WSNode("nr_next", "u1", 3, "<action>click[buy now]</action>", "Bought", s0, branch="R", step=3, parent_id="nr")
    leaves_tie = [_WSLeaf("ll", "u1", "search_results", ["nl"], 0.0), _WSLeaf("lr", "u1", "search_results", ["nr", "nr_next"], 0.0)]
    audits_tie = [{
        "fork_id": "ws_tie", "left_node_id": "nl", "right_node_id": "nr",
        "left_leaf_ids": ["ll"], "right_leaf_ids": ["lr"],
        "left_rewards": [0.0], "right_rewards": [0.0],
        "left_mean": 0.0, "right_mean": 0.0, "new_experience_ids": ["ws_s1"],
    }]
    tree_tie = _WSTree([nl, nr, nr_next], leaves_tie, audits_tie)
    assert select_reflector_forks(tree_tie, k=16, include_positive_rescues=True) == []

    leaves_win = [_WSLeaf("ll", "u1", "search_results", ["nl"], 0.0), _WSLeaf("lr", "u1", "search_results", ["nr", "nr_next"], 1.0)]
    audits_win = [dict(audits_tie[0], fork_id="ws_win", right_rewards=[1.0], right_mean=1.0)]
    tree_win = _WSTree([nl, nr, nr_next], leaves_win, audits_win)
    forks = select_reflector_forks(tree_win, k=16, include_positive_rescues=True, preserve_depth_buckets=True)
    selected = select_window_reflector_contrasts(forks, k=16, per_bucket=4, include_positive_rescues=True, natural_phase_buckets=True)
    examples = edge_search_examples_from_forks(selected)
    assert len(examples) == 1
    assert examples[0]["comparison_criterion"] == "terminal_subtree_value"
    assert examples[0]["winner_side"] == "right"
    assert examples[0]["effect"] == "helped"
    u = ExperienceUpdater.__new__(ExperienceUpdater)
    u.max_new_experiences = 3
    u.max_new_task_experiences = 1
    u.max_new_step_experiences = 2
    prompt = build_webshop_v3_analysis_prompt(u, examples, tree_win.bank_snapshot, 1)
    assert "terminal_subtree_value" in prompt
    assert "Added experience effect: helped" in prompt

    nr_noexp = _WSNode("nr", "u1", 2, "<action>click[b02]</action>", "Item page 2", s0, branch="R", step=2, new_exp_ids=[])
    tree_noexp = _WSTree([nl, nr_noexp, nr_next], leaves_win, [dict(audits_win[0], new_experience_ids=[])])
    forks2 = select_reflector_forks(tree_noexp, k=16, include_positive_rescues=True)
    ex2 = edge_search_examples_from_forks(forks2)[0]
    assert ex2["contrast_source"] == "noexp_fork" and ex2["effect"] == "none"
