
from types import SimpleNamespace
import pytest

from agent_system.environments.prompts.search import SEARCH_TEMPLATE_NO_HIS_WITH_MEMORY
from agent_system.memory.experience_memory import ExperienceMemory
from agent_system.memory.experience_updater import ExperienceUpdater
from agent_system.tree.core import DecisionNode, Leaf, TreeRollout
from agent_system.tree.reflector_selection_v3 import _paired_leaves
from agent_system.tree.runner import _choose_single_fork_experience


def test_turn1_prompt_omits_retrieved_passages_and_direct_answer_note():
    mem = ExperienceMemory.__new__(ExperienceMemory)
    task_only = {
        "task_experiences": [
            {
                "experience_id": "task_000001",
                "title": "Decompose multi-hop queries",
                "principle": "Find the bridge entity first, then search the target attribute.",
                "when_to_apply": "Decompose multi-hop queries",
            }
        ],
        "step_experiences": [],
    }
    txt_t1 = mem.format_for_prompt(task_only)
    assert "redundant searches" not in txt_t1
    assert "retrieved passages" not in txt_t1.lower()
    assert "retrieved passages" not in SEARCH_TEMPLATE_NO_HIS_WITH_MEMORY.lower()

    with_step = {
        "task_experiences": task_only["task_experiences"],
        "step_experiences": [
            {
                "experience_id": "step_000001",
                "title": "Stop when evidence is explicit",
                "principle": "Answer concisely when passages support the answer.",
                "when_to_apply": "Stop when evidence is explicit",
            }
        ],
    }
    txt_t2 = mem.format_for_prompt(with_step)
    assert "### Candidate step-level experience" in txt_t2
    assert "output `<answer>` directly" not in txt_t2


def test_multi_experience_fork_selection_3_and_5():
    cands = [
        {"experience_id": f"step_{i:06d}", "retrieval_score": 0.9 - 0.05 * i, "similarity": 0.7 - 0.02 * i}
        for i in range(1, 8)
    ]
    # Include a duplicate ID to verify deduplication
    cands.insert(1, dict(cands[0]))
    payload = {"step_experiences": cands, "experience_ids": [c["experience_id"] for c in cands]}

    c1 = _choose_single_fork_experience(payload, "step_experiences", candidate_limit=12, max_inject=1)
    assert c1["experience_ids"] == ["step_000001"]

    c3 = _choose_single_fork_experience(payload, "step_experiences", candidate_limit=12, max_inject=3)
    assert c3["experience_ids"] == ["step_000001", "step_000002", "step_000003"]
    assert len(c3["step_experiences"]) == 3
    assert c3["task_experiences"] == []

    c5 = _choose_single_fork_experience(payload, "step_experiences", candidate_limit=12, max_inject=5)
    assert c5["experience_ids"] == ["step_000001", "step_000002", "step_000003", "step_000004", "step_000005"]
    assert len(c5["step_experiences"]) == 5

    # Fewer candidates than max_inject
    small_payload = {"task_experiences": cands[:2], "experience_ids": ["step_000001", "step_000001"]}
    cs = _choose_single_fork_experience(small_payload, "task_experiences", candidate_limit=12, max_inject=3)
    assert cs["experience_ids"] == ["step_000001"]


def test_paired_leaves_blocks_invalid_winning_fork_action():
    def mk_node(nid, valid):
        n = SimpleNamespace(node_id=nid, depth=2, valid=valid, new_experience_ids=())
        return n

    tree = SimpleNamespace(nodes={"L": mk_node("L", True), "R": mk_node("R", False)})
    leaves = {
        "l1": Leaf("u1", "l1", ("L",), 0.0, "nq"),
        "r1": Leaf("u1", "r1", ("R",), 1.0, "nq"),
    }
    audit = {
        "left_node_id": "L",
        "right_node_id": "R",
        "left_leaf_ids": ["l1"],
        "right_leaf_ids": ["r1"],
        "left_rewards": [0.0],
        "right_rewards": [1.0],
        "left_mean": 0.0,
        "right_mean": 1.0,
    }
    assert _paired_leaves(tree, audit, leaves, include_positive_rescues=True) is None

    tree.nodes["R"].valid = True
    res = _paired_leaves(tree, audit, leaves, include_positive_rescues=True)
    assert res is not None and res[3] == "right"

    # Also test interference blocked if left_node is invalid
    tree2 = SimpleNamespace(nodes={"L": mk_node("L", False), "R": mk_node("R", True)})
    leaves2 = {"l1": Leaf("u1", "l1", ("L",), 1.0, "nq"), "r1": Leaf("u1", "r1", ("R",), 0.0, "nq")}
    audit2 = dict(audit, left_rewards=[1.0], right_rewards=[0.0], left_mean=1.0, right_mean=0.0)
    assert _paired_leaves(tree2, audit2, leaves2, include_positive_rescues=True) is None


def test_reflector_prompt_encourages_broad_reusable_strategies():
    updater = ExperienceUpdater(api_key="dummy", base_url="http://127.0.0.1:9/v1", model="dummy")
    prompt = updater._build_search_analysis_prompt([], {"task_experiences": [], "step_experiences": []}, 1)
    assert "EXISTING EXPERIENCES" in prompt
    assert "propose NEW or revised" in prompt
    assert "Returning [] is completely fine" not in prompt


def test_multi_experience_fork_credits_in_tree_rollout():
    from agent_system.tree.core import ForkRecord, SearchBranchState

    st = SearchBranchState(
        uid="s1:q0",
        question="Who directed Inception?",
        ground_truth="Christopher Nolan",
        data_source="nq",
    )
    tree = TreeRollout()
    nL = DecisionNode("s1:q0", "s1:q0:node:L", None, "s1:q0:fork:root", 1, "L", st, (), "pL", "pL")
    nL.action = "<search>Inception director</search>"
    nL.valid = True
    nR = DecisionNode("s1:q0", "s1:q0:node:R", None, "s1:q0:fork:root", 1, "R", st, ("task_000001", "task_000002", "task_000003"), "pR", "pL")
    nR.action = "<search>Inception 2010 film director</search>"
    nR.valid = True
    tree.nodes["s1:q0:node:L"] = nL
    tree.nodes["s1:q0:node:R"] = nR
    tree.forks["s1:q0:fork:root"] = ForkRecord(
        "s1:q0:fork:root", "s1:q0", 1, "s1:q0:node:L", "s1:q0:node:R",
        ("task_000001", "task_000002", "task_000003"), (0.0, 0.0, 0.0)
    )
    tree.leaves = [
        Leaf("s1:q0", "leafL", ("s1:q0:node:L",), 0.0, "nq"),
        Leaf("s1:q0", "leafR", ("s1:q0:node:R",), 1.0, "nq"),
    ]
    tree.evaluate_forks()
    credits = tree.fork_credits()
    assert len(credits) == 3
    for eid in ("task_000001", "task_000002", "task_000003"):
        matching = [v for k, v in credits.items() if k[0] == eid]
        assert matching == [1.0]
