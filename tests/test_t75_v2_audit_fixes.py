import json
import math
from types import SimpleNamespace

import numpy as np
import pytest

from agent_system.environments.env_manager import _experience_memory_kwargs
from agent_system.memory.experience_memory import ExperienceMemory
from agent_system.memory.experience_updater import ExperienceUpdater
from agent_system.tree.core import (
    DecisionNode,
    ForkRecord,
    Leaf,
    QuestionEvidence,
    SearchBranchState,
    TreeRollout,
    trajectory_reflector_examples,
)
from agent_system.tree.edge_fork_adapter import edge_search_examples_from_forks
from agent_system.tree.metrics import build_clean_wandb_metrics
from agent_system.tree.reflector_selection_v3 import (
    select_reflector_forks,
    select_window_reflector_contrasts,
)
from agent_system.tree.runner import (
    build_step_retrieval_query,
    conditional_rollout_metrics,
    parse_search_observation,
    tree_progress_metrics,
)
from agent_system.tree.training import manage_tree_experiences


def _make_prod_3doc_obs(doc1_body=None, doc2_body=None, doc3_body=None):
    b1 = doc1_body or ("Alpha biography filler " * 22 + "alpha_tail_token_111.")
    b2 = doc2_body or ("Beta filmography filler " * 22 + "beta_tail_token_222.")
    b3 = doc3_body or ("Gamma discography filler " * 22 + "GOLD_DOC3_ANSWER_333.")
    payload = {
        "result": (
            f'Doc 1: "The First Time (Album)"\n{b1}\n'
            f'Doc 2: "Second Chance"\n{b2}\n'
            f'Doc 3: "Third Person"\n{b3}'
        )
    }
    return f"<information>{json.dumps(payload)}</information>"


# ---------------------------------------------------------------------------
# P0.1: parse_search_observation + build_step_retrieval_query + answer_ready
# ---------------------------------------------------------------------------

def test_p01_parse_production_json_and_legacy_and_empty():
    raw = _make_prod_3doc_obs()
    plain, docs, is_empty = parse_search_observation(raw)
    assert not is_empty
    assert len(docs) == 3
    assert [t for t, _ in docs] == ["The First Time (Album)", "Second Chance", "Third Person"]
    assert "alpha_tail_token_111" in docs[0][1]
    assert "beta_tail_token_222" in docs[1][1]
    assert "GOLD_DOC3_ANSWER_333" in docs[2][1]
    assert "GOLD_DOC3_ANSWER_333" in plain

    legacy = (
        "<information>"
        "Doc 1(Title: Foo (film)) First body text. "
        "Doc 2(Title: Bar) Second body text."
        "</information>"
    )
    _, legacy_docs, legacy_empty = parse_search_observation(legacy)
    assert not legacy_empty
    assert legacy_docs == [("Foo (film)", "First body text."), ("Bar", "Second body text.")]

    for empty_raw in (
        '<information>{"result": "No search results found."}</information>',
        '<information>{"result": "Search error: HTTP 500"}</information>',
        "<information>No matching results</information>",
        "",
    ):
        _, edocs, eflag = parse_search_observation(empty_raw)
        assert eflag is True
        assert edocs == []


def test_p01_build_step_retrieval_query_full_docs_and_no_keyword_misclassification():
    raw = _make_prod_3doc_obs()
    state = SearchBranchState(
        uid="s1:q0",
        question='Who produced the album "The First Time"?',
        ground_truth=["Producer X"],
        data_source="hotpotqa",
        turns=1,
        history=[("<search>The First Time album</search>", raw)],
        last_observation=raw,
    )
    query_1800 = build_step_retrieval_query(state, max_steps=4)
    assert len(query_1800) <= 1800
    assert "Doc 1 (The First Time (Album)):" in query_1800
    assert "Doc 2 (Second Chance):" in query_1800
    assert "Doc 3 (Third Person):" in query_1800
    query = build_step_retrieval_query(state, max_steps=4, max_total_chars=3600)
    # Full Doc 1..3 bodies preserved when total fits budget, and plain Question included
    assert "Doc 1 (The First Time (Album)):" in query
    assert "alpha_tail_token_111" in query
    assert "beta_tail_token_222" in query
    assert "GOLD_DOC3_ANSWER_333" in query
    assert 'Question: Who produced the album "The First Time"?' in query
    assert "comparison question" not in query
    # Raw policy observation must never be mutated
    assert state.last_observation == raw


def test_p01_build_step_retrieval_query_caps_abnormal_length_fairly():
    huge = _make_prod_3doc_obs(
        doc1_body="A" * 3000,
        doc2_body="B" * 3000,
        doc3_body="C" * 3000,
    )
    state = SearchBranchState(
        uid="s1:q1",
        question="Test?",
        ground_truth=["x"],
        data_source="nq",
        turns=1,
        history=[("<search>test</search>", huge)],
        last_observation=huge,
    )
    query = build_step_retrieval_query(state, max_steps=4, max_total_chars=1200)
    assert "Doc 1 (The First Time (Album)):" in query
    assert "Doc 2 (Second Chance):" in query
    assert "Doc 3 (Third Person):" in query
    assert len(query) < 2000


def test_p01_answer_ready_decodes_json_escaped_observation():
    obs = '<information>{"result": "Doc 1: \\"Quote Test\\"\\nHe said \\"Target Answer\\" clearly."}</information>'
    st = SearchBranchState("u1", "Q?", ['"Target Answer"'], "nq", turns=1, last_observation=obs)
    tree = TreeRollout()
    tree.nodes["L"] = DecisionNode("u1", "L", None, "f1", 2, "L", st, (), "p", "n", action="<search>more</search>")
    tree.nodes["R"] = DecisionNode("u1", "R", None, "f1", 2, "R", st, ("step_1",), "p", "n", action="<answer>Target Answer</answer>")
    tree.forks["f1"] = ForkRecord("f1", "u1", 2, "L", "R", ("step_1",), (0.0,))
    tree.leaves = [Leaf("u1", "l0", ("L",), 0.0, "nq"), Leaf("u1", "r0", ("R",), 1.0, "nq")]
    tree.evaluate_forks()
    m = tree_progress_metrics(tree)
    assert m["answer_ready/fork_count"] == 1.0


# ---------------------------------------------------------------------------
# P0.2: OPSD gate blocks invalid left or right actions
# ---------------------------------------------------------------------------

def test_p02_opsd_gate_blocks_invalid_left_and_right_actions():
    def _build(left_valid, right_valid, left_r, right_r):
        st = SearchBranchState("u1", "Q?", ["a"], "nq")
        tree = TreeRollout()
        tree.nodes["L"] = DecisionNode("u1", "L", None, "f1", 1, "L", st, (), "p", "n", action="<search>a</search>", valid=left_valid)
        tree.nodes["R"] = DecisionNode("u1", "R", None, "f1", 1, "R", st, ("task_1",), "p", "n", action="<search>b</search>", valid=right_valid)
        tree.forks["f1"] = ForkRecord("f1", "u1", 1, "L", "R", ("task_1",), (0.0,))
        tree.leaves = [Leaf("u1", "l0", ("L",), left_r, "nq"), Leaf("u1", "r0", ("R",), right_r, "nq")]
        audits = tree.evaluate_forks()
        return tree, audits[0]

    # Invalid left blocks gate even when delta > 0
    t1, a1 = _build(False, True, 0.0, 1.0)
    assert a1["delta"] == 1.0
    assert a1["gate"] is False
    assert a1["gate_blocked_invalid"] is True
    assert a1["weight"] == 0.0
    assert a1["left_valid"] is False and a1["right_valid"] is True
    assert tree_progress_metrics(t1)["exp_ab/all/invalid_blocked_count"] == 1.0

    # Invalid right blocks gate even when delta > 0
    _, a2 = _build(True, False, 0.0, 1.0)
    assert a2["gate"] is False
    assert a2["gate_blocked_invalid"] is True
    assert a2["weight"] == 0.0

    # Both valid allows gate
    _, a3 = _build(True, True, 0.0, 1.0)
    assert a3["gate"] is True
    assert a3["gate_blocked_invalid"] is False
    assert a3["weight"] == 1.0

    # Invalid node with delta <= 0 is NOT counted as gate_blocked_invalid
    _, a4 = _build(False, True, 1.0, 0.0)
    assert a4["gate"] is False
    assert a4["gate_blocked_invalid"] is False


# ---------------------------------------------------------------------------
# P0.3 + P0.4: Structured 3-doc Reflector formatting & exact real leaf counts
# ---------------------------------------------------------------------------

def test_p03_p04_unbalanced_tree_real_leaf_counts_and_full_3doc_reflector_format():
    raw_obs = _make_prod_3doc_obs()
    st = SearchBranchState(
        uid="u1",
        question="Which work is in Doc 3?",
        ground_truth=["GOLD_DOC3_ANSWER_333"],
        data_source="hotpotqa",
        turns=1,
        history=[("<search>first query</search>", raw_obs)],
        last_observation=raw_obs,
    )
    tree = TreeRollout()
    tree.bank_snapshot = {
        "task_experiences": [],
        "step_experiences": [{"experience_id": "step_000001", "trigger": "T", "recommended_action": "A"}],
    }
    # Unbalanced tree where ONLY f_root is harmful (delta < 0):
    #   L -> LL (0.0), LR -> LRL (0.0), LRR -> LRRL (1.0), LRRR (1.0)
    # Recursive value: V(LRR)=1.0 -> V(LR)=0.5 -> V(L)=0.25, while real leaves = 2/4!
    # Old buggy round(V * total) = round(0.25 * 4) = 1/4 != real 2/4.
    tree.nodes["L"] = DecisionNode("u1", "L", None, "f_root", 2, "L", st.clone(), (), "p", "n", action="<search>good query</search>")
    tree.nodes["R"] = DecisionNode("u1", "R", None, "f_root", 2, "R", st.clone(), ("step_000001",), "p", "n", action="<search>bad query</search>")
    tree.nodes["LL"] = DecisionNode("u1", "LL", "L", "f_l", 3, "L", st.clone(), (), "p", "n", action="<answer>wrong0</answer>")
    tree.nodes["LR"] = DecisionNode("u1", "LR", "L", "f_l", 3, "R", st.clone(), ("step_000001",), "p", "n", action="<search>deeper</search>")
    tree.nodes["LRL"] = DecisionNode("u1", "LRL", "LR", "f_lr", 4, "L", st.clone(), (), "p", "n", action="<answer>wrong1</answer>")
    tree.nodes["LRR"] = DecisionNode("u1", "LRR", "LR", "f_lr", 4, "R", st.clone(), ("step_000001",), "p", "n", action="<search>deeper2</search>")
    tree.nodes["LRRL"] = DecisionNode("u1", "LRRL", "LRR", "f_lrr", 5, "L", st.clone(), (), "p", "n", action="<answer>GOLD_DOC3_ANSWER_333</answer>")
    tree.nodes["LRRR"] = DecisionNode("u1", "LRRR", "LRR", "f_lrr", 5, "R", st.clone(), ("step_000001",), "p", "n", action="<answer>GOLD_DOC3_ANSWER_333</answer>")
    tree.forks["f_root"] = ForkRecord("f_root", "u1", 2, "L", "R", ("step_000001",), (0.0,))
    tree.forks["f_l"] = ForkRecord("f_l", "u1", 3, "LL", "LR", ("step_000001",), (0.0,))
    tree.forks["f_lr"] = ForkRecord("f_lr", "u1", 4, "LRL", "LRR", ("step_000001",), (0.0,))
    tree.forks["f_lrr"] = ForkRecord("f_lrr", "u1", 5, "LRRL", "LRRR", ("step_000001",), (0.0,))
    tree.leaves = [
        Leaf("u1", "leaf_LL", ("L", "LL"), 0.0, "hotpotqa"),
        Leaf("u1", "leaf_LRL", ("L", "LR", "LRL"), 0.0, "hotpotqa"),
        Leaf("u1", "leaf_LRRL", ("L", "LR", "LRR", "LRRL"), 1.0, "hotpotqa"),
        Leaf("u1", "leaf_LRRR", ("L", "LR", "LRR", "LRRR"), 1.0, "hotpotqa"),
        Leaf("u1", "leaf_R", ("R",), 0.0, "hotpotqa"),
    ]
    tree.evaluate_forks()

    forks = select_reflector_forks(tree, k=5, seed=0)
    assert len(forks) == 1
    f = forks[0]
    assert f["fork_id"] == "f_root"
    assert f["left_subtree_rate"] == pytest.approx(0.25)
    assert f["left_subtree_successes"] == 2
    assert f["left_subtree_leaves"] == 4
    assert f["right_subtree_successes"] == 0
    assert f["right_subtree_leaves"] == 1

    examples = edge_search_examples_from_forks(forks)
    pair = examples[0]["paired_rollout"]
    assert pair["without_experience"]["success_leaves"] == 2
    assert pair["without_experience"]["total"] == 4
    assert pair["without_experience"]["recursive_value"] == pytest.approx(0.25)

    updater = ExperienceUpdater(api_key="dummy", base_url="http://localhost", model="dummy")
    rendered = updater._format_search_example(1, examples[0], {})
    # P0.4: exact real leaf success + separate recursive_value, never fake 1/4
    assert "LEFT subtree: real_leaf_success=2/4, recursive_value=0.2500" in rendered
    assert "RIGHT subtree: real_leaf_success=0/1, recursive_value=0.0000" in rendered
    assert "1/4" not in rendered
    # P0.3: full 3 docs including Doc 3 tail visible to Reflector
    assert "Doc 1 (The First Time (Album)):" in rendered
    assert "Doc 2 (Second Chance):" in rendered
    assert "Doc 3 (Third Person):" in rendered
    assert "GOLD_DOC3_ANSWER_333" in rendered


# ---------------------------------------------------------------------------
# P1.5: Action-family balanced Reflector contrast selection
# ---------------------------------------------------------------------------

def test_p15_action_family_balanced_selection_single_step_and_window():
    tree = TreeRollout()
    tree.bank_snapshot = {
        "task_experiences": [],
        "step_experiences": [{"experience_id": "step_1", "trigger": "T", "recommended_action": "A"}],
    }
    specs = [
        ("ss0", "<search>alpha one</search>", "<search>beta one</search>"),
        ("ss1", "<search>alpha two</search>", "<search>beta two</search>"),
        ("ss2", "<search>alpha three</search>", "<search>beta three</search>"),
        ("ss3", "<search>alpha four</search>", "<search>beta four</search>"),
        ("as0", "<answer>Paris</answer>", "<search>capital of France</search>"),
        ("as1", "<answer>Berlin</answer>", "<search>capital of Germany</search>"),
        ("aa0", "<answer>1999</answer>", "<answer>2001</answer>"),
        ("aa1", "<answer>2010</answer>", "<answer>2012</answer>"),
    ]
    for name, la, ra in specs:
        st = SearchBranchState(name, f"Question {name}?", ["ans"], "nq", turns=1)
        tree.nodes[f"L_{name}"] = DecisionNode(name, f"L_{name}", None, f"f_{name}", 2, "L", st.clone(), (), "p", "n", action=la)
        tree.nodes[f"R_{name}"] = DecisionNode(name, f"R_{name}", None, f"f_{name}", 2, "R", st.clone(), ("step_1",), "p", "n", action=ra)
        tree.forks[f"f_{name}"] = ForkRecord(f"f_{name}", name, 2, f"L_{name}", f"R_{name}", ("step_1",), (0.0,))
        tree.leaves.append(Leaf(name, f"leafL_{name}", (f"L_{name}",), 1.0, "nq"))
        tree.leaves.append(Leaf(name, f"leafR_{name}", (f"R_{name}",), 0.0, "nq"))
    tree.evaluate_forks()

    # Single-step balanced selection
    diag_single = {}
    sel_single = select_reflector_forks(tree, k=3, seed=7, balance_action_families=True, diagnostics=diag_single)
    fams_single = {c["action_family"] for c in sel_single}
    assert fams_single == {"search/search", "answer/search", "answer/answer"}
    assert diag_single["eligible_by_family"]["search/search"] == 4
    assert diag_single["eligible_by_family"]["answer/search"] == 2
    assert diag_single["eligible_by_family"]["answer/answer"] == 2

    # Window balanced selection
    pool = trajectory_reflector_examples(tree, k=100, seed=7)
    diag_win = {}
    sel_win = select_window_reflector_contrasts(
        pool, k=3, per_bucket=3, seed=7, balance_action_families=True, diagnostics=diag_win
    )
    fams_win = set(diag_win["selected_by_family"].keys())
    assert fams_win == {"search/search", "answer/search", "answer/answer"}
    assert len(sel_win) == 3


# ---------------------------------------------------------------------------
def test_p17_ema_min_full_samples_protects_step_000037_from_small_n_shock():
    # Exact real step_000037 shock from tree_management_step70.json:
    # utility_before=+0.0124, fork_count=3, delta_window=-1/3, beta=0.2
    def _run_step(min_full, n_samples, val):
        bank = {
            "task_experiences": [],
            "step_experiences": [{"experience_id": "step_000037", "utility": 0.0124}],
        }
        ev = QuestionEvidence()
        ev.record({("step_000037", f"q{i}"): val for i in range(n_samples)})
        updates = ev.merge_window(
            bank,
            step=70,
            beta=0.2,
            management_interval_steps=5,
            negative_utility_threshold=-0.005,
            ema_min_full_samples=min_full,
        )
        return bank["step_experiences"][0]["utility"], updates[0]

    # Legacy min_full=0 collapses utility to -0.05675
    u_legacy, upd_legacy = _run_step(0, 3, -1.0 / 3.0)
    assert upd_legacy["effective_beta"] == pytest.approx(0.2)
    assert u_legacy == pytest.approx(0.8 * 0.0124 + 0.2 * (-1.0 / 3.0), abs=1e-6)
    assert u_legacy < -0.05

    # Cross-model Pareto-calibrated min_full=30 damps beta_eff=0.02 so rule stays positive (+0.0055)
    u_new, upd_new = _run_step(30, 3, -1.0 / 3.0)
    assert upd_new["effective_beta"] == pytest.approx(0.02)
    assert u_new == pytest.approx(0.98 * 0.0124 + 0.02 * (-1.0 / 3.0), abs=1e-6)
    assert u_new > 0.0

    # Large sample count (n=35 >= 30) applies full beta=0.2
    u_full, upd_full = _run_step(30, 35, -1.0 / 3.0)
    assert upd_full["effective_beta"] == pytest.approx(0.2)
    assert u_full == pytest.approx(u_legacy, abs=1e-6)


# ---------------------------------------------------------------------------
# Metrics + scripts/compare_eval_runs.py
# ---------------------------------------------------------------------------

def test_new_metrics_zero_rescue_all_diff_and_curated_wandb_panels():
    tree = TreeRollout()
    # q0: 0/4 rescued; q1: 0/4 not rescued; q2: 1/4 rescued; q3: 4/4 not triggered
    tree.leaves = [
        Leaf("s1:q0", "t0", ("n0",), 1.0, "nq", source="tree"),
        Leaf("s1:q1", "t1", ("n1",), 0.0, "nq", source="tree"),
        Leaf("s1:q2", "t2", ("n2",), 1.0, "nq", source="tree"),
    ]
    questions = [{"question": f"q{i}"} for i in range(4)]
    pass_counts = {"s1:q0": 0, "s1:q1": 0, "s1:q2": 1, "s1:q3": 4}
    cm = conditional_rollout_metrics(
        tree,
        questions,
        1,
        pass_counts,
        {"natural_tokens": 100, "natural_search_calls": 4, "natural_peak": 4},
    )
    assert cm["tree/rescue_rate"] == pytest.approx(2.0 / 3.0)
    assert cm["tree/zero_trigger_count_questions"] == 2
    assert cm["tree/zero_rescue_count_questions"] == 1
    assert cm["tree/zero_rescue_rate"] == pytest.approx(0.5)

    # All-diff delta includes zero-delta diff-action forks
    st = SearchBranchState("u1", "Q?", ["a"], "nq")
    t2 = TreeRollout()
    for i, (lr, rr) in enumerate([(0.0, 1.0), (0.0, 0.0)]):
        t2.nodes[f"L{i}"] = DecisionNode(f"u{i}", f"L{i}", None, f"f{i}", 2, "L", st, (), "p", "n", action="<search>a</search>")
        t2.nodes[f"R{i}"] = DecisionNode(f"u{i}", f"R{i}", None, f"f{i}", 2, "R", st, ("step_1",), "p", "n", action="<search>b</search>")
        t2.forks[f"f{i}"] = ForkRecord(f"f{i}", f"u{i}", 2, f"L{i}", f"R{i}", ("step_1",), (0.0,))
        t2.leaves.append(Leaf(f"u{i}", f"lL{i}", (f"L{i}",), lr, "nq"))
        t2.leaves.append(Leaf(f"u{i}", f"lR{i}", (f"R{i}",), rr, "nq"))
    t2.evaluate_forks()
    pm = tree_progress_metrics(t2)
    assert pm["exp_ab/step_S/delta_mean"] == pytest.approx(1.0)
    assert pm["exp_ab/step_S/all_diff_delta_mean"] == pytest.approx(0.5)
    assert pm["exp_ab/step_S/diff_action_count"] == 2.0
    assert pm["exp_ab/step_S/informative_count"] == 1.0

    # Curated W&B panels map all 6 new keys
    cleaned = build_clean_wandb_metrics({
        "tree/zero_rescue_rate": 0.25,
        "retrieval/step_pass_rate": 0.75,
        "exp_ab/task_T/all_diff_delta_mean": 0.03,
        "exp_ab/step_S/all_diff_delta_mean": 0.02,
        "gate/invalid_blocked_count": 3.0,
        "kd/active_tokens": 128.0,
    })
    assert cleaned["1_eval/train_zero_rescue_rate"] == 0.25
    assert cleaned["2_tree_exp/step_retrieval_pass_rate"] == 0.75
    assert cleaned["2_tree_exp/task_all_diff_delta_mean"] == 0.03
    assert cleaned["2_tree_exp/step_all_diff_delta_mean"] == 0.02
    assert cleaned["2_tree_exp/gate_invalid_blocked"] == 3.0
    assert cleaned["4_loss/opsd_active_tokens"] == 128.0


def test_compare_eval_runs_paired_stats_and_executed_search_split(tmp_path):
    from scripts.compare_eval_runs import _load_run, compare_runs

    base_p = tmp_path / "base.jsonl"
    cand_p = tmp_path / "cand.jsonl"
    base_rows = [
        {"index": 0, "source": "nq", "strict_em": 0.0, "turns": 4, "search_calls": 4, "final_action": "<search>q4</search>"},
        {"index": 1, "source": "nq", "strict_em": 1.0, "turns": 2, "search_calls": 1, "final_action": "<answer>ok</answer>"},
        {"index": 2, "source": "hotpotqa", "strict_em": 0.0, "turns": 3, "search_calls": 2, "final_action": "<answer>no</answer>"},
    ]
    cand_rows = [
        {"index": 0, "source": "nq", "strict_em": 1.0, "turns": 2, "search_calls": 1, "final_action": "<answer>yes</answer>"},
        {"index": 1, "source": "nq", "strict_em": 1.0, "turns": 2, "search_calls": 1, "final_action": "<answer>ok</answer>"},
        {"index": 2, "source": "hotpotqa", "strict_em": 1.0, "turns": 4, "search_calls": 3, "final_action": "<answer>yes</answer>"},
    ]
    base_p.write_text("\n".join(json.dumps(r) for r in base_rows))
    cand_p.write_text("\n".join(json.dumps(r) for r in cand_rows))

    loaded_base = _load_run([base_p])
    # Turn-4 terminal <search> counted as 4 search_actions but only 3 executed_searches
    assert loaded_base[0]["search_actions"] == 4
    assert loaded_base[0]["executed_searches"] == 3
    assert loaded_base[0]["no_answer"] is True

    rep = compare_runs(loaded_base, _load_run([cand_p]))
    assert rep["ALL"]["gained"] == 2
    assert rep["ALL"]["regressed"] == 0
    assert rep["ALL"]["net_questions"] == 2
    assert rep["nq"]["net_questions"] == 1
    assert rep["hotpotqa"]["net_questions"] == 1
    assert rep["nq"]["base_mean_search_actions"] == pytest.approx(2.5)
    assert rep["nq"]["base_mean_executed_searches"] == pytest.approx(2.0)


# ---------------------------------------------------------------------------
# Codex Round-1 Audit Regression Tests
# ---------------------------------------------------------------------------

def test_codex_p1_compare_eval_runs_rejects_duplicates_missing_shard_and_source_mismatch(tmp_path):
    from scripts.compare_eval_runs import _load_run, compare_runs

    # 1. Duplicate global index across two shards must raise ValueError (no silent overwrite)
    s0 = tmp_path / "dup0.jsonl"
    s1 = tmp_path / "dup1.jsonl"
    s0.write_text(json.dumps({"index": 0, "source": "nq", "strict_em": 1.0, "turns": 1, "search_calls": 0, "final_action": "<answer>a</answer>"}) + "\n")
    s1.write_text(json.dumps({"index": 0, "source": "hotpotqa", "strict_em": 0.0, "turns": 2, "search_calls": 1, "final_action": "<answer>b</answer>"}) + "\n")
    with pytest.raises(ValueError, match="Duplicate question key"):
        _load_run([s0, s1])

    # 2. Valid global-indexed shards load cleanly
    b0 = tmp_path / "base_s0.jsonl"
    b1 = tmp_path / "base_s1.jsonl"
    b0.write_text(json.dumps({"index": 10, "source": "nq", "strict_em": 1.0, "turns": 1, "search_calls": 0, "final_action": "<answer>a</answer>"}) + "\n")
    b1.write_text(json.dumps({"index": 20, "source": "hotpotqa", "strict_em": 0.0, "turns": 2, "search_calls": 1, "final_action": "<answer>b</answer>"}) + "\n")
    base_rows = _load_run([b0, b1])
    assert set(base_rows.keys()) == {10, 20}

    # 3. Missing shard in candidate must raise ValueError unless allow_subset=True
    cand_partial = tmp_path / "cand_partial.jsonl"
    cand_partial.write_text(json.dumps({"index": 10, "source": "nq", "strict_em": 1.0, "turns": 1, "search_calls": 0, "final_action": "<answer>a</answer>"}) + "\n")
    with pytest.raises(ValueError, match="Question set mismatch"):
        compare_runs(base_rows, _load_run([cand_partial]))

    # 4. Both sides missing same shard caught by expected_total
    with pytest.raises(ValueError, match="Expected 3 matched questions"):
        compare_runs(base_rows, base_rows, expected_total=3)

    # 5. Source mismatch for same key must raise ValueError
    cand_bad_src = tmp_path / "cand_bad_src.jsonl"
    cand_bad_src.write_text(
        json.dumps({"index": 10, "source": "hotpotqa", "strict_em": 1.0, "turns": 1, "search_calls": 0, "final_action": "<answer>a</answer>"}) + "\n"
        + json.dumps({"index": 20, "source": "hotpotqa", "strict_em": 1.0, "turns": 1, "search_calls": 0, "final_action": "<answer>b</answer>"}) + "\n"
    )
    with pytest.raises(ValueError, match="Source mismatch"):
        compare_runs(base_rows, _load_run([cand_bad_src]))

    # 6. Full match with expected_total=2 succeeds
    cand_full = tmp_path / "cand_full.jsonl"
    cand_full.write_text(
        json.dumps({"index": 10, "source": "nq", "strict_em": 1.0, "turns": 1, "search_calls": 0, "final_action": "<answer>a</answer>"}) + "\n"
        + json.dumps({"index": 20, "source": "hotpotqa", "strict_em": 1.0, "turns": 2, "search_calls": 1, "final_action": "<answer>b</answer>"}) + "\n"
    )
    rep = compare_runs(base_rows, _load_run([cand_full]), expected_total=2)
    assert rep["ALL"]["n"] == 2
    assert rep["ALL"]["net_questions"] == 1


def test_codex_p1_parser_preserves_doc_containing_no_results_nested_quotes_and_corrupt_json():
    # Exact Codex real-data regression: article body contains "no results show, those scores..."
    obs_with_phrase = _make_prod_3doc_obs(
        doc2_body="When no results show, those scores are discarded by the official committee."
    )
    _, docs, is_empty = parse_search_observation(obs_with_phrase)
    assert is_empty is False
    assert len(docs) == 3
    assert "no results show, those scores" in docs[1][1]

    # Nested quotes in title-only line: Doc 1: "The "Hit""
    nested_q = '<information>{"result": "Doc 1: \\"The \\"Hit\\"\\""}</information>'
    _, docs_q, is_empty_q = parse_search_observation(nested_q)
    assert is_empty_q is False
    assert docs_q == [('The "Hit"', "")]

    # Corrupted/truncated JSON must be marked empty rather than leaked as prose
    corrupt = '<information>{"result": "truncated without closing quote</information>'
    _, docs_c, is_empty_c = parse_search_observation(corrupt)
    assert is_empty_c is True
    assert docs_c == []

    # Hard total length cap on build_step_retrieval_query (including prefix & titles)
    huge = _make_prod_3doc_obs(doc1_body="X" * 2500, doc2_body="Y" * 2500, doc3_body="Z" * 2500)
    st = SearchBranchState("u_cap", "Q?", ["a"], "nq", turns=1, history=[("<search>q</search>", huge)], last_observation=huge)
    q = build_step_retrieval_query(st, max_steps=4, max_total_chars=600)
    assert len(q) <= 600


def test_codex_p2_local_remote_strict_tiebreak_parity_across_topk_and_edge_cases(monkeypatch):
    import requests

    # Reverse-ordered IDs with identical similarity=0.45, utility=0.0, retrieval_count=0 straddling top_k=2
    bank = {
        "task_experiences": [],
        "step_experiences": [
            {"experience_id": "step_z", "retrieval_obs": "tie", "utility": 0.0, "retrieval_count": 0},
            {"experience_id": "step_m", "retrieval_obs": "tie", "utility": 0.0, "retrieval_count": 0},
            {"experience_id": "step_a", "retrieval_obs": "tie", "utility": 0.0, "retrieval_count": 0},
        ],
    }
    vec_q = np.array([1.0, 0.0], dtype=np.float32)
    vec_45 = np.array([0.45, math.sqrt(1.0 - 0.45 ** 2)], dtype=np.float32)
    vec_25 = np.array([0.25, math.sqrt(1.0 - 0.25 ** 2)], dtype=np.float32)

    def fake_enc(texts, normalize_embeddings=True):
        return np.stack([vec_45 if "tie" in t else (vec_25 if "low" in t else vec_q) for t in texts], axis=0)

    for alpha in (0.5, None):
        mem_loc = ExperienceMemory(
            load_initial_experiences=False, retrieval_mode="embedding",
            step_similarity_threshold=0.30, retrieval_alpha=alpha,
            retrieval_ucb_c=0.2,
        )
        monkeypatch.setattr(mem_loc, "_encode_texts", fake_enc)
        mem_loc.replace_experiences_keep_cache_incremental(bank)
        loc_ids = [x["experience_id"] for x in mem_loc.retrieve_step_experiences_batch(["q"], top_k=2)[0]["step_experiences"]]

        mem_rem = ExperienceMemory(
            load_initial_experiences=False, retrieval_mode="embedding",
            experience_retrieval_service_url="http://127.0.0.1:29999",
            step_similarity_threshold=0.30, retrieval_alpha=alpha,
            retrieval_ucb_c=0.2,
        )
        mem_rem.experiences = json.loads(json.dumps(bank))

        class DummyResp:
            def raise_for_status(self):
                return None

            def json(self):
                return {
                    "result": [{
                        "query_text": "q",
                        "step_experiences": [
                            {"experience_id": "step_z", "similarity": 0.45},
                            {"experience_id": "step_m", "similarity": 0.45},
                            {"experience_id": "step_a", "similarity": 0.45},
                        ],
                    }]
                }

        monkeypatch.setattr(requests.Session, "post", lambda *a, **kw: DummyResp())
        rem_ids = [x["experience_id"] for x in mem_rem.retrieve_step_experiences_batch(["q"], top_k=2)[0]["step_experiences"]]
        assert loc_ids == ["step_a", "step_m"]
        assert rem_ids == loc_ids

    # Edge cases: empty pool, single item above threshold, single item below threshold
    mem_edge = ExperienceMemory(
        load_initial_experiences=False, retrieval_mode="embedding",
        step_similarity_threshold=0.30, retrieval_alpha=0.5,
        retrieval_ucb_c=0.2,
    )
    monkeypatch.setattr(mem_edge, "_encode_texts", fake_enc)
    assert mem_edge.retrieve_step_experiences_batch(["q"], top_k=2)[0]["step_experiences"] == []
    mem_edge.replace_experiences_keep_cache_incremental({
        "task_experiences": [],
        "step_experiences": [{"experience_id": "step_one", "retrieval_obs": "tie", "utility": 0.0, "retrieval_count": 0}],
    })
    assert [x["experience_id"] for x in mem_edge.retrieve_step_experiences_batch(["q"], top_k=2)[0]["step_experiences"]] == ["step_one"]
    mem_edge.replace_experiences_keep_cache_incremental({
        "task_experiences": [],
        "step_experiences": [{"experience_id": "step_low", "retrieval_obs": "low", "utility": 0.0, "retrieval_count": 0}],
    })
    assert mem_edge.retrieve_step_experiences_batch(["q"], top_k=2)[0]["step_experiences"] == []


def test_codex_polish_ema_negative_window_reasons_and_extreme_12ex_reflector_cap():
    # 1. Explicit negative_window_reason across negative, zero, and idle windows
    bank = {
        "task_experiences": [],
        "step_experiences": [{"experience_id": "step_r1", "utility": 0.003}],
    }
    ev = QuestionEvidence()
    ev.record({("step_r1", "q1"): -1.0})
    u1 = ev.merge_window(bank, step=10, beta=0.2, management_interval_steps=5, negative_utility_threshold=-0.005, ema_min_full_samples=20)
    assert u1[0]["negative_window_reason"] == "observed_negative_delta"
    assert bank["step_experiences"][0]["evidence"]["last_negative_window_reason"] == "observed_negative_delta"

    # Zero-delta window does NOT advance negative streak (only active delta < 0 advances)
    ev.record({("step_r1", "q2"): 0.0})
    u2 = ev.merge_window(bank, step=15, beta=0.2, management_interval_steps=5, negative_utility_threshold=None, ema_min_full_samples=5)
    assert u2[0]["negative_window_reason"] is None
    assert bank["step_experiences"][0]["evidence"]["consecutive_negative_windows"] == 1

    # Idle window (no new credit) does NOT forge negative windows
    ev.merge_window(bank, step=20, beta=0.2, management_interval_steps=5, negative_utility_threshold=None, ema_min_full_samples=5)
    assert bank["step_experiences"][0]["evidence"]["consecutive_negative_windows"] == 1
    assert "consecutive_inactive_windows" not in bank["step_experiences"][0]["evidence"]

    # 2. Extreme 12-example Reflector batch with 500-char titles & 5000-char bodies stays safely < 180k chars
    extreme_payload = {
        "result": (
            f'Doc 1: "{"T1_" * 180}"\n{"B1 " * 1800}\n'
            f'Doc 2: "{"T2_" * 180}"\n{"B2 " * 1800}\n'
            f'Doc 3: "{"T3_" * 180}"\n{"B3 " * 1800}'
        )
    }
    extreme_obs = f"<information>{json.dumps(extreme_payload)}</information>"
    updater = ExperienceUpdater(api_key="dummy", base_url="http://localhost", model="dummy")
    batch_12 = [
        {
            "mode": "trajectory_pair",
            "fork_id": f"s1:q{i}:fork:L",
            "task": f"Extreme long question {i}?",
            "data_source": "hotpotqa",
            "fork_depth": 2,
            "anchor_obs": extreme_obs,
            "search_history": [("<search>q0</search>", extreme_obs)],
            "success_turns": [{"depth": 2, "action": "<search>g</search>", "observation": extreme_obs}],
            "failed_turns": [{"depth": 2, "action": "<search>b</search>", "observation": extreme_obs}],
            "common_task_experience": [],
            "added_experiences": [],
            "paired_rollout": {
                "without_experience": {"action": "<search>g</search>", "recursive_value": 1.0, "success_leaves": 1, "total": 1, "experience_ids": []},
                "with_experience": {"action": "<search>b</search>", "recursive_value": 0.0, "success_leaves": 0, "total": 1, "experience_ids": []},
            },
            "delta": -1.0,
            "effect": "harmed",
        }
        for i in range(12)
    ]
    prompt = updater._build_search_analysis_prompt(batch_12, {"task_experiences": [], "step_experiences": []}, 1)
    assert len(prompt) < 180000


def test_codex_final_idle_eviction_persists_last_negative_window_reason_in_management_json(tmp_path):
    """End-to-end: unified dual-track eviction fires on upper_2se < 0 (Track 1) and does NOT forge idle streaks."""
    from omegaconf import OmegaConf

    mem = ExperienceMemory(load_initial_experiences=False, retrieval_mode="template")
    mem.replace_experiences_keep_cache_incremental({
        "task_experiences": [],
        "step_experiences": [
            {
                "experience_id": "step_stat_die",
                "task_type": "general",
                "title": "Statistically harmful rule",
                "principle": "P",
                "when_to_apply": "W",
                "retrieval_obs": "R",
                "utility": -0.02,
                "retrieval_count": 12,
                "created_at_step": 0,
                "evidence": {
                    "consecutive_negative_windows": 1,
                    "last_negative_management_step": 25,
                    "last_negative_window_reason": "observed_negative_delta",
                },
            },
            {
                "experience_id": "step_idle_keep",
                "task_type": "general",
                "title": "Idle rule without stat trigger",
                "principle": "P2",
                "when_to_apply": "W2",
                "retrieval_obs": "R2",
                "utility": -0.02,
                "retrieval_count": 25,
                "created_at_step": 0,
                "evidence": {
                    "consecutive_negative_windows": 3,
                    "last_negative_management_step": 25,
                    "last_negative_window_reason": "observed_negative_delta",
                },
            },
        ],
    })
    ev = QuestionEvidence()
    # Give step_stat_die 10 independent negative questions (upper_2se < 0)
    for i in range(10):
        ev.record({("step_stat_die", f"q{i}"): -0.5 if i % 2 == 0 else -0.4})
    trainer = SimpleNamespace(
        global_steps=30,
        tree_evidence=ev,
        envs=SimpleNamespace(retrieval_memory=mem),
        _sync_experiences_to_retrieval_server=lambda *a, **kw: None,
        config=OmegaConf.create({
            "trainer": {"default_local_dir": str(tmp_path)},
            "env": {
                "tree_experience": {
                    "utility_update_interval": 5,
                    "utility_ema_beta": 0.15,
                    "utility_ema_min_full_samples": 5,
                    "protect_recent_steps": 15,
                },
                "experience_memory": {
                    "management": {
                        "eviction_enabled": True,
                        "eviction_utility_threshold": None,
                        "eviction_min_exposures": 10,
                        "eviction_negative_windows": 4,
                        "eviction_logic": "or",
                        "eviction_protect_recent_steps": 15,
                    }
                },
            },
        }),
    )
    tree = TreeRollout()
    tree.metrics = {}
    metrics = manage_tree_experiences(trainer, tree)
    assert metrics["bank/deleted_negative"] == 1
    assert metrics["bank/deleted_neg_by_stat"] == 1
    assert [x["experience_id"] for x in mem.experiences["step_experiences"]] == ["step_idle_keep"]
    assert mem.experiences["step_experiences"][0]["evidence"]["consecutive_negative_windows"] == 3
    report = json.loads((tmp_path / "tree_management_step30.json").read_text(encoding="utf-8"))
    assert len(report["deleted_negative"]) == 1
    rec = report["deleted_negative"][0]
    assert rec["experience_id"] == "step_stat_die"
    assert rec["reason"] == "hard_negative_utility"
    assert rec["hard_neg_trigger"] == "stat"



def test_reflector_selects_and_prioritizes_positive_rescue_and_formats_objectively():
    """Pain Point 2: objective EM=1 vs EM=0 selection accepts positive rescue (L=0, R=1),
    prioritizes it over interference (L=1, R=0), and formats it without 'harmful/misleading'."""
    from agent_system.tree.core import DecisionNode, ForkRecord, Leaf, SearchBranchState, TreeRollout
    from agent_system.tree.reflector_selection_v3 import (
        select_reflector_forks,
        select_window_reflector_contrasts,
    )
    from agent_system.tree.edge_fork_adapter import edge_search_examples_from_forks
    from agent_system.memory.experience_updater import ExperienceUpdater

    tree = TreeRollout()
    # Q1: positive rescue (L=0, R=1)
    s1 = SearchBranchState("q_rescue", "Who directed the 1932 film?", ["Karl Freund"], "nq")
    tree.nodes["L1"] = DecisionNode("q_rescue", "L1", None, "F1", 1, "L", s1.clone(), (), "p", "n", action="<search>film</search>")
    tree.nodes["R1"] = DecisionNode("q_rescue", "R1", None, "F1", 1, "R", s1.clone(), ("step_000001",), "p", "n", action="<search>film 1932 director</search>")
    tree.forks["F1"] = ForkRecord("F1", "q_rescue", 1, "L1", "R1", ("step_000001",), (0.0,))
    tree.leaves.extend([
        Leaf("q_rescue", "leaf_L1", ("L1",), 0.0, "nq"),
        Leaf("q_rescue", "leaf_R1", ("R1",), 1.0, "nq"),
    ])

    # Q2: old interference (L=1, R=0)
    s2 = SearchBranchState("q_interf", "When was Alice born?", ["1980"], "nq")
    tree.nodes["L2"] = DecisionNode("q_interf", "L2", None, "F2", 1, "L", s2.clone(), (), "p", "n", action="<search>Alice birthday</search>")
    tree.nodes["R2"] = DecisionNode("q_interf", "R2", None, "F2", 1, "R", s2.clone(), ("step_000002",), "p", "n", action="<answer>1950</answer>")
    tree.forks["F2"] = ForkRecord("F2", "q_interf", 1, "L2", "R2", ("step_000002",), (0.0,))
    tree.leaves.extend([
        Leaf("q_interf", "leaf_L2", ("L2",), 1.0, "nq"),
        Leaf("q_interf", "leaf_R2", ("R2",), 0.0, "nq"),
    ])
    tree.evaluate_forks()

    # Default (include_positive_rescues=False) preserves legacy interference-only behavior
    legacy_sel = select_reflector_forks(tree, k=2, seed=0)
    assert [x["fork_id"] for x in legacy_sel] == ["F2"]

    selected = select_reflector_forks(tree, k=2, seed=0, include_positive_rescues=True)
    assert len(selected) == 2
    by_id = {x["fork_id"]: x for x in selected}
    assert by_id["F1"]["winner_side"] == "right"
    assert by_id["F1"]["contrast_source"] == "positive_rescue"
    assert by_id["F2"]["winner_side"] == "left"
    assert by_id["F2"]["contrast_source"] == "interference"

    diag = {}
    win_sel = select_window_reflector_contrasts(
        selected, k=2, per_bucket=2, seed=0, include_positive_rescues=True, diagnostics=diag
    )
    assert len(win_sel) == 2
    assert diag["selected_by_source"] == {"positive_rescue": 1, "interference": 1}

    adapted = edge_search_examples_from_forks([by_id["F1"], by_id["F2"]])
    updater = object.__new__(ExperienceUpdater)
    txt_rescue = updater._format_search_example(1, adapted[0], {})
    txt_interf = updater._format_search_example(2, adapted[1], {})
    assert "POSITIVE RESCUE (LEFT failed, RIGHT succeeded)" in txt_rescue
    assert "RIGHT action (with new experience, succeeded)" in txt_rescue
    assert "harmful/misleading" not in txt_rescue
    assert "INTERFERENCE (LEFT succeeded, RIGHT failed)" in txt_interf
    assert "harmful/misleading" in txt_interf


# (Anti-leakage prompt rule deferred per review until SFT demonstration check)


def test_reflector_six_field_and_legacy_ten_field_end_to_end_parse_upsert_inject():
    """Verify full parse -> postprocess -> reassign_id -> ExperienceMemory upsert -> format/inject
    for: (1) new 6-field schema (with empty avoid_action), (2) legacy 10-field schema,
    (3) valid empty array [], (4) malformed item missing recommended_action."""
    import json
    from agent_system.memory.experience_updater import ExperienceUpdater
    from agent_system.memory.experience_memory import ExperienceMemory

    updater = object.__new__(ExperienceUpdater)
    updater.SEARCH_TASK_TYPES = ExperienceUpdater.SEARCH_TASK_TYPES
    updater.max_new_experiences_per_update = 4

    fake_traj = [{
        "reflector_version": "v3",
        "fork_id": "f1",
        "source_leaf_ids": ["leaf_1"],
        "paired_rollout": {
            "without_experience": {"action": "<search>wrong</search>"},
            "with_experience": {"action": "<search>right</search>"},
        },
        "failed_turns": [],
        "success_turns": [],
    }]

    # (1) New 6-field item (no experience_id/task_type/expected_effect/state_cues, empty avoid_action)
    six_field_json = json.dumps([{
        "experience_type": "step",
        "trigger": "A snippet gives a relative's birthday instead of the target person's.",
        "recommended_action": "Search the target person's full name plus 'born' or 'birthday'.",
        "avoid_action": "",
        "retrieval_text": "Retrieved snippet gives a relative's birth date rather than the target person's.",
        "source_examples": [1],
    }])
    p1 = updater._parse_experiences_response(six_field_json)
    assert updater.last_parse_succeeded is True
    assert len(p1) == 1
    pp1 = updater._postprocess_search_experiences(p1, fake_traj)
    assert len(pp1) == 1
    assert pp1[0]["task_type"] == "unknown"
    assert pp1[0]["avoid_action"] == ""
    pp1 = updater._reassign_exp_ids(pp1, 10)
    assert pp1[0]["experience_id"] == "exp_000010"

    # (2) Legacy 10-field item
    ten_field_json = json.dumps([{
        "experience_id": "exp_000099",
        "experience_type": "task",
        "task_type": "multi_hop_reasoning",
        "trigger": "A question asks for an officeholder in a specific event year.",
        "recommended_action": "Query the office, location, and year; if tenure changed mid-year, verify against the exact event date.",
        "avoid_action": "Do not pick a predecessor or successor from the same year.",
        "expected_effect": "Prevents mid-year term errors.",
        "state_cues": ["officeholder", "event year"],
        "retrieval_text": "Question asks who held an office during a specific historical event.",
        "source_examples": [1],
    }])
    p2 = updater._parse_experiences_response(ten_field_json)
    assert updater.last_parse_succeeded is True
    assert len(p2) == 1
    pp2 = updater._postprocess_search_experiences(p2, fake_traj)
    assert len(pp2) == 1
    assert pp2[0]["task_type"] == "multi_hop_reasoning"
    assert pp2[0]["state_cues"] == ["officeholder", "event year"]
    pp2 = updater._reassign_exp_ids(pp2, 11)
    assert pp2[0]["experience_id"] == "exp_000011"

    # Bank upsert + injection formatting works for both 6-field and 10-field items
    mem = ExperienceMemory(load_initial_experiences=False, retrieval_mode="template")
    bank = {"task_experiences": [pp2[0]], "step_experiences": [pp1[0]]}
    mem.replace_experiences_keep_cache_incremental(bank)
    formatted = mem.format_for_prompt({
        "task_experiences": [pp2[0]],
        "step_experiences": [pp1[0]],
        "experiences": [pp2[0], pp1[0]],
    })
    assert "relative's birthday" in formatted
    assert "mid-year" in formatted

    # (3) Valid empty array []
    p3 = updater._parse_experiences_response("[]")
    assert updater.last_parse_succeeded is True
    assert p3 == []

    # (4) Malformed item missing recommended_action -> rejected cleanly
    bad_json = json.dumps([{
        "experience_type": "step",
        "trigger": "Some trigger",
        "avoid_action": "",
        "retrieval_text": "Some retrieval text.",
        "source_examples": [1],
    }])
    p4 = updater._parse_experiences_response(bad_json)
    assert updater.last_parse_succeeded is False
    assert p4 == []


def test_sft_experience_phrase_mask_only_zeros_boilerplate_inside_think():
    """Pain Point 3: SFT phrase mask zeros ONLY self-referential experience boilerplate
    inside <think>...</think>, keeping all downstream reasoning and <search>/<answer> unmasked."""
    from agent_system.tree.runner import compute_sft_experience_phrase_mask
    from agent_system.environments.prompts.search import (
        SEARCH_TEMPLATE,
        SEARCH_TEMPLATE_NO_HIS,
        SEARCH_TEMPLATE_NO_HIS_WITH_MEMORY,
        SEARCH_TEMPLATE_WITH_MEMORY,
    )

    # Check neutral candidate-experience prompt wording (only on memory templates)
    assert "Use a candidate experience above only if its When condition applies" in SEARCH_TEMPLATE_NO_HIS_WITH_MEMORY
    assert "Use a candidate experience above only if its When condition applies" in SEARCH_TEMPLATE_WITH_MEMORY
    for tmpl in (SEARCH_TEMPLATE_NO_HIS, SEARCH_TEMPLATE):
        assert "candidate experience" not in tmpl.lower()

    class _WordTok:
        def __init__(self, toks):
            self._toks = toks
        def decode(self, ids, skip_special_tokens=False):
            return "".join(self._toks[i] for i in ids)

    # Case 1: "The relevant experience suggests that" inside <think>
    toks = [
        "<think>", "The ", "relevant ", "experience ", "suggests ", "that ",
        "I ", "should ", "search ", "for ", "Ed Wood nationality.", "</think>",
        "<search>", "Ed Wood nationality", "</search>", "<pad>",
    ]
    tok = _WordTok(toks)
    ids = list(range(len(toks)))
    base_mask = [1] * (len(toks) - 1) + [0]
    m, n_masked = compute_sft_experience_phrase_mask(ids, tok, base_mask=base_mask)
    assert n_masked == 5  # "The ", "relevant ", "experience ", "suggests ", "that "
    assert m[0] == 1      # "<think>" preserved
    assert m[1:6] == [0, 0, 0, 0, 0]
    assert all(x == 1 for x in m[6:15])  # reasoning + <search> 100% preserved
    assert m[15] == 0     # padding stays 0

    # Case 2: "Based on the retrieved guidance, " inside <think>
    toks2 = [
        "<think>", "Based ", "on ", "the ", "retrieved ", "guidance, ",
        "we ", "only ", "know ", "the ", "first ", "director.", "</think>",
        "<search>", "second director", "</search>",
    ]
    m2, n2 = compute_sft_experience_phrase_mask(list(range(len(toks2))), _WordTok(toks2))
    assert n2 == 5
    assert m2[1:6] == [0, 0, 0, 0, 0]
    assert all(x == 1 for x in m2[6:])

    # Case 3: Clean reasoning without boilerplate -> 0 tokens masked
    toks3 = ["<think>", "Doc 1 ", "only ", "mentions ", "Deadpool 2.", "</think>", "<search>", "Deadpool 3", "</search>"]
    m3, n3 = compute_sft_experience_phrase_mask(list(range(len(toks3))), _WordTok(toks3))
    assert n3 == 0
    assert all(x == 1 for x in m3)


def test_actor_sft_response_mask_whitelist_denominator_and_zero_gradient():
    """Verify Codex Blocker 1 end-to-end:
    1) dp_actor.py whitelists sft_response_mask when sft_enabled=True.
    2) Local SFT denominator counts only unmasked tokens (2 out of 3).
    3) Direct SFT gradient on the masked middle token is exactly 0.0 while unmasked tokens get -coef/2.
    """
    import inspect
    import torch
    from verl.workers.actor.dp_actor import DataParallelPPOActor

    from pathlib import Path
    src = Path(inspect.getfile(DataParallelPPOActor)).read_text(encoding='utf-8')
    assert 'select_keys.append("sft_response_mask")' in src
    assert 'mask_for_sft = mask_for_sft * mb["sft_response_mask"].to(' in src

    # Simulate 1 row with 3 valid tokens, middle token masked via sft_response_mask=[1, 0, 1]
    response_mask = torch.tensor([[1.0, 1.0, 1.0]])
    sft_response_mask = torch.tensor([[1.0, 0.0, 1.0]])
    weights = torch.tensor([1.0])
    sft_coef = 0.05

    # Exact local denominator & numerator logic from dp_actor.py
    mask_for_sft = response_mask * sft_response_mask
    mini_sft_denominator = (mask_for_sft * weights.unsqueeze(-1)).sum().clamp_min(1)
    assert float(mini_sft_denominator.item()) == 2.0

    log_prob = torch.tensor([[-0.5, -1.2, -0.8]], requires_grad=True)
    sft_mask = (sft_response_mask * response_mask) * weights.unsqueeze(-1)
    sft_numerator = -(log_prob * sft_mask).sum()
    loss = sft_coef * sft_numerator / mini_sft_denominator
    loss.backward()

    assert log_prob.grad[0, 1].item() == 0.0
    assert abs(log_prob.grad[0, 0].item() - (-sft_coef / 2.0)) < 1e-6
    assert abs(log_prob.grad[0, 2].item() - (-sft_coef / 2.0)) < 1e-6


def test_shared_node_failed_first_success_second_gets_sft_masked_and_metrics_preserved():
    """Verify Codex Blocker 2 end-to-end:
    When a shared experience-injected node leads to a failed leaf FIRST (weight=0) and a successful leaf
    SECOND (weight=1), node_mixed representative row has sft_weight=0, yet pack_training_rows MUST still
    mask the boilerplate phrase using successful_nodes and record non-zero masked metrics."""
    import torch
    from agent_system.tree.core import DecisionNode, Leaf, SearchBranchState, TreeRollout
    from agent_system.tree.runner import pack_training_rows

    class _FakeTok:
        def __init__(self, toks):
            self._toks = toks
        def decode(self, ids, skip_special_tokens=False):
            return "".join(self._toks[i] for i in ids if 0 <= i < len(self._toks))

    toks = [
        "<think>", "The ", "relevant ", "experience ", "suggests ", "that ",
        "we ", "search.", "</think>", "<search>", "q", "</search>",
    ]
    R = len(toks)

    class _FakeCollector:
        def __init__(self):
            self.tokenizer = _FakeTok(toks)
        def _tokenize_text_prompts(self, texts, device="cpu"):
            n = len(texts)
            return {
                "input_ids": torch.ones((n, 4), dtype=torch.long),
                "attention_mask": torch.ones((n, 4), dtype=torch.long),
            }

    tree = TreeRollout()
    st = SearchBranchState("u1", "Question?", ["ans"], "nq")
    node = DecisionNode(
        "u1", "shared_R", None, "f1", 1, "R", st, ("step_1",),
        actual_prompt_text="PROMPT_WITH_EXP",
        noexp_prompt_text="PROMPT_NO_EXP",
        action="<search>q</search>",
        valid=True,
    )
    node.tensors = {
        "input_ids": torch.cat([torch.ones(4, dtype=torch.long), torch.arange(R, dtype=torch.long)]),
        "attention_mask": torch.ones(4 + R, dtype=torch.long),
        "position_ids": torch.arange(4 + R, dtype=torch.long),
        "responses": torch.arange(R, dtype=torch.long),
    }
    tree.nodes["shared_R"] = node
    tree.leaves = [
        Leaf("u1", "leaf_fail", ("shared_R",), 0.0, "nq"),
        Leaf("u1", "leaf_win", ("shared_R",), 1.0, "nq"),
    ]

    # Representative row comes from the FAILED leaf (sft_weight=0.0), while successful_nodes contains "shared_R"!
    rep_rows = [{
        "uid": "u1", "traj_uid": "t1", "leaf_id": "leaf_fail", "node_id": "shared_R",
        "fork_id": "f1", "row_id": "leaf_fail:shared_R",
        "reward": 0.0, "advantage": 0.0, "kd_weight": 0.0, "sft_weight": 0.0,
        "kd_canonical": False, "is_padding_copy": False,
    }]
    batch = pack_training_rows(
        _FakeCollector(), tree, rep_rows, success_sft=True, successful_nodes={"shared_R"}
    )
    sft_m = batch.batch["sft_response_mask"][0].tolist()
    assert sft_m[0] == 1
    assert sft_m[1:6] == [0, 0, 0, 0, 0]
    assert all(x == 1 for x in sft_m[6:])
    assert getattr(tree, "_last_sft_masked_tokens", 0.0) == 5.0
    assert getattr(tree, "_last_sft_masked_rows", 0.0) == 1.0
