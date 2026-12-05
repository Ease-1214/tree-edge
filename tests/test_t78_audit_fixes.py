"""Regression test suite for T078 audit fixes, per-question SFT normalization, and EDGE UCB=0.5 restoration."""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from omegaconf import OmegaConf

from agent_system.memory.experience_memory import ExperienceMemory
from agent_system.memory.experience_updater import ExperienceUpdater
from agent_system.multi_turn_rollout.rollout_loop import TrajectoryCollector
from agent_system.tree.core import (
    DecisionNode,
    ForkRecord,
    Leaf,
    QuestionEvidence,
    SearchBranchState,
    TreeRollout,
)
from agent_system.tree.question_batches import node_mixed_plan, question_batches
from agent_system.tree.reflector_selection_v3 import (
    _action_difference,
    _paired_leaves,
    select_window_reflector_contrasts,
)
from agent_system.tree.runner import compute_sft_experience_phrase_mask
from agent_system.tree.training import manage_tree_experiences
from verl import DataProto
from verl.trainer.ppo.ray_trainer import apply_invalid_action_penalty
from verl.utils.torch_functional import get_constant_schedule_with_warmup


ROOT = Path(__file__).resolve().parents[1]


def test_p0_1_small_batch_never_produces_empty_minibatches():
    rows = []
    for i in range(4):
        for _ in range(3):
            rows.append(dict(
                uid=f"q{i}",
                node_id=f"n{i}",
                advantage=1.0,
                kd_weight=0.0,
                sft_weight=0.0,
                kd_canonical=False,
            ))
    lengths = [100] * len(rows)
    plan = node_mixed_plan(rows, lengths, world_size=4, batch_size=4, seed=0, max_mini_batches=6)
    assert len(plan) == 1
    for mini in plan:
        global_w = sum(item["w_tok"] for rank_items in mini for item in rank_items)
        assert global_w > 0

    bins = question_batches(rows, batch_size=2, max_mini_batches=10)
    assert len(bins) == 4
    assert all(len(b) > 0 for b in bins)


def test_p0_2_unified_negative_streak_prevents_inactive_pingpong():
    mem = ExperienceMemory(retrieval_mode="template", load_initial_experiences=False)
    mem.experiences["step_experiences"] = [
        {
            "experience_id": "step_bad",
            "title": "Bad rule",
            "principle": "Bad action",
            "when_to_apply": "Always",
            "retrieval_obs": "Always",
            "utility": -0.02,
            "retrieval_count": 50,
            "created_at_step": 0,
            "evidence": {"consecutive_negative_windows": 0},
        }
    ]
    ev = QuestionEvidence()
    evicted_step = None
    for w in range(1, 5):
        step = w * 5
        if w == 4:
            ev.record({("step_bad", f"q{w}"): -0.5})
        ev.merge_window(
            mem.experiences,
            step=step,
            beta=0.15,
            management_interval_steps=5,
            negative_utility_threshold=-0.015,
        )
        res = mem.evict_excess_experiences(
            step,
            max_task_experiences=None,
            max_step_experiences=None,
            protect_recent_steps=0,
            min_exposures=30,
            utility_threshold=-0.015,
            negative_windows=4,
        )
        if res["removed"]:
            evicted_step = step
            break
    assert evicted_step == 20
    assert len(mem.experiences["step_experiences"]) == 0


def test_p0_4_and_edge_ucb_0_5_in_launch_scripts():
    t75 = (ROOT / "examples/grpo_trainer/run_t75.sh").read_text()
    t76 = (ROOT / "examples/grpo_trainer/run_t76.sh").read_text()
    assert "reflector_include_natural_contrasts" not in t75
    assert "RETRIEVAL_UCB_C:-0.5" in t75
    assert "RETRIEVAL_UCB_C:-0.5" in t76
    assert "EDGE_EMBED_URL-http://127.0.0.1:29700" in t76


def test_p1_1_step1_nonzero_warmup_lr():
    p = torch.nn.Parameter(torch.tensor(1.0))
    opt = torch.optim.AdamW([p], lr=2e-5)
    sched = get_constant_schedule_with_warmup(opt, num_warmup_steps=5)
    lrs = []
    for _ in range(6):
        lrs.append(opt.param_groups[0]["lr"])
        opt.step()
        sched.step()
    assert lrs[0] == pytest.approx(4e-6)
    assert lrs[4] == pytest.approx(2e-5)
    assert lrs[5] == pytest.approx(2e-5)


def test_p1_2_fork_credits_blocks_positive_credit_on_invalid_right():
    st = SearchBranchState("u1", "Capital of France?", ["Paris"], "nq")
    tree = TreeRollout()
    tree.nodes["L"] = DecisionNode(
        "u1", "L", None, "f1", 1, "L", st.clone(), (), "p", "n",
        action="<answer>London</answer>", valid=True,
    )
    tree.nodes["R"] = DecisionNode(
        "u1", "R", None, "f1", 1, "R", st.clone(), ("task_000001",), "p", "n",
        action="<answer>Paris</answer><search>extra</search>", valid=False,
    )
    tree.forks["f1"] = ForkRecord("f1", "u1", 1, "L", "R", ("task_000001",), (0.0,))
    tree.leaves = [
        Leaf("u1", "leaf_L", ("L",), 0.0, "nq"),
        Leaf("u1", "leaf_R", ("R",), 1.0, "nq"),
    ]
    tree.evaluate_forks()
    assert tree.audits[0]["gate"] is False
    assert tree.audits[0]["gate_blocked_invalid"] is True
    assert tree.fork_credits() == {}


def test_p1_3_reflector_selection_fixes():
    assert _action_difference("", "<search>foo</search>") is None
    assert _action_difference("<search>foo</search>", "malformed output") is None

    st = SearchBranchState("u1", "Multi-hop Q?", ["Ans"], "hotpotqa")
    tree = TreeRollout()
    tree.nodes["L"] = DecisionNode("u1", "L", None, "f1", 1, "L", st.clone(), (), "p", "n", action="<search>q1</search>", valid=True)
    tree.nodes["R"] = DecisionNode("u1", "R", None, "f1", 1, "R", st.clone(), ("task_000001",), "p", "n", action="<search>q2</search>", valid=True)
    tree.nodes["LL"] = DecisionNode("u1", "LL", "L", "f2", 2, "L", st.clone(), (), "p", "n", action="<answer>Ans</answer>", valid=True)
    tree.nodes["LR"] = DecisionNode("u1", "LR", "L", "f2", 2, "R", st.clone(), (), "p", "n", action="<answer>Wrong</answer>", valid=True)
    tree.forks["f1"] = ForkRecord("f1", "u1", 1, "L", "R", ("task_000001",), (0.0,))
    tree.leaves = [
        Leaf("u1", "l1", ("L", "LL"), 1.0, "hotpotqa"),
        Leaf("u1", "l2", ("L", "LR"), 0.0, "hotpotqa"),
        Leaf("u1", "r1", ("R",), 1.0, "hotpotqa"),
    ]
    tree.evaluate_forks()
    leaves = {lf.leaf_id: lf for lf in tree.leaves}
    paired = _paired_leaves(tree, tree.audits[0], leaves, include_positive_rescues=True)
    assert paired is not None
    (win_lf, lose_lf), lrate, rrate, side = paired
    assert side == "right" and lrate == pytest.approx(0.5) and rrate == pytest.approx(1.0)
    assert win_lf.reward == 1.0 and lose_lf.reward == 0.0

    pool = [
        {
            "fork_id": f"f{i}",
            "fork_depth": 1,
            "data_source": "hotpotqa",
            "task": f"Question {i}?",
            "left_action": f"<search>alpha {i}</search>",
            "right_action": f"<search>beta {i}</search>",
            "left_subtree_rate": 0.0,
            "right_subtree_rate": 1.0,
        }
        for i in range(6)
    ]
    diag = {}
    selected = select_window_reflector_contrasts(
        pool, k=6, per_bucket=4, include_positive_rescues=True, diagnostics=diag
    )
    assert len(selected) == 6
    assert diag["deduped_by_family"] == {"search/search": 6}


def test_p1_4_sft_masking_multibyte_and_t077_phrases():
    chunks = [
        b"<think>The candidate",
        bytes([0xC2]),
        bytes([0xA0]),
        b"experience applies here. Now search.</think><search>foo</search>",
    ]

    class ByteBPETokenizer:
        def decode(self, ids, skip_special_tokens=False):
            raw = b"".join(chunks[i] for i in ids)
            return raw.decode("utf-8", errors="replace")

    tok = ByteBPETokenizer()
    mask, cnt = compute_sft_experience_phrase_mask([0, 1, 2, 3], tok)
    assert mask[1] == 0 and mask[2] == 0
    assert cnt >= 3

    class CharTok:
        def __init__(self, text):
            self.chars = list(text)
        def decode(self, ids, skip_special_tokens=False):
            return "".join(self.chars[i] for i in ids)

    for phrase, expected_masked in [
        ("The retrieved relevant experience suggests searching the bridge entity.", "The retrieved relevant experience suggests"),
        ("The candidate experience applies to this question.", "The candidate experience applies to this question"),
        ("The When condition applies here, so search the movie.", "The When condition applies here,"),
        ("This candidate experience does not apply to this question, so I will ignore it.", "This candidate experience does not apply to this question, so I will ignore it"),
    ]:
        full = f"<think>{phrase} Real reasoning follows.</think><search>bridge</search>"
        ct = CharTok(full)
        m, c = compute_sft_experience_phrase_mask(list(range(len(full))), ct)
        assert c >= len(expected_masked), f"Phrase prefix not masked: {phrase} (masked={c})"
        idx_real = full.index("Real reasoning")
        assert all(m[i] == 1 for i in range(idx_real, len(full)))


def test_p1_5_symmetric_prompt_pair_truncation():
    class WordTok:
        def encode(self, text, add_special_tokens=False):
            return text.split(" ")
        def decode(self, ids, skip_special_tokens=False):
            return " ".join(ids)

    tok = WordTok()
    history = " ".join(f"tok{i}" for i in range(120))
    teacher = "System " + " ".join(f"exp{i}" for i in range(40)) + "\nHistory:\n" + history + "\nNow it's your turn to respond."
    student = "System\nHistory:\n" + history + "\nNow it's your turn to respond."

    ta, sb = TrajectoryCollector.truncate_search_prompt_pair_middle(teacher, student, tok, max_length=100)
    assert len(tok.encode(ta)) <= 100
    assert len(tok.encode(sb)) <= 100
    hist_ta = ta.split("History:\n", 1)[1].split("\nNow it's your turn to respond", 1)[0]
    hist_sb = sb.split("History:\n", 1)[1].split("\nNow it's your turn to respond", 1)[0]
    assert hist_ta == hist_sb


def test_p1_7_curated_seed_env_search():
    seed_path = ROOT / "memory_data/search/offline_seed_t77_curated.json"
    mem = ExperienceMemory(
        experiences_json_path=str(seed_path),
        retrieval_mode="template",
        load_initial_experiences=True,
    )
    assert mem.experiences["metadata"]["env"] == "search"
    tt = mem._detect_task_type("Who directed Inception?")
    assert tt != "pick_and_place" and tt in ("direct_retrieval", "multi_hop_retrieval", "comparison", "general", "search")


def test_p1_8_experience_updater_fixes():
    up = object.__new__(ExperienceUpdater)
    up.max_new_experiences_per_update = 5
    up.last_parse_succeeded = False
    up.last_json_repaired = False
    up.last_answer_leak_dropped = 0
    up.last_invalid_v3_dropped = 0
    up.last_invalid_fork_type_dropped = 0

    assert up._extract_answer("<Answer>Christopher Nolan</Answer>") == "Christopher Nolan"

    ex_actor = [{
        "reflector_version": "v3",
        "winner_side": "right",
        "paired_rollout": {"with_experience": {"action": "<Answer>actor</Answer>"}},
        "success_turns": [],
    }]
    good_rule = {
        "experience_type": "task",
        "source_examples": [1],
        "trigger": "Question asks about an actor in a film",
        "recommended_action": "Search the actor and film title together.",
        "retrieval_text": "Question asks about an actor in a film.",
    }
    kept = up._postprocess_search_experiences([dict(good_rule)], ex_actor)
    assert len(kept) == 1 and up.last_answer_leak_dropped == 0

    ex_nolan = [{
        "reflector_version": "v3",
        "winner_side": "right",
        "paired_rollout": {"with_experience": {"action": "<Answer>Christopher Nolan</Answer>"}},
        "success_turns": [],
    }]
    leaked_rule = {
        "experience_type": "task",
        "source_examples": [1],
        "trigger": "Question mentions Christopher Nolan",
        "recommended_action": "Answer Christopher Nolan directly.",
        "retrieval_text": "Question mentions Christopher Nolan.",
    }
    kept2 = up._postprocess_search_experiences([dict(leaked_rule)], ex_nolan)
    assert len(kept2) == 0 and up.last_answer_leak_dropped == 1

    parsed = up._parse_experiences_response('{"bad": true, "state_cues": []}')
    assert parsed == [] and up.last_parse_succeeded is False

    fenced = 'Here is my analysis [1]:\n```json\n[{"trigger":"T","recommended_action":"A","retrieval_text":"R"}]\n```\nEnd [2].'
    parsed2 = up._parse_experiences_response(fenced)
    assert len(parsed2) == 1 and up.last_parse_succeeded is True


def test_p1_9_valid_action_ratio_weighted_no_padding():
    B, P, R = 3, 2, 2
    batch = DataProto.from_dict(
        tensors={
            "token_level_scores": torch.zeros(B, R),
            "prompts": torch.ones(B, P, dtype=torch.long),
            "attention_mask": torch.ones(B, P + R, dtype=torch.long),
            "w_tok": torch.tensor([3.0, 1.0, 0.0]),
            "is_padding_copy": torch.tensor([False, False, True]),
        },
        non_tensors={
            "is_action_valid": np.array([True, False, False]),
        },
    )
    _, metrics = apply_invalid_action_penalty(batch, invalid_action_penalty_coef=0.0)
    assert metrics["episode/valid_action_ratio"] == pytest.approx(0.75)


def test_p1_10_evolution_guard_and_null_threshold(tmp_path):
    mem = ExperienceMemory(retrieval_mode="template", load_initial_experiences=False)
    tree = TreeRollout()
    tree.metrics = {}
    trainer = SimpleNamespace(
        global_steps=5,
        tree_evidence=QuestionEvidence(),
        envs=SimpleNamespace(retrieval_memory=mem),
        _sync_experiences_to_retrieval_server=lambda *a, **kw: None,
        config=OmegaConf.create({
            "trainer": {"default_local_dir": str(tmp_path / "ckpt")},
            "env": {
                "tree_experience": {
                    "utility_update_interval": 5,
                    "utility_ema_beta": 0.15,
                    "protect_recent_steps": 0,
                },
                "experience_memory": {
                    "enable_experience_evolution": False,
                    "management": {"eviction_enabled": True, "eviction_utility_threshold": None},
                },
            },
        }),
    )
    m = manage_tree_experiences(trainer, tree)
    assert m["bank/evolution_disabled"] == 1.0

    trainer.config.env.experience_memory.enable_experience_evolution = True
    m2 = manage_tree_experiences(trainer, tree)
    assert m2["bank/deleted_negative"] == 0


def test_p1_11_per_question_sft_normalization():
    tree = TreeRollout()
    st_easy = SearchBranchState("q_easy", "Easy?", ["A"], "nq")
    for i in range(6):
        nid = f"e_win_{i}"
        tree.nodes[nid] = DecisionNode("q_easy", nid, None, None, 1, "L", st_easy, (), "p", "n", action="<answer>A</answer>", valid=True)
        tree.leaves.append(Leaf("q_easy", f"el_w{i}", (nid,), 1.0, "nq"))
    for i in range(2):
        nid = f"e_lose_{i}"
        tree.nodes[nid] = DecisionNode("q_easy", nid, None, None, 1, "L", st_easy, (), "p", "n", action="<answer>X</answer>", valid=True)
        tree.leaves.append(Leaf("q_easy", f"el_l{i}", (nid,), 0.0, "nq"))

    st_hard = SearchBranchState("q_hard", "Hard?", ["B"], "hotpotqa")
    tree.nodes["h_win"] = DecisionNode("q_hard", "h_win", None, None, 1, "R", st_hard, (), "p", "n", action="<answer>B</answer>", valid=True)
    tree.leaves.append(Leaf("q_hard", "hl_w0", ("h_win",), 1.0, "hotpotqa"))
    for i in range(7):
        nid = f"h_lose_{i}"
        tree.nodes[nid] = DecisionNode("q_hard", nid, None, None, 1, "L", st_hard, (), "p", "n", action="<answer>Y</answer>", valid=True)
        tree.leaves.append(Leaf("q_hard", f"hl_l{i}", (nid,), 0.0, "hotpotqa"))

    rows = tree.expanded_rows()
    easy_sft = sum(r["sft_weight"] for r in rows if r["uid"] == "q_easy")
    hard_sft = sum(r["sft_weight"] for r in rows if r["uid"] == "q_hard")
    assert easy_sft == pytest.approx(1.0)
    assert hard_sft == pytest.approx(1.0)


def test_p2_1_and_p2_2_val_default_and_empty_search():
    tc = object.__new__(TrajectoryCollector)
    tc.config = OmegaConf.create({"env": {"experience_memory": {}}})
    assert tc._is_memory_injection_enabled_for_val() is False

    from agent_system.environments.env_package.search.third_party.skyrl_gym.envs.search.env import SearchEnv
    env = object.__new__(SearchEnv)
    env.turns = 0
    env.max_turns = 4
    env.done = False
    env.chat_history = []
    env.ground_truth = {"target": ["Paris"]}
    env.data_source = "nq"
    out = env.step("<search>   </search>")
    assert out["metadata"]["tool_calling"] is False


# ---------------------------------------------------------------------------
# Round-2 Audit Counterexample Regression Tests
# ---------------------------------------------------------------------------
def test_r2_node_mixed_plan_fewer_nodes_than_world_size():
    rows = [dict(uid="q0", node_id="n0", advantage=1.0, kd_weight=0.0, sft_weight=0.0, kd_canonical=False)]
    plan = node_mixed_plan(rows, [50], world_size=4, batch_size=4, seed=0, max_mini_batches=6)
    assert len(plan) == 1
    assert sum(item["w_tok"] for rank_items in plan[0] for item in rank_items) == 1


def test_r2_symmetric_truncation_orig_teacher_and_noexp_equality():
    class WordTok:
        def encode(self, text, add_special_tokens=False):
            return text.split(" ")
        def decode(self, ids, skip_special_tokens=False):
            return " ".join(ids)

    tok = WordTok()
    history = " ".join(f"tok{i}" for i in range(90))
    nr_orig = "System " + " ".join(f"exp{i}" for i in range(30)) + "\nHistory:\n" + history + "\nNow it's your turn to respond."
    nl_orig = "System\nHistory:\n" + history + "\nNow it's your turn to respond."
    nr_noexp = nl_orig
    nl_noexp = nl_orig

    # Simulate runner.py L1464-1474 fix
    max_plen = 110  # Teacher=126 > 110, Student=96 <= 110
    nl_was_noexp = (nl_noexp == nl_orig)
    nr_act, nl_act = TrajectoryCollector.truncate_search_prompt_pair_middle(nr_orig, nl_orig, tok, max_plen)
    nl_noexp_out = nl_act if nl_was_noexp else TrajectoryCollector.truncate_search_prompt_pair_middle(nr_orig, nl_noexp, tok, max_plen)[1]
    _, nr_noexp_out = TrajectoryCollector.truncate_search_prompt_pair_middle(nr_orig, nr_noexp, tok, max_plen)

    def _hist(p):
        return p.split("History:\n", 1)[1].split("\nNow it's your turn to respond", 1)[0]

    assert _hist(nr_act) == _hist(nl_act) == _hist(nr_noexp_out) == _hist(nl_noexp_out)
    assert nl_act == nl_noexp_out
    assert nr_noexp_out.count("[... earlier retrieved passages truncated ...]") == 1


def test_r2_json_parser_prose_dict_multi_fenced_and_stopwords():
    up = object.__new__(ExperienceUpdater)
    up.max_new_experiences_per_update = 5
    up.last_parse_succeeded = False
    up.last_json_repaired = False
    up.last_answer_leak_dropped = 0
    up.last_invalid_v3_dropped = 0
    up.last_invalid_fork_type_dropped = 0

    # 1) Prose-wrapped dict containing "state_cues": [] must NOT fake parse success
    parsed = up._parse_experiences_response('Here is the JSON:\n{"bad": true, "state_cues": []}')
    assert parsed == [] and up.last_parse_succeeded is False

    # 2) Two fenced blocks: invalid dict first, valid array second -> parses second block
    dual = '```json\n{"note": "meta"}\n```\n```json\n[{"trigger":"T","recommended_action":"A","retrieval_text":"R"}]\n```'
    parsed2 = up._parse_experiences_response(dual)
    assert len(parsed2) == 1 and up.last_parse_succeeded is True

    # 3) Real QA answers like "American" or "Queen" must NOT be in stopwords (must trigger leak filter)
    for entity in ("American", "Queen", "Earth"):
        ex = [{
            "reflector_version": "v3",
            "winner_side": "right",
            "paired_rollout": {"with_experience": {"action": f"<answer>{entity}</answer>"}},
            "success_turns": [],
        }]
        rule = {
            "experience_type": "task",
            "source_examples": [1],
            "trigger": f"Question asks about {entity}",
            "recommended_action": f"Return {entity}.",
            "retrieval_text": f"Question about {entity}.",
        }
        kept = up._postprocess_search_experiences([dict(rule)], ex)
        assert kept == [] and up.last_answer_leak_dropped == 1


def test_r2_evolution_disabled_still_updates_ema_and_clears_buffers(tmp_path):
    mem = ExperienceMemory(retrieval_mode="template", load_initial_experiences=False)
    mem.experiences["task_experiences"] = [{
        "experience_id": "task_000001",
        "title": "T",
        "principle": "P",
        "when_to_apply": "W",
        "retrieval_obs": "W",
        "utility": 0.0,
        "retrieval_count": 0,
        "created_at_step": 0,
        "evidence": {},
    }]
    st = SearchBranchState("u1", "Q?", ["A"], "nq")
    tree = TreeRollout()
    tree.metrics = {}
    tree.nodes["L"] = DecisionNode("u1", "L", None, "f1", 1, "L", st.clone(), (), "p", "n", action="<search>q1</search>", valid=True)
    tree.nodes["R"] = DecisionNode("u1", "R", None, "f1", 1, "R", st.clone(), ("task_000001",), "p", "n", action="<search>q2</search>", valid=True)
    tree.forks["f1"] = ForkRecord("f1", "u1", 1, "L", "R", ("task_000001",), (0.0,))
    tree.leaves = [Leaf("u1", "lL", ("L",), 0.0, "nq"), Leaf("u1", "lR", ("R",), 1.0, "nq")]
    tree.evaluate_forks()

    ev = QuestionEvidence()
    trainer = SimpleNamespace(
        global_steps=5,
        tree_evidence=ev,
        envs=SimpleNamespace(retrieval_memory=mem),
        _sync_experiences_to_retrieval_server=lambda *a, **kw: None,
        config=OmegaConf.create({
            "trainer": {"default_local_dir": str(tmp_path / "ckpt")},
            "env": {
                "tree_experience": {
                    "utility_update_interval": 5,
                    "utility_ema_beta": 0.15,
                    "protect_recent_steps": 0,
                    "reflector_include_positive_rescues": True,
                },
                "experience_memory": {
                    "enable_experience_evolution": False,
                    "management": {"eviction_enabled": False},
                },
            },
        }),
    )
    m = manage_tree_experiences(trainer, tree)
    assert m["bank/evolution_disabled"] == 1.0
    assert m["reflector/skip_reason"] == 2
    assert m["reflector/submitted"] == 0
    # EMA updated and buffers cleared (zero leak!)
    assert mem.experiences["task_experiences"][0]["utility"] == pytest.approx(0.15)
    assert ev.state["pending"] == {}
    assert ev.state["contrasts"] == []


def test_r2_cosine_wsd_warmup_and_sft_regex_extended():
    from verl.utils.torch_functional import (
        get_cosine_schedule_with_warmup,
        get_wsd_schedule_with_warmup,
    )
    for fn in (get_cosine_schedule_with_warmup, get_wsd_schedule_with_warmup):
        p = torch.nn.Parameter(torch.tensor(1.0))
        opt = torch.optim.AdamW([p], lr=2e-5)
        sched = fn(opt, num_warmup_steps=5, num_training_steps=200)
        assert opt.param_groups[0]["lr"] == pytest.approx(4e-6)
        opt.step()
        sched.step()
        assert opt.param_groups[0]["lr"] == pytest.approx(8e-6)

    class CharTok:
        def __init__(self, text):
            self.chars = list(text)
        def decode(self, ids, skip_special_tokens=False):
            return "".join(self.chars[i] for i in ids)

    for phrase in [
        "Its When condition applies to the current question and passages.",
        "The first candidate experience doesn't apply, so I'll ignore it.",
        "Experience 1 applies here.",
    ]:
        full = f"<think>{phrase} Real search next.</think><search>q</search>"
        m, c = compute_sft_experience_phrase_mask(list(range(len(full))), CharTok(full))
        assert c >= len(phrase) - 2, f"Missed: {phrase}"

    # Must NOT falsely mask ordinary English "experience of the expedition"
    normal = "<think>Based on the experience of the expedition, search year.</think><search>year</search>"
    _, c_norm = compute_sft_experience_phrase_mask(list(range(len(normal))), CharTok(normal))
    assert c_norm == 0


def test_r2_launch_scripts_foolproofing():
    t76 = (ROOT / "examples/grpo_trainer/run_t76.sh").read_text()
    t75 = (ROOT / "examples/grpo_trainer/run_t75.sh").read_text()
    grpo = (ROOT / "examples/grpo_trainer/run_t75_grpo_n8_fix6.sh").read_text()
    perf = (ROOT / "examples/grpo_trainer/run_t062_perf.sh").read_text()
    assert "LOAD_INITIAL_EXPERIENCES:-True" in t76
    assert "SFT_EXPERIENCE_ONLY:-False" in t76
    assert "EDGE_DISTILL_COEF:-0.05" in t76
    assert "RETRIEVAL_UCB_C:-0.5" in t76
    assert "EDGE_EMBED_URL-http://127.0.0.1:29700" in t75
    assert "EDGE_EMBED_URL-http://127.0.0.1:29700" in grpo
    assert "ENABLE_DYNAMIC_MANAGEMENT=${ENABLE_DYNAMIC_MANAGEMENT:-true}" in perf
