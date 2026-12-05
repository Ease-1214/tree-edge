import os
import re
import types
from pathlib import Path
import pytest
import torch

from agent_system.environments.prompts.search import (
    SEARCH_TEMPLATE_NO_HIS_WITH_MEMORY,
    SEARCH_TEMPLATE_WITH_MEMORY,
)
from agent_system.memory.experience_memory import ExperienceMemory
from agent_system.memory.experience_updater import ExperienceUpdater
from agent_system.tree.core import DecisionNode, ForkRecord, Leaf, TreeRollout
from agent_system.tree.edge_fork_adapter import edge_search_examples_from_forks
from agent_system.tree.reflector_selection_v3 import (
    select_reflector_forks,
    select_window_reflector_contrasts,
)
from agent_system.tree.runner import (
    SearchBranchState,
    build_step_retrieval_query,
    tree_progress_metrics,
)
from verl.utils.torch_functional import get_wsd_schedule_with_warmup


def test_a1_prompts_and_tip_rendering_have_no_when_condition_triggers():
    for tmpl in (SEARCH_TEMPLATE_NO_HIS_WITH_MEMORY, SEARCH_TEMPLATE_WITH_MEMORY):
        assert "When condition" not in tmpl
        assert "candidate experience" not in tmpl.lower()
        assert "Apply silently if helpful" in tmpl

    mem = ExperienceMemory.__new__(ExperienceMemory)
    rendered = mem.format_for_prompt(
        {
            "task_experiences": [
                {
                    "trigger": "a question asks for two linked entities",
                    "recommended_action": "search the bridge entity first",
                    "avoid_action": "avoid guessing from memory",
                }
            ],
            "step_experiences": [
                {
                    "trigger": "retrieved passages lack the target date",
                    "recommended_action": "query the person and event together",
                    "avoid_action": "",
                }
            ],
        }
    )
    assert "### Task-level tips" in rendered
    assert "### Step-level tips" in rendered
    assert "Candidate" not in rendered
    assert "- When:" not in rendered
    assert "- If a question asks for two linked entities: search the bridge entity first. (Avoid: guessing from memory.)" in rendered
    assert "- If retrieved passages lack the target date: query the person and event together." in rendered


def test_a1_and_c3_unified_neutral_reflector_prompt():
    updater = ExperienceUpdater.__new__(ExperienceUpdater)
    updater.max_new_experiences_per_update = 5
    noexp_fork = {
        "task": "Who directed Inception?",
        "fork_id": "s1:q0:fork:root",
        "fork_depth": 1,
        "fork_observation": "",
        "common_search_history": [],
        "left_action": "<search>Inception</search>",
        "right_action": "<search>Inception director</search>",
        "left_experience_ids": [],
        "right_experience_ids": [],
        "added_experiences": [],
        "left_subtree_rate": 0.0,
        "right_subtree_rate": 1.0,
        "left_subtree_leaves": 1,
        "right_subtree_leaves": 1,
        "left_subtree_successes": 0,
        "right_subtree_successes": 1,
        "winner_side": "right",
        "contrast_source": "noexp_fork",
        "source_leaf_ids": ["l1", "r1"],
        "success_turns": [],
        "failed_turns": [],
    }
    exp_fork = dict(
        noexp_fork,
        fork_id="s6:q1:fork:root",
        right_experience_ids=["task_000001"],
        added_experiences=[{"experience_id": "task_000001", "trigger": "t", "recommended_action": "a"}],
        left_subtree_rate=1.0,
        right_subtree_rate=0.0,
        left_subtree_successes=1,
        right_subtree_successes=0,
        winner_side="left",
        contrast_source="interference",
    )
    examples = edge_search_examples_from_forks([noexp_fork, exp_fork])
    assert examples[0]["contrast_source"] == "noexp_fork"
    assert examples[0]["effect"] == "none"
    assert examples[1]["contrast_source"] == "interference"
    assert examples[1]["effect"] == "harmed"

    prompt = updater._build_search_analysis_prompt(
        examples,
        {"task_experiences": [], "step_experiences": []},
        next_exp_idx=1,
    )
    assert "POSITIVE RESCUE" not in prompt
    assert "INTERFERENCE" not in prompt
    assert "NATURAL CONTRAST" not in prompt
    assert "Keep rules transferable across question topics" in prompt
    assert "Experiences added to RIGHT at this fork: none" in prompt
    assert "LEFT action (failed): <search>Inception</search>" in prompt
    assert "RIGHT action (succeeded): <search>Inception director</search>" in prompt
    assert "LEFT action (succeeded): <search>Inception</search>" in prompt
    assert "RIGHT action (failed): <search>Inception director</search>" in prompt


def test_b2_wsd_schedule_exact_phases_and_yaml_registration():
    param = torch.nn.Parameter(torch.zeros(1))
    opt = torch.optim.SGD([param], lr=2e-5)
    sched = get_wsd_schedule_with_warmup(
        opt, num_warmup_steps=20, num_training_steps=200, decay_ratio=0.3, min_lr_ratio=0.2
    )
    lrs = []
    for _ in range(200):
        lrs.append(opt.param_groups[0]["lr"])
        opt.step()
        sched.step()
    # Step 1 (idx 0): 1/20 of peak = 1e-6 (non-zero Step 1)
    assert lrs[0] == pytest.approx(1e-6, rel=1e-6)
    # Step 10 (idx 9): 10/20 = 1e-5
    assert lrs[9] == pytest.approx(1e-5, rel=1e-6)
    # Step 20..140 (idx 19..139): exact 2e-5 plateau (60% stable)
    assert lrs[19] == pytest.approx(2e-5, rel=1e-6)
    assert all(lr == pytest.approx(2e-5, rel=1e-6) for lr in lrs[19:140])
    # Step 141..200 (idx 140..199): strictly decreasing cosine tail ending at 0.2 * 2e-5 = 4e-6
    assert lrs[140] < 2e-5
    assert all(lrs[i] > lrs[i + 1] for i in range(140, 199))
    assert lrs[199] == pytest.approx(4e-6, rel=1e-6)

    yaml_txt = Path("verl/trainer/config/ppo_trainer.yaml").read_text(encoding="utf-8")
    assert "decay_ratio:" in yaml_txt
    assert "sft_difficulty_weighting:" in yaml_txt
    assert "allow_noexp_fork:" in yaml_txt


def _make_node(uid, nid, depth=1, branch="N", valid=True, action="<search>q</search>", new_eids=()):
    st = SearchBranchState(uid, f"Question for {uid}?", ["ans"], "nq", last_observation="obs")
    return DecisionNode(
        uid=uid, node_id=nid, parent_id=None, fork_id="", depth=depth, branch=branch,
        state_before=st, new_experience_ids=new_eids, actual_prompt_text="p",
        noexp_prompt_text="p", action=action, valid=valid,
        source="natural" if branch == "N" else "tree",
    )


def test_c1_difficulty_weighted_sft_across_all_five_buckets():
    tree = TreeRollout(sft_difficulty_weighting=True)
    # Construct 5 questions covering 0/4, 1/4, 2/4, 3/4, 4/4 natural pass counts
    # Each non-4/4 question also gets 1 winning Guided tree leaf (+1 losing tree leaf)
    specs = [
        ("q0", 0, 1, 1),  # 0/4 nat + 1 tree win => k=1, q_w=1.00 => leaf_w=1.00
        ("q1", 1, 1, 1),  # 1/4 nat + 1 tree win => k=2, q_w=0.75 => leaf_w=0.375
        ("q2", 2, 1, 1),  # 2/4 nat + 1 tree win => k=3, q_w=0.50 => leaf_w=0.1667
        ("q3", 3, 1, 1),  # 3/4 nat + 1 tree win => k=4, q_w=0.25 => leaf_w=0.0625
        ("q4", 4, 0, 0),  # 4/4 nat => k=4, q_w=0.0 => leaf_w=0.0
    ]
    for uid, nat_wins, tree_wins, tree_losses in specs:
        for i in range(4):
            nid = f"{uid}:nat:{i}"
            tree.nodes[nid] = _make_node(uid, nid, branch="N")
            tree.leaves.append(Leaf(uid, f"{nid}:leaf", (nid,), 1 if i < nat_wins else 0, "nq", source="natural"))
        for i in range(tree_wins):
            nid = f"{uid}:tw:{i}"
            tree.nodes[nid] = _make_node(uid, nid, branch="R", new_eids=("task_1",))
            tree.leaves.append(Leaf(uid, f"{nid}:leaf", (nid,), 1, "nq", source="tree"))
        for i in range(tree_losses):
            nid = f"{uid}:tl:{i}"
            tree.nodes[nid] = _make_node(uid, nid, branch="L")
            tree.leaves.append(Leaf(uid, f"{nid}:leaf", (nid,), 0, "nq", source="tree"))

    rows = tree.expanded_rows()
    by_uid_total = {}
    by_nid = {r["node_id"]: r["sft_weight"] for r in rows}
    for r in rows:
        by_uid_total[r["uid"]] = by_uid_total.get(r["uid"], 0.0) + r["sft_weight"]

    assert by_uid_total["q0"] == pytest.approx(1.00)
    assert by_uid_total["q1"] == pytest.approx(0.75)
    assert by_uid_total["q2"] == pytest.approx(0.50)
    assert by_uid_total["q3"] == pytest.approx(0.25)
    assert by_uid_total["q4"] == pytest.approx(0.00)
    # Guided and Plain winning leaves of the SAME question get identical leaf weights
    assert by_nid["q1:nat:0"] == pytest.approx(0.375)
    assert by_nid["q1:tw:0"] == pytest.approx(0.375)
    assert by_nid["q3:nat:0"] == pytest.approx(0.0625)
    assert by_nid["q3:tw:0"] == pytest.approx(0.0625)

    # Legacy mode (sft_difficulty_weighting=False) preserves 1/k == 1.0 total per non-4/4 uid
    tree.sft_difficulty_weighting = False
    legacy_rows = tree.expanded_rows()
    legacy_q3 = sum(r["sft_weight"] for r in legacy_rows if r["uid"] == "q3")
    assert legacy_q3 == pytest.approx(1.0)


def test_c2_clean_step_retrieval_query():
    long_obs = '<information>{"result": "Doc 1: ' + ("x" * 2000) + '"}</information>'
    st = SearchBranchState("u1", "Who wrote Hamlet?", ["Shakespeare"], "nq", last_observation=long_obs)
    q = build_step_retrieval_query(st)
    assert q == f"Who wrote Hamlet?\n\nCurrent observation: Doc 1: {'x' * 2000}"
    assert "Question:" not in q
    assert "Turn " not in q
    assert "Retrieved passages:" not in q
    assert len(q) > 2000


def test_c3_noexp_fork_guards_metrics_and_equal_444_selection():
    tree = TreeRollout()
    # Fork 1: No-Exp fork at depth 1 where RIGHT won (R=1, L=0)
    l1 = _make_node("q1", "q1:L", depth=1, branch="L", action="<search>bad query</search>", new_eids=())
    r1 = _make_node("q1", "q1:R", depth=1, branch="R", action="<search>good query</search>", new_eids=())
    tree.nodes["q1:L"], tree.nodes["q1:R"] = l1, r1
    tree.forks["q1:f1"] = ForkRecord("q1:f1", "q1", 1, "q1:L", "q1:R", (), ())
    tree.leaves.append(Leaf("q1", "q1:L:leaf", ("q1:L",), 0, "nq", source="tree"))
    tree.leaves.append(Leaf("q1", "q1:R:leaf", ("q1:R",), 1, "nq", source="tree"))

    # Fork 2: Experience fork at depth 1 where RIGHT won with task_1
    l2 = _make_node("q2", "q2:L", depth=1, branch="L", action="<search>plain</search>", new_eids=())
    r2 = _make_node("q2", "q2:R", depth=1, branch="R", action="<search>guided</search>", new_eids=("task_1",))
    tree.nodes["q2:L"], tree.nodes["q2:R"] = l2, r2
    tree.forks["q2:f1"] = ForkRecord("q2:f1", "q2", 1, "q2:L", "q2:R", ("task_1",), (0.0,))
    tree.leaves.append(Leaf("q2", "q2:L:leaf", ("q2:L",), 0, "nq", source="tree"))
    tree.leaves.append(Leaf("q2", "q2:R:leaf", ("q2:R",), 1, "nq", source="tree"))

    audits = tree.evaluate_forks()
    by_fid = {a["fork_id"]: a for a in audits}
    # Guard 1: No-Exp fork MUST have gate=False, kd_weight=0.0; Exp fork has gate=True
    assert by_fid["q1:f1"]["gate"] is False
    assert by_fid["q1:f1"]["weight"] == 0.0
    assert by_fid["q2:f1"]["gate"] is True
    assert by_fid["q2:f1"]["weight"] == pytest.approx(1.0)

    # Guard 2: fork_credits only credits task_1 from Fork 2, never No-Exp fork
    credits = tree.fork_credits()
    assert len(credits) == 1
    assert next(iter(credits.keys()))[0] == "task_1"

    # Guard 3: exp_ab/* only counts Experience forks (not diluted by No-Exp fork)
    m = tree_progress_metrics(tree)
    assert m["exp_ab/all/forks"] == 1.0
    assert m["exp_ab/all/delta_mean"] == pytest.approx(1.0)
    assert m["tree/noexp_fork_count"] == 1.0
    assert m["tree/noexp_informative_count"] == 1.0

    # Guard 4: Reflector selects BOTH forks equally, tagging No-Exp as contrast_source="noexp_fork"
    # Even with include_positive_rescues=False, symmetric noexp_fork with R>L is still eligible!
    selected = select_reflector_forks(tree, k=12, seed=0, include_positive_rescues=True)
    sources = {x["fork_id"]: x["contrast_source"] for x in selected}
    assert sources["q1:f1"] == "noexp_fork"
    assert sources["q2:f1"] == "positive_rescue"

    diag = {}
    win_sel = select_window_reflector_contrasts(
        selected, k=12, per_bucket=4, seed=0, include_positive_rescues=True, diagnostics=diag
    )
    assert len(win_sel) == 2
    assert diag["selected_by_source"]["noexp_fork"] == 1
    assert diag["selected_by_source"]["positive_rescue"] == 1


def test_t79_launch_script_has_all_locked_defaults():
    txt = Path("examples/grpo_trainer/run_t79.sh").read_text(encoding="utf-8")
    expected_snippets = [
        "actor_rollout_ref.actor.optim.lr=${ACTOR_LR:-2e-5}",
        "actor_rollout_ref.actor.optim.lr_warmup_steps=-1",
        "actor_rollout_ref.actor.optim.lr_warmup_steps_ratio=${LR_WARMUP_RATIO:-0.1}",
        "actor_rollout_ref.actor.optim.warmup_style=${LR_WARMUP_STYLE:-wsd}",
        "actor_rollout_ref.actor.optim.decay_ratio=${LR_DECAY_RATIO:-0.3}",
        "actor_rollout_ref.actor.optim.min_lr_ratio=${MIN_LR_RATIO:-0.2}",
        "actor_rollout_ref.actor.use_kl_loss=${USE_KL_LOSS:-True}",
        "actor_rollout_ref.actor.kl_loss_coef=${KL_LOSS_COEF:-0.001}",
        "actor_rollout_ref.actor.kl_loss_type=${KL_LOSS_TYPE:-low_var_kl}",
        "actor_rollout_ref.actor.invalid_action_penalty_coef=${INVALID_ACTION_PENALTY_COEF:-0.05}",
        "env.tree_experience.conditional_natural.max_trigger_pass=${MAX_TRIGGER_PASS:-3}",
        "env.tree_experience.task_inject_k=${TASK_INJECT_K:-2}",
        "env.tree_experience.step_inject_k=${STEP_INJECT_K:-3}",
        "env.tree_experience.sft_difficulty_weighting=${SFT_DIFFICULTY_WEIGHTING:-True}",
        "env.tree_experience.allow_noexp_fork=${ALLOW_NOEXP_FORK:-True}",
        "env.experience_memory.load_initial_experiences=${LOAD_INITIAL_EXPERIENCES:-False}",
        "env.experience_memory.similarity_threshold=${TASK_SIM_THRESHOLD:-0.35}",
        "env.experience_memory.step_similarity_threshold=${STEP_SIM_THRESHOLD:-0.25}",
        "+env.tree_experience.dedup_max_minibatches=${DEDUP_MAX_MINIBATCHES:-8}",
        "env.tree_experience.consolidate_kd_first_mb=${CONSOLIDATE_KD_FIRST_MB:-True}",
        "env.experience_memory.management.retrieval_ucb_c=${RETRIEVAL_UCB_C:-0.15}",
        "env.experience_memory.management.eviction_logic=${EVICTION_LOGIC:-or}",
        "env.experience_memory.management.eviction_utility_threshold=${EVICTION_UTILITY_THRESHOLD:--0.025}",
        "env.tree_experience.utility_ema_min_full_samples=${UTILITY_EMA_MIN_FULL_SAMPLES:-20}",
        "env.tree_experience.max_forks_per_question=${MAX_FORKS_PER_QUESTION:-0}",
        "env.tree_experience.max_fork_depth=${MAX_FORK_DEPTH:-3}",
        "actor_rollout_ref.actor.success_sft.coef=${SUCCESS_SFT_COEF:-0.05}",
        "actor_rollout_ref.actor.edge_distillation.coef=${EDGE_DISTILL_COEF:-0.15}",
        "env.experience_memory.max_new_task_experiences=${MAX_NEW_TASK_EXPERIENCES:-2}",
        "env.experience_memory.max_new_step_experiences=${MAX_NEW_STEP_EXPERIENCES:-4}",
        "env.experience_memory.max_completion_tokens=${MAX_COMPLETION_TOKENS:-4096}",
        "env.tree_experience.reflector_balance_action_families=${REFLECTOR_BALANCE_ACTION_FAMILIES:-False}",
        "actor_rollout_ref.actor.edge_distillation.token_kl_clip=${EDGE_TOKEN_KL_CLIP:-2.0}",
        "export GRADIENT_DIAGNOSTIC_FULL_MB0=${GRADIENT_DIAGNOSTIC_FULL_MB0:-1}",
    ]
    for s in expected_snippets:
        assert s in txt, f"Missing expected T079 flag in run_t79.sh: {s}"


def test_c3_end_to_end_empty_bank_collect_tree_batch(monkeypatch, tmp_path):
    """End-to-end test: empty bank (K_1=empty) + allow_noexp_fork=True + sft_difficulty_weighting=True."""
    from types import SimpleNamespace
    from omegaconf import OmegaConf
    from verl import DataProto
    from verl.utils.model import compute_position_id_with_mask
    from agent_system.tree import runner

    class EmptyMemory:
        experiences = {"task_experiences": [], "step_experiences": []}

        def __init__(self):
            self.step_queries = []

        def retrieve_task_experiences_batch(self, texts, **kwargs):
            return [{"experience_ids": [], "task_experiences": [], "step_experiences": []} for _ in texts]

        def retrieve_step_experiences_batch(self, texts, **kwargs):
            self.step_queries.append(list(texts))
            return [{"experience_ids": [], "task_experiences": [], "step_experiences": []} for _ in texts]

        def format_for_prompt(self, item):
            return ""

    class MockCollector:
        def __init__(self):
            self.config = OmegaConf.create({
                "env": {
                    "max_steps": 2,
                    "history_length": 2,
                    "tree_experience": {
                        "task_top_k": 12,
                        "step_top_k": 12,
                        "task_inject_k": 2,
                        "step_inject_k": 3,
                        "max_forks_per_question": 4,
                        "sft_difficulty_weighting": True,
                        "allow_noexp_fork": True,
                        "conditional_natural": {
                            "enable": True,
                            "natural_rollouts": 4,
                            "max_trigger_pass": 3,
                        },
                        "dedup_shared_prefix": True,
                        "dedup_batching": "node_mixed",
                        "dedup_max_minibatches": 8,
                    },
                    "seed": 1,
                },
                "actor_rollout_ref": {
                    "actor": {
                        "edge_distillation": {"path_tier": 2},
                        "success_sft": {"enable": True, "coef": 0.05},
                        "invalid_action_penalty_coef": 0.05,
                    }
                },
                "trainer": {"default_local_dir": str(tmp_path / "checkpoints")},
            })
            self._call = 0
            self.tokenizer = SimpleNamespace(
                batch_decode=self._decode,
            )

        def _decode(self, rows, **kwargs):
            self._call += 1
            out = []
            for idx in range(len(rows)):
                out.append(f"<search>query_{self._call}_{idx}</search>")
            return out

        def _apply_chat_template_to_text_obs(self, text):
            return text

        def _tokenize_text_prompts(self, texts, device="cpu"):
            ids = torch.tensor(
                [[ord(c) % 100 + 1 for c in t[-63:]] + [0] * (64 - min(63, len(t))) for t in texts],
                dtype=torch.long,
            )
            mask = (ids != 0).long()
            return dict(input_ids=ids, attention_mask=mask, position_ids=compute_position_id_with_mask(mask))

    class MockActor:
        world_size = 2

        def generate_sequences(self, batch):
            response = torch.ones(len(batch), 4, dtype=torch.long)
            ids = torch.cat([batch.batch["input_ids"], response], dim=-1)
            mask = torch.cat([batch.batch["attention_mask"], torch.ones_like(response)], -1)
            return DataProto.from_dict(tensors={
                "responses": response,
                "input_ids": ids,
                "attention_mask": mask,
                "position_ids": compute_position_id_with_mask(mask),
                "rollout_log_probs": torch.full_like(response, -0.5, dtype=torch.float32),
            })

    # q0: 0/4 natural (triggers tree), q1: 4/4 natural (skipped from tree & SFT)
    nat_pass_targets = {0: 0, 1: 4}

    def fake_execute(config, backend, nodes, actions):
        out = []
        for n, act in zip(nodes, actions):
            q = int(n.state_before.question[1:])
            if n.source == "natural":
                done = True
                rew = 1.0 if n.state_before.natural_sample_id < nat_pass_targets[q] else 0.0
                out.append((("obs", rew, done, {}), []))
            else:
                if n.depth == 1:
                    out.append((("<information>Doc 1: passage</information>", 0.0, False, {}), []))
                else:
                    # Make R branches succeed and L branches fail so forks are informative!
                    rew = 1.0 if n.branch == "R" else 0.0
                    out.append((("done", rew, True, {}), []))
        return out

    monkeypatch.setattr(runner, "execute_decisions", fake_execute)
    mem = EmptyMemory()
    manager = SimpleNamespace(
        retrieval_memory=mem,
        envs=None,
        projection_f=lambda resps: (list(resps), [True] * len(resps)),
    )
    items = [
        dict(question="q0", ground_truth=["ans"], data_source="nq"),
        dict(question="q1", ground_truth=["ans"], data_source="nq"),
    ]
    gen_batch = DataProto.from_dict(
        tensors={"input_ids": torch.ones(2, 2, dtype=torch.long)},
        non_tensors={"env_kwargs": runner.object_array(items)},
        meta_info={"global_step": 1},
    )
    collector = MockCollector()
    batch = runner.tree_multi_turn_loop(collector, gen_batch, MockActor(), manager)
    tree = collector.last_tree

    # Empty bank STILL produced clean same-state No-Exp forks across depth 1 and depth 2!
    assert len(tree.forks) >= 2
    assert all(len(fk.new_experience_ids) == 0 for fk in tree.forks.values())
    assert tree.metrics["tree/noexp_fork_count"] == float(len(tree.forks))
    assert tree.metrics["exp_ab/all/forks"] == 0.0
    assert tree.metrics["gate/negative_utility_rate"] == 0.0
    assert float(batch.batch["kd_weight"].sum()) == 0.0
    # Step retrieval queries used clean EDGE/GRASP format (no "Question:" or "Turn ")
    assert mem.step_queries and all("Current observation:" in q and "Turn " not in q for q in mem.step_queries[0])
    # Reflector can immediately extract clean contrasts from empty-bank step 1!
    contrasts = select_reflector_forks(tree, k=12, seed=0, include_positive_rescues=True)
    assert len(contrasts) >= 1
    assert all(c["contrast_source"] == "noexp_fork" for c in contrasts)



def test_t79_consolidate_kd_into_first_minibatch():
    """All KD-active canonical nodes must land exclusively in MB 0, balanced across ranks."""
    from agent_system.tree.question_batches import node_mixed_plan

    rows = []
    seq_lens = []
    # 20 KD-active nodes + 140 non-KD nodes across 4 ranks, 8 minibatches
    for i in range(160):
        is_kd = i < 20
        rows.append(
            dict(
                uid=f"q{i // 4}",
                node_id=f"n{i}",
                advantage=0.5 if (i % 2 == 0) else -0.5,
                kd_weight=1.0 if is_kd else 0.0,
                kd_canonical=is_kd,
                sft_weight=0.25 if (i % 3 == 0) else 0.0,
            )
        )
        seq_lens.append(400 + (i % 7) * 80)

    plan = node_mixed_plan(
        rows, seq_lens, world_size=4, batch_size=20, seed=42,
        max_mini_batches=8, consolidate_kd_first_mb=True,
    )
    assert len(plan) == 8
    mb0_kd = [n for r in plan[0] for n in r if n["kd_weight"] > 0]
    other_kd = [n for mb in plan[1:] for r in mb for n in r if n["kd_weight"] > 0]
    assert len(mb0_kd) == 20
    assert len(other_kd) == 0
    # Each of the 4 ranks in MB 0 should get roughly equal KD nodes (5 each)
    per_rank_kd = [sum(1 for n in r if n["kd_weight"] > 0) for r in plan[0]]
    assert min(per_rank_kd) >= 4 and max(per_rank_kd) <= 6
    # Total w_tok across MBs stays well balanced
    mb_weights = [sum(n["w_tok"] for r in mb for n in r) for mb in plan]
    assert max(mb_weights) - min(mb_weights) <= 8


def test_t79_per_token_kl_clip_preserves_normal_and_caps_outliers():
    """kl_clip=2.0 must leave normal tokens exact while smoothly scaling extreme KL explosions."""
    from agent_system.tree.loss import tree_topk_loss

    # Row 0: small normal KL (<< 2.0); Row 1: extreme KL explosion (>> 2.0)
    s_base = torch.tensor([[[1.0, 0.9, 0.8, 0.7]], [[12.0, 0.0, 0.0, 0.0]]], dtype=torch.float32)
    t_base = torch.tensor([[[0.9, 1.0, 0.8, 0.7]], [[-12.0, 0.0, 0.0, 0.0]]], dtype=torch.float32)
    mask = torch.ones((2, 1), dtype=torch.float32)
    w = torch.ones(2, dtype=torch.float32)

    # 1. Normal row alone: clipped == unclipped to machine precision (both loss & grad)
    s0_a = s_base[:1].clone().requires_grad_(True)
    s0_b = s_base[:1].clone().requires_grad_(True)
    loss_a, kl_a, _ = tree_topk_loss(s0_a, t_base[:1], mask[:1], w[:1], mask[:1], kl_clip=None)
    loss_b, kl_b, _ = tree_topk_loss(s0_b, t_base[:1], mask[:1], w[:1], mask[:1], kl_clip=2.0)
    assert float(kl_a.item()) < 0.2
    torch.testing.assert_close(loss_a, loss_b)
    loss_a.backward()
    loss_b.backward()
    torch.testing.assert_close(s0_a.grad, s0_b.grad)

    # 2. Extreme outlier row alone: raw kl metric stays unclipped, loss & grad norm scaled by 2.0 / kl
    s1_a = s_base[1:].clone().requires_grad_(True)
    s1_b = s_base[1:].clone().requires_grad_(True)
    loss_ea, kl_ea, _ = tree_topk_loss(s1_a, t_base[1:], mask[1:], w[1:], mask[1:], kl_clip=None)
    loss_eb, kl_eb, _ = tree_topk_loss(s1_b, t_base[1:], mask[1:], w[1:], mask[1:], kl_clip=2.0)
    assert float(kl_ea.item()) > 10.0
    torch.testing.assert_close(kl_ea, kl_eb)  # raw KL metric unclipped
    torch.testing.assert_close(loss_eb, torch.tensor(2.0))
    loss_ea.backward()
    loss_eb.backward()
    expected_scale = 2.0 / float(kl_ea.item())
    torch.testing.assert_close(s1_b.grad, s1_a.grad * expected_scale, rtol=1e-4, atol=1e-5)


def test_t79_eviction_or_logic_and_guards():
    """Verify OR eviction catches hard-neg & chronic dilute losers while sparing recovering & positive rules."""
    from agent_system.memory.experience_memory import ExperienceMemory

    mem = ExperienceMemory.__new__(ExperienceMemory)
    mem._retrieval_ucb_c = 0.15
    mem._task_experience_embeddings_cache = None
    mem._step_experience_embeddings_cache = None
    mem._query_cache = {}
    mem._retrieval_ucb_c = 0.15
    mem.experiences = {
        "task_experiences": [
            # 0. Below -0.025 with only negW == 1 -> SPARE (1-window grace for Reflector replace & noise shield)
            {"experience_id": "t_one_neg_grace", "created_at_step": 10, "retrieval_count": 100, "utility": -0.030,
             "evidence": {"consecutive_negative_windows": 1}},
            # 1. Below -0.025 & negW >= 2 -> EVICT under OR (would survive under AND)
            {"experience_id": "t_hard_neg", "created_at_step": 10, "retrieval_count": 100, "utility": -0.030,
             "evidence": {"consecutive_negative_windows": 2}},
            # 2. Below -0.015 BUT recovering (negW == 0) -> SPARE
            {"experience_id": "t_recovering", "created_at_step": 10, "retrieval_count": 100, "utility": -0.018,
             "evidence": {"consecutive_negative_windows": 0}},
            # 3. Chronic dilute loser (u=-0.011 > -0.015, negW=4, u<0) -> EVICT under OR
            {"experience_id": "t_chronic", "created_at_step": 10, "retrieval_count": 500, "utility": -0.011,
             "evidence": {"consecutive_negative_windows": 4}},
            # 4. Positive utility with 4 tiny dips (u=+0.008, negW=4) -> SPARE (u >= 0!)
            {"experience_id": "t_pos_dip", "created_at_step": 10, "retrieval_count": 500, "utility": +0.008,
             "evidence": {"consecutive_negative_windows": 4}},
            # 5. Protected young rule (age < 15) -> SPARE
            {"experience_id": "t_young", "created_at_step": 95, "retrieval_count": 100, "utility": -0.030,
             "evidence": {"consecutive_negative_windows": 2}},
        ],
        "step_experiences": [],
    }
    # Phase-3 capacity-only call (utility_threshold=None) must NEVER run hard eviction even with eviction_logic='or'
    cap_only = mem.evict_excess_experiences(
        current_step=100, max_task_experiences=200, max_step_experiences=200,
        protect_recent_steps=15, min_exposures=30, utility_threshold=None,
        negative_windows=4, eviction_logic="or",
    )
    assert cap_only["removed"] == []

    # Phase-1 negative eviction with OR logic
    res = mem.evict_excess_experiences(
        current_step=100, max_task_experiences=None, max_step_experiences=None,
        protect_recent_steps=15, min_exposures=30, utility_threshold=-0.025,
        negative_windows=4, eviction_logic="or",
    )
    removed_ids = {r["experience_id"] for r in res["removed"]}
    assert removed_ids == {"t_hard_neg", "t_chronic"}
    kept_ids = {e["experience_id"] for e in mem.experiences["task_experiences"]}
    assert kept_ids == {"t_one_neg_grace", "t_recovering", "t_pos_dip", "t_young"}


def test_t79_sft_boilerplate_regex_catches_7b_virus_on_all_rows():
    """Hardened regex must catch 7B 'This fits the ... candidate task-level experience' virus."""
    from agent_system.tree.runner import _SFT_EXP_BOILERPLATE_RE

    virus_7b = (
        'The question asks when the Nobel Prize was instituted. '
        'This fits the "The question asks when an event began" candidate task-level experience.'
    )
    virus_tip = 'Which matches the optional background guidance tips above. Let us search now.'
    clean = 'The question asks when the Nobel Prize for Literature was instituted. Let us search.'
    assert _SFT_EXP_BOILERPLATE_RE.search(virus_7b) is not None
    assert _SFT_EXP_BOILERPLATE_RE.search(virus_tip) is not None
    assert _SFT_EXP_BOILERPLATE_RE.search(clean) is None



def test_t79_verification_metrics_cover_all_blindspots():
    """Verify all 7 new T079 checklist metrics compute cleanly with exact values."""
    from agent_system.tree.runner import tree_progress_metrics
    from verl.utils.actor_metric_totals import ActorMetricTotals

    # 1. natural/exp_boilerplate_rate + gate/exp_same_action_rate + gate/noexp_same_action_rate
    tree = TreeRollout()
    n0 = _make_node("q0", "n0", branch="N", action="<search>a</search>")
    n0.raw_response = "<think>This fits the 'foo' candidate task-level experience.</think><search>a</search>"
    n1 = _make_node("q0", "n1", branch="N", action="<search>b</search>")
    n1.raw_response = "<think>Clean reasoning.</think><search>b</search>"
    eL = _make_node("q0", "eL", branch="L", action="<search>a</search>")
    eL.fork_id = "f_exp"
    eR = _make_node("q0", "eR", branch="R", action="<search>b</search>", new_eids=("task_1",))
    eR.fork_id = "f_exp"
    zL = _make_node("q0", "zL", branch="L", action="<search>c</search>")
    zL.fork_id = "f_noexp"
    zR = _make_node("q0", "zR", branch="R", action="<search>c</search>")
    zR.fork_id = "f_noexp"
    for n in (n0, n1, eL, eR, zL, zR):
        tree.nodes[n.node_id] = n
    tree.forks["f_exp"] = ForkRecord("f_exp", "q0", 1, "eL", "eR", ("task_1",), (0.01,))
    tree.forks["f_noexp"] = ForkRecord("f_noexp", "q0", 1, "zL", "zR", (), ())
    tree.leaves = [
        Leaf("q0", "l_eL", ("eL",), 0, "nq", source="tree"),
        Leaf("q0", "l_eR", ("eR",), 1, "nq", source="tree"),
        Leaf("q0", "l_zL", ("zL",), 0, "nq", source="tree"),
        Leaf("q0", "l_zR", ("zR",), 0, "nq", source="tree"),
    ]
    tree.evaluate_forks()
    m = tree_progress_metrics(tree)
    assert m["natural/exp_boilerplate_rate"] == pytest.approx(0.5)
    assert m["gate/exp_same_action_rate"] == pytest.approx(0.0)
    assert m["gate/noexp_same_action_rate"] == pytest.approx(1.0)

    # 2. kd/clipped_token_rate & kd/max_token_kl in ActorMetricTotals
    totals = ActorMetricTotals(torch.device("cpu"))
    data = {
        "edge_distill_weight": torch.tensor([1.0, 0.0]),
        "w_tok": torch.tensor([1.0, 1.0]),
        "kd_path_has_T": torch.tensor([False, False]),
        "responses": torch.tensor([[1, 2, 3, 4], [1, 2, 3, 4]]),
    }
    mask = torch.ones((2, 4))
    kl = torch.tensor([[0.1, 0.2, 1.5, 8.0], [99.0, 99.0, 99.0, 99.0]])
    totals.kd(data, mask, mask, torch.tensor(0.5), tree_batch=False, kl=kl, kl_clip=2.0)
    out = totals.finalize(coefficient=0.2)
    assert out["kd/clipped_token_rate"] == pytest.approx(0.25)  # 1 of 4 active tokens > 2.0
    assert out["kd/max_token_kl"] == pytest.approx(8.0)         # ignores inactive row's 99.0

    # 3. OR eviction hard_neg_trigger tags ("threshold" vs "streak")
    from agent_system.memory.experience_memory import ExperienceMemory
    mem = ExperienceMemory.__new__(ExperienceMemory)
    mem._retrieval_ucb_c = 0.15
    mem._task_experience_embeddings_cache = None
    mem._step_experience_embeddings_cache = None
    mem._query_cache = {}
    mem._retrieval_ucb_c = 0.15
    mem.experiences = {
        "task_experiences": [
            {"experience_id": "by_t", "created_at_step": 1, "retrieval_count": 50, "utility": -0.03, "evidence": {"consecutive_negative_windows": 2}},
            {"experience_id": "by_s", "created_at_step": 1, "retrieval_count": 50, "utility": -0.01, "evidence": {"consecutive_negative_windows": 4}},
            {"experience_id": "by_b", "created_at_step": 1, "retrieval_count": 50, "utility": -0.03, "evidence": {"consecutive_negative_windows": 4}},
        ],
        "step_experiences": [],
    }
    ev = mem.evict_excess_experiences(100, protect_recent_steps=15, min_exposures=30, utility_threshold=-0.025, negative_windows=4, eviction_logic="or")
    trig = {r["experience_id"]: r["hard_neg_trigger"] for r in ev["removed"]}
    assert trig == {"by_t": "threshold", "by_s": "streak", "by_b": "both"}



def test_t79_experience_evolution_telemetry_and_lineage():
    import numpy as np
    from agent_system.memory.experience_memory import ExperienceMemory
    from agent_system.tree.training import (
        _compute_gini,
        _snapshot_cached_pool_embeddings,
        compute_bank_evolution_metrics,
        write_new_experiences,
    )

    # Gini sanity
    assert _compute_gini([10, 10, 10, 10]) == pytest.approx(0.0, abs=1e-6)
    assert _compute_gini([100, 1, 1, 1]) > 0.65

    mem = ExperienceMemory.__new__(ExperienceMemory)
    mem.experiences = {
        "metadata": {},
        "task_experiences": [
            {
                "experience_id": "task_000001",
                "title": "Decompose bridge entities",
                "when_to_apply": "When question asks two hops",
                "principle": "Search bridge entity first",
                "utility": 0.04,
                "retrieval_count": 80,
                "created_at_step": 5,
                "evidence": {"consecutive_negative_windows": 0},
            },
            {
                "experience_id": "task_000002",
                "title": "Bad narrow heuristic",
                "when_to_apply": "Always",
                "principle": "Guess without searching",
                "utility": -0.025,
                "retrieval_count": 60,
                "created_at_step": 10,
                "evidence": {"consecutive_negative_windows": 2},
            },
        ],
        "step_experiences": [
            {
                "experience_id": "step_000001",
                "title": "Query refinement",
                "when_to_apply": "When search returns irrelevant docs",
                "principle": "Narrow query with exact entity name",
                "utility": 0.02,
                "retrieval_count": 50,
                "created_at_step": 5,
                "replaced_from": "step_000000",
                "replaced_old_utility": -0.01,
                "evidence": {"consecutive_negative_windows": 0},
            },
            {
                "experience_id": "step_000002",
                "title": "Fresh immature rule",
                "when_to_apply": "When ambiguous",
                "principle": "Verify date",
                "utility": 0.0,
                "retrieval_count": 5,
                "created_at_step": 45,
                "evidence": {"consecutive_negative_windows": 0},
            },
        ],
    }
    mem._task_experience_embeddings_cache = {
        "items": list(mem.experiences["task_experiences"]),
        "embeddings": np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32),
    }
    mem._step_experience_embeddings_cache = {
        "items": list(mem.experiences["step_experiences"]),
        "embeddings": np.array([[1.0, 0.0], [1.0, 0.0]], dtype=np.float32),
    }
    mem._query_cache = {}
    mem._retrieval_ucb_c = 0.15
    mem.reserve_experience_ids()

    cached = _snapshot_cached_pool_embeddings(mem)
    assert set(cached.keys()) == {"task", "step"}

    # Test replace records lineage metadata and real assigned new_id
    events = []
    rep_res = write_new_experiences(
        mem,
        [
            {
                "experience_type": "task",
                "action": "replace",
                "replaces_id": "task_000002",
                "title": "Verify with targeted search",
                "when_to_apply": "When entity is unfamiliar",
                "principle": "Search authoritative entity page first",
            }
        ],
        step=50,
        events_out=events,
    )
    assert rep_res["bank/replaced"] == 1
    assert len(events) == 1
    assert events[0]["event"] == "replace"
    assert events[0]["old_id"] == "task_000002"
    assert events[0]["new_id"] and events[0]["new_id"].startswith("task_")
    assert events[0]["old_title"] == "Bad narrow heuristic"

    # Eviction record carries readable text
    mem.experiences["step_experiences"].append(
        {
            "experience_id": "step_000099",
            "title": "Toxic stale rule",
            "when_to_apply": "On any step",
            "principle": "Stop early",
            "utility": -0.03,
            "retrieval_count": 45,
            "created_at_step": 10,
            "evidence": {"consecutive_negative_windows": 2},
        }
    )
    ev = mem.evict_excess_experiences(
        50,
        protect_recent_steps=15,
        min_exposures=30,
        utility_threshold=-0.025,
        negative_windows=4,
        eviction_logic="or",
    )
    assert len(ev["removed"]) == 1
    assert ev["removed"][0]["title"] == "Toxic stale rule"
    assert ev["removed"][0]["hard_neg_trigger"] == "threshold"

    evo = compute_bank_evolution_metrics(
        mem,
        step=50,
        min_exposures=30,
        negative_removed=ev["removed"],
        cached_pool_embeddings=cached,
        evergreen_min_age=30,
    )
    assert evo["bank/task_size"] == 2.0
    assert evo["bank/step_size"] == 2.0
    assert evo["bank/mature_count"] == 2.0  # task_000001 and step_000001
    assert evo["bank/mature_positive_rate"] == pytest.approx(1.0)
    assert evo["bank/evergreen_count"] == 2.0
    assert evo["bank/replace_mature_count"] == 1.0
    assert evo["bank/replace_improvement_rate"] == pytest.approx(1.0)
    assert evo["bank/replace_mean_delta_u"] == pytest.approx(0.03, abs=1e-6)
    assert evo["bank/evicted_mean_age"] == pytest.approx(40.0)
    assert evo["bank/evicted_mean_exposure"] == pytest.approx(45.0)
    assert evo["bank/task_mean_pairwise_sim"] == pytest.approx(0.0, abs=1e-6)
    assert evo["bank/step_mean_pairwise_sim"] == pytest.approx(1.0, abs=1e-6)


def test_t79_offline_evolution_analyzer(tmp_path):
    import importlib.util
    import json

    script = Path(__file__).resolve().parents[2] / "scripts/analyze_experience_evolution.py"
    spec = importlib.util.spec_from_file_location("analyze_experience_evolution", script)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    ckpt = tmp_path / "checkpoints"
    ckpt.mkdir()
    (ckpt / "experience_bank_step5.json").write_text(
        json.dumps(
            {
                "task_experiences": [
                    {
                        "experience_id": "task_000001",
                        "title": "Good early rule",
                        "principle": "Split multi-hop queries",
                        "utility": 0.0,
                        "retrieval_count": 0,
                        "created_at_step": 5,
                    },
                    {
                        "experience_id": "task_000002",
                        "title": "Weak early rule",
                        "principle": "Repeat query verbatim",
                        "utility": 0.0,
                        "retrieval_count": 0,
                        "created_at_step": 5,
                    },
                ],
                "step_experiences": [],
            }
        ),
        encoding="utf-8",
    )
    (ckpt / "experience_bank_step40.json").write_text(
        json.dumps(
            {
                "task_experiences": [
                    {
                        "experience_id": "task_000001",
                        "title": "Good early rule",
                        "principle": "Split multi-hop queries",
                        "utility": 0.035,
                        "retrieval_count": 120,
                        "created_at_step": 5,
                    },
                    {
                        "experience_id": "task_000003",
                        "title": "Upgraded rule",
                        "principle": "Reformulate with bridge entity",
                        "utility": 0.022,
                        "retrieval_count": 65,
                        "created_at_step": 25,
                        "replaced_from": "task_000002",
                        "replaced_old_utility": -0.018,
                        "replaced_old_title": "Weak early rule",
                        "replaced_old_principle": "Repeat query verbatim",
                    },
                ],
                "step_experiences": [],
            }
        ),
        encoding="utf-8",
    )
    (ckpt / "tree_management_step40.json").write_text(
        json.dumps(
            {
                "step": 40,
                "metrics": {"bank/added": 2, "bank/replaced": 1},
                "deleted_negative": [
                    {
                        "experience_id": "step_000009",
                        "pool": "step_experiences",
                        "utility": -0.025,
                        "exposure": 55,
                        "created_at_step": 10,
                        "consecutive_negative_windows": 2,
                        "hard_neg_trigger": "threshold",
                        "title": "Noisy step rule",
                        "principle": "Abandon search early",
                    }
                ],
                "deleted_capacity": {"removed": []},
            }
        ),
        encoding="utf-8",
    )

    rep = mod.analyze_run(tmp_path, min_exposures=30, evergreen_min_age=30)
    assert rep["final_step"] == 40
    assert len(rep["trajectory"]) == 2
    assert rep["eviction_summary"]["total_negative_evicted"] == 1
    assert rep["eviction_summary"]["trigger_counts"]["threshold"] == 1
    assert rep["replace_summary"]["mature_replaced_rules"] == 1
    assert rep["replace_summary"]["improvement_rate"] == pytest.approx(1.0)
    assert rep["replace_summary"]["mean_delta_u"] == pytest.approx(0.04, abs=1e-6)
    assert len(rep["top_evergreen"]["task"]) == 1
    assert rep["top_evergreen"]["task"][0]["experience_id"] == "task_000001"

    md = mod.render_markdown(rep)
    assert "## 1. Bank Evolution Trajectory" in md
    assert "## 4. Self-Evolution (`replace`) Lineage & Improvement" in md
    assert "Weak early rule" in md
    assert "Upgraded rule" in md


def test_t79_full_binary_d1_d3_and_no_fork_d4(monkeypatch, tmp_path):
    """Verify D1-D3 full binary splitting (1+2+4=7 forks -> 8 leaves) and D4 zero retrieval / zero forking."""
    from types import SimpleNamespace
    from omegaconf import OmegaConf
    import torch
    from verl import DataProto
    from verl.utils.model import compute_position_id_with_mask
    import agent_system.tree.runner as runner

    class TrackingMemory:
        experiences = {"task_experiences": [], "step_experiences": []}

        def __init__(self):
            self.task_calls = 0
            self.step_calls = 0
            self.step_call_depths_sizes = []

        def retrieve_task_experiences_batch(self, texts, **kwargs):
            self.task_calls += 1
            return [{"experience_ids": [], "task_experiences": [], "step_experiences": []} for _ in texts]

        def retrieve_step_experiences_batch(self, texts, **kwargs):
            self.step_calls += 1
            self.step_call_depths_sizes.append(len(texts))
            return [{"experience_ids": [], "task_experiences": [], "step_experiences": []} for _ in texts]

        def format_for_prompt(self, item):
            return ""

    class MockCollector:
        def __init__(self):
            self.config = OmegaConf.create({
                "env": {
                    "max_steps": 4,
                    "history_length": 4,
                    "tree_experience": {
                        "task_top_k": 12,
                        "step_top_k": 12,
                        "task_inject_k": 2,
                        "step_inject_k": 3,
                        "max_forks_per_question": 0,
                        "max_fork_depth": 3,
                        "sft_difficulty_weighting": True,
                        "allow_noexp_fork": True,
                        "conditional_natural": {
                            "enable": True,
                            "natural_rollouts": 4,
                            "max_trigger_pass": 3,
                        },
                        "dedup_shared_prefix": True,
                        "dedup_batching": "node_mixed",
                        "dedup_max_minibatches": 8,
                    },
                    "seed": 1,
                },
                "actor_rollout_ref": {
                    "actor": {
                        "edge_distillation": {"path_tier": 2},
                        "success_sft": {"enable": True, "coef": 0.05},
                        "invalid_action_penalty_coef": 0.05,
                    }
                },
                "trainer": {"default_local_dir": str(tmp_path / "checkpoints")},
            })
            self._call = 0
            self.tokenizer = SimpleNamespace(batch_decode=self._decode)

        def _decode(self, rows, **kwargs):
            self._call += 1
            return [f"<search>q_{self._call}_{i}</search>" for i in range(len(rows))]

        def _apply_chat_template_to_text_obs(self, text):
            return text

        def _tokenize_text_prompts(self, texts, device="cpu"):
            ids = torch.tensor(
                [[ord(c) % 100 + 1 for c in t[-63:]] + [0] * (64 - min(63, len(t))) for t in texts],
                dtype=torch.long,
            )
            mask = (ids != 0).long()
            return dict(input_ids=ids, attention_mask=mask, position_ids=compute_position_id_with_mask(mask))

    class MockActor:
        world_size = 2

        def generate_sequences(self, batch):
            response = torch.ones(len(batch), 4, dtype=torch.long)
            ids = torch.cat([batch.batch["input_ids"], response], dim=-1)
            mask = torch.cat([batch.batch["attention_mask"], torch.ones_like(response)], -1)
            return DataProto.from_dict(tensors={
                "responses": response,
                "input_ids": ids,
                "attention_mask": mask,
                "position_ids": compute_position_id_with_mask(mask),
                "rollout_log_probs": torch.full_like(response, -0.5, dtype=torch.float32),
            })

    def fake_execute(config, backend, nodes, actions):
        out = []
        for n, _ in zip(nodes, actions):
            if n.source == "natural":
                out.append((("obs", 0.0, True, {}), []))
            elif n.depth < 4:
                out.append(((f"<information>Doc d{n.depth}</information>", 0.0, False, {}), []))
            else:
                rew = 1.0 if n.branch == "L" and len(n.state_before.path) >= 3 and n.state_before.path[-1] == "R" else 0.0
                out.append((("done", rew, True, {}), []))
        return out

    monkeypatch.setattr(runner, "execute_decisions", fake_execute)
    mem = TrackingMemory()
    manager = SimpleNamespace(
        retrieval_memory=mem,
        envs=None,
        projection_f=lambda resps: (list(resps), [True] * len(resps)),
    )
    items = [dict(question="q0", ground_truth=["ans"], data_source="nq")]
    gen_batch = DataProto.from_dict(
        tensors={"input_ids": torch.ones(1, 2, dtype=torch.long)},
        non_tensors={"env_kwargs": runner.object_array(items)},
        meta_info={"global_step": 1},
    )
    collector = MockCollector()
    batch = runner.tree_multi_turn_loop(collector, gen_batch, MockActor(), manager)
    tree = collector.last_tree

    fork_depths = sorted(f.depth for f in tree.forks.values())
    assert fork_depths == [1, 2, 2, 3, 3, 3, 3], f"Expected 1+2+4 forks at D1-D3, got {fork_depths}"
    tree_leaves = [lf for lf in tree.leaves if lf.source == "tree"]
    assert len(tree_leaves) == 8, f"Expected 8 leaves, got {len(tree_leaves)}"
    assert mem.task_calls == 1
    # Step retrieval must run ONLY on Depth 2 (2 active) and Depth 3 (4 active), NEVER on Depth 4!
    assert mem.step_calls == 2
    assert mem.step_call_depths_sizes == [2, 4]
    assert tree.metrics["retrieval/max_forks_capped_states"] == 0.0


def test_t79_audit_mf1_wandb_whitelist_and_noexp_neg_utility_rate(monkeypatch, tmp_path):
    from agent_system.tree.metrics import build_clean_wandb_metrics, CLEAN_WANDB_PANELS

    raw = {
        "actor/kl_loss": 0.012,
        "kd/clipped_token_rate": 0.015,
        "kd/max_token_kl": 4.2,
        "dedup/mb0_kd_row_share": 1.0,
        "sft/tree_weight_share": 0.45,
        "grad/pg_kd_cosine": 0.14,
        "grad/pg_sft_cosine": 0.08,
        "natural/exp_boilerplate_rate": 0.0,
        "gate/exp_same_action_rate": 0.35,
        "gate/same_action_rate": 0.60,
        "gate/noexp_same_action_rate": 0.72,
        "tree/noexp_fork_count": 120.0,
        "tree/leaves_per_question": 5.4,
        "retrieval/task_pass_rate": 0.65,
        "bank/mature_positive_rate": 0.68,
        "bank/evergreen_count": 18.0,
        "bank/deleted_neg_by_threshold": 1.0,
        "bank/deleted_neg_by_streak": 2.0,
        "bank/replace_improvement_rate": 0.75,
        "retrieval/exposure_weighted_utility": 0.014,
        "retrieval/bank_coverage_rate": 0.62,
        "retrieval/exposure_gini": 0.31,
        "reflector/selected_noexp_fork": 3.0,
    }
    clean = build_clean_wandb_metrics(raw)
    for key in (
        "4_loss/kl_loss",
        "4_loss/kd_clipped_token_rate",
        "4_loss/kd_max_token_kl",
        "4_loss/mb0_kd_row_share",
        "4_loss/sft_tree_weight_share",
        "4_loss/grad_pg_kd_cosine",
        "5_behavior/natural_exp_boilerplate_rate",
        "2_tree_exp/noexp_fork_count",
        "3_memory/mature_positive_rate",
        "3_memory/evergreen_count",
        "3_memory/evicted_by_threshold",
        "3_memory/evicted_by_streak",
        "3_memory/exposure_weighted_utility",
        "3_memory/bank_coverage_rate",
        "3_memory/exposure_gini",
        "3_memory/replace_improvement_rate",
    ):
        assert key in clean, f"Missing {key} in CLEAN_WANDB_PANELS"
    # 2_tree_exp/same_action_rate must prefer gate/exp_same_action_rate over mixed gate/same_action_rate
    assert clean["2_tree_exp/same_action_rate"] == pytest.approx(0.35)


def test_t79_audit_mf2_low_var_kl_no_nan_and_max_token_kl_masked_inf():
    import torch
    from verl.trainer.ppo.core_algos import kl_penalty
    from verl.utils.actor_metric_totals import ActorMetricTotals

    # Extreme ref - lp = 99 previously caused exp(99) = inf -> clamp backward 0*inf = NaN
    lp = torch.tensor([[-99.0, -1.0]], dtype=torch.float32, requires_grad=True)
    ref = torch.tensor([[0.0, -1.0]], dtype=torch.float32)
    kld = kl_penalty(logprob=lp, ref_logprob=ref, kl_penalty="low_var_kl")
    kld.sum().backward()
    assert torch.isfinite(kld).all()
    assert torch.isfinite(lp.grad).all()

    # Masked/inactive token holding inf must NOT poison kd/max_token_kl via inf * 0 = nan
    totals = ActorMetricTotals(torch.device("cpu"))
    assert totals.max_token_kl.shape == (1,)
    data = {
        "edge_distill_weight": torch.tensor([1.0]),
        "w_tok": torch.tensor([1.0]),
        "responses": torch.tensor([[1, 2, 3]]),
        "kd_path_has_T": torch.tensor([False]),
    }
    mask = torch.tensor([[1.0, 1.0, 0.0]])
    kl = torch.tensor([[0.5, 1.2, float("inf")]])
    totals.kd(data, mask, mask, torch.tensor(0.85), tree_batch=False, kl=kl, kl_clip=2.0)
    out = totals.finalize(0.20)
    assert out["kd/max_token_kl"] == pytest.approx(1.2, abs=1e-6)


def test_t79_audit_mf3_tip_formatting_and_sft_regex_precision_recall():
    from agent_system.memory.experience_memory import ExperienceMemory
    from agent_system.tree.runner import _SFT_EXP_BOILERPLATE_RE

    mem = ExperienceMemory.__new__(ExperienceMemory)
    sec = mem._format_experience_section(
        "### Task-level tips",
        [
            {
                "trigger": "When the question asks about two entities",
                "recommended_action": "Search each entity separately",
                "avoid_action": "Avoid: combining both entities in one query",
            }
        ],
    )
    assert "- If the question asks about two entities: Search each entity separately. (Avoid: combining both entities in one query.)" in sec
    assert "If When" not in sec
    assert "Avoid: Avoid:" not in sec

    # Branch 4 must NOT swallow reasoning after ", so ..." or "</think>"
    s1 = "This matches the 'Multi-hop' step-level tip, so I will search Y.</think>"
    m1 = _SFT_EXP_BOILERPLATE_RE.search(s1)
    assert m1 is not None
    assert "search Y" not in m1.group(0)
    assert "</think>" not in m1.group(0)

    # Must catch new T079 phrasings ("tips above", "optional background guidance")
    for leak in (
        "The tips above suggest searching the birth year first.",
        "The tips above do not apply to this question.",
        "Following the optional background guidance, I will search X.",
        "This fits the 'Query refinement' candidate task-level experience.",
    ):
        assert _SFT_EXP_BOILERPLATE_RE.search(leak) is not None, f"Failed to catch: {leak}"

    # Must NOT false-positive on ordinary natural QA reasoning
    for benign in (
        "According to the tip from an informant, the suspect fled.",
        "Based on the tip of the iceberg, we should look deeper.",
        "The question asks about the founding date of Acme Corp.",
    ):
        assert _SFT_EXP_BOILERPLATE_RE.search(benign) is None, f"False positive on: {benign}"


def test_t79_audit_mf4_replace_fallback_to_add_when_phase1_evicted():
    from agent_system.memory.experience_memory import ExperienceMemory
    from agent_system.tree.training import write_new_experiences

    mem = ExperienceMemory.__new__(ExperienceMemory)
    mem.experiences = {"metadata": {}, "task_experiences": [], "step_experiences": []}
    mem._task_experience_embeddings_cache = None
    mem._step_experience_embeddings_cache = None
    mem._query_cache = {}
    mem.reserve_experience_ids()

    events = []
    res = write_new_experiences(
        mem,
        [
            {
                "experience_type": "step",
                "action": "replace",
                "replaces_id": "step_000007",
                "title": "Better search strategy",
                "when_to_apply": "When query fails",
                "principle": "Use canonical entity name",
            }
        ],
        step=30,
        events_out=events,
        recently_evicted_ids={"step_000007"},
    )
    assert res["bank/added"] == 1
    assert res["reflector/replace_fallback_to_add"] == 1
    assert res["reflector/skipped_invalid_replace"] == 0
    assert len(mem.experiences["step_experiences"]) == 1
    assert mem.experiences["step_experiences"][0]["replaced_evicted_from"] == "step_000007"


def test_t79_audit_mf5_step_query_unwraps_json_and_caps_length():
    import json
    from types import SimpleNamespace
    from agent_system.tree.runner import build_step_retrieval_query

    raw_json_obs = "<information>" + json.dumps({"result": 'Doc 1: "Title"\nBody text here.'}) + "</information>"
    q = build_step_retrieval_query(SimpleNamespace(question="Who wrote X?", last_observation=raw_json_obs))
    assert '{"result":' not in q
    assert "<information>" not in q
    assert 'Doc 1: "Title"' in q
    assert q.startswith("Who wrote X?\n\nCurrent observation: ")

    huge = "<information>" + json.dumps({"result": "A" * 10000}) + "</information>"
    q_capped = build_step_retrieval_query(SimpleNamespace(question="Q?", last_observation=huge))
    assert len(q_capped) == 4000


def test_t79_audit_p03_reflector_per_question_prefers_exp_over_noexp():
    from agent_system.tree.reflector_selection_v3 import select_window_reflector_contrasts

    contrasts = [
        {
            "fork_id": "q1:d2:exp",
            "fork_depth": 2,
            "data_source": "hotpotqa",
            "task": "Who directed the sequel to X?",
            "contrast_source": "positive_rescue",
            "left_subtree_rate": 0.0,
            "right_subtree_rate": 0.5,
            "left_action": "<search>wrong query</search>",
            "right_action": "<search>better query</search>",
            "action_distinction": 0.8,
        },
        {
            "fork_id": "q1:d3:noexp",
            "fork_depth": 3,
            "data_source": "hotpotqa",
            "task": "Who directed the sequel to X?",
            "contrast_source": "noexp_fork",
            "left_subtree_rate": 0.0,
            "right_subtree_rate": 1.0,
            "left_action": "<search>foo</search>",
            "right_action": "<answer>bar</answer>",
            "action_distinction": 1.0,
        },
        {
            "fork_id": "q2:d3:noexp",
            "fork_depth": 3,
            "data_source": "nq",
            "task": "When was Y founded?",
            "contrast_source": "noexp_fork",
            "left_subtree_rate": 0.0,
            "right_subtree_rate": 1.0,
            "left_action": "<search>old</search>",
            "right_action": "<answer>1999</answer>",
            "action_distinction": 1.0,
        },
    ]
    sel = select_window_reflector_contrasts(contrasts, k=12, seed=0, include_positive_rescues=True)
    ids = {x["fork_id"] for x in sel}
    assert "q1:d2:exp" in ids
    assert "q1:d3:noexp" not in ids
    assert "q2:d3:noexp" in ids


def test_t79_audit_mf4_replace_respects_protect_recent_steps():
    from agent_system.memory.experience_memory import ExperienceMemory
    from agent_system.tree.training import write_new_experiences

    mem = ExperienceMemory.__new__(ExperienceMemory)
    mem.experiences = {
        "metadata": {},
        "task_experiences": [],
        "step_experiences": [
            {
                "experience_id": "step_000010",
                "title": "Young rule",
                "when_to_apply": "When searching",
                "principle": "Refine query",
                "utility": -0.02,
                "retrieval_count": 40,
                "created_at_step": 25,
            }
        ],
    }
    mem._task_experience_embeddings_cache = None
    mem._step_experience_embeddings_cache = None
    mem._query_cache = {}
    mem._retrieval_ucb_c = 0.15
    mem.reserve_experience_ids()

    res_young = write_new_experiences(
        mem,
        [{
            "experience_type": "step",
            "action": "replace",
            "replaces_id": "step_000010",
            "trigger": "Passage names entity without attribute",
            "recommended_action": "Use exact entity in follow-up query",
            "retrieval_obs": "Passage identifies entity without requested attribute.",
            "task_type": "multi_hop",
        }],
        step=30,
        replace_protect_recent_steps=15,
    )
    # T079-v2: replace hitting a protected rule keeps the protected rule untouched
    # AND downgrades the new rule cleanly to `add` instead of discarding it.
    assert res_young["bank/replaced"] == 0
    assert res_young["reflector/skipped_invalid_replace"] == 0
    assert res_young["reflector/replace_fallback_to_add"] == 1
    assert res_young["bank/added"] == 1
    assert any(e["experience_id"] == "step_000010" for e in mem.experiences["step_experiences"])
    assert len(mem.experiences["step_experiences"]) == 2

    res_old = write_new_experiences(
        mem,
        [{
            "experience_type": "step",
            "action": "replace",
            "replaces_id": "step_000010",
            "trigger": "Candidates conflict on distinguishing qualifier",
            "recommended_action": "Query competing candidates with the qualifier",
            "retrieval_obs": "Retrieved candidates match different subsets of qualifiers.",
            "task_type": "multi_hop",
        }],
        step=45,
        replace_protect_recent_steps=15,
    )
    assert res_old["bank/replaced"] == 1
    assert all(e["experience_id"] != "step_000010" for e in mem.experiences["step_experiences"])


# ==============================================================================
# T079-v2 Verified Subtraction & Dual-Budget Tests
# ==============================================================================

def test_t79_v2_uniform_kd_weight_one_across_depths():
    """Gated experience forks get uniform KD weight 1.0 regardless of delta (0.25/0.5/1.0);
    delta stays logged accurately and non-gated forks remain 0.0."""
    from agent_system.tree.core import (
        DecisionNode, ForkRecord, Leaf, SearchBranchState, TreeRollout,
    )

    def _run_tree(l_rewards, r_rewards, *, exps=("task_000001",), same=False, valid_r=True):
        st = SearchBranchState(
            uid="q1", question="Who?", data_source="hotpotqa",
            ground_truth="Alice", history=[], last_observation="",
        )
        n_l = DecisionNode(
            node_id="nL", uid="q1", parent_id=None, depth=1, branch="L",
            fork_id="f1", state_before=st, actual_prompt_text="p", noexp_prompt_text="p", action="<search>a</search>",
            valid=True, new_experience_ids=(),
        )
        n_r = DecisionNode(
            node_id="nR", uid="q1", parent_id=None, depth=1, branch="R",
            fork_id="f1", state_before=st, actual_prompt_text="p", noexp_prompt_text="p",
            action="<search>a</search>" if same else "<search>b</search>",
            valid=valid_r, new_experience_ids=tuple(exps),
        )
        leaves = [
            Leaf(leaf_id=f"l{i}", uid="q1", data_source="hotpotqa", node_ids=("nL",), reward=float(r))
            for i, r in enumerate(l_rewards)
        ] + [
            Leaf(leaf_id=f"r{i}", uid="q1", data_source="hotpotqa", node_ids=("nR",), reward=float(r))
            for i, r in enumerate(r_rewards)
        ]
        fk = ForkRecord(
            fork_id="f1", uid="q1", depth=1,
            left_node_id="nL", right_node_id="nR",
            new_experience_ids=tuple(exps), utility_snapshot=(0.0,) if exps else (),
        )
        tree = TreeRollout(nodes={"nL": n_l, "nR": n_r}, forks={"f1": fk}, leaves=leaves, audits=[])
        tree.evaluate_forks()
        return tree.audits[0]

    # D1 4v4 delta=0.25 -> gate=True, weight=1.0
    a_d1 = _run_tree([0, 0, 0, 0], [1, 0, 0, 0])
    assert a_d1["gate"] is True and a_d1["delta"] == pytest.approx(0.25) and a_d1["weight"] == 1.0
    # D2 2v2 delta=0.50 -> gate=True, weight=1.0
    a_d2 = _run_tree([0, 0], [1, 0])
    assert a_d2["gate"] is True and a_d2["delta"] == pytest.approx(0.50) and a_d2["weight"] == 1.0
    # D3 1v1 delta=1.00 -> gate=True, weight=1.0
    a_d3 = _run_tree([0], [1])
    assert a_d3["gate"] is True and a_d3["delta"] == pytest.approx(1.00) and a_d3["weight"] == 1.0
    # Non-gated: noexp_fork, same_action, delta<=0, invalid -> weight=0.0
    assert _run_tree([0], [1], exps=())["weight"] == 0.0
    assert _run_tree([0], [1], same=True)["weight"] == 0.0
    assert _run_tree([1], [0])["weight"] == 0.0
    assert _run_tree([0], [1], valid_r=False)["weight"] == 0.0


def test_t79_v2_reflector_selection_filters_turn1_blind_guess_and_stops_d3_cannibalizing_d1():
    """Verify simplified Reflector v3 selection:
    1) Excludes Turn-1 answer/answer and lucky answer-beats-search at D1;
    2) Keeps D1 search/search (including 2/4 vs 1/4 delta=0.25) and search-beats-answer;
    3) Keeps D2/D3 answer/answer & answer/search mid-search;
    4) Buckets by depth FIRST so D3 (delta=1.0) on the same question never kills D1 (delta=0.25).
    """
    from agent_system.tree.reflector_selection_v3 import (
        _is_turn1_blind_guess,
        select_window_reflector_contrasts,
    )

    assert _is_turn1_blind_guess("<answer>A</answer>", "<answer>B</answer>", 1, "right") is True
    assert _is_turn1_blind_guess("<answer>A</answer>", "<search>q</search>", 1, "left") is True
    assert _is_turn1_blind_guess("<answer>A</answer>", "<search>q</search>", 1, "right") is False
    assert _is_turn1_blind_guess("<search>q1</search>", "<search>q2</search>", 1, "right") is False
    # Depth >= 2 (after passages retrieved): answer/answer & answer winning are allowed
    assert _is_turn1_blind_guess("<answer>A</answer>", "<answer>B</answer>", 2, "right") is False
    assert _is_turn1_blind_guess("<answer>A</answer>", "<search>q</search>", 3, "left") is False

    # Construct 12 questions where EVERY question has BOTH a D1 search/search (delta=0.25)
    # AND a D3 answer/search (delta=1.0), PLUS junk D1 blind-guess forks on extra questions.
    candidates = []
    for i in range(12):
        candidates.append({
            "fork_id": f"q{i}:d1",
            "fork_depth": 1,
            "data_source": "hotpotqa",
            "task": f"Real question {i}?",
            "left_action": f"<search>broad topic {i}</search>",
            "right_action": f"<search>specific entity qualifier {i}</search>",
            "left_subtree_rate": 0.25,
            "right_subtree_rate": 0.50,
            "contrast_source": "noexp_fork",
        })
        candidates.append({
            "fork_id": f"q{i}:d2",
            "fork_depth": 2,
            "data_source": "hotpotqa",
            "task": f"Real question {i}?",
            "left_action": "<answer>Wrong</answer>",
            "right_action": f"<search>verify attr {i}</search>",
            "left_subtree_rate": 0.0,
            "right_subtree_rate": 1.0,
            "contrast_source": "noexp_fork",
        })
        candidates.append({
            "fork_id": f"q{i}:d3",
            "fork_depth": 3,
            "data_source": "hotpotqa",
            "task": f"Real question {i}?",
            "left_action": "<answer>WrongA</answer>",
            "right_action": "<answer>RightB</answer>",
            "left_subtree_rate": 0.0,
            "right_subtree_rate": 1.0,
            "contrast_source": "noexp_fork",
        })
    # Add Turn-1 blind guesses that used to dominate D1 via |delta|=1.0
    for j in range(6):
        candidates.append({
            "fork_id": f"blind_aa_{j}",
            "fork_depth": 1,
            "data_source": "nq",
            "task": f"Blind AA {j}?",
            "left_action": "<answer>Guess1</answer>",
            "right_action": "<answer>Guess2</answer>",
            "left_subtree_rate": 0.0,
            "right_subtree_rate": 1.0,
            "contrast_source": "noexp_fork",
        })
        candidates.append({
            "fork_id": f"blind_lucky_{j}",
            "fork_depth": 1,
            "data_source": "nq",
            "task": f"Blind lucky {j}?",
            "left_action": "<answer>Lucky</answer>",
            "right_action": f"<search>proper search {j}</search>",
            "left_subtree_rate": 1.0,
            "right_subtree_rate": 0.0,
            "contrast_source": "noexp_fork",
        })

    sel = select_window_reflector_contrasts(
        candidates, k=12, per_bucket=4, seed=42, include_positive_rescues=True
    )
    assert len(sel) == 12
    depths = [c["fork_depth"] for c in sel]
    assert depths.count(1) == 4
    assert depths.count(2) == 4
    assert depths.count(3) == 4
    # All 12 selected questions must be distinct across depths
    assert len({c["task"] for c in sel}) == 12
    # Zero Turn-1 blind guesses survived
    assert all(not c["fork_id"].startswith("blind_") for c in sel)


def test_t79_v2_paired_leaves_allows_d1_small_delta_with_nonzero_loser():
    """Symmetric _paired_leaves accepts D1 2/4 vs 1/4 (delta=0.25, max(loser)==1)."""
    from agent_system.tree.core import (
        DecisionNode, ForkRecord, Leaf, SearchBranchState, TreeRollout,
    )
    from agent_system.tree.reflector_selection_v3 import select_reflector_forks

    st = SearchBranchState(
        uid="q1", question="Which film?", data_source="hotpotqa",
        ground_truth="FilmX", history=[], last_observation="",
    )
    n_l = DecisionNode(
        node_id="nL", uid="q1", parent_id=None, depth=1, branch="L",
        fork_id="f1", state_before=st, actual_prompt_text="p", noexp_prompt_text="p", action="<search>broad film query</search>",
        valid=True, new_experience_ids=(),
    )
    n_r = DecisionNode(
        node_id="nR", uid="q1", parent_id=None, depth=1, branch="R",
        fork_id="f1", state_before=st, actual_prompt_text="p", noexp_prompt_text="p", action="<search>exact director cast</search>",
        valid=True, new_experience_ids=(),
    )
    leaves = [
        Leaf(leaf_id=f"l{i}", uid="q1", data_source="hotpotqa", node_ids=("nL",), reward=float(r))
        for i, r in enumerate([1, 0, 0, 0])  # 1/4 = 0.25
    ] + [
        Leaf(leaf_id=f"r{i}", uid="q1", data_source="hotpotqa", node_ids=("nR",), reward=float(r))
        for i, r in enumerate([1, 1, 0, 0])  # 2/4 = 0.50
    ]
    fk = ForkRecord(
        fork_id="f1", uid="q1", depth=1,
        left_node_id="nL", right_node_id="nR",
        new_experience_ids=(), utility_snapshot=(),
    )
    tree = TreeRollout(nodes={"nL": n_l, "nR": n_r}, forks={"f1": fk}, leaves=leaves, audits=[])
    tree.evaluate_forks()
    sel = select_reflector_forks(tree, k=12, seed=0, include_positive_rescues=True)
    assert len(sel) == 1
    assert sel[0]["fork_id"] == "f1"
    assert sel[0]["winner_side"] == "right"


def test_t79_v2_independent_task_and_step_reflector_quotas_and_protected_prompt_sync():
    """Verify:
    1) format_utility_for_prompt hides negative u as u=0.000 while age < protect_recent_steps;
    2) _build_search_analysis_prompt includes (task)/(step) pool tag and independent 0-2 / 0-4 budget text;
    3) analyze_failures independently caps task<=2 and step<=4 without step crowding out task.
    """
    from types import SimpleNamespace
    import json as _json
    from agent_system.memory.experience_updater import ExperienceUpdater

    young_task = {
        "experience_id": "task_000001",
        "task_type": "comparison",
        "utility": -0.021,
        "retrieval_count": 500,
        "created_at_step": 5,
        "trigger": "T trigger",
        "recommended_action": "T action",
    }
    mature_step = {
        "experience_id": "step_000001",
        "task_type": "multi_hop",
        "utility": -0.018,
        "retrieval_count": 200,
        "created_at_step": 5,
        "trigger": "S trigger",
        "recommended_action": "S action",
    }
    assert ExperienceUpdater.format_utility_for_prompt(young_task, current_step=15, protect_recent_steps=15) == "u=0.000"
    assert ExperienceUpdater.format_utility_for_prompt(young_task, current_step=20, protect_recent_steps=15) == "u=-0.021"

    updater = ExperienceUpdater.__new__(ExperienceUpdater)
    updater.model = "dummy"
    updater.max_completion_tokens = 3072
    updater.token_limit_param = "max_tokens"
    updater.max_new_experiences_per_update = 6
    updater.max_new_task_experiences = 2
    updater.max_new_step_experiences = 4
    updater.update_history = []
    updater._audit_request_count = 0

    bank = {"task_experiences": [young_task], "step_experiences": [mature_step]}
    prompt_s15 = updater._build_search_analysis_prompt([], bank, 1, current_step=15, protect_recent_steps=15)
    assert "[task_000001; comparison | u=0.000] (task)" in prompt_s15
    assert "[step_000001; multi_hop | u=0.000] (step)" in prompt_s15
    assert "Generate 0-2 task experiences AND 0-4 step experiences" in prompt_s15

    prompt_s20 = updater._build_search_analysis_prompt([], bank, 1, current_step=20, protect_recent_steps=15)
    assert "[task_000001; comparison | u=-0.021] (task)" in prompt_s20
    assert "[step_000001; multi_hop | u=-0.018] (step)" in prompt_s20

    # Mock LLM returning 3 task + 5 step -> independent caps keep exact 2 task + 4 step
    mock_items = []
    for i in range(3):
        mock_items.append({
            "action": "add", "replaces_id": None, "experience_type": "task",
            "trigger": f"Task trigger {i}", "recommended_action": f"Task act {i}",
            "avoid_action": "", "task_type": "multi_hop",
            "retrieval_text": f"Question structure {i}.", "source_examples": [1],
        })
    for i in range(5):
        mock_items.append({
            "action": "add", "replaces_id": None, "experience_type": "step",
            "trigger": f"Step trigger {i}", "recommended_action": f"Step act {i}",
            "avoid_action": "", "task_type": "multi_hop",
            "retrieval_text": f"Passage state {i}.", "source_examples": [1],
        })
    updater._completion_with_deadline = lambda req: SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=_json.dumps(mock_items)))]
    )
    fake_traj = [{
        "fork_id": "s15:q1:fork:root", "fork_depth": 1, "task": "Test question?",
        "left_action": "<search>a</search>", "right_action": "<search>b</search>",
        "paired_rollout": {
            "without_experience": {"action": "<search>a</search>", "score": 0.0, "total": 1},
            "with_experience": {"action": "<search>b</search>", "score": 1.0, "total": 1},
        },
        "winner_side": "right", "contrast_source": "noexp_fork",
        "source_leaf_ids": ["l1", "r1"], "success_turns": [], "failed_turns": [],
    }]
    out = updater.analyze_failures(fake_traj, bank, current_step=15, protect_recent_steps=15)
    assert sum(1 for x in out if x["experience_type"] == "task") == 2
    assert sum(1 for x in out if x["experience_type"] == "step") == 4
    assert len(out) == 6


def test_t79_v2_audit_fixes_clean_ascii_interleaved_harvest_and_truncated_length_guard():
    """Verify all 3 external-audit conditional-GO fixes:
    1) Zero mojibake in ExperienceUpdater independent-budget prompt;
    2) dedup_across_depths=False interleaves D1/D2/D3 so tail slices stay balanced;
    3) finish_reason=='length' on a truncated JSON array fails closed instead of returning [obj1].
    """
    from types import SimpleNamespace
    from agent_system.memory.experience_updater import ExperienceUpdater
    from agent_system.tree.reflector_selection_v3 import _stratified_random_bucket_select

    # 1) Clean ASCII prompt
    updater = ExperienceUpdater.__new__(ExperienceUpdater)
    updater.model = "dummy"
    updater.max_completion_tokens = 4096
    updater.token_limit_param = "max_tokens"
    updater.max_new_experiences_per_update = 6
    updater.max_new_task_experiences = 2
    updater.max_new_step_experiences = 4
    updater.update_history = []
    updater._audit_request_count = 0
    prompt = updater._build_search_analysis_prompt([], {"task_experiences": [], "step_experiences": []}, 1)
    assert "independent -- do not let one crowd out the other" in prompt
    assert not any(0x4E00 <= ord(c) <= 0x9FFF for c in prompt)

    # 2) Round-robin interleaved harvest keeps all 3 depths in tail slice
    cands = []
    for d in (1, 2, 3):
        for i in range(6):
            cands.append({
                "fork_id": f"d{d}_{i}",
                "fork_depth": d,
                "question_key": ("hotpotqa", f"q_{i}"),
                "uid": f"u_{i}",
            })
    selected, _ = _stratified_random_bucket_select(
        cands, k=100, per_bucket=4, seed=7, dedup_across_depths=False
    )
    assert len(selected) == 18
    tail_depths = {c["fork_depth"] for c in selected[-6:]}
    assert tail_depths == {1, 2, 3}

    # 3) Truncated JSON array at finish_reason == "length" fails closed (returns [])
    truncated_json = (
        '[{"action": "add", "replaces_id": null, "experience_type": "task", '
        '"trigger": "Valid first rule", "recommended_action": "Search with qualifier", '
        '"avoid_action": "", "task_type": "multi_hop", '
        '"retrieval_text": "Question asks for entity with qualifier.", "source_examples": [1]}, '
        '{"action": "add", "replaces_id": null, "experience_type": "step", "trigger": "CUT_OFF'
    )
    updater._completion_with_deadline = lambda req: SimpleNamespace(
        choices=[SimpleNamespace(
            finish_reason="length",
            message=SimpleNamespace(content=truncated_json),
        )]
    )
    fake_traj = [{
        "fork_id": "s5:q1:fork:root", "fork_depth": 1, "task": "Test?",
        "left_action": "<search>a</search>", "right_action": "<search>b</search>",
        "paired_rollout": {
            "without_experience": {"action": "<search>a</search>", "score": 0.0, "total": 1},
            "with_experience": {"action": "<search>b</search>", "score": 1.0, "total": 1},
        },
        "winner_side": "right", "contrast_source": "noexp_fork",
        "source_leaf_ids": ["l1", "r1"], "success_turns": [], "failed_turns": [],
    }]
    out = updater.analyze_failures(fake_traj, {"task_experiences": [], "step_experiences": []})
    assert out == []
    assert updater.last_update_succeeded is False
    assert updater.last_failure_reason == "truncated_response_length"
