"""Pre-launch regression suite for Commit 5 (Codex independent audit gate):
1. Full Hydra CLI composition across Search (run_search_edge -> run_t062_perf -> run_t79),
   ALFWorld (run_alfworld_phase_tree_1.5b.sh), and WebShop (start_webshop_1.5b_251.sh).
2. Real `tree_multi_turn_loop` entrypoint execution across ALFWorld, WebShop, and Search.
3. Strict integer `source_examples` contract across all 3 domains (rejecting float 1.9, '1.9', bool, mixed [1, 1.9]).
4. WebShop 5-field malformed-action provenance (`raw_response`, `parsed_action`, `valid`, `executed_env_action`, `obs`)
   and explicit `[INVALID_FORMAT; env_executed=...]` Reflector rendering.
5. `task_type=general` + `phase_scope` generation prohibition & retrieval phase enforcement.
6. Search `None`-safe formatting & postprocessing on missing/zero-success receipts.
"""
from __future__ import annotations

from copy import deepcopy
import json
import pathlib
import re
import shlex
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
import torch

ROOT = pathlib.Path(__file__).resolve().parents[1]


def _extract_ppo_overrides_from_bash(script_path: pathlib.Path, env_subs: dict[str, str]) -> list[str]:
    """Parse continuation-joined Hydra CLI arguments after `verl.trainer.main_ppo` or chained launcher."""
    text = script_path.read_text(encoding="utf-8")
    joined_lines: list[str] = []
    buf = ""
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.endswith("\\"):
            buf += line[:-1] + " "
        else:
            buf += line
            joined_lines.append(buf.strip())
            buf = ""
    if buf:
        joined_lines.append(buf.strip())

    target_cmd = ""
    for cmd in joined_lines:
        if "verl.trainer.main_ppo" in cmd or "run_t062_perf.sh" in cmd or "run_search_edge.sh" in cmd:
            target_cmd = cmd
    assert target_cmd, f"No launcher command found in {script_path}"

    # Strip trailing redirections / pipes like `2>&1 | tee ...`
    target_cmd = re.split(r"\s+2>&1\b|\s+\|\s+", target_cmd)[0].strip()

    def _expand_vars(s: str) -> str:
        # Handle ${VAR:-default} and ${VAR-default}
        s = re.sub(
            r"\$\{([A-Za-z0-9_]+):-([^}]*)\}",
            lambda m: env_subs.get(m.group(1), m.group(2)),
            s,
        )
        s = re.sub(
            r"\$\{([A-Za-z0-9_]+)-([^}]*)\}",
            lambda m: env_subs.get(m.group(1), m.group(2)),
            s,
        )
        # Handle ${VAR} and $VAR
        s = re.sub(
            r"\$\{([A-Za-z0-9_]+)\}",
            lambda m: env_subs.get(m.group(1), "stub"),
            s,
        )
        s = re.sub(
            r"\$([A-Za-z0-9_]+)",
            lambda m: env_subs.get(m.group(1), "stub"),
            s,
        )
        return s

    tokens = shlex.split(target_cmd, posix=True)
    overrides: list[str] = []
    started = False
    for tok in tokens:
        if tok in ("verl.trainer.main_ppo", "examples/grpo_trainer/run_t062_perf.sh", "vllm"):
            started = True
            continue
        if not started:
            continue
        if tok in ('"$@"', "$@", "${RESUME_ARGS[@]}", "${REMOTE_RETRIEVAL_ARGS[@]}"):
            continue
        expanded = _expand_vars(tok)
        if "=" in expanded:
            overrides.append(expanded)
    assert overrides, f"No overrides parsed from {script_path}"
    return overrides


def test_hydra_composition_all_three_launchers():
    hydra = pytest.importorskip("hydra")
    from hydra import compose, initialize_config_dir

    cfg_dir = str((ROOT / "verl" / "trainer" / "config").resolve())
    common_env = {
        "ENGINE": "vllm",
        "MODEL_PATH": "/tmp/model",
        "TRAIN_DATA": "/tmp/train.parquet",
        "VAL_DATA": "/tmp/val.parquet",
        "DATA_DIR": "/tmp/data",
        "RUN_DIR": "/tmp/run",
        "RUN_NAME": "smoke-run",
        "WANDB_NAME": "smoke-wandb",
        "EXPERIENCES_JSON": "/tmp/exp.json",
        "EMBEDDING_MODEL": "/tmp/embed",
        "SEARCH_URL": "http://127.0.0.1:29661/retrieve",
        "N_GPUS_PER_NODE": "2",
        "N_GPUS": "4",
        "TENSOR_MODEL_PARALLEL_SIZE": "1",
        "NUM_CPUS_PER_ENV_WORKER": "0.1",
        "TRAIN_DATA_SIZE": "16",
        "TRAIN_BATCH_SIZE": "16",
        "VAL_DATA_SIZE": "128",
        "VAL_BATCH_SIZE": "134",
        "EVAL_DATASET": "eval_out_of_distribution",
        "GROUP_SIZE": "8",
        "ENABLE_EXP_ROLLOUT": "true",
        "EXP_ROLLOUT_WARMUP_STEPS": "null",
        "ENABLE_EXPERIENCE_EVOLUTION": "true",
        "ENABLE_DYNAMIC_MANAGEMENT": "true",
        "RETRIEVAL_MODE": "embedding",
        "EDGE_TOKEN_SELECTION": "teacher_topk",
        "EDGE_TOP_K": "20",
        "EXPERIENCE_UPDATE_BASE_URL": "http://127.0.0.1:29663/v1",
        "EXPERIENCE_UPDATE_MODEL": "gpt-test",
        "MODEL_DTYPE_ARG": "bf16",
        "PERF_FSDP_SIZE": "1",
        "DYN": "True",
        "PERF_PPO_TOKENS": "12288",
        "PERF_LOGPROB_TOKENS": "24576",
        "PERF_VLLM_UTIL": "0.45",
        "PERF_VLLM_BATCHED_TOKENS": "12288",
        "PERF_CHUNKED_PREFILL": "True",
        "FREE_CACHE": "False",
        "EAGER": "False",
        "PERF_STEPS": "200",
        "PERF_TAG": "smoke",
        "LR": "2e-5",
        "TOTAL_EPOCHS": "150",
        "ALFWORLD_SERVER_URLS": "http://127.0.0.1:29811,http://127.0.0.1:29812",
    }

    search_ov = (
        _extract_ppo_overrides_from_bash(ROOT / "examples/grpo_trainer/run_search_edge.sh", common_env)
        + _extract_ppo_overrides_from_bash(ROOT / "examples/grpo_trainer/run_t062_perf.sh", common_env)
        + _extract_ppo_overrides_from_bash(ROOT / "examples/grpo_trainer/run_t79.sh", common_env)
        + ["trainer.resume_mode=auto"]
    )
    alf_ov = _extract_ppo_overrides_from_bash(
        ROOT / "examples/grpo_trainer/run_alfworld_phase_tree_1.5b.sh", common_env
    )
    ws_ov = _extract_ppo_overrides_from_bash(
        ROOT / "scripts/start_webshop_1.5b_251.sh", common_env
    )

    with initialize_config_dir(version_base=None, config_dir=cfg_dir):
        cfg_search = compose(config_name="ppo_trainer", overrides=search_ov)
        assert cfg_search.env.env_name == "search"
        assert cfg_search.env.tree_experience.dedup_batching == "node_mixed"
        assert int(cfg_search.env.tree_experience.semantic_candidate_k) == 6
        assert int(cfg_search.env.experience_memory.management.replace_min_exposures) == 15

        cfg_alf = compose(config_name="ppo_trainer", overrides=alf_ov)
        assert cfg_alf.env.tree_experience.mode == "alfworld_phase"
        assert int(cfg_alf.env.experience_memory.management.replace_min_exposures) == 15

        cfg_ws = compose(config_name="ppo_trainer", overrides=ws_ov)
        assert cfg_ws.env.tree_experience.mode == "webshop_phase"
        assert cfg_ws.env.tree_experience.webshop_reward_mode == "binary"
        assert int(cfg_ws.env.experience_memory.management.replace_min_exposures) == 15


class _DummyTokenizer:
    pad_token_id = 0
    eos_token_id = 2

    def batch_decode(self, tensor_batch, skip_special_tokens=True):
        out = []
        for row in tensor_batch:
            code = int(row[0].item())
            out.append(self._decode_map.get(code, "<action>look</action>"))
        return out

    _decode_map = {
        11: "<think>pick</think><action>take apple 1 from countertop 1</action>",
        12: "<think>put</think><action>move apple 1 to fridge 1</action>",
        21: "<think>s</think><action>search[blue chair]</action>",
        22: "<think>back</think><action>click[back to search]</action>",
        23: "<think>unclosed malformed response <action>click[buy now]</action>",
        31: "<think>q</think><search>capital of france</search>",
        32: "<think>a</think><answer>Paris</answer>",
    }


class _DummyCollector:
    def __init__(self, config):
        self.config = config
        self.tokenizer = _DummyTokenizer()

    def _apply_chat_template_to_text_obs(self, text):
        return str(text)

    def _tokenize_text_prompts(self, prompts, device="cpu"):
        n = len(prompts)
        input_ids = torch.ones((n, 6), dtype=torch.long)
        attention_mask = torch.ones((n, 6), dtype=torch.long)
        position_ids = torch.arange(6, dtype=torch.long).unsqueeze(0).expand(n, -1).clone()
        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "position_ids": position_ids,
        }


def _make_dummy_actor(code_fn):
    def _gen(in_batch):
        from verl import DataProto
        p_ids = in_batch.batch["input_ids"]
        p_mask = in_batch.batch["attention_mask"]
        n = p_ids.shape[0]
        resp = torch.zeros((n, 4), dtype=torch.long)
        for i in range(n):
            resp[i, 0] = code_fn(i, n)
            resp[i, 1:] = 1
        r_mask = torch.ones((n, 4), dtype=torch.long)
        full_ids = torch.cat([p_ids, resp], dim=1)
        full_mask = torch.cat([p_mask, r_mask], dim=1)
        pos = torch.arange(full_ids.shape[1], dtype=torch.long).unsqueeze(0).expand(n, -1).clone()
        return DataProto.from_dict(
            tensors={
                "prompts": p_ids,
                "responses": resp,
                "input_ids": full_ids,
                "attention_mask": full_mask,
                "position_ids": pos,
            }
        )

    return SimpleNamespace(generate_sequences=_gen, world_size=1, wg=SimpleNamespace(world_size=1))


def test_real_tree_multi_turn_loop_all_three_domains(tmp_path):
    from omegaconf import OmegaConf
    from verl import DataProto
    from agent_system.tree.runner import tree_multi_turn_loop

    # 1. ALFWorld real entrypoint (`tree_multi_turn_loop -> alfworld_phase_tree_loop`)
    alf_cfg = OmegaConf.create({
        "trainer": {"default_local_dir": str(tmp_path / "alf_ckpt")},
        "data": {"max_prompt_length": 64, "max_response_length": 16, "truncation": "left"},
        "actor_rollout_ref": {
            "actor": {
                "use_invalid_action_penalty": True,
                "invalid_action_penalty_coef": 0.1,
                "ppo_mini_batch_size": 4,
                "edge_distillation": {"enable": True, "path_tier": 2},
            }
        },
        "env": {
            "env_name": "alfworld/AlfredTWEnv",
            "max_steps": 3,
            "history_length": 2,
            "alfworld": {"eval_dataset": "eval_out_of_distribution"},
            "tree_experience": {
                "enable": True,
                "mode": "alfworld_phase",
                "alfworld_server_urls": ["http://127.0.0.1:29811"],
                "conditional_natural": {"enable": False, "natural_rollouts": 0, "max_trigger_pass": 3},
                "max_fork_depth": 2,
                "max_leaves_per_question": 4,
                "allow_noexp_fork": True,
                "sft_difficulty_weighting": True,
                "sft_length_normalize": True,
                "opsd_max_steps_per_phase": 0,
                "opsd_skip_phase1": False,
                "dedup_shared_prefix": True,
                "dedup_batching": "node_mixed",
                "dedup_max_minibatches": 0,
                "dedup_expanded_batch_size": 16,
                "consolidate_kd_first_mb": True,
            },
        },
    })

    class _MockAlfPool:
        def __init__(self, server_urls):
            self._n = 0
            self.clone_ms_samples = []

        def reset(self, uid, split, game_idx, max_steps=50):
            self._n += 1
            return {
                "session_id": f"alf_s{self._n}",
                "obs": "You are in the middle of a room.\nYour task is to: put some apple on fridge.",
                "admissible_commands": ["take apple 1 from countertop 1", "move apple 1 to fridge 1", "look"],
                "gamefile": "pick_and_place_simple-Apple-None-Fridge-1/trial_1",
            }

        def clone_session(self, sid):
            self._n += 1
            return {
                "child_session_id": f"{sid}_c{self._n}",
                "obs": "You pick up the apple 1 from the countertop 1.",
                "admissible_commands": ["move apple 1 to fridge 1", "look"],
            }

        def step_batch(self, items):
            out = []
            for sid, act in items:
                if "take apple" in act:
                    out.append({
                        "obs": "You pick up the apple 1 from the countertop 1.",
                        "admissible_commands": ["move apple 1 to fridge 1", "look"],
                        "won": False,
                        "done": False,
                    })
                else:
                    out.append({
                        "obs": "You move the apple 1 to the fridge 1.",
                        "admissible_commands": ["look"],
                        "won": True,
                        "done": True,
                    })
            return out

        def close(self, sid):
            pass

        def close_all(self):
            pass

    gen_batch = DataProto.from_dict(
        tensors={"dummy": torch.zeros((1, 1), dtype=torch.long)},
        non_tensors={"extra_info": np.array([{"split": "train", "index": 0}], dtype=object)},
        meta_info={"global_step": 1},
    )
    alf_turn = {"calls": 0}

    def _alf_code(i, n):
        alf_turn["calls"] += 1
        return 11 if alf_turn["calls"] <= 2 else 12

    alf_collector = _DummyCollector(alf_cfg)
    manager = SimpleNamespace(retrieval_memory=None)
    with patch("agent_system.tree.alfworld_phase_runner.AlfWorldHttpPoolClient", _MockAlfPool):
        batch_alf = tree_multi_turn_loop(
            alf_collector, gen_batch, _make_dummy_actor(_alf_code), manager
        )
    tree_alf = alf_collector.last_tree
    assert len(tree_alf.leaves) >= 2
    assert len(batch_alf) >= 2
    assert any(getattr(n, "executed_env_action", "") for n in tree_alf.nodes.values())

    # 2. WebShop real entrypoint (`tree_multi_turn_loop -> webshop_phase_tree_loop`)
    # Exercises BOTH malformed response executing `click[buy now]` AND D4 return-to-blank-search!
    ws_cfg = OmegaConf.create({
        "trainer": {"default_local_dir": str(tmp_path / "ws_ckpt")},
        "data": {"max_prompt_length": 64, "max_response_length": 16, "truncation": "left"},
        "actor_rollout_ref": {
            "actor": {
                "use_invalid_action_penalty": True,
                "invalid_action_penalty_coef": 0.1,
                "ppo_mini_batch_size": 4,
                "edge_distillation": {"enable": True, "path_tier": 2},
            }
        },
        "env": {
            "env_name": "Webshop",
            "seed": 0,
            "max_steps": 4,
            "history_length": 2,
            "tree_experience": {
                "enable": True,
                "mode": "webshop_phase",
                "webshop_server_urls": ["http://127.0.0.1:29671"],
                "webshop_reward_mode": "convex",
                "conditional_natural": {"enable": False, "natural_rollouts": 0, "max_trigger_pass": 3},
                "max_fork_depth": 4,
                "max_leaves_per_question": 8,
                "allow_noexp_fork": True,
                "sft_difficulty_weighting": True,
                "sft_length_normalize": True,
                "dedup_shared_prefix": True,
                "dedup_batching": "node_mixed",
                "dedup_max_minibatches": 0,
                "dedup_expanded_batch_size": 16,
                "consolidate_kd_first_mb": True,
            },
        },
    })

    class _MockWsPool:
        num_goals = 10

        def __init__(self, server_urls):
            self._n = 0
            self.clone_ms_samples = []

        def reset_batch(self, items):
            res = []
            for _ in items:
                self._n += 1
                res.append({
                    "session_id": f"ws_s{self._n}",
                    "obs": "WebShop [SEP] Instruction: [SEP] Find me a blue chair [SEP] Search",
                    "available_actions": {"has_search_bar": True, "clickables": ["search"]},
                    "page_name": "init",
                    "current_url": "http://ws/init",
                })
            return res

        def clone_batch(self, sids):
            res = []
            for sid in sids:
                self._n += 1
                res.append({"child_session_id": f"{sid}_c{self._n}"})
            return res

        def step_batch(self, items):
            out = []
            for sid, act in items:
                if act.startswith("search["):
                    out.append({
                        "obs": "Instruction: [SEP] Find me a blue chair [SEP] Back to Search [SEP] B00TEST123 [SEP] Blue Chair",
                        "available_actions": {"has_search_bar": False, "clickables": ["back to search", "b00test123"]},
                        "page_name": "search_results",
                        "current_url": "http://ws/results",
                        "task_score": 0.0,
                        "won": False,
                        "done": False,
                    })
                elif act == "click[back to search]":
                    out.append({
                        "obs": "WebShop [SEP] Instruction: [SEP] Find me a blue chair [SEP] Search",
                        "available_actions": {"has_search_bar": True, "clickables": ["search"]},
                        "page_name": "init",
                        "current_url": "http://ws/init",
                        "task_score": 0.0,
                        "won": False,
                        "done": False,
                    })
                else:
                    out.append({
                        "obs": "Thank you for shopping with us! [SEP] Your score (min 0.0, max 1.0) [SEP] 0.50",
                        "available_actions": {"has_search_bar": False, "clickables": []},
                        "page_name": "done",
                        "current_url": "http://ws/done",
                        "task_score": 0.5,
                        "won": False,
                        "done": True,
                    })
            return out

        def close_many(self, sids):
            pass

        def close_all(self):
            pass

    ws_step = {"round": 0}

    def _ws_code(i, n):
        # Round 1: search -> search_results; Round 2: click[back to search] -> blank init; Round 3: malformed buy now!
        if i == 0 and ws_step["round"] == 0:
            ws_step["round"] = 1
            return 21
        if ws_step["round"] == 1:
            if i == n - 1:
                ws_step["round"] = 2
            return 21 if n == 2 else 22
        return 23  # malformed response without <action>, yet projection extracts click[buy now]!

    ws_collector = _DummyCollector(ws_cfg)
    with patch("agent_system.tree.webshop_phase_runner.WebShopHttpPoolClient", _MockWsPool):
        batch_ws = tree_multi_turn_loop(
            ws_collector, gen_batch, _make_dummy_actor(_ws_code), manager
        )
    tree_ws = ws_collector.last_tree

    invalid_exec_nodes = [
        n for n in tree_ws.nodes.values()
        if not n.valid and n.action == "" and n.executed_env_action == "click[buy now]"
    ]
    assert len(invalid_exec_nodes) >= 1
    from agent_system.tree.core import _turn_records
    from agent_system.memory.webshop_reflector_v3 import _render_webshop_turns
    sample_leaf = next(l for l in tree_ws.leaves if invalid_exec_nodes[0].node_id in l.node_ids)
    turns = _turn_records(tree_ws, sample_leaf, {})
    bad_turn = next(t for t in turns if t["node_id"] == invalid_exec_nodes[0].node_id)
    assert bad_turn["valid"] is False
    assert bad_turn["action"] == ""
    assert bad_turn["executed_env_action"] == "click[buy now]"
    assert "unclosed malformed response" in bad_turn["raw_response"]
    rendered_lines = "\n".join(_render_webshop_turns(turns))
    assert "[INVALID_FORMAT; env_executed=click[buy now]]" in rendered_lines

    # 3. Search real entrypoint (`tree_multi_turn_loop` Search path)
    search_cfg = OmegaConf.create({
        "trainer": {"default_local_dir": str(tmp_path / "search_ckpt")},
        "data": {"max_prompt_length": 64, "max_response_length": 16, "truncation": "left"},
        "actor_rollout_ref": {
            "actor": {
                "use_invalid_action_penalty": True,
                "invalid_action_penalty_coef": 0.1,
                "ppo_mini_batch_size": 4,
                "edge_distillation": {"enable": True, "path_tier": 2},
            }
        },
        "env": {
            "env_name": "search",
            "max_steps": 2,
            "history_length": 2,
            "search": {"search_url": "http://127.0.0.1:29661/retrieve"},
            "tree_experience": {
                "enable": True,
                "conditional_natural": {"enable": False, "natural_rollouts": 0, "max_trigger_pass": 3},
                "task_top_k": 6,
                "step_top_k": 6,
                "task_inject_k": 1,
                "step_inject_k": 1,
                "semantic_candidate_k": 6,
                "allow_noexp_fork": True,
                "max_forks_per_question": 0,
                "max_fork_depth": 2,
                "sft_difficulty_weighting": True,
                "sft_length_normalize": True,
                "dedup_shared_prefix": True,
                "dedup_batching": "node_mixed",
                "dedup_max_minibatches": 0,
                "dedup_expanded_batch_size": 16,
                "consolidate_kd_first_mb": True,
            },
        },
    })

    class _DummySearchMem:
        experiences = {"task_experiences": [], "step_experiences": []}

        def retrieve_task_experiences_batch(self, queries, top_k=6, semantic_candidate_k=6):
            return [{"task_experiences": [], "step_experiences": [], "experience_ids": []} for _ in queries]

        def retrieve_step_experiences_batch(self, queries, top_k=6, semantic_candidate_k=6):
            return [{"task_experiences": [], "step_experiences": [], "experience_ids": []} for _ in queries]

        def format_for_prompt(self, combined):
            return ""

    def _mock_execute_decisions(config, backend, nodes, actions):
        out = []
        for act in actions:
            if "<answer>" in act:
                out.append((("", 1.0, True, {"tool_calling": False}), []))
            else:
                out.append((("<information>Doc 1: \"France\"\nParis is the capital.</information>", 0.0, False, {"tool_calling": True}), []))
        return out

    search_gen_batch = DataProto.from_dict(
        tensors={"dummy": torch.zeros((1, 1), dtype=torch.long)},
        non_tensors={
            "env_kwargs": np.array(
                [{"question": "What is the capital of France?", "ground_truth": {"target": ["Paris"]}, "data_source": "nq"}],
                dtype=object,
            )
        },
        meta_info={"global_step": 1},
    )
    s_calls = {"d": 0}

    def _s_code(i, n):
        s_calls["d"] += 1
        return 31 if s_calls["d"] <= 2 else 32

    from agent_system.environments.env_package.search.projection import search_projection
    s_collector = _DummyCollector(search_cfg)
    search_mgr = SimpleNamespace(
        retrieval_memory=_DummySearchMem(),
        envs=SimpleNamespace(retrieval_batch_size=0),
        projection_f=search_projection,
    )
    with patch("agent_system.tree.runner.execute_decisions", _mock_execute_decisions):
        batch_s = tree_multi_turn_loop(
            s_collector, search_gen_batch, _make_dummy_actor(_s_code), search_mgr
        )
    tree_s = s_collector.last_tree
    assert len(tree_s.leaves) >= 2
    assert len(batch_s) >= 2


def test_strict_integer_source_examples_all_three_domains():
    from agent_system.memory.reflector_material import parse_strict_example_index
    from agent_system.memory.alfworld_reflector_v3 import postprocess_alfworld_v3_experiences
    from agent_system.memory.webshop_reflector_v3 import postprocess_webshop_v3_experiences
    from agent_system.memory.experience_updater import ExperienceUpdater

    # Direct helper checks (including 5000-digit int_max_str_digits overflow string & valid=0 legacy int)
    from agent_system.memory.reflector_material import format_turn_action_for_reflector
    assert parse_strict_example_index(1, 5) == 1
    assert parse_strict_example_index(" 2 ", 5) == 2
    for bad in (1.9, 1.0, "1.9", "1.0", True, False, 0, -1, None, {}, [], "abc", "6", "9" * 5000):
        assert parse_strict_example_index(bad, 5) is None, f"Failed to reject {bad!r}"
    assert format_turn_action_for_reflector({"action": "<action>click[buy now]</action>", "valid": 0, "executed_env_action": "click[buy now]"}) == "[INVALID_FORMAT; env_executed=click[buy now]]"
    assert format_turn_action_for_reflector({"action": "<action>click[buy now]</action>", "valid": "0", "executed_env_action": "click[buy now]"}) == "[INVALID_FORMAT; env_executed=click[buy now]]"
    assert format_turn_action_for_reflector({"action": "<action>click[buy now]</action>", "valid": "false", "executed_env_action": "click[buy now]"}) == "[INVALID_FORMAT; env_executed=click[buy now]]"
    assert format_turn_action_for_reflector({"action": "<action>click[buy now]</action>", "valid": 1, "executed_env_action": "click[buy now]"}) == "click[buy now]"
    assert format_turn_action_for_reflector({"action": "<action>click[buy now]</action>", "valid": "1", "executed_env_action": "click[buy now]"}) == "click[buy now]"

    fake_trajs = [
        {
            "fork_id": "f1",
            "fork_depth": 2,
            "task": "put clean mug on desk",
            "task_type": "pick_clean_then_place_in_recep",
            "anchor_obs": "You pick up the mug 1 from the desk 1.",
            "source_leaf_ids": ["leaf_a", "leaf_b"],
            "reflector_version": "v3",
            "paired_rollout": {
                "without_experience": {"action": "<search>q1</search>"},
                "with_experience": {"action": "<answer>Paris</answer>"},
            },
            "winner_side": "right",
            "success_turns": [],
        },
        {
            "fork_id": "f2",
            "fork_depth": 1,
            "task": "second example",
            "task_type": "init",
            "source_leaf_ids": ["leaf_c"],
            "reflector_version": "v3",
            "paired_rollout": {},
            "success_turns": [],
        },
    ]
    up = ExperienceUpdater.__new__(ExperienceUpdater)

    for bad_sources in ([1.9], [1.0], ["1.9"], [True], [0], [-1], [3], [1, 1.9], [1, 99]):
        alf_card = [{
            "action": "add",
            "experience_type": "step",
            "task_type": "pick_clean_then_place_in_recep",
            "trigger": "Holding uncleaned mug",
            "recommended_action": "Go to sinkbasin and clean mug before placing.",
            "avoid_action": "",
            "retrieval_text": "Target mug is held uncleaned.",
            "source_examples": bad_sources,
        }]
        ws_card = [{
            "action": "add",
            "experience_type": "step",
            "task_type": "item_page",
            "trigger": "Required size option is visible",
            "recommended_action": "Click the required size before clicking buy now.",
            "avoid_action": "",
            "retrieval_text": "Item page shows selectable size buttons.",
            "source_examples": bad_sources,
        }]
        q_card = [{
            "action": "add",
            "experience_type": "step",
            "task_type": "multi_hop",
            "trigger": "Bridge entity found in passage",
            "recommended_action": "Issue a second query naming the bridge entity.",
            "avoid_action": "",
            "retrieval_text": "Retrieved passage identifies bridge entity but lacks target attribute.",
            "source_examples": bad_sources,
        }]
        assert postprocess_alfworld_v3_experiences(deepcopy(alf_card), fake_trajs) == []
        assert postprocess_webshop_v3_experiences(deepcopy(ws_card), fake_trajs) == []
        assert up._postprocess_search_experiences(deepcopy(q_card), fake_trajs) == []

    # Valid integer & strict integer string must still pass 3/3
    for good_sources in ([1], ["1"], [1, 2]):
        c_a = postprocess_alfworld_v3_experiences([{
            "action": "add",
            "experience_type": "step",
            "task_type": "pick_clean_then_place_in_recep",
            "trigger": "Holding uncleaned mug",
            "recommended_action": "Go to sinkbasin and clean mug before placing.",
            "avoid_action": "",
            "retrieval_text": "Target mug is held uncleaned.",
            "source_examples": good_sources,
        }], fake_trajs)
        c_w = postprocess_webshop_v3_experiences([{
            "action": "add",
            "experience_type": "step",
            "task_type": "item_page",
            "trigger": "Required size option is visible",
            "recommended_action": "Click the required size before clicking buy now.",
            "avoid_action": "",
            "retrieval_text": "Item page shows selectable size buttons.",
            "source_examples": good_sources,
        }], fake_trajs)
        c_q = up._postprocess_search_experiences([{
            "action": "add",
            "experience_type": "step",
            "task_type": "multi_hop",
            "trigger": "Bridge entity found in passage",
            "recommended_action": "Issue a second query naming the bridge entity.",
            "avoid_action": "",
            "retrieval_text": "Retrieved passage identifies bridge entity but lacks target attribute.",
            "source_examples": good_sources,
        }], fake_trajs)
        assert len(c_a) == 1 and len(c_w) == 1 and len(c_q) == 1


def test_general_phase_scope_contract_generation_and_retrieval():
    from omegaconf import OmegaConf
    from agent_system.memory.alfworld_reflector_v3 import postprocess_alfworld_v3_experiences
    from agent_system.memory.experience_memory import ExperienceMemory

    # 1. Generation side: a `general` Step card (when source is root/general) never keeps `phase_scope`
    gen_trajs = [{
        "fork_id": "f_root",
        "fork_depth": 1,
        "task": "generic household task",
        "task_type": "general",
        "source_leaf_ids": ["l1"],
    }]
    res = postprocess_alfworld_v3_experiences([{
        "action": "add",
        "experience_type": "step",
        "task_type": "general",
        "phase_scope": "process",
        "trigger": "Receptacle is closed",
        "recommended_action": "Open the closed receptacle before inspecting contents.",
        "avoid_action": "",
        "retrieval_text": "Target receptacle is closed.",
        "source_examples": [1],
    }], gen_trajs)
    assert len(res) == 1
    assert res[0]["task_type"] == "general"
    assert "phase_scope" not in res[0]

    # 2. Retrieval side: if a legacy/manual `general` card DOES carry `phase_scope="process"`,
    # it MUST NOT bypass `@pick` or `@place` filtering!
    mem = ExperienceMemory(
        retrieval_mode="embedding",
        load_initial_experiences=False,
        similarity_threshold=0.0,
        step_similarity_threshold=0.0,
    )
    mem._encode_texts = lambda texts, normalize_embeddings=True: np.ones((len(texts), 4), dtype=np.float32) * 0.5
    mem.upsert_experience_groups(step_experiences=[
        {
            "experience_id": "step_gen_proc",
            "task_type": "general",
            "phase_scope": "process",
            "trigger": "Target object heated at microwave",
            "recommended_action": "Move heated object to destination.",
            "retrieval_text": "Target object heated at microwave",
            "utility": 0.0,
            "retrieval_count": 0,
        },
        {
            "experience_id": "step_gen_unscoped",
            "task_type": "general",
            "trigger": "Closed container encountered",
            "recommended_action": "Open container to check inside.",
            "retrieval_text": "Target object heated at microwave or closed container",
            "utility": 0.0,
            "retrieval_count": 0,
        },
    ])

    res_pick = mem.retrieve_step_experiences_batch(
        ["Target object heated at microwave"],
        top_k=5,
        scope_filter_task_types=["pick_heat_then_place_in_recep@pick"],
    )[0]
    res_proc = mem.retrieve_step_experiences_batch(
        ["Target object heated at microwave"],
        top_k=5,
        scope_filter_task_types=["pick_heat_then_place_in_recep@process"],
    )[0]
    at_pick = [x["experience_id"] for x in res_pick.get("step_experiences", [])]
    at_proc = [x["experience_id"] for x in res_proc.get("step_experiences", [])]

    assert "step_gen_proc" not in at_pick, "general+phase_scope=process leaked into @pick!"
    assert "step_gen_unscoped" in at_pick
    assert "step_gen_proc" in at_proc

    res_gen_plain = mem.retrieve_step_experiences_batch(
        ["Target object heated at microwave"],
        top_k=5,
        scope_filter_task_types=["general"],
    )[0]
    at_gen_plain = [x["experience_id"] for x in res_gen_plain.get("step_experiences", [])]
    assert "step_gen_proc" not in at_gen_plain
    assert "step_gen_unscoped" in at_gen_plain


def test_search_none_receipt_and_zero_success_safety():
    from agent_system.tree.edge_fork_adapter import edge_search_examples_from_forks
    from agent_system.memory.experience_updater import ExperienceUpdater

    zs_input = [{
        "fork_id": "s5:q1:f1:d1",
        "fork_depth": 1,
        "task": "Who wrote Hamlet?",
        "data_source": "nq",
        "contrast_source": "zero_success_failure",
        "left_subtree_leaves": 4,
        "left_subtree_rate": 0.0,
        "failed_turns": [None, {"depth": 1, "action": None, "observation": None}],
        "success_turns": [None],
        "source_leaf_ids": ["l0"],
        "reflector_version": "v3",
    }]
    adapted = edge_search_examples_from_forks(zs_input)
    assert adapted[0]["paired_rollout"]["with_experience"] is None

    up = ExperienceUpdater.__new__(ExperienceUpdater)
    up.max_new_experiences_per_update = 4
    up.max_new_task_experiences = 2
    up.max_new_step_experiences = 2

    formatted = up._format_search_example(1, adapted[0], {})
    assert "Who wrote Hamlet?" in formatted

    # Also test completely missing paired_rollout = None
    sparse = {
        "fork_id": "s5:q2:f1:d2",
        "fork_depth": 2,
        "task": "Sparse test?",
        "paired_rollout": None,
        "success_turns": [None, {"depth": 2, "action": "<answer>Shakespeare</answer>", "observation": None}],
        "failed_turns": None,
        "source_leaf_ids": ["l1"],
        "reflector_version": "v3",
    }
    formatted_sparse = up._format_search_example(2, sparse, {})
    assert "Sparse test?" in formatted_sparse

    kept = up._postprocess_search_experiences([{
        "action": "add",
        "experience_type": "step",
        "task_type": "single_hop",
        "trigger": "Passage names the playwright directly",
        "recommended_action": "Extract the exact playwright name without extra search.",
        "avoid_action": "",
        "retrieval_text": "Retrieved passage explicitly states the author.",
        "source_examples": [1, 2],
    }], [adapted[0], sparse])
    assert len(kept) == 1
    assert kept[0]["evidence"]["source_traj_uids"] == ["l0", "l1"]
