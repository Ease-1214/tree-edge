"""WebShop Phase-Tree counterfactual rollout runner (T079-v2 unified architecture).

Unifies WebShop with Search-QA and ALFWorld under the exact same Semantic
Macro-Phase Counterfactual Experience Tree:
  - D1 (`init` page): Task-level experience T (persists across ENTIRE episode
        under D1 Right), query formulation & overall goal tracking.
  - D2 (`search_results` page): Step/Phase-level experience S (`scope=search_results`
        or `general`), product filtering, price checking, pagination / query refinement.
  - D3 (`item_page`): Step/Phase-level experience S (`scope=item_page` or `general`),
        option selection (size/color/style), constraint check, `buy now` or backtrack.
  - D4 (natural backtrack to a NEW search query or NEW product ASIN): expands
        naturally up to `max_fork_depth=4` (`max_leaves_per_question=16` symmetric
        recursive `leaf_quota`), while `(page_phase, query/asin)` dedup blocks
        degenerate repeated visits from creating fake forks.

Continuous reward + empirically calibrated SFT / OPSD gating:
  - GRPO, Tree `subtree_value`, and Experience EMA utility use full continuous
    `task_score in [0, 1]` (5.3x denser credit signal than binary 0/1 on 1.5B).
  - Success-SFT uses `sft_reward_threshold` (default 0.999 -> exact `score == 1.0`
    purchases only, never imitating partial mistakes).
  - OPSD uses `opsd_min_delta` (default 0.15) & `opsd_min_right_value` (default 0.50)
    so only genuine, meaningful counterfactual rescues are distilled.
  - 100% Bank-Free evaluation (`inject_memory_in_val=False`).
"""
from __future__ import annotations

from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from dataclasses import dataclass, field
import json
import os
from pathlib import Path
import re
import statistics
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import requests

from verl import DataProto
from agent_system.environments.env_package.webshop.projection import webshop_projection
from agent_system.environments.prompts.webshop import (
    WEBSHOP_TEMPLATE,
    WEBSHOP_TEMPLATE_NO_HIS,
    WEBSHOP_TEMPLATE_NO_HIS_WITH_MEMORY,
    WEBSHOP_TEMPLATE_WITH_MEMORY,
)
from agent_system.tree.core import DecisionNode, ForkRecord, Leaf, TreeRollout
from agent_system.tree.runner import (
    _balanced_generate_sequences,
    _choose_single_fork_experience,
    conditional_rollout_metrics,
    object_array,
    pack_training_rows,
    tree_progress_metrics,
)


# ---------------------------------------------------------------------------
# 1. WebShop Page-Phase Boundary & Dedup Key Detector
# ---------------------------------------------------------------------------

_SEARCH_ACT_RE = re.compile(r"search\[(.*?)\]", re.I)


def extract_webshop_task(raw_obs: str) -> str:
    parts = str(raw_obs or "").split(" [SEP] ")
    if len(parts) >= 3 and parts[1] == "Instruction:":
        return parts[2].strip()
    return str(raw_obs or "")[:240].strip()


def format_webshop_obs(raw_obs: str, task: str) -> str:
    parts = str(raw_obs or "").split(" [SEP] ")
    try:
        idx = parts.index(task)
        return " [SEP] ".join(f"'{p}'" for p in parts[idx + 1 :])
    except ValueError:
        return str(raw_obs or "")


def format_webshop_avail_actions(avail: Dict[str, Any]) -> str:
    actions = []
    if avail.get("has_search_bar"):
        actions.append("search[<your query>]")
    for txt in avail.get("clickables", []) or []:
        actions.append(f"click[{txt}]")
    return "\n".join(f"'{a}'," for a in actions)


def parse_webshop_page_dedup_key(page_name: str, url: str, action: str = "") -> str:
    """Return canonical dedup key `(page_phase, query/asin)` for WebShop transitions."""
    p = str(page_name or "init").strip().lower()
    u = str(url or "")
    if p == "search_results":
        if "search_results/" in u:
            from urllib.parse import unquote_plus
            tail = u.split("search_results/", 1)[1].split("/")
            raw_q = tail[1] if len(tail) > 1 else tail[0]
            q = " ".join(unquote_plus(raw_q).strip().lower().split())
        else:
            m = _SEARCH_ACT_RE.search(action or "")
            if m and m.group(1).strip():
                q = " ".join(m.group(1).strip().lower().split())
            else:
                q = "unknown"
        return f"search_results:{q}"
    if p == "item_page":
        if "item_page/" in u:
            tail = u.split("item_page/", 1)[1].split("/")
            asin = tail[1].strip().lower() if len(tail) > 1 else tail[0].strip().lower()
        else:
            asin = u[-16:].lower()
        return f"item_page:{asin}"
    return p


def detect_webshop_phase_transition(
    prev_page: str,
    new_page: str,
    new_url: str,
    action: str,
    done: bool,
    seen_phase_keys: Tuple[str, ...],
) -> Optional[Tuple[str, str]]:
    """Detect genuine semantic macro-phase boundaries on WebShop (4-stage adaptive tree):
    - D1: initial `init` search query formulation.
    - D2: initial `search_results` candidate product selection.
    - D3: `item_page` option configuration & constraint verification.
    - D4: conditional backtrack recovery out of `item_page` to `search_results`/`init`.
    """
    if done:
        return None
    np_name = str(new_page or "").strip().lower()
    prev_name = str(prev_page or "").strip().lower()
    n_items = sum(1 for k in (seen_phase_keys or ()) if str(k).startswith("item_page:"))
    if np_name == "init" and n_items > 0:
        key = f"backtrack_init:{n_items}"
        if key in seen_phase_keys:
            return None
        return "init", key
    if np_name in ("search_results", "item_page"):
        base_key = parse_webshop_page_dedup_key(np_name, new_url, action)
        key = f"backtrack_results:{n_items}:{base_key}" if (np_name == "search_results" and prev_name == "item_page" and n_items > 0) else base_key
        if key in seen_phase_keys:
            return None
        return np_name, key
    return None


# ---------------------------------------------------------------------------
# 2. HTTP WebShop v2 Microservice Pool Client (4+ ports, keep-alive, /step_batch)
# ---------------------------------------------------------------------------

class WebShopHttpPoolClient:
    def __init__(self, server_urls: Optional[List[str]] = None, timeout: float = 60.0):
        raw_urls = server_urls or [
            u.strip()
            for u in os.environ.get(
                "WEBSHOP_SERVER_URLS",
                "http://127.0.0.1:29671,http://127.0.0.1:29672,http://127.0.0.1:29673,http://127.0.0.1:29674",
            ).split(",")
            if u.strip()
        ]
        self.urls = [u.rstrip("/") for u in raw_urls]
        if not self.urls:
            self.urls = ["http://127.0.0.1:29671"]
        self.timeout = float(timeout)
        self._sessions: Dict[str, requests.Session] = {u: requests.Session() for u in self.urls}
        self._sid_to_url: Dict[str, str] = {}
        self.clone_ms_samples: List[float] = []
        self._rr = 0
        self.num_goals = 6910
        try:
            h = self._sessions[self.urls[0]].get(f"{self.urls[0]}/health", timeout=10.0).json()
            self.num_goals = int(h.get("num_goals", 6910) or 6910)
        except Exception:
            pass

    def _pick_url(self, hint_idx: Optional[int] = None) -> str:
        if hint_idx is not None:
            return self.urls[int(hint_idx) % len(self.urls)]
        u = self.urls[self._rr % len(self.urls)]
        self._rr += 1
        return u

    def _post(self, url: str, path: str, payload: Dict[str, Any]) -> Dict[str, Any]:
        resp = self._sessions[url].post(f"{url}{path}", json=payload, headers={"Connection": "close"}, timeout=self.timeout)
        resp.raise_for_status()
        return resp.json()

    def reset_batch(self, items: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        if not items:
            return []
        by_url: Dict[str, List[Tuple[int, Dict[str, Any]]]] = defaultdict(list)
        for i, it in enumerate(items):
            u = self._pick_url(it.get("qidx"))
            req = {"goal_idx": int(it["goal_idx"])}
            if it.get("session_id"):
                req["session_id"] = it["session_id"]
            by_url[u].append((i, req))

        out: List[Optional[Dict[str, Any]]] = [None] * len(items)

        def _worker(u_pairs):
            u, pairs = u_pairs
            res = self._post(u, "/reset_batch", {"items": [p[1] for p in pairs]})["results"]
            for (orig_i, _), r in zip(pairs, res):
                self._sid_to_url[r["session_id"]] = u
                out[orig_i] = r

        with ThreadPoolExecutor(max_workers=min(len(by_url), 16)) as ex:
            list(ex.map(_worker, by_url.items()))
        return out  # type: ignore[return-value]

    def step_batch(self, pairs: List[Tuple[str, str]]) -> List[Dict[str, Any]]:
        if not pairs:
            return []
        by_url: Dict[str, List[Tuple[int, str, str]]] = defaultdict(list)
        for i, (sid, act) in enumerate(pairs):
            u = self._sid_to_url[sid]
            by_url[u].append((i, sid, act))

        out: List[Optional[Dict[str, Any]]] = [None] * len(pairs)

        def _worker(u_items):
            u, sub = u_items
            payload = {"items": [{"session_id": sid, "action": act} for _, sid, act in sub]}
            res = self._post(u, "/step_batch", payload)["results"]
            for (orig_i, _, _), r in zip(sub, res):
                out[orig_i] = r

        with ThreadPoolExecutor(max_workers=min(len(by_url), 16)) as ex:
            list(ex.map(_worker, by_url.items()))
        return out  # type: ignore[return-value]

    def clone_session(self, parent_sid: str) -> Dict[str, Any]:
        u = self._sid_to_url[parent_sid]
        t0 = time.perf_counter()
        res = self._post(u, "/clone_session", {"parent_session_id": parent_sid})
        self.clone_ms_samples.append((time.perf_counter() - t0) * 1000.0)
        self._sid_to_url[res["child_session_id"]] = u
        return res

    def clone_batch(self, parent_sids: List[str]) -> List[Dict[str, Any]]:
        if not parent_sids:
            return []
        by_url: Dict[str, List[Tuple[int, str]]] = defaultdict(list)
        for i, sid in enumerate(parent_sids):
            by_url[self._sid_to_url[sid]].append((i, sid))

        out: List[Optional[Dict[str, Any]]] = [None] * len(parent_sids)
        t0 = time.perf_counter()

        def _worker(u_items):
            u, sub = u_items
            payload = {"items": [{"parent_session_id": sid} for _, sid in sub]}
            res = self._post(u, "/clone_batch", payload)["results"]
            for (orig_i, _), r in zip(sub, res):
                self._sid_to_url[r["child_session_id"]] = u
                out[orig_i] = r

        with ThreadPoolExecutor(max_workers=min(len(by_url), 16)) as ex:
            list(ex.map(_worker, by_url.items()))
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        per_item_ms = elapsed_ms / max(1, len(parent_sids))
        for r in out:
            if r is not None and "clone_us" in r:
                self.clone_ms_samples.append(float(r["clone_us"]) / 1000.0)
            else:
                self.clone_ms_samples.append(per_item_ms)
        return out  # type: ignore[return-value]

    def close_many(self, sids: List[str]) -> None:
        if not sids:
            return
        by_url: Dict[str, List[str]] = defaultdict(list)
        for sid in sids:
            u = self._sid_to_url.pop(sid, None)
            if u is not None:
                by_url[u].append(sid)
        for u, group in by_url.items():
            try:
                self._post(u, "/close_batch", {"session_ids": group})
            except Exception:
                pass

    def close_all(self) -> None:
        self.close_many(list(self._sid_to_url.keys()))
        for sess in self._sessions.values():
            try:
                sess.close()
            except Exception:
                pass


# ---------------------------------------------------------------------------
# 3. Branch State & Prompt Helpers
# ---------------------------------------------------------------------------

@dataclass
class WebShopBranchState:
    uid: str
    question: str
    goal_idx: int
    session_id: str
    current_obs: str
    available_actions: Dict[str, Any]
    page_name: str = "init"
    current_url: str = ""
    history: List[Tuple[str, str]] = field(default_factory=list)
    last_observation: str = ""
    parent_id: Optional[str] = None
    depth: int = 1
    branch: str = "L"
    turns: int = 0
    leaf_quota: int = 16
    seen_phase_keys: Tuple[str, ...] = ()
    active_fork_id: str = ""
    active_phase_root_id: Optional[str] = None
    active_phase_step_idx: int = 0
    active_exp_ids: Tuple[str, ...] = ()
    task_exp_text: str = ""
    active_exp_text: str = ""
    active_teacher_exp_text: str = ""
    active_path_has_T: bool = False
    task_memory: Dict[str, Any] = field(default_factory=dict)
    last_active_page_scope: str = "init"
    ground_truth: Any = None
    done: bool = False
    won: bool = False
    last_score: float = 0.0
    natural_sample_id: Optional[int] = None

    @property
    def data_source(self) -> str:
        """Current page-phase scope for Step retrieval & Reflector attribution.

        Preserves `init` when `back to search` returns to the blank search-bar home page
        at D4 so item-list `search_results` cards are never mis-routed onto a search-bar-only page.
        """
        p = str(self.page_name or "general").strip().lower()
        return p if p in ("init", "search_results", "item_page") else "general"

    def clone_metadata(self) -> "WebShopBranchState":
        return WebShopBranchState(
            uid=self.uid,
            question=self.question,
            goal_idx=self.goal_idx,
            session_id=self.session_id,
            current_obs=self.current_obs,
            available_actions=deepcopy(self.available_actions),
            page_name=self.page_name,
            current_url=self.current_url,
            history=list(self.history),
            last_observation=self.last_observation,
            parent_id=self.parent_id,
            depth=self.depth,
            branch=self.branch,
            turns=self.turns,
            leaf_quota=self.leaf_quota,
            seen_phase_keys=tuple(self.seen_phase_keys),
            active_fork_id=self.active_fork_id,
            active_phase_root_id=self.active_phase_root_id,
            active_phase_step_idx=self.active_phase_step_idx,
            active_exp_ids=tuple(self.active_exp_ids),
            task_exp_text=self.task_exp_text,
            active_exp_text=self.active_exp_text,
            active_teacher_exp_text=self.active_teacher_exp_text,
            active_path_has_T=self.active_path_has_T,
            task_memory=deepcopy(self.task_memory),
            last_active_page_scope=self.last_active_page_scope,
            ground_truth=self.ground_truth,
            done=self.done,
            won=self.won,
            last_score=self.last_score,
            natural_sample_id=self.natural_sample_id,
        )


def _combine_exp_texts(task_txt: str, step_txt: str) -> str:
    parts = [x.strip() for x in (task_txt, step_txt) if x and x.strip()]
    return "\n".join(parts)


def _format_exp_text(memory, payload: Dict[str, Any]) -> str:
    if memory is None or not payload or not payload.get("experience_ids"):
        return ""
    try:
        return str(memory.format_for_prompt(payload) or "").strip()
    except Exception:
        return ""


def build_webshop_prompt(
    state: WebShopBranchState,
    *,
    experience_text: str = "",
    history_length: int = 2,
) -> str:
    avail_str = format_webshop_avail_actions(state.available_actions)
    use_mem = bool(experience_text and experience_text.strip())
    if state.turns == 0 or history_length <= 0 or not state.history:
        if use_mem:
            return WEBSHOP_TEMPLATE_NO_HIS_WITH_MEMORY.format(
                task_description=state.question,
                retrieved_memories=experience_text.strip(),
                current_observation=state.current_obs,
                available_actions=avail_str,
            )
        return WEBSHOP_TEMPLATE_NO_HIS.format(
            task_description=state.question,
            current_observation=state.current_obs,
            available_actions=avail_str,
        )

    his = state.history[-history_length:]
    start_idx = state.turns - len(his) + 1
    his_str = ""
    for k, (ho, ha) in enumerate(his):
        his_str += f"\n[Observation {start_idx + k}: '{ho}', Action {start_idx + k}: '{ha}']"
    if use_mem:
        return WEBSHOP_TEMPLATE_WITH_MEMORY.format(
            task_description=state.question,
            retrieved_memories=experience_text.strip(),
            step_count=state.turns,
            history_length=len(his),
            action_history=his_str,
            current_step=state.turns + 1,
            current_observation=state.current_obs,
            available_actions=avail_str,
        )
    return WEBSHOP_TEMPLATE.format(
        task_description=state.question,
        step_count=state.turns,
        history_length=len(his),
        action_history=his_str,
        current_step=state.turns + 1,
        current_observation=state.current_obs,
        available_actions=avail_str,
    )


def build_webshop_task_query(state: WebShopBranchState) -> str:
    return f"Shopping goal: {state.question}"


def build_webshop_step_query(state: WebShopBranchState) -> str:
    obs_snip = str(state.current_obs or "")[:360]
    return f"Page: {state.page_name}\nShopping goal: {state.question}\nCurrent page: {obs_snip}"


def _sample_train_goal_specs(gen_batch, step: int, num_goals: int, seed: int = 0) -> List[Dict[str, Any]]:
    bs = len(gen_batch)
    lo = min(500, max(0, num_goals - bs))
    hi = max(lo + bs, num_goals)
    rng = np.random.RandomState((int(seed) + 10007 * int(step)) & 0x7FFFFFFF)
    pool_range = np.arange(lo, hi)
    chosen = rng.choice(pool_range, size=bs, replace=(len(pool_range) < bs)).tolist()
    return [{"qidx": i, "goal_idx": int(g), "uid": f"s{step}:q{i}"} for i, g in enumerate(chosen)]


def _record_leaf(
    tree: TreeRollout,
    last_node_id: str,
    uid: str,
    leaf_id: str,
    reward: float,
    data_source: str,
    source: str = "tree",
) -> Leaf:
    chain: List[str] = []
    cur = last_node_id
    while cur is not None:
        chain.append(cur)
        cur = tree.nodes[cur].parent_id
    chain.reverse()
    leaf = Leaf(
        uid=uid,
        leaf_id=leaf_id,
        node_ids=tuple(chain),
        reward=float(reward),
        data_source=data_source,
        source=source,
    )
    tree.leaves.append(leaf)
    return leaf


def _dump_webshop_trajectories(tree: TreeRollout, path: Path) -> None:
    records = []
    for leaf in tree.leaves:
        turns = []
        for nid in leaf.node_ids:
            n = tree.nodes[nid]
            turns.append(
                {
                    "node_id": nid,
                    "depth": n.depth,
                    "branch": n.branch,
                    "page_scope": n.state_before.data_source,
                    "action": n.action,
                    "valid": bool(n.valid),
                    "raw_response": str(n.raw_response or "")[:500],
                    "parsed_action": str(getattr(n, "parsed_action", "") or ""),
                    "executed_env_action": str(getattr(n, "executed_env_action", "") or ""),
                    "obs": str(n.observation or "")[:1200],
                    "exp_ids": list(n.new_experience_ids),
                }
            )
        first = tree.nodes[leaf.node_ids[0]] if leaf.node_ids else None
        records.append(
            {
                "leaf_id": leaf.leaf_id,
                "uid": leaf.uid,
                "source": leaf.source,
                "reward": float(leaf.reward),
                "question": first.state_before.question if first else "",
                "turns": turns,
            }
        )
    path.write_text(json.dumps(records, indent=2))


# ---------------------------------------------------------------------------
# 4. Main Entry: WebShop Phase-Tree Counterfactual Rollout Loop
# ---------------------------------------------------------------------------

def webshop_phase_tree_loop(collector, gen_batch, actor, manager):
    """Run Conditional Natural Probing + Natural-Depth Page Phase-Tree on WebShop."""
    config = collector.config
    step = int(gen_batch.meta_info.get("global_step", 0))
    te_cfg = config.env.tree_experience
    actor_cfg = config.actor_rollout_ref.actor
    edge_cfg = actor_cfg.get("edge_distillation", {}) or {}

    max_steps = int(config.env.get("max_steps", 15))
    history_length = int(config.env.get("history_length", 2))
    max_fork_depth = int(te_cfg.get("max_fork_depth", 4))
    max_leaves = int(te_cfg.get("max_leaves_per_question", 2 ** max_fork_depth))
    if max_leaves <= 0:
        max_leaves = 2 ** max_fork_depth
    allow_noexp_fork = bool(te_cfg.get("allow_noexp_fork", True))
    task_top_k = int(te_cfg.get("task_top_k", 6))
    step_top_k = int(te_cfg.get("step_top_k", 6))
    task_inject_k = int(te_cfg.get("task_inject_k", 1))
    step_inject_k = int(te_cfg.get("step_inject_k", 1))
    semantic_candidate_k = int(te_cfg.get("semantic_candidate_k", max(task_top_k, step_top_k)))
    opsd_max_steps_per_phase = int(te_cfg.get("opsd_max_steps_per_phase", 0))
    opsd_skip_phase1 = bool(te_cfg.get("opsd_skip_phase1", False))
    sft_length_normalize = bool(te_cfg.get("sft_length_normalize", True))

    reward_mode = str(te_cfg.get("webshop_reward_mode", "continuous") or "continuous").strip().lower()
    _non_bin = reward_mode in ("continuous", "convex")
    sft_reward_threshold = float(te_cfg.get("sft_reward_threshold", 0.999 if _non_bin else 0.0))
    opsd_min_delta = float(te_cfg.get("opsd_min_delta", 0.10 if _non_bin else 0.0))
    opsd_min_right_value = float(te_cfg.get("opsd_min_right_value", 0.999 if reward_mode == "convex" else (0.50 if _non_bin else 0.0)))

    server_urls = list(te_cfg.get("webshop_server_urls", []) or [])
    pool = WebShopHttpPoolClient(server_urls=server_urls)

    tree = TreeRollout(
        invalid_action_penalty_coef=(
            float(actor_cfg.get("invalid_action_penalty_coef", 0.1))
            if actor_cfg.get("use_invalid_action_penalty", True)
            else 0.0
        ),
        sft_difficulty_weighting=bool(te_cfg.get("sft_difficulty_weighting", True)),
        opsd_max_steps_per_phase=opsd_max_steps_per_phase,
        opsd_skip_phase1=opsd_skip_phase1,
        sft_length_normalize=sft_length_normalize,
        sft_reward_threshold=sft_reward_threshold,
        opsd_min_delta=opsd_min_delta,
        opsd_min_right_value=opsd_min_right_value,
    )

    memory = getattr(manager, "retrieval_memory", None)
    if memory is not None:
        if isinstance(memory.experiences, dict):
            memory.experiences.setdefault("metadata", {})["env"] = "webshop"
        tree.bank_snapshot = deepcopy(memory.experiences)
    else:
        tree.bank_snapshot = {"task_experiences": [], "step_experiences": []}

    utility_lookup = {
        item["experience_id"]: float(item.get("utility", 0.0) or 0.0)
        for p in ("task_experiences", "step_experiences")
        for item in (tree.bank_snapshot.get(p, []) or [])
        if item.get("experience_id")
    }

    goal_specs = _sample_train_goal_specs(gen_batch, step, pool.num_goals, seed=int(config.env.get("seed", 0)))
    cond_cfg = te_cfg.get("conditional_natural", {})
    cond_enabled = bool(cond_cfg.get("enable", True))
    max_trigger_pass = int(cond_cfg.get("max_trigger_pass", 3))
    natural_n = int(cond_cfg.get("natural_rollouts", 4))
    tree.conditional_natural = cond_enabled

    fork_seq_counter = defaultdict(int)
    node_seq_counter = defaultdict(int)
    leaf_seq_counter = defaultdict(int)
    depth_fork_counts = Counter()
    phase_transition_counts = Counter()
    phases_per_leaf: List[int] = []
    task_retrieval_opps = 0
    task_retrieval_hits = 0
    step_retrieval_opps = 0
    step_retrieval_hits = 0
    exact_succ_natural: List[float] = []
    exact_succ_tree: List[float] = []
    scores_natural: List[float] = []
    scores_tree: List[float] = []

    def _compute_leaf_reward(score: float, won: bool) -> float:
        if reward_mode == "binary":
            return 1.0 if won else 0.0
        clamped = float(max(0.0, min(1.0, score)))
        if reward_mode == "convex":
            return 0.5 * clamped + (0.5 if won else 0.0)
        return clamped

    def _next_node_id(uid: str, depth: int, branch: str) -> str:
        node_seq_counter[uid] += 1
        return f"{uid}:d{depth}:{branch}:n{node_seq_counter[uid]}"

    def _retrieve_for_states(states: List[WebShopBranchState], is_task: bool) -> List[Dict[str, Any]]:
        if not states or memory is None:
            return [{"experience_ids": [], "task_experiences": [], "step_experiences": []} for _ in states]
        if is_task:
            queries = [build_webshop_task_query(s) for s in states]
            raw = memory.retrieve_task_experiences_batch(
                queries,
                top_k=task_top_k,
                semantic_candidate_k=max(task_top_k, semantic_candidate_k),
                scope_filter_task_types=["init" for _ in states],
            )
            return [
                _choose_single_fork_experience(p, "task_experiences", task_top_k, max_inject=task_inject_k)
                for p in raw
            ]
        queries = [build_webshop_step_query(s) for s in states]
        raw = memory.retrieve_step_experiences_batch(
            queries,
            top_k=step_top_k,
            semantic_candidate_k=max(step_top_k, semantic_candidate_k),
            scope_filter_task_types=[s.data_source for s in states],
        )
        return [
            _choose_single_fork_experience(p, "step_experiences", step_top_k, max_inject=step_inject_k)
            for p in raw
        ]

    pass_counts: Counter = Counter()
    natural_stats: Dict[str, Any] = {"natural_tokens": 0, "natural_search_calls": 0, "natural_peak": 0}
    triggered_specs: List[Dict[str, Any]] = []
    tree_tokens = 0
    tree_peak = 0

    try:
        # ------------------------------------------------------------------
        # Stage 1: Conditional Natural Probing (4 plain rollouts / question)
        # ------------------------------------------------------------------
        if cond_enabled and natural_n > 0:
            nat_reset_items = []
            nat_meta = []
            for spec in goal_specs:
                for r_idx in range(natural_n):
                    nat_reset_items.append({"qidx": spec["qidx"], "goal_idx": spec["goal_idx"]})
                    nat_meta.append((spec, r_idx))
            nat_res = pool.reset_batch(nat_reset_items)
            nat_active: List[WebShopBranchState] = []
            for (spec, r_idx), r0 in zip(nat_meta, nat_res):
                task = extract_webshop_task(r0["obs"])
                fobs = format_webshop_obs(r0["obs"], task)
                nat_active.append(
                    WebShopBranchState(
                        uid=spec["uid"],
                        question=task,
                        goal_idx=spec["goal_idx"],
                        session_id=r0["session_id"],
                        current_obs=fobs,
                        available_actions=r0["available_actions"],
                        page_name=r0.get("page_name", "init"),
                        current_url=r0.get("current_url", ""),
                        last_observation=fobs,
                        depth=1,
                        branch="N",
                        seen_phase_keys=(f"init:{r0['session_id']}",),
                        natural_sample_id=r_idx,
                    )
                )

            nat_tokens = 0
            nat_peak = 0
            for step_idx in range(1, max_steps + 1):
                if not nat_active:
                    break
                nat_peak = max(nat_peak, len(nat_active))
                decisions: List[DecisionNode] = []
                for state in nat_active:
                    nid = f"{state.uid}:natural:{state.natural_sample_id}:step:{step_idx}"
                    raw_p = build_webshop_prompt(state, experience_text="", history_length=history_length)
                    ptxt = collector._apply_chat_template_to_text_obs(raw_p)
                    decisions.append(
                        DecisionNode(
                            uid=state.uid,
                            node_id=nid,
                            parent_id=state.parent_id,
                            fork_id="",
                            depth=step_idx,
                            branch="N",
                            state_before=state.clone_metadata(),
                            new_experience_ids=(),
                            actual_prompt_text=ptxt,
                            noexp_prompt_text=ptxt,
                            path_has_T=False,
                            source="natural",
                        )
                    )

                prompt_tensors = collector._tokenize_text_prompts(
                    [node.actual_prompt_text for node in decisions], device="cpu"
                )
                raw_ids = [
                    ids[mask.bool()].tolist()
                    for ids, mask in zip(prompt_tensors["input_ids"], prompt_tensors["attention_mask"])
                ]
                in_batch = DataProto.from_dict(
                    tensors=prompt_tensors,
                    non_tensors={"raw_prompt_ids": object_array(raw_ids)},
                    meta_info=deepcopy(gen_batch.meta_info),
                )
                output = _balanced_generate_sequences(actor, in_batch)
                responses = collector.tokenizer.batch_decode(
                    output.batch["responses"], skip_special_tokens=True
                )
                parsed_actions, valids = webshop_projection(list(responses))
                step_results = pool.step_batch([(s.session_id, a) for s, a in zip(nat_active, parsed_actions)])

                nxt_nat: List[WebShopBranchState] = []
                closed_sids: List[str] = []
                for i, (state, node, raw_r, act, valid, env_res) in enumerate(
                    zip(nat_active, decisions, responses, parsed_actions, valids, step_results)
                ):
                    fobs = format_webshop_obs(env_res["obs"], state.question)
                    score = float(env_res.get("task_score", 0.0))
                    won = bool(env_res.get("won", False))
                    done = bool(env_res.get("done", False)) or (step_idx >= max_steps)

                    node.raw_response = str(raw_r or "")
                    node.tensors = {k: t[i].detach().cpu().clone() for k, t in output.batch.items()}
                    R = node.tensors["responses"].numel()
                    node.actual_prompt_ids = node.tensors["input_ids"][:-R].tolist() if step == 1 else []
                    node.response_ids = node.tensors["responses"].tolist()
                    node.response_mask = node.tensors["attention_mask"][-R:].tolist()
                    node.valid = bool(valid)
                    node.parsed_action = str(act or "")
                    node.executed_env_action = str(act or "")
                    node.action = f"<action>{act}</action>" if node.valid else ""
                    node.observation = fobs
                    node.done = done
                    rew = _compute_leaf_reward(score, won)
                    node.terminal_reward = rew if done else None
                    nat_tokens += int(sum(node.response_mask))
                    tree.nodes[node.node_id] = node

                    state.history.append((state.current_obs, act))
                    state.turns += 1
                    state.current_obs = fobs
                    state.available_actions = env_res["available_actions"]
                    state.page_name = env_res.get("page_name", state.page_name)
                    if state.page_name in ("init", "search_results", "item_page"):
                        state.last_active_page_scope = state.page_name
                    state.current_url = env_res.get("current_url", state.current_url)
                    state.last_observation = fobs
                    state.done = done
                    state.won = won
                    state.last_score = score
                    state.parent_id = node.node_id

                    if done:
                        closed_sids.append(state.session_id)
                        exact_succ_natural.append(1.0 if won else 0.0)
                        scores_natural.append(score)
                        _is_pass = (rew >= sft_reward_threshold) if sft_reward_threshold > 0.0 else (rew > 0.0)
                        if _is_pass:
                            pass_counts[state.uid] += 1
                        _record_leaf(
                            tree,
                            node.node_id,
                            node.uid,
                            f"{node.uid}:natural:{state.natural_sample_id}:leaf",
                            rew,
                            state.last_active_page_scope,
                            source="natural",
                        )
                    else:
                        nxt_nat.append(state)
                pool.close_many(closed_sids)
                nat_active = nxt_nat

            natural_stats = {
                "natural_tokens": nat_tokens,
                "natural_search_calls": sum(1 for n in tree.nodes.values() if n.source == "natural"),
                "natural_peak": nat_peak,
            }
            tree.natural_pass_counts = {spec["uid"]: int(pass_counts.get(spec["uid"], 0)) for spec in goal_specs}
            triggered_specs = [spec for spec in goal_specs if int(pass_counts.get(spec["uid"], 0)) <= max_trigger_pass]
        else:
            tree.natural_pass_counts = {}
            triggered_specs = list(goal_specs)

        # ------------------------------------------------------------------
        # Stage 2: Counterfactual Semantic Macro-Phase Tree (D1..D4)
        # ------------------------------------------------------------------
        pending_forks: Dict[str, Dict[str, Any]] = {}
        active: List[WebShopBranchState] = []

        if triggered_specs:
            root_res = pool.reset_batch([{"qidx": s["qidx"], "goal_idx": s["goal_idx"]} for s in triggered_specs])
            root_states: List[WebShopBranchState] = []
            for spec, r0 in zip(triggered_specs, root_res):
                task = extract_webshop_task(r0["obs"])
                fobs = format_webshop_obs(r0["obs"], task)
                root_states.append(
                    WebShopBranchState(
                        uid=spec["uid"],
                        question=task,
                        goal_idx=spec["goal_idx"],
                        session_id=r0["session_id"],
                        current_obs=fobs,
                        available_actions=r0["available_actions"],
                        page_name=r0.get("page_name", "init"),
                        current_url=r0.get("current_url", ""),
                        last_observation=fobs,
                        depth=1,
                        branch="L",
                        leaf_quota=max_leaves,
                        seen_phase_keys=(f"init:{r0['session_id']}",),
                    )
                )

            d1_payloads = _retrieve_for_states(root_states, is_task=True)
            d1_to_fork = []
            for root_st, payload in zip(root_states, d1_payloads):
                task_retrieval_opps += 1
                exp_ids = tuple(payload.get("experience_ids", []) or ())
                if exp_ids:
                    task_retrieval_hits += 1
                exp_text = _format_exp_text(memory, payload)
                can_fork = (bool(exp_ids) or allow_noexp_fork) and max_fork_depth >= 1 and root_st.leaf_quota >= 2
                if not can_fork:
                    active.append(root_st)
                else:
                    d1_to_fork.append((root_st, payload, exp_ids, exp_text))

            d1_clones = pool.clone_batch([s.session_id for s, _, _, _ in d1_to_fork])
            for (root_st, payload, exp_ids, exp_text), cl in zip(d1_to_fork, d1_clones):
                fork_seq_counter[root_st.uid] += 1
                fork_id = f"{root_st.uid}:f{fork_seq_counter[root_st.uid]}:d1"
                depth_fork_counts[1] += 1
                left_q = root_st.leaf_quota // 2
                right_q = root_st.leaf_quota - left_q

                right_st = root_st.clone_metadata()
                left_st = root_st
                left_st.depth = 1
                left_st.branch = "L"
                left_st.leaf_quota = left_q
                left_st.active_fork_id = fork_id
                left_st.active_phase_root_id = None
                left_st.active_phase_step_idx = 0
                left_st.active_exp_ids = ()
                left_st.task_exp_text = ""
                left_st.active_exp_text = ""
                left_st.active_teacher_exp_text = exp_text
                left_st.active_path_has_T = False

                right_st.session_id = cl["child_session_id"]
                right_st.depth = 1
                right_st.branch = "R"
                right_st.leaf_quota = right_q
                right_st.active_fork_id = fork_id
                right_st.active_phase_root_id = None
                right_st.active_phase_step_idx = 0
                right_st.active_exp_ids = exp_ids
                right_st.task_exp_text = exp_text
                right_st.active_exp_text = ""
                right_st.active_teacher_exp_text = ""
                right_st.active_path_has_T = bool(exp_ids)
                if exp_ids:
                    right_st.task_memory = deepcopy(payload)

                pending_forks[fork_id] = {
                    "uid": root_st.uid,
                    "depth": 1,
                    "exp_ids": exp_ids,
                    "util_snap": tuple(utility_lookup.get(e, 0.0) for e in exp_ids),
                    "left_node_id": None,
                    "right_node_id": None,
                }
                active.extend([left_st, right_st])

        while active:
            tree_peak = max(tree_peak, len(active))
            decisions: List[DecisionNode] = []
            for state in active:
                node_id = _next_node_id(state.uid, state.depth, state.branch)
                if state.active_phase_root_id is None:
                    state.active_phase_root_id = node_id
                    state.active_phase_step_idx = 0
                phase_root = state.active_phase_root_id
                p_step_idx = state.active_phase_step_idx

                raw_noexp = build_webshop_prompt(state, experience_text="", history_length=history_length)
                noexp_prompt = collector._apply_chat_template_to_text_obs(raw_noexp)
                combined_actual = _combine_exp_texts(state.task_exp_text, state.active_exp_text)
                if combined_actual:
                    raw_actual = build_webshop_prompt(state, experience_text=combined_actual, history_length=history_length)
                    actual_prompt = collector._apply_chat_template_to_text_obs(raw_actual)
                else:
                    actual_prompt = noexp_prompt

                teacher_prompt = ""
                within_kd_cap = (opsd_max_steps_per_phase <= 0) or (p_step_idx < opsd_max_steps_per_phase)
                if state.branch == "L" and state.active_fork_id and state.active_teacher_exp_text and within_kd_cap:
                    comb_t = _combine_exp_texts(state.task_exp_text, state.active_teacher_exp_text)
                    raw_t = build_webshop_prompt(state, experience_text=comb_t, history_length=history_length)
                    teacher_prompt = collector._apply_chat_template_to_text_obs(raw_t)

                node_exp_ids = state.active_exp_ids if p_step_idx == 0 else ()
                decisions.append(
                    DecisionNode(
                        uid=state.uid,
                        node_id=node_id,
                        parent_id=state.parent_id,
                        fork_id=state.active_fork_id,
                        depth=state.depth,
                        branch=state.branch,
                        state_before=state.clone_metadata(),
                        new_experience_ids=node_exp_ids,
                        actual_prompt_text=actual_prompt,
                        noexp_prompt_text=noexp_prompt,
                        path_has_T=state.active_path_has_T,
                        source="tree",
                        phase_root_node_id=phase_root,
                        phase_step_index=p_step_idx,
                        teacher_prompt_text=teacher_prompt,
                    )
                )

                if p_step_idx == 0 and state.active_fork_id in pending_forks:
                    pf = pending_forks[state.active_fork_id]
                    if state.branch == "L":
                        pf["left_node_id"] = node_id
                    elif state.branch == "R":
                        pf["right_node_id"] = node_id
                    if pf["left_node_id"] and pf["right_node_id"]:
                        tree.forks[state.active_fork_id] = ForkRecord(
                            fork_id=state.active_fork_id,
                            uid=pf["uid"],
                            depth=pf["depth"],
                            left_node_id=pf["left_node_id"],
                            right_node_id=pf["right_node_id"],
                            new_experience_ids=pf["exp_ids"],
                            utility_snapshot=pf["util_snap"],
                        )
                        del pending_forks[state.active_fork_id]

            prompt_tensors = collector._tokenize_text_prompts(
                [node.actual_prompt_text for node in decisions], device="cpu"
            )
            raw_ids = [
                ids[mask.bool()].tolist()
                for ids, mask in zip(prompt_tensors["input_ids"], prompt_tensors["attention_mask"])
            ]
            in_batch = DataProto.from_dict(
                tensors=prompt_tensors,
                non_tensors={"raw_prompt_ids": object_array(raw_ids)},
                meta_info=deepcopy(gen_batch.meta_info),
            )
            output = _balanced_generate_sequences(actor, in_batch)
            responses = collector.tokenizer.batch_decode(
                output.batch["responses"], skip_special_tokens=True
            )
            parsed_actions, valids = webshop_projection(list(responses))
            step_results = pool.step_batch([(s.session_id, a) for s, a in zip(active, parsed_actions)])

            continuing: List[WebShopBranchState] = []
            fork_candidates: List[WebShopBranchState] = []
            closed_sids: List[str] = []

            for i, (state, node, raw_r, act, valid, env_res) in enumerate(
                zip(active, decisions, responses, parsed_actions, valids, step_results)
            ):
                fobs = format_webshop_obs(env_res["obs"], state.question)
                score = float(env_res.get("task_score", 0.0))
                won = bool(env_res.get("won", False))
                done = bool(env_res.get("done", False)) or (state.turns + 1 >= max_steps)

                node.raw_response = str(raw_r or "")
                node.tensors = {k: t[i].detach().cpu().clone() for k, t in output.batch.items()}
                R = node.tensors["responses"].numel()
                node.actual_prompt_ids = node.tensors["input_ids"][:-R].tolist() if step == 1 else []
                node.response_ids = node.tensors["responses"].tolist()
                node.response_mask = node.tensors["attention_mask"][-R:].tolist()
                node.valid = bool(valid)
                node.parsed_action = str(act or "")
                node.executed_env_action = str(act or "")
                node.action = f"<action>{act}</action>" if node.valid else ""
                node.observation = fobs
                node.done = done
                rew = _compute_leaf_reward(score, won)
                node.terminal_reward = rew if done else None
                tree_tokens += int(sum(node.response_mask))
                tree.nodes[node.node_id] = node

                prev_page = state.page_name
                state.history.append((state.current_obs, act))
                state.turns += 1
                state.current_obs = fobs
                state.available_actions = env_res["available_actions"]
                state.page_name = env_res.get("page_name", state.page_name)
                if state.page_name in ("init", "search_results", "item_page"):
                    state.last_active_page_scope = state.page_name
                state.current_url = env_res.get("current_url", state.current_url)
                state.last_observation = fobs
                state.done = done
                state.won = won
                state.last_score = score
                state.parent_id = node.node_id
                state.active_phase_step_idx += 1

                if done:
                    closed_sids.append(state.session_id)
                    leaf_seq_counter[state.uid] += 1
                    phases_per_leaf.append(state.depth)
                    exact_succ_tree.append(1.0 if won else 0.0)
                    scores_tree.append(score)
                    _record_leaf(
                        tree,
                        node.node_id,
                        node.uid,
                        f"{node.uid}:tree:leaf{leaf_seq_counter[state.uid]}",
                        rew,
                        state.last_active_page_scope,
                        source="tree",
                    )
                    continue

                trans = detect_webshop_phase_transition(
                    prev_page=prev_page,
                    new_page=state.page_name,
                    new_url=state.current_url,
                    action=act,
                    done=False,
                    seen_phase_keys=state.seen_phase_keys,
                )
                if trans is not None:
                    page_scope, mkey = trans
                    phase_transition_counts[page_scope] += 1
                    if str(mkey).startswith("backtrack_init:"):
                        phase_transition_counts["backtrack_init"] += 1
                    elif str(mkey).startswith("backtrack_results:"):
                        phase_transition_counts["backtrack_results"] += 1
                    state.seen_phase_keys = state.seen_phase_keys + (mkey,)
                    next_depth = state.depth + 1
                    if next_depth <= max_fork_depth and state.leaf_quota >= 2:
                        fork_candidates.append(state)
                    else:
                        state.depth = min(next_depth, max_fork_depth)
                        state.active_fork_id = ""
                        state.active_phase_root_id = None
                        state.active_phase_step_idx = 0
                        state.active_exp_ids = ()
                        state.active_exp_text = ""
                        state.active_teacher_exp_text = ""
                        continuing.append(state)
                else:
                    # P0-1: If agent backtracked out of the current page phase (e.g., item_page -> search_results/init),
                    # clear phase-scoped step experience & OPSD phase anchor so item_page guidance never leaks cross-page.
                    _same_item_view = {str(prev_page or "").lower(), str(state.page_name or "").lower()} <= {
                        "item_page",
                        "item_sub_page",
                    }
                    if str(state.page_name or "").lower() != str(prev_page or "").lower() and not _same_item_view:
                        state.active_fork_id = ""
                        state.active_phase_root_id = None
                        state.active_phase_step_idx = 0
                        state.active_exp_ids = ()
                        state.active_exp_text = ""
                        state.active_teacher_exp_text = ""
                    continuing.append(state)

            pool.close_many(closed_sids)

            if fork_candidates:
                step_payloads = _retrieve_for_states(fork_candidates, is_task=False)
                step_to_fork = []
                for cand_st, payload in zip(fork_candidates, step_payloads):
                    step_retrieval_opps += 1
                    exp_ids = tuple(payload.get("experience_ids", []) or ())
                    if exp_ids:
                        step_retrieval_hits += 1
                    exp_text = _format_exp_text(memory, payload)
                    next_depth = cand_st.depth + 1
                    if not exp_ids and not allow_noexp_fork:
                        cand_st.depth = next_depth
                        cand_st.active_fork_id = ""
                        cand_st.active_phase_root_id = None
                        cand_st.active_phase_step_idx = 0
                        cand_st.active_exp_ids = ()
                        cand_st.active_exp_text = ""
                        cand_st.active_teacher_exp_text = ""
                        continuing.append(cand_st)
                    else:
                        step_to_fork.append((cand_st, exp_ids, exp_text, next_depth))

                step_clones = pool.clone_batch([s.session_id for s, _, _, _ in step_to_fork])
                for (cand_st, exp_ids, exp_text, next_depth), cl in zip(step_to_fork, step_clones):
                    fork_seq_counter[cand_st.uid] += 1
                    fork_id = f"{cand_st.uid}:f{fork_seq_counter[cand_st.uid]}:d{next_depth}"
                    depth_fork_counts[next_depth] += 1
                    left_q = cand_st.leaf_quota // 2
                    right_q = cand_st.leaf_quota - left_q

                    right_st = cand_st.clone_metadata()
                    left_st = cand_st
                    left_st.depth = next_depth
                    left_st.branch = "L"
                    left_st.leaf_quota = left_q
                    left_st.active_fork_id = fork_id
                    left_st.active_phase_root_id = None
                    left_st.active_phase_step_idx = 0
                    left_st.active_exp_ids = ()
                    left_st.active_exp_text = ""
                    left_st.active_teacher_exp_text = exp_text

                    right_st.session_id = cl["child_session_id"]
                    right_st.depth = next_depth
                    right_st.branch = "R"
                    right_st.leaf_quota = right_q
                    right_st.active_fork_id = fork_id
                    right_st.active_phase_root_id = None
                    right_st.active_phase_step_idx = 0
                    right_st.active_exp_ids = exp_ids
                    right_st.active_exp_text = exp_text
                    right_st.active_teacher_exp_text = ""

                    pending_forks[fork_id] = {
                        "uid": cand_st.uid,
                        "depth": next_depth,
                        "exp_ids": exp_ids,
                        "util_snap": tuple(utility_lookup.get(e, 0.0) for e in exp_ids),
                        "left_node_id": None,
                        "right_node_id": None,
                    }
                    continuing.extend([left_st, right_st])

            active = continuing
    finally:
        pool.close_all()

    tree.evaluate_forks()
    rows = tree.expanded_rows()

    sft_cfg = actor_cfg.get("success_sft", {}) or {}
    sft_enabled = bool(sft_cfg.get("enable", False))
    sft_exp_only = bool(sft_cfg.get("experience_only", False))
    if sft_enabled and sft_exp_only:
        for row in rows:
            if float(row.get("sft_weight", 0.0)) > 0.0:
                node = tree.nodes[row["node_id"]]
                if node.actual_prompt_text == node.noexp_prompt_text:
                    row["sft_weight"] = 0.0

    dedup = bool(te_cfg.get("dedup_shared_prefix", False))
    batching = str(te_cfg.get("dedup_batching", "node_mixed") or "node_mixed")
    prepacked = dedup and batching == "node_mixed"
    start_pack = time.perf_counter()
    if prepacked:
        from agent_system.tree.question_batches import unique_training_representatives
        representatives = unique_training_representatives(rows)
        all_success_nodes = {r["node_id"] for r in rows if float(r.get("sft_weight", 0.0)) > 0.0}
        batch = pack_training_rows(
            collector, tree, representatives, success_sft=sft_enabled, successful_nodes=all_success_nodes
        )
    else:
        batch = pack_training_rows(collector, tree, rows, success_sft=sft_enabled)
    pack_seconds = time.perf_counter() - start_pack

    leaf_counts = Counter(leaf.uid for leaf in tree.leaves if leaf.source == "tree")
    generation_counts = Counter(node.uid for node in tree.nodes.values() if node.source == "tree")
    _exp_audits = [x for x in tree.audits if x.get("new_experience_ids")]

    metrics = {
        "tree/leaves_per_question": statistics.mean(leaf_counts.values()) if leaf_counts else 0.0,
        "tree/generations_per_question": statistics.mean(generation_counts.values()) if generation_counts else 0.0,
        "tree/active_rows_peak": float(tree_peak),
        "tree/rollout_tokens": float(tree_tokens),
        "gate/fork_count": float(len(tree.forks)),
        "gate/trigger_count": float(sum(bool(x["gate"]) for x in tree.audits)),
        "gate/invalid_blocked_count": float(sum(bool(x.get("gate_blocked_invalid", False)) for x in tree.audits)),
        "gate/same_action_rate": statistics.mean(x["same_action"] for x in tree.audits) if tree.audits else 0.0,
        "gate/negative_utility_rate": statistics.mean(x["utility_mean"] < 0 for x in _exp_audits) if _exp_audits else 0.0,
        "kd/canonical_rows": float(int(batch.batch["kd_canonical"].sum())),
        "sft/masked_exp_phrase_tokens": float(getattr(tree, "_last_sft_masked_tokens", 0.0)),
        "sft/masked_exp_phrase_rows": float(getattr(tree, "_last_sft_masked_rows", 0.0)),
        "retrieval/task_opportunities": float(task_retrieval_opps),
        "retrieval/task_pass_rate": task_retrieval_hits / max(1, task_retrieval_opps) if task_retrieval_opps else 0.0,
        "retrieval/step_opportunities": float(step_retrieval_opps),
        "retrieval/step_pass_rate": step_retrieval_hits / max(1, step_retrieval_opps) if step_retrieval_opps else 0.0,
        "perf/pack_training_rows_seconds": float(pack_seconds),
        "dedup/expanded_rows": float(len(rows)),
        "dedup/packed_input_rows": float(len(batch)),
        "dedup/prepacked_unique_nodes": float(prepacked),
        "webshop_phase/d1_forks": float(depth_fork_counts[1]),
        "webshop_phase/d2_forks": float(depth_fork_counts[2]),
        "webshop_phase/d3_forks": float(depth_fork_counts[3]),
        "webshop_phase/d4_forks": float(depth_fork_counts[4]),
        "webshop_phase/d5_forks": float(depth_fork_counts[5]),
        "webshop_phase/trans_search_results": float(phase_transition_counts["search_results"]),
        "webshop_phase/trans_item_page": float(phase_transition_counts["item_page"]),
        "webshop_phase/trans_backtrack_init": float(phase_transition_counts["backtrack_init"]),
        "webshop_phase/trans_backtrack_results": float(phase_transition_counts["backtrack_results"]),
        "webshop_phase/mean_phases_per_tree_leaf": float(statistics.mean(phases_per_leaf)) if phases_per_leaf else 0.0,
        "webshop_phase/clone_ms_mean": float(statistics.mean(pool.clone_ms_samples)) if pool.clone_ms_samples else 0.0,
        "webshop_phase/valid_action_rate": float(sum(1 for n in tree.nodes.values() if n.valid) / max(1, len(tree.nodes))),
        "webshop_phase/natural_exact_succ": float(statistics.mean(exact_succ_natural)) if exact_succ_natural else 0.0,
        "webshop_phase/tree_exact_succ": float(statistics.mean(exact_succ_tree)) if exact_succ_tree else 0.0,
        "webshop_phase/natural_score_mean": float(statistics.mean(scores_natural)) if scores_natural else 0.0,
        "webshop_phase/tree_score_mean": float(statistics.mean(scores_tree)) if scores_tree else 0.0,
    }
    metrics.update(tree_progress_metrics(tree))
    if sft_enabled:
        _tot_sft_w = sum(float(r.get("sft_weight", 0.0)) for r in rows)
        _tree_sft_w = sum(
            float(r.get("sft_weight", 0.0))
            for r in rows if getattr(tree.nodes[r["node_id"]], "source", "") != "natural"
        )
        metrics["sft/tree_weight_share"] = (_tree_sft_w / _tot_sft_w) if _tot_sft_w > 0 else 0.0
    if cond_enabled:
        metrics.update(
            conditional_rollout_metrics(
                tree,
                [{"question": str(i)} for i in range(len(goal_specs))],
                step,
                pass_counts,
                natural_stats,
                max_trigger_pass=max_trigger_pass,
            )
        )

    if dedup:
        from agent_system.tree.question_batches import prepare_dedup_batch, real_node_loads
        start_dedup = time.perf_counter()
        world_size = int(getattr(actor, "world_size", 1) or 1)
        _arr = config.get("actor_rollout_ref", {}) or {}
        _rollout_cfg = _arr.get("rollout", {}) or {}
        _ref_cfg = _arr.get("ref", {}) or {}
        _algo_cfg = config.get("algorithm", {}) or {}
        _rollout_mb = int(_rollout_cfg.get("log_prob_micro_batch_size_per_gpu", 4) or 4)
        _actor_mb = int(actor_cfg.get("ppo_micro_batch_size_per_gpu", 4) or 4)
        if _algo_cfg.get("use_kl_in_reward", False) or actor_cfg.get("use_kl_loss", False):
            _ref_mb = int(_ref_cfg.get("log_prob_micro_batch_size_per_gpu", _rollout_mb) or _rollout_mb)
        else:
            _ref_mb = _rollout_mb
        _per_gpu_divisor = int(np.lcm.reduce(np.array([_ref_mb, _rollout_mb, _actor_mb, 4])).item())
        batch = prepare_dedup_batch(
            batch,
            tree,
            world_size,
            batching=batching,
            seed=int(config.env.get("seed", 0)) + step,
            expanded_rows=rows if prepacked else None,
            batch_size=int(te_cfg.get("dedup_expanded_batch_size", 256)),
            max_mini_batches=int(te_cfg.get("dedup_max_minibatches", 6)),
            per_gpu_divisor=_per_gpu_divisor,
            consolidate_kd_first_mb=bool(te_cfg.get("consolidate_kd_first_mb", True)),
        )
        metrics["perf/dedup_batch_seconds"] = float(time.perf_counter() - start_dedup)
        metrics.update(
            real_node_loads(
                batch,
                world_size,
                edge_enabled=bool(edge_cfg.get("enable", False)),
                success_sft=sft_enabled,
            )
        )

    tree.metrics = metrics
    collector.last_tree = tree

    trainer_cfg = config.get("trainer", {}) or {}
    default_local_dir = trainer_cfg.get("default_local_dir", None)
    if default_local_dir:
        root = Path(default_local_dir).parent / "tree-private"
        root.mkdir(parents=True, exist_ok=True)
        (root / f"structure-step{step}.json").write_text(
            json.dumps(
                dict(
                    leaves_per_question=dict(leaf_counts),
                    generations_per_question=dict(generation_counts),
                    conditional_natural=cond_enabled,
                    natural_pass_counts=tree.natural_pass_counts,
                    metrics=tree.metrics,
                ),
                indent=2,
            )
        )
        _dump_webshop_trajectories(tree, root / f"webshop-trajs-step{step}.json")

    return batch

