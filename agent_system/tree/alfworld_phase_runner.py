"""ALFWorld Phase-Tree counterfactual rollout runner (T079-v2 faithful extension).

Core idea:
  Generalize Search-QA's counterfactual experience tree (Task T across entire
  trajectory + Step S per decision point) to long-horizon ALFWorld (up to 50 steps)
  by treating each physical macro-phase as one logical decision depth:
    - D1 (episode start, Phase 1): Task-level experience T (persists across ENTIRE
          trajectory under D1 Right), find & acquire target object.
    - D2 (1st physical state transition, e.g. `You pick up <target_obj> ...`, Phase 2):
          Step/Phase-level experience S (persists across ENTIRE Phase 2, combined as
          T + S under D1 Right), process at appliance / use lamp / place.
    - D3 (2nd physical state transition, e.g. `You heat|cool|clean ...` or
          non-terminal `You move <target_obj> ...`, Phase 3):
          Step/Phase-level experience S, place processed object / collect 2nd item.
    - D4 (natural 4th phase when present, e.g. `pick_two` 2nd object pickup):
          naturally expands without artificial cap (`max_fork_depth=4`,
          `max_leaves_per_question=16` with symmetric recursive `leaf_quota`).

Invariants preserved 1:1 with Search-QA T079-v2:
  1. Conditional Natural Probing: 4 plain no-experience rollouts per task; trigger
     tree when natural pass_count <= max_trigger_pass (3).
  2. Natural task-adaptive phase count (1, 2, 3, or 4 phases — never artificially
     forced; Phase 1 failure naturally stops at D1).
  3. Target-object milestone guard (prevents picking/dropping irrelevant objects
     from burning phase depth or polluting Step retrieval).
  4. Isolated same-state cloning via torch-free HTTP ALFWorld microservice pool
     (`/clone_session` with `_FREE_LIBS` handle reuse: ~20 ms/clone, 0 VMA leak).
  5. Full-Phase OPSD uniformly across all depths (D1..D4) with weighted KD
     denominator (`per_step_w = 1/m` summing to `1.0` per gated fork).
  6. Full `unique_training_representatives` + `prepare_dedup_batch` +
     `consolidate_kd_first_mb=True` + `tree-private/` audit & trajectory dumps.
  7. 100% Bank-Free evaluation (no experience memory at test time).
"""
from __future__ import annotations

from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from copy import copy as _shallow_copy, deepcopy
from dataclasses import dataclass, field
import json
import os
from pathlib import Path
import re
import statistics
import time
import urllib.request
import zlib
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from verl import DataProto
from agent_system.environments.env_package.alfworld.projection import alfworld_projection
from agent_system.environments.prompts.alfworld import (
    ALFWORLD_TEMPLATE,
    ALFWORLD_TEMPLATE_NO_HIS,
    ALFWORLD_TEMPLATE_NO_HIS_WITH_MEMORY,
    ALFWORLD_TEMPLATE_WITH_MEMORY,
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
# 1. Physical State-Transition Milestone Detector + Target-Object Guard (Q3)
# ---------------------------------------------------------------------------

PICK_MILESTONE_PREFIXES = (
    "You pick up the ",
    "PickupObjectFromReceptacleObject:",
    "PickupEmptyReceptacleObject:",
    "PickupFullReceptacleObject:",
)

PROCESS_MILESTONE_PREFIXES = (
    "You heat the ",
    "You clean the ",
    "You cool the ",
    "You turn on the ",
)

PLACE_MILESTONE_PREFIXES = (
    "You move the ",
    "PutObjectInReceptacleObject:",
    "PutEmptyReceptacleObjectinReceptacle:",
    "PutFullReceptacleObjectInReceptacle:",
)

ALL_MILESTONE_GROUPS = (
    ("pick", PICK_MILESTONE_PREFIXES),
    ("process", PROCESS_MILESTONE_PREFIXES),
    ("place", PLACE_MILESTONE_PREFIXES),
)

_OBJ_EXTRACT_RE = re.compile(
    r"(?:pick up the|move the|put the|heat the|clean the|cool the)\s+([a-zA-Z]+(?:\s+[a-zA-Z]+){0,3})\s+(\d+)",
    re.I,
)
_DEST_RECEP_RE = re.compile(
    r"(?:move the|put the)\s+.+?\s+(?:to|in|on|into|onto)\s+the\s+([a-zA-Z]+(?:\s+[a-zA-Z]+){0,3})\s+\d+",
    re.I,
)
_TURN_ON_RE = re.compile(
    r"turn on the\s+([a-zA-Z]+(?:\s+[a-zA-Z]+){0,3})\s+(\d+)",
    re.I,
)


def _norm_token(s: str) -> str:
    return re.sub(r"[^a-z0-9]", "", (s or "").lower())


def _word_boundary_token_match(tok: str, task_desc: str) -> bool:
    """Strict whole-token match supporting singular/plural inflections and optional
    internal spaces (e.g. 'salt shaker' <-> 'saltshaker'), while rejecting partial
    compound collisions ('knife' != 'butterknife', 'box' != 'tissuebox', 'desk' != 'desklamp').
    """
    if not tok or not task_desc:
        return True
    words = [w for w in re.split(r"[^a-z0-9]+", tok.strip().lower()) if w]
    if not words:
        return True
    task_low = task_desc.lower()
    prefix_pat = r"\s*".join(re.escape(w) for w in words[:-1]) + (r"\s*" if len(words) > 1 else "")
    last = words[-1]
    last_forms = {last, last + "s", last + "es"}
    if last.endswith("fe") and len(last) > 2:
        last_forms.add(last[:-2] + "ves")
    elif last.endswith("f") and len(last) > 2:
        last_forms.add(last[:-1] + "ves")
    elif last.endswith("y") and len(last) > 2:
        last_forms.add(last[:-1] + "ies")
    if last.endswith("ves") and len(last) > 3:
        last_forms.add(last[:-3] + "fe")
        last_forms.add(last[:-3] + "f")
    elif last.endswith("ies") and len(last) > 3:
        last_forms.add(last[:-3] + "y")
    elif last.endswith("es") and len(last) > 3:
        last_forms.add(last[:-2])
    elif last.endswith("s") and len(last) > 2:
        last_forms.add(last[:-1])

    alt = "|".join(sorted((re.escape(f) for f in last_forms if f), key=len, reverse=True))
    pat = rf"(?<![a-z]){prefix_pat}(?:{alt})(?![a-z])"
    if re.search(pat, task_low):
        # Guard against multi-word spaced compound in task_low ('put a butter knife' when tok='knife' or 'desk' in 'desk lamp')
        if len(words) == 1:
            # Ensure matched word is not immediately preceded/followed by compound head/tail in spaced task_low
            # Check all occurrences; accept only if at least one occurrence is standalone (not part of spaced compound)
            task_tokens = [w for w in re.split(r"[^a-z0-9]+", task_low) if w]
            known_compounds = {
                ("butter", "knife"), ("butter", "knives"),
                ("tissue", "box"), ("tissue", "boxes"),
                ("desk", "lamp"), ("desk", "lamps"),
                ("floor", "lamp"), ("floor", "lamps"),
                ("toilet", "paper"), ("paper", "towel"), ("hand", "towel"),
                ("soap", "bar"), ("soap", "bottle"), ("spray", "bottle"), ("wine", "bottle"), ("glass", "bottle"),
                ("dish", "sponge"), ("dining", "table"), ("side", "table"), ("coffee", "table"),
                ("coffee", "machine"), ("garbage", "can"), ("watering", "can"),
            }
            for idx_w, tw in enumerate(task_tokens):
                if tw in last_forms:
                    prev_pair = (task_tokens[idx_w - 1], tw) if idx_w > 0 else None
                    next_pair = (tw, task_tokens[idx_w + 1]) if idx_w + 1 < len(task_tokens) else None
                    if prev_pair not in known_compounds and next_pair not in known_compounds:
                        return True
            return False
        return True
    # Also support compact tok ('saltshaker') against spaced task_desc ('salt shaker')
    if len(words) == 1 and len(last) > 5:
        task_words = [w for w in re.split(r"[^a-z0-9]+", task_low) if w]
        for i in range(len(task_words)):
            joined = ""
            for j in range(i, min(len(task_words), i + 4)):
                joined += task_words[j]
                if j > i and joined in last_forms:
                    return True
    return False


def _token_in_task(tok: str, task_desc: str) -> bool:
    return _word_boundary_token_match(tok, task_desc)


def extract_milestone_object_instance(raw_obs: str) -> str:
    m = _OBJ_EXTRACT_RE.search(raw_obs or "")
    if not m:
        return ""
    return f"{m.group(1).strip().lower()} {m.group(2)}"


def _parse_task_goal_roles(task_desc: str) -> Tuple[str, str]:
    """Extract (target_object_clause, destination_clause) from ALFWorld goal; empty on unrecognized format."""
    task = re.sub(r"^your\s+task\s+is\s+to\s*:\s*", "", (task_desc or "").strip().lower()).rstrip(".")
    match = re.fullmatch(
        r"(?:put|place|find|heat|clean|cool|wash|rinse(?:\s+off)?|chill|warm|look at|examine)\s+"
        r"(?:(?:a|an|some|the|two)\s+)?"
        r"(?:(?:hot|cool|cold|clean|heated|chilled|warm)\s+)?"
        r"(.+?)\s+(?:and|in|on|into|onto|under|with|at)\s+(.+)",
        task,
    )
    if not match:
        return "", ""
    target, destination = match.groups()
    destination = re.sub(r"^put\s+(?:it|them)\s+(?:in|on|into|onto)\s+", "", destination)
    destination = re.sub(r"^(?:a|an|the)\s+", "", destination)
    return target.strip(), destination.strip()


def matches_task_target_receptacle(raw_obs: str, task_desc: str) -> bool:
    if not task_desc:
        return True
    m = _DEST_RECEP_RE.search(raw_obs or "")
    if not m:
        return True
    _, destination = _parse_task_goal_roles(task_desc)
    # Fail-open to whole-task match if goal phrasing does not match the template
    return _word_boundary_token_match(m.group(1), destination if destination else task_desc)


def matches_task_target_object(raw_obs: str, task_desc: str) -> bool:
    """Distinguish target object from destination receptacle, failing open on unrecognized goal phrasing."""
    if not task_desc:
        return True
    m = _OBJ_EXTRACT_RE.search(raw_obs or "")
    if not m:
        return True
    obj = m.group(1).lower().strip()
    if not obj:
        return True
    target, _ = _parse_task_goal_roles(task_desc)
    return _word_boundary_token_match(obj, target if target else task_desc)

def detect_phase_milestone(
    raw_obs: str,
    won: bool,
    *,
    task_desc: str = "",
    task_type: str = "",
    seen_milestone_keys: Tuple[str, ...] = (),
    check_target_object: bool = True,
) -> Optional[str]:
    """Return physical milestone category ('pick'|'process'|'place') if a
    genuine, non-duplicate non-terminal world-state transition occurred, else None.

    Guards (calibrated from Step-1 trajectory forensics):
      1. Non-lamp 'turn on' ignored unless task involves lamp/light.
      2. Picked/processed/placed object must match task target object.
      3. 'place' ('You move ...') is only a real non-terminal forward milestone in
         two-object tasks ('pick_two_obj_and_place') AND when placed on the target
         receptacle; in single-object tasks, placing correctly ends the game (won=True),
         so a non-terminal place means un-processed or wrong receptacle.
      4. Deduplicate per (category, object_instance) along the branch so repeatedly
         picking up and dropping the same object (e.g. mug 1) cannot spawn fake D3/D4 loops.
    """
    if won:
        return None
    text = (raw_obs or "").strip()
    if not text:
        return None
    task_low = (task_desc or "").lower()
    is_pick_two = (task_type == "pick_two_obj_and_place") or bool(re.search(r"\btwo\b", task_low))
    for category, prefixes in ALL_MILESTONE_GROUPS:
        for prefix in prefixes:
            if text.startswith(prefix):
                if prefix == "You turn on the ":
                    if task_low and ("lamp" not in task_low and "light" not in task_low) and task_type != "look_at_obj_in_light":
                        return None
                    # In look_at_obj_in_light, holding the target object when turning on the lamp
                    # immediately wins (won=True). If 'pick' was ALREADY completed earlier yet
                    # won is False, the agent dropped the target object and turned on the lamp empty-handed.
                    if seen_milestone_keys and any(k == "pick" or str(k).startswith("pick:") for k in seen_milestone_keys):
                        return None
                    if task_desc:
                        m_lamp = _TURN_ON_RE.search(text)
                        if m_lamp:
                            _, dest_lamp = _parse_task_goal_roles(task_desc)
                            if not _word_boundary_token_match(m_lamp.group(1), dest_lamp if dest_lamp else task_desc):
                                return None
                elif category == "process" and (task_low or task_type):
                    if prefix == "You heat the ":
                        if task_type and task_type != "pick_heat_then_place_in_recep":
                            return None
                        if task_low and not re.search(r"\b(heat|hot|warm)\b", task_low):
                            return None
                    elif prefix == "You clean the ":
                        if task_type and task_type != "pick_clean_then_place_in_recep":
                            return None
                        if task_low and not re.search(r"\b(clean|wash|rinse)\b", task_low):
                            return None
                    elif prefix == "You cool the ":
                        if task_type and task_type != "pick_cool_then_place_in_recep":
                            return None
                        if task_low and not re.search(r"\b(cool|cold|chill)\b", task_low):
                            return None
                if check_target_object and category in ("pick", "process", "place") and task_desc:
                    if not matches_task_target_object(text, task_desc):
                        return None
                if category == "place":
                    # Only pick_two has a legitimate non-terminal placement milestone (object #1 -> target recep)
                    if task_desc or task_type:
                        if not is_pick_two:
                            return None
                        if task_desc and not matches_task_target_receptacle(text, task_desc):
                            return None
                obj_inst = extract_milestone_object_instance(text)
                if not obj_inst and prefix == "You turn on the ":
                    obj_inst = "lamp"
                mkey = f"{category}:{obj_inst}" if (is_pick_two and obj_inst) else category
                if seen_milestone_keys and mkey in seen_milestone_keys:
                    return None
                return category
    return None


def parse_alfworld_task_type(gamefile: str) -> str:
    """Extract canonical ALFWorld task family from a game.tw-pddl path."""
    if not gamefile:
        return "alfworld_unknown"
    parts = gamefile.replace("\\", "/").split("/")
    for part in reversed(parts):
        for family in (
            "pick_and_place_simple",
            "pick_clean_then_place_in_recep",
            "pick_heat_then_place_in_recep",
            "pick_cool_then_place_in_recep",
            "look_at_obj_in_light",
            "pick_two_obj_and_place",
        ):
            if part.startswith(family):
                return family
    return "alfworld_unknown"


def extract_task_description(initial_obs: str) -> str:
    """Extract the 'Your task is to: ...' sentence from ALFWorld reset obs."""
    marker = "Your task is to:"
    for line in (initial_obs or "").splitlines():
        if marker in line:
            return line.split(marker, 1)[1].strip()
    return (initial_obs or "").strip()[:200]


# ---------------------------------------------------------------------------
# 2. Multi-Port Concurrent HTTP ALFWorld Microservice Pool Client
# ---------------------------------------------------------------------------

class AlfWorldHttpPoolClient:
    """Deterministic qidx-sharded concurrent HTTP keep-alive client with /step_batch support."""

    _QIDX_RE = re.compile(r":q(\d+)(?:$|:)")

    def __init__(self, server_urls: List[str], timeout: float = 30.0):
        import requests
        from requests.adapters import HTTPAdapter

        urls = [u.rstrip("/") for u in (server_urls or []) if u and str(u).strip()]
        if not urls:
            env_urls = os.environ.get("ALFWORLD_SERVER_URLS", "http://127.0.0.1:29801")
            urls = [u.strip().rstrip("/") for u in env_urls.split(",") if u.strip()]
        self.urls = urls
        self.timeout = float(timeout)
        self._active_sessions: Dict[str, str] = {}
        self.clone_ms_samples: List[float] = []
        self._executor = ThreadPoolExecutor(max_workers=min(32, max(4, len(self.urls) * 2)))
        self._sessions: Dict[str, requests.Session] = {}
        self._batch_supported: Dict[str, bool] = {}
        for u in self.urls:
            sess = requests.Session()
            sess.trust_env = False
            sess.headers["Connection"] = "close"
            adapter = HTTPAdapter(pool_connections=16, pool_maxsize=32)
            sess.mount("http://", adapter)
            sess.mount("https://", adapter)
            self._sessions[u] = sess
            self._batch_supported[u] = True

    def _url_for_uid(self, uid: str) -> str:
        # Exact round-robin sharding by qidx when uid has ':q{idx}' (1 question per port at 16 ports!)
        m = self._QIDX_RE.search(uid or "")
        if m:
            idx = int(m.group(1)) % len(self.urls)
        else:
            idx = zlib.crc32((uid or "").encode("utf-8")) % len(self.urls)
        return self.urls[idx]

    def _post(self, url: str, path: str, payload: Dict[str, Any]) -> Dict[str, Any]:
        sess = self._sessions.get(url)
        if sess is not None:
            resp = sess.post(f"{url}{path}", json=payload, timeout=self.timeout)
            resp.raise_for_status()
            return resp.json()
        data = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            f"{url}{path}",
            data=data,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def reset(
        self,
        uid: str,
        *,
        split: str = "train",
        game_idx: int = 0,
        max_steps: int = 50,
        session_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        url = self._url_for_uid(uid)
        res = self._post(
            url,
            "/reset",
            {
                "session_id": session_id,
                "split": split,
                "game_idx": int(game_idx),
                "max_steps": int(max_steps),
            },
        )
        self._active_sessions[res["session_id"]] = url
        return res

    def step(self, session_id: str, action: str) -> Dict[str, Any]:
        url = self._active_sessions[session_id]
        return self._post(url, "/step", {"session_id": session_id, "action": action})

    def _step_port_batch(self, url: str, items: List[Tuple[int, str, str]]) -> List[Tuple[int, Dict[str, Any]]]:
        if len(items) == 1 or not self._batch_supported.get(url, True):
            return [(idx, self._post(url, "/step", {"session_id": sid, "action": act})) for idx, sid, act in items]
        try:
            res = self._post(
                url,
                "/step_batch",
                {"items": [{"session_id": sid, "action": act} for _, sid, act in items]},
            )
            return [(idx, r) for (idx, _, _), r in zip(items, res["results"])]
        except Exception as e:
            if "404" in str(e):
                self._batch_supported[url] = False
                return [(idx, self._post(url, "/step", {"session_id": sid, "action": act})) for idx, sid, act in items]
            raise

    def step_batch(self, pairs: List[Tuple[str, str]]) -> List[Dict[str, Any]]:
        if len(pairs) <= 1:
            return [self.step(sid, act) for sid, act in pairs]
        by_url: Dict[str, List[Tuple[int, str, str]]] = {}
        for idx, (sid, act) in enumerate(pairs):
            u = self._active_sessions[sid]
            by_url.setdefault(u, []).append((idx, sid, act))
        out: List[Optional[Dict[str, Any]]] = [None] * len(pairs)
        futs = [self._executor.submit(self._step_port_batch, u, items) for u, items in by_url.items()]
        for f in futs:
            for idx, r in f.result():
                out[idx] = r
        return out  # type: ignore[return-value]

    def clone_session(
        self,
        parent_session_id: str,
        child_session_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        url = self._active_sessions[parent_session_id]
        res = self._post(
            url,
            "/clone_session",
            {
                "parent_session_id": parent_session_id,
                "child_session_id": child_session_id,
            },
        )
        self._active_sessions[res["child_session_id"]] = url
        if "clone_ms" in res:
            self.clone_ms_samples.append(float(res["clone_ms"]))
        return res

    def close(self, session_id: str) -> None:
        url = self._active_sessions.pop(session_id, None)
        if not url:
            return
        try:
            self._post(url, "/close", {"session_id": session_id})
        except Exception:
            pass

    def close_all(self) -> None:
        sids = list(self._active_sessions.keys())
        if len(sids) > 1:
            futs = [self._executor.submit(self.close, sid) for sid in sids]
            for f in futs:
                try:
                    f.result()
                except Exception:
                    pass
        else:
            for sid in sids:
                self.close(sid)
        for _s in self._sessions.values():
            try:
                _s.close()
            except Exception:
                pass
        self._executor.shutdown(wait=False)


# ---------------------------------------------------------------------------
# 3. ALFWorld Branch State & Prompt / Query Builders
# ---------------------------------------------------------------------------

@dataclass
class AlfWorldBranchState:
    uid: str
    question: str
    data_source: str
    game_index: int
    split: str
    session_id: str
    current_obs: str
    ground_truth: Any = None
    admissible_actions: List[str] = field(default_factory=list)
    history: List[Tuple[str, str]] = field(default_factory=list)
    turns: int = 0
    done: bool = False
    won: bool = False
    task_memory: Dict[str, Any] = field(default_factory=dict)
    last_observation: str = ""
    last_milestone: str = ""
    last_milestone_type: str = ""
    seen_milestone_keys: Tuple[str, ...] = ()
    parent_id: Optional[str] = None
    path: Tuple[str, ...] = ()
    natural_sample_id: Optional[int] = None
    depth: int = 1
    branch: str = "N"
    leaf_quota: int = 16
    active_fork_id: str = ""
    active_phase_root_id: Optional[str] = None
    active_phase_step_idx: int = 0
    active_exp_ids: Tuple[str, ...] = ()
    task_exp_text: str = ""
    active_exp_text: str = ""
    active_teacher_exp_text: str = ""
    active_path_has_T: bool = False

    def clone_metadata(self) -> "AlfWorldBranchState":
        c = _shallow_copy(self)
        c.admissible_actions = list(self.admissible_actions)
        c.history = list(self.history)
        c.task_memory = dict(self.task_memory) if self.task_memory else {}
        return c

def format_alfworld_history(history: List[Tuple[str, str]], history_length: int) -> Tuple[str, int]:
    """Match SimpleMemory.fetch formatting identically."""
    if history_length <= 0 or not history:
        return "", 0
    window = history[-history_length:]
    start_step = len(history) - len(window) + 1
    parts = []
    for offset, (obs, act) in enumerate(window):
        idx = start_step + offset
        parts.append(f"\n[Observation {idx}: '{obs}', Action {idx}: '{act}']")
    return "".join(parts), len(window)


def build_alfworld_prompt(
    state: AlfWorldBranchState,
    *,
    experience_text: str = "",
    history_length: int = 2,
) -> str:
    """Build exact ALFWorld text prompt using verl-agent's official templates."""
    adm = "\n ".join(f"'{s}'" for s in state.admissible_actions if s != "help")
    is_init = (state.turns == 0)
    use_mem = bool((experience_text or "").strip())

    if is_init or history_length <= 0:
        if use_mem:
            return ALFWORLD_TEMPLATE_NO_HIS_WITH_MEMORY.format(
                task_description=state.question,
                retrieved_memories=experience_text.strip(),
                current_step=state.turns + 1,
                current_observation=state.current_obs,
                admissible_actions=adm,
            )
        return ALFWORLD_TEMPLATE_NO_HIS.format(
            current_observation=state.current_obs,
            admissible_actions=adm,
        )

    action_history, valid_len = format_alfworld_history(state.history, history_length)
    if use_mem:
        return ALFWORLD_TEMPLATE_WITH_MEMORY.format(
            task_description=state.question,
            retrieved_experiences=experience_text.strip(),
            step_count=state.turns,
            history_length=valid_len,
            action_history=action_history,
            current_step=state.turns + 1,
            current_observation=state.current_obs,
            admissible_actions=adm,
        )
    return ALFWORLD_TEMPLATE.format(
        task_description=state.question,
        step_count=state.turns,
        history_length=valid_len,
        action_history=action_history,
        current_step=state.turns + 1,
        current_observation=state.current_obs,
        admissible_actions=adm,
    )


def build_alfworld_task_query(state: AlfWorldBranchState) -> str:
    return f"Your task is to: {state.question}"


def infer_alfworld_milestone_phase(obs: str, explicit_type: str = "") -> str:
    et = str(explicit_type or "").strip().lower()
    if et in ("pick", "process", "place"):
        return et
    t = str(obs or "").strip()
    if t.startswith("You pick up "):
        return "pick"
    if any(t.startswith(p) for p in ("You heat ", "You clean ", "You cool ", "You turn on ")):
        return "process"
    if t.startswith("You move "):
        return "place"
    return ""


def build_alfworld_step_scope(state: AlfWorldBranchState) -> str:
    ms = infer_alfworld_milestone_phase(
        state.last_milestone or state.last_observation,
        getattr(state, "last_milestone_type", ""),
    )
    return f"{state.data_source}@{ms}" if ms else state.data_source


def build_alfworld_step_query(state: AlfWorldBranchState) -> str:
    """Clean, empirically verified Phase-2/3/4 retrieval query (100% Top-3 class match)."""
    ev = state.last_milestone or state.last_observation
    return (
        f"Task: {state.question}. "
        f"Event: {ev}. "
        f"Observation: {state.current_obs}."
    )


def _combine_exp_texts(task_text: str, step_text: str) -> str:
    parts = [p.strip() for p in (task_text or "", step_text or "") if p and p.strip()]
    return "\n".join(parts)


def _format_exp_text(memory, payload: Dict[str, Any]) -> str:
    if not payload or not payload.get("experience_ids"):
        return ""
    if memory is not None and hasattr(memory, "format_for_prompt"):
        return str(memory.format_for_prompt(payload) or "").strip()
    lines = []
    for pool in ("task_experiences", "step_experiences", "experiences"):
        for item in payload.get(pool, []) or []:
            trig = item.get("trigger") or ""
            rec = item.get("recommended_action") or ""
            av = item.get("avoid_action") or ""
            lines.append(f"- When {trig}: {rec}" + (f" (Avoid: {av})" if av else ""))
    return "\n".join(lines).strip()


def _extract_game_specs(gen_batch, step: int) -> List[Dict[str, Any]]:
    """Extract deterministic ALFWorld game specs (game_idx, split) for this batch."""
    n = len(gen_batch)
    env_kwargs = None
    if hasattr(gen_batch, "non_tensor_batch") and "env_kwargs" in gen_batch.non_tensor_batch:
        env_kwargs = list(gen_batch.non_tensor_batch["env_kwargs"])
    specs = []
    for i in range(n):
        kw = env_kwargs[i] if (env_kwargs is not None and i < len(env_kwargs)) else {}
        if not isinstance(kw, dict):
            kw = {}
        game_idx = kw.get("game_idx")
        if game_idx is None:
            game_idx = max(0, int(step) - 1) * n + i
        specs.append({
            "game_idx": int(game_idx),
            "split": str(kw.get("split", "train")),
        })
    return specs


def _leaf_reward(won: bool, steps: int, gamma: float) -> float:
    if not won:
        return 0.0
    if gamma >= 1.0:
        return 1.0
    return float(gamma ** max(0, int(steps) - 1))


def _record_leaf(
    tree: TreeRollout,
    last_node_id: str,
    uid: str,
    leaf_id: str,
    reward: float,
    data_source: str,
    source: str,
) -> None:
    path = []
    cursor = last_node_id
    while cursor is not None:
        path.append(cursor)
        cursor = tree.nodes[cursor].parent_id
    tree.leaves.append(
        Leaf(
            uid=uid,
            leaf_id=leaf_id,
            node_ids=tuple(reversed(path)),
            reward=float(reward),
            data_source=data_source,
            source=source,
        )
    )


def _dump_alfworld_trajectories(
    tree: TreeRollout,
    out_path: Path,
    max_natural: int = 32,
    max_tree: int = 96,
) -> None:
    """Save rich human-readable trajectory & milestone diagnostics (balanced natural + tree)."""
    nat_leaves = [l for l in tree.leaves if l.source == "natural"][:max_natural]
    tree_leaves = [l for l in tree.leaves if l.source != "natural"][:max_tree]
    records = []
    for leaf in nat_leaves + tree_leaves:
        turns = []
        for nid in leaf.node_ids:
            n = tree.nodes[nid]
            turns.append({
                "node_id": nid,
                "depth": int(n.depth),
                "branch": n.branch,
                "step": int(getattr(n.state_before, "turns", 0)) + 1,
                "valid": bool(n.valid),
                "action": n.action,
                "parsed_action": str(getattr(n, "parsed_action", "") or ""),
                "executed_env_action": str(getattr(n, "executed_env_action", "") or ""),
                "raw_response": (n.raw_response or "")[:240],
                "obs": (n.observation or "")[:240],
                "exp_ids": list(n.new_experience_ids),
                "path_has_T": bool(n.path_has_T),
            })
        first = tree.nodes[leaf.node_ids[0]] if leaf.node_ids else None
        records.append({
            "uid": leaf.uid,
            "leaf_id": leaf.leaf_id,
            "source": leaf.source,
            "task_type": leaf.data_source,
            "task": first.state_before.question if first else "",
            "reward": float(leaf.reward),
            "num_steps": len(turns),
            "turns": turns,
        })
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(records, ensure_ascii=False, indent=2))


# ---------------------------------------------------------------------------
# 4. Conditional Natural Probing (4 Plain No-Experience Rollouts)
# ---------------------------------------------------------------------------

def run_alfworld_natural_rollouts(
    collector,
    gen_batch,
    actor,
    pool: AlfWorldHttpPoolClient,
    tree: TreeRollout,
    game_specs: List[Dict[str, Any]],
    step: int,
    *,
    n: int = 4,
    max_steps: int = 50,
    history_length: int = 2,
    gamma: float = 1.0,
) -> Tuple[Counter, Dict[str, Any], Dict[str, Dict[str, Any]]]:
    """Run `n` independent no-experience Plain rollouts per task in batched lockstep."""
    active: List[AlfWorldBranchState] = []
    root_meta_by_uid: Dict[str, Dict[str, Any]] = {}

    for qidx, spec in enumerate(game_specs):
        uid = f"s{step}:q{qidx}"
        r0 = pool.reset(uid, split=spec["split"], game_idx=spec["game_idx"], max_steps=max_steps)
        task_desc = extract_task_description(r0["obs"])
        task_type = parse_alfworld_task_type(r0.get("gamefile", ""))
        root_meta_by_uid[uid] = {
            "game_idx": spec["game_idx"],
            "split": spec["split"],
            "task_desc": task_desc,
            "task_type": task_type,
        }
        for sample in range(n):
            if sample == 0:
                sid = r0["session_id"]
                obs0 = r0["obs"]
                adm0 = list(r0["admissible_commands"])
            else:
                cl = pool.clone_session(r0["session_id"])
                sid = cl["child_session_id"]
                obs0 = cl["obs"]
                adm0 = list(cl["admissible_commands"])
            active.append(
                AlfWorldBranchState(
                    uid=uid,
                    question=task_desc,
                    data_source=task_type,
                    game_index=spec["game_idx"],
                    split=spec["split"],
                    session_id=sid,
                    current_obs=obs0,
                    admissible_actions=adm0,
                    last_observation=obs0,
                    natural_sample_id=sample,
                    depth=1,
                    branch="N",
                )
            )

    tokens = 0
    peak = 0
    for step_idx in range(1, max_steps + 1):
        if not active:
            break
        peak = max(peak, len(active))
        decisions: List[DecisionNode] = []
        for state in active:
            node_id = f"{state.uid}:natural:{state.natural_sample_id}:step:{step_idx}"
            raw_prompt = build_alfworld_prompt(
                state, experience_text="", history_length=history_length
            )
            prompt_text = collector._apply_chat_template_to_text_obs(raw_prompt)
            decisions.append(
                DecisionNode(
                    uid=state.uid,
                    node_id=node_id,
                    parent_id=state.parent_id,
                    fork_id="",
                    depth=step_idx,  # Exact turn index so unique_first_action_rate only checks step 1!
                    branch="N",
                    state_before=state.clone_metadata(),
                    new_experience_ids=(),
                    actual_prompt_text=prompt_text,
                    noexp_prompt_text=prompt_text,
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
        batch = DataProto.from_dict(
            tensors=prompt_tensors,
            non_tensors={"raw_prompt_ids": object_array(raw_ids)},
            meta_info=deepcopy(gen_batch.meta_info),
        )
        output = _balanced_generate_sequences(actor, batch)
        responses = collector.tokenizer.batch_decode(
            output.batch["responses"], skip_special_tokens=True
        )
        adm_pools = [node.state_before.admissible_actions for node in decisions]
        parsed_actions, valids = alfworld_projection(list(responses), adm_pools)
        step_results = pool.step_batch([(s.session_id, a) for s, a in zip(active, parsed_actions)])

        next_active: List[AlfWorldBranchState] = []
        for i, (state, node, raw_resp, act, valid, env_res) in enumerate(
            zip(active, decisions, responses, parsed_actions, valids, step_results)
        ):
            obs = str(env_res["obs"])
            adm = list(env_res["admissible_commands"])
            won = bool(env_res["won"])
            done = bool(env_res["done"]) or (step_idx >= max_steps)

            node.raw_response = str(raw_resp or "")
            node.tensors = {
                k: t[i].detach().cpu().clone() for k, t in output.batch.items()
            }
            R = node.tensors["responses"].numel()
            node.actual_prompt_ids = node.tensors["input_ids"][:-R].tolist() if step == 1 else []
            node.response_ids = node.tensors["responses"].tolist()
            node.response_mask = node.tensors["attention_mask"][-R:].tolist()
            node.valid = bool(valid)
            node.parsed_action = str(act or "")
            node.executed_env_action = str(act or "")
            node.action = f"<action>{act}</action>" if node.valid else ""
            node.observation = obs
            node.done = done
            rew = _leaf_reward(won, step_idx, gamma)
            node.terminal_reward = rew if done else None
            tokens += int(sum(node.response_mask))
            tree.nodes[node.node_id] = node

            state.history.append((state.current_obs, act))
            state.turns += 1
            state.current_obs = obs
            state.admissible_actions = adm
            state.last_observation = obs
            state.done = done
            state.won = won
            state.parent_id = node.node_id

            if done:
                pool.close(state.session_id)
                _record_leaf(
                    tree,
                    node.node_id,
                    node.uid,
                    f"{node.uid}:natural:{state.natural_sample_id}:leaf",
                    rew,
                    state.data_source,
                    source="natural",
                )
            else:
                next_active.append(state)
        active = next_active

    pass_counts = Counter(
        l.uid for l in tree.leaves if l.source == "natural" and l.reward > 0.0
    )
    nat_steps = sum(1 for n in tree.nodes.values() if n.source == "natural")
    return pass_counts, {
        "natural_tokens": tokens,
        "natural_search_calls": nat_steps,
        "natural_peak": peak,
    }, root_meta_by_uid


# ---------------------------------------------------------------------------
# 5. Main Entry: ALFWorld Phase-Tree Counterfactual Rollout Loop
# ---------------------------------------------------------------------------

def alfworld_phase_tree_loop(collector, gen_batch, actor, manager):
    """Run Conditional Natural Probing + Natural-Depth Physical Phase-Tree on ALFWorld."""
    config = collector.config
    step = int(gen_batch.meta_info.get("global_step", 0))
    te_cfg = config.env.tree_experience
    actor_cfg = config.actor_rollout_ref.actor

    max_steps = int(config.env.get("max_steps", 50))
    history_length = int(config.env.get("history_length", 2))
    # Natural depth up to 4 phases (2-phase -> <=4 leaves, 3-phase -> <=8, 4-phase pick_two -> <=16)
    max_fork_depth = int(te_cfg.get("max_fork_depth", 4))
    max_leaves = int(te_cfg.get("max_leaves_per_question", 2 ** max_fork_depth))
    if max_leaves <= 0:
        max_leaves = 2 ** max_fork_depth
    allow_noexp_fork = bool(te_cfg.get("allow_noexp_fork", True))
    task_top_k = int(te_cfg.get("task_top_k", 6))
    step_top_k = int(te_cfg.get("step_top_k", 12))
    task_inject_k = int(te_cfg.get("task_inject_k", 1))
    step_inject_k = int(te_cfg.get("step_inject_k", 1))
    semantic_candidate_k = int(te_cfg.get("semantic_candidate_k", max(task_top_k, step_top_k)))
    opsd_max_steps_per_phase = int(te_cfg.get("opsd_max_steps_per_phase", 0))
    opsd_skip_phase1 = bool(te_cfg.get("opsd_skip_phase1", False))
    sft_length_normalize = bool(te_cfg.get("sft_length_normalize", True))
    gamma = float(te_cfg.get("branch_return_gamma", 1.0))

    server_urls = list(te_cfg.get("alfworld_server_urls", []) or [])
    pool = AlfWorldHttpPoolClient(server_urls=server_urls)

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
    )

    memory = getattr(manager, "retrieval_memory", None)
    if memory is not None:
        tree.bank_snapshot = deepcopy(memory.experiences)
    else:
        tree.bank_snapshot = {"task_experiences": [], "step_experiences": []}

    utility_lookup = {
        item["experience_id"]: float(item.get("utility", 0.0) or 0.0)
        for p in ("task_experiences", "step_experiences")
        for item in (tree.bank_snapshot.get(p, []) or [])
        if item.get("experience_id")
    }

    game_specs = _extract_game_specs(gen_batch, step)
    cond_cfg = te_cfg.get("conditional_natural", {})
    cond_enabled = bool(cond_cfg.get("enable", True))
    max_trigger_pass = int(cond_cfg.get("max_trigger_pass", 3))
    natural_n = int(cond_cfg.get("natural_rollouts", 4))
    tree.conditional_natural = cond_enabled

    fork_seq_counter = defaultdict(int)
    node_seq_counter = defaultdict(int)
    leaf_seq_counter = defaultdict(int)
    depth_fork_counts = Counter()
    milestone_counts = Counter()
    phases_per_leaf: List[int] = []
    task_retrieval_opps = 0
    task_retrieval_hits = 0
    step_retrieval_opps = 0
    step_retrieval_hits = 0

    def _next_node_id(uid: str, depth: int, branch: str) -> str:
        node_seq_counter[uid] += 1
        return f"{uid}:d{depth}:{branch}:n{node_seq_counter[uid]}"

    def _retrieve_for_states(states: List[AlfWorldBranchState], is_task: bool) -> List[Dict[str, Any]]:
        if not states or memory is None:
            return [{"experience_ids": [], "task_experiences": [], "step_experiences": []} for _ in states]
        if is_task:
            queries = [build_alfworld_task_query(s) for s in states]
            raw = memory.retrieve_task_experiences_batch(
                queries,
                top_k=task_top_k,
                semantic_candidate_k=max(task_top_k, semantic_candidate_k),
                scope_filter_task_types=[s.data_source for s in states],
            )
            return [
                _choose_single_fork_experience(p, "task_experiences", task_top_k, max_inject=task_inject_k)
                for p in raw
            ]
        queries = [build_alfworld_step_query(s) for s in states]
        raw = memory.retrieve_step_experiences_batch(
            queries,
            top_k=step_top_k,
            semantic_candidate_k=max(step_top_k, semantic_candidate_k),
            scope_filter_task_types=[build_alfworld_step_scope(s) for s in states],
        )
        return [
            _choose_single_fork_experience(p, "step_experiences", step_top_k, max_inject=step_inject_k)
            for p in raw
        ]

    try:
        natural_stats: Dict[str, Any] = {}
        pass_counts: Counter = Counter()

        if cond_enabled:
            pass_counts, natural_stats, _ = run_alfworld_natural_rollouts(
                collector,
                gen_batch,
                actor,
                pool,
                tree,
                game_specs,
                step,
                n=natural_n,
                max_steps=max_steps,
                history_length=history_length,
                gamma=gamma,
            )
            tree.natural_pass_counts = dict(pass_counts)
        else:
            tree.natural_pass_counts = {}

        # Stage 1: Initialize D1 Root States for Triggered Tasks
        root_states: List[AlfWorldBranchState] = []
        for qidx, spec in enumerate(game_specs):
            uid = f"s{step}:q{qidx}"
            if cond_enabled and pass_counts.get(uid, 0) > max_trigger_pass:
                continue
            r0 = pool.reset(uid, split=spec["split"], game_idx=spec["game_idx"], max_steps=max_steps)
            task_desc = extract_task_description(r0["obs"])
            task_type = parse_alfworld_task_type(r0.get("gamefile", ""))
            root_states.append(
                AlfWorldBranchState(
                    uid=uid,
                    question=task_desc,
                    data_source=task_type,
                    game_index=spec["game_idx"],
                    split=spec["split"],
                    session_id=r0["session_id"],
                    current_obs=r0["obs"],
                    admissible_actions=list(r0["admissible_commands"]),
                    last_observation=r0["obs"],
                    depth=1,
                    branch="L",
                    leaf_quota=max_leaves,
                )
            )

        pending_forks: Dict[str, Dict[str, Any]] = {}
        active: List[AlfWorldBranchState] = []

        if root_states:
            d1_payloads = _retrieve_for_states(root_states, is_task=True)
            for root_st, payload in zip(root_states, d1_payloads):
                task_retrieval_opps += 1
                exp_ids = tuple(payload.get("experience_ids", []) or ())
                if exp_ids:
                    task_retrieval_hits += 1
                exp_text = _format_exp_text(memory, payload)
                can_fork = (
                    (bool(exp_ids) or allow_noexp_fork)
                    and max_fork_depth >= 1
                    and root_st.leaf_quota >= 2
                )
                if not can_fork:
                    root_st.active_phase_root_id = None
                    root_st.active_phase_step_idx = 0
                    active.append(root_st)
                    continue

                fork_seq_counter[root_st.uid] += 1
                fork_id = f"{root_st.uid}:f{fork_seq_counter[root_st.uid]}:d1"
                depth_fork_counts[1] += 1

                left_q = root_st.leaf_quota // 2
                right_q = root_st.leaf_quota - left_q

                cl = pool.clone_session(root_st.session_id)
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

                right_st = root_st.clone_metadata()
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

        # Stage 2: Lockstep Batched Stepping + Physical Milestone D2/D3/D4 Forks
        tree_tokens = 0
        tree_peak = 0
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

                raw_noexp = build_alfworld_prompt(
                    state, experience_text="", history_length=history_length
                )
                noexp_prompt = collector._apply_chat_template_to_text_obs(raw_noexp)
                combined_actual_exp = _combine_exp_texts(state.task_exp_text, state.active_exp_text)
                if combined_actual_exp:
                    raw_actual = build_alfworld_prompt(
                        state, experience_text=combined_actual_exp, history_length=history_length
                    )
                    actual_prompt = collector._apply_chat_template_to_text_obs(raw_actual)
                else:
                    actual_prompt = noexp_prompt

                within_kd_cap = (opsd_max_steps_per_phase <= 0) or (p_step_idx < opsd_max_steps_per_phase)
                teacher_prompt = ""
                if (
                    state.branch == "L"
                    and state.active_fork_id
                    and state.active_teacher_exp_text
                    and within_kd_cap
                ):
                    combined_teacher_exp = _combine_exp_texts(
                        state.task_exp_text, state.active_teacher_exp_text
                    )
                    raw_teacher = build_alfworld_prompt(
                        state,
                        experience_text=combined_teacher_exp,
                        history_length=history_length,
                    )
                    teacher_prompt = collector._apply_chat_template_to_text_obs(raw_teacher)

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
                [n.actual_prompt_text for n in decisions], device="cpu"
            )
            raw_ids = [
                ids[mask.bool()].tolist()
                for ids, mask in zip(prompt_tensors["input_ids"], prompt_tensors["attention_mask"])
            ]
            batch = DataProto.from_dict(
                tensors=prompt_tensors,
                non_tensors={"raw_prompt_ids": object_array(raw_ids)},
                meta_info=deepcopy(gen_batch.meta_info),
            )
            output = _balanced_generate_sequences(actor, batch)
            responses = collector.tokenizer.batch_decode(
                output.batch["responses"], skip_special_tokens=True
            )
            adm_pools = [n.state_before.admissible_actions for n in decisions]
            parsed_actions, valids = alfworld_projection(list(responses), adm_pools)
            step_results = pool.step_batch([(s.session_id, a) for s, a in zip(active, parsed_actions)])

            continuing: List[AlfWorldBranchState] = []
            fork_candidates: List[AlfWorldBranchState] = []

            for i, (state, node, raw_resp, act, valid, env_res) in enumerate(
                zip(active, decisions, responses, parsed_actions, valids, step_results)
            ):
                obs = str(env_res["obs"])
                adm = list(env_res["admissible_commands"])
                won = bool(env_res["won"])
                done = bool(env_res["done"]) or (state.turns + 1 >= max_steps)

                node.raw_response = str(raw_resp or "")
                node.tensors = {
                    k: t[i].detach().cpu().clone() for k, t in output.batch.items()
                }
                R = node.tensors["responses"].numel()
                node.actual_prompt_ids = node.tensors["input_ids"][:-R].tolist() if step == 1 else []
                node.response_ids = node.tensors["responses"].tolist()
                node.response_mask = node.tensors["attention_mask"][-R:].tolist()
                node.valid = bool(valid)
                node.parsed_action = str(act or "")
                node.executed_env_action = str(act or "")
                node.action = f"<action>{act}</action>" if node.valid else ""
                node.observation = obs
                node.done = done
                rew = _leaf_reward(won, state.turns + 1, gamma)
                node.terminal_reward = rew if done else None
                tree_tokens += int(sum(node.response_mask))
                tree.nodes[node.node_id] = node

                state.history.append((state.current_obs, act))
                state.turns += 1
                state.current_obs = obs
                state.admissible_actions = adm
                state.last_observation = obs
                state.done = done
                state.won = won
                state.parent_id = node.node_id
                state.active_phase_step_idx += 1

                if done:
                    pool.close(state.session_id)
                    leaf_seq_counter[state.uid] += 1
                    phases_per_leaf.append(state.depth)
                    _record_leaf(
                        tree,
                        node.node_id,
                        node.uid,
                        f"{node.uid}:tree:leaf{leaf_seq_counter[state.uid]}",
                        rew,
                        state.data_source,
                        source="tree",
                    )
                    continue

                ms = detect_phase_milestone(
                    obs,
                    won,
                    task_desc=state.question,
                    task_type=state.data_source,
                    seen_milestone_keys=state.seen_milestone_keys,
                    check_target_object=True,
                )
                if ms is not None:
                    milestone_counts[ms] += 1
                    state.last_milestone = obs.strip()
                    state.last_milestone_type = ms
                    _obj_inst = extract_milestone_object_instance(obs)
                    if not _obj_inst and obs.strip().startswith("You turn on the "):
                        _obj_inst = "lamp"
                    _is_p2 = (state.data_source == "pick_two_obj_and_place") or bool(re.search(r"\btwo\b", (state.question or "").lower()))
                    _mkey = f"{ms}:{_obj_inst}" if (_is_p2 and _obj_inst) else ms
                    state.seen_milestone_keys = state.seen_milestone_keys + (_mkey,)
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
                    continuing.append(state)

            if fork_candidates:
                step_payloads = _retrieve_for_states(fork_candidates, is_task=False)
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
                        continue

                    fork_seq_counter[cand_st.uid] += 1
                    fork_id = f"{cand_st.uid}:f{fork_seq_counter[cand_st.uid]}:d{next_depth}"
                    depth_fork_counts[next_depth] += 1

                    left_q = cand_st.leaf_quota // 2
                    right_q = cand_st.leaf_quota - left_q

                    cl = pool.clone_session(cand_st.session_id)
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

    # ------------------------------------------------------------------
    # Stage 3: Evaluate Forks + Pack + Standard Dedup & MB0 KD Pipeline
    # ------------------------------------------------------------------
    tree.evaluate_forks()
    rows = tree.expanded_rows()

    edge_cfg = actor_cfg.get("edge_distillation", {}) or {}
    if int(edge_cfg.get("path_tier", 2)) == 1:
        for row in rows:
            if tree.nodes[row["node_id"]].path_has_T:
                row["kd_weight"], row["kd_canonical"] = 0.0, False

    sft_enabled = bool((actor_cfg.get("success_sft", {}) or {}).get("enable", False))
    sft_exp_only = bool((actor_cfg.get("success_sft", {}) or {}).get("experience_only", False))
    if sft_enabled and sft_exp_only:
        for row in rows:
            if row["sft_weight"] > 0:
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
        all_success_nodes = {
            r["node_id"]
            for r in rows
            if float(r.get("sft_weight", 0.0)) > 0.0
        }
        batch = pack_training_rows(
            collector, tree, representatives, success_sft=sft_enabled,
            successful_nodes=all_success_nodes,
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
        "alfworld_phase/d1_forks": float(depth_fork_counts[1]),
        "alfworld_phase/d2_forks": float(depth_fork_counts[2]),
        "alfworld_phase/d3_forks": float(depth_fork_counts[3]),
        "alfworld_phase/d4_forks": float(depth_fork_counts[4]),
        "alfworld_phase/milestones_pick": float(milestone_counts["pick"]),
        "alfworld_phase/milestones_process": float(milestone_counts["process"]),
        "alfworld_phase/milestones_place": float(milestone_counts["place"]),
        "alfworld_phase/mean_phases_per_tree_leaf": (
            float(statistics.mean(phases_per_leaf)) if phases_per_leaf else 0.0
        ),
        "alfworld_phase/clone_ms_mean": (
            float(statistics.mean(pool.clone_ms_samples)) if pool.clone_ms_samples else 0.0
        ),
        "alfworld_phase/valid_action_rate": float(sum(1 for n in tree.nodes.values() if n.valid) / max(1, len(tree.nodes))),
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
                [{"question": str(i)} for i in range(len(game_specs))],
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
            batch, tree, world_size,
            batching=batching,
            seed=int(config.env.get("seed", 0)) + step,
            expanded_rows=rows if prepacked else None,
            batch_size=int(te_cfg.get("dedup_expanded_batch_size", 256)),
            max_mini_batches=int(te_cfg.get("dedup_max_minibatches", 6)),
            per_gpu_divisor=_per_gpu_divisor,
            consolidate_kd_first_mb=bool(te_cfg.get("consolidate_kd_first_mb", True)),
        )
        metrics["perf/dedup_batch_seconds"] = float(time.perf_counter() - start_dedup)
        metrics.update(real_node_loads(
            batch, world_size,
            edge_enabled=bool(edge_cfg.get("enable", False)),
            success_sft=sft_enabled,
        ))

    tree.metrics = metrics
    collector.last_tree = tree

    # Always create tree-private/ and persist structure + rich ALFWorld trajectories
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
        _dump_alfworld_trajectories(tree, root / f"alfworld-trajs-step{step}.json")

    return batch
