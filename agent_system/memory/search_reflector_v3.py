"""Search-QA v3 Reflector built on the shared unified_reflector core.

Provides:
- Two-section Task Candidates (root=1) / Step Candidates (internal>=2) input rendering
  with lossless SEARCH_REFLECTOR_OBS_CAP = 2400 and purely structural deduplication
  (stripping <think> monologues, removing 100% duplicate anchor_obs / repeated-turn
  passages, and dropping redundant LEFT/RIGHT first-action lines);
- Unified ~179-word static prompt via `render_unified_reflector_prompt`;
- Hard cross-section citation validation, Search answer-leak filtering, and
  schema normalization aligned with `ExperienceUpdater` and `training.py`.
"""
from __future__ import annotations

import hashlib
import re
from typing import Any, Dict, List, Optional, Sequence

from agent_system.memory.reflector_material import analyze_paired_fork_material
from agent_system.memory.unified_reflector import (
    assemble_principle,
    format_existing_bank_for_prompt,
    partition_two_section_examples,
    render_unified_reflector_prompt,
    validate_two_section_citations,
)

SEARCH_REFLECTOR_OBS_CAP = 2400

SEARCH_TASK_TYPES = (
    "general",
    "direct_retrieval",
    "entity_attribute_lookup",
    "multi_hop_reasoning",
    "comparison",
    "temporal",
    "numeric",
    "list_intersection",
    "source_identification",
    "location_chain",
    "answer_normalization",
)

SEARCH_TASK_TYPES_SPEC = ", ".join(SEARCH_TASK_TYPES)
SEARCH_GENERALIZATION_RULE = (
    "never copy specific people, places, works, organizations, dates, numbers, "
    "or answers; focus on transferable search/reasoning structure."
)

_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", re.I | re.S)
_THINK_OR_ACTION_TAG_RE = re.compile(r"</?(?:think|action)>", re.I)
_EXAMPLE_CITE_RE = re.compile(
    r"(?:\s*\((?:e\.g\.,?\s*)?(?:examples?|contrasts?)\s+#?\d+(?:\s*(?:,|and|&)\s*#?\d+)*\)"
    r"|\b(?:in|as\s+in|from|see)\s+(?:examples?|contrasts?)\s+#?\d+(?:\s*(?:,|and|&)\s*#?\d+)*[:,]?\s*)",
    re.I,
)
_RETRIEVAL_IMPERATIVE_RE = re.compile(
    r"^(?:use|apply)\s+this\s+(?:strategy|rule|experience|guidance)\s+(?:when|for|after|if)\s+",
    re.I,
)

_KIND_ALIASES = {
    "t": "task",
    "s": "step",
    "task-level": "task",
    "step-level": "step",
    "task_experience": "task",
    "step_experience": "step",
}


def strip_search_think_tags(action: Any) -> str:
    """Strip <think>...</think> monologues while preserving clean <search>/<answer>."""
    s = str(action or "")
    s = _THINK_BLOCK_RE.sub(" ", s)
    s = re.sub(r"</?think>", " ", s, flags=re.I)
    return re.sub(r"\s+", " ", s).strip()


def format_search_observation(raw_text: Any, max_chars: int = SEARCH_REFLECTOR_OBS_CAP) -> str:
    """Format Doc 1..N passages with lossless SEARCH_REFLECTOR_OBS_CAP=2400 budgeting."""
    from agent_system.tree.runner import parse_search_observation

    plain, docs, _ = parse_search_observation(raw_text)
    if not docs:
        plain = re.sub(r"\s+", " ", plain).strip()
        return (plain[:max_chars] + "...") if len(plain) > max_chars else plain
    safe_docs = [(t[:120].strip(), re.sub(r"\s+", " ", b).strip()) for t, b in docs]
    full_parts = [
        (f"Doc {i} ({t}): {b}" if t else f"Doc {i}: {b}")
        for i, (t, b) in enumerate(safe_docs, start=1)
    ]
    joined = "\n".join(full_parts)
    if len(joined) <= max_chars:
        return joined
    n_docs = len(safe_docs)
    overhead = sum(len(t) + 18 for t, _ in safe_docs)
    per_body = max(40, (max_chars - overhead) // max(1, n_docs))
    parts = []
    for i, (t, b) in enumerate(safe_docs, start=1):
        clipped = b[:per_body].rstrip() + ("..." if len(b) > per_body else "")
        parts.append(f"Doc {i} ({t}): {clipped}" if t else f"Doc {i}: {clipped}")
    return "\n".join(parts)[:max_chars]


def _resolve_compact_experiences(items: Any, lookup: Dict[str, Dict[str, Any]]) -> List[str]:
    if not items:
        return []
    if isinstance(items, (str, dict)):
        items = [items]
    resolved: List[str] = []
    for item in items:
        if isinstance(item, dict):
            eid = str(item.get("experience_id") or "").strip()
            if lookup is not None and eid and eid not in lookup:
                continue
            ref = lookup.get(eid) if (lookup is not None and eid) else item
            trig = str(ref.get("trigger") or ref.get("when_to_apply") or ref.get("title") or "").strip()
            rec = str(ref.get("recommended_action") or ref.get("principle") or "").strip()
            eid_label = eid or "?"
            resolved.append(f"[{eid_label}] {trig} -> {rec}" if (trig or rec) else f"[{eid_label}]")
        elif isinstance(item, str) and item.strip():
            eid = item.strip()
            if lookup is not None and eid not in lookup:
                continue
            ref = lookup.get(eid) if lookup is not None else None
            if ref:
                trig = str(ref.get("trigger") or ref.get("when_to_apply") or ref.get("title") or "").strip()
                rec = str(ref.get("recommended_action") or ref.get("principle") or "").strip()
                resolved.append(f"[{eid}] {trig} -> {rec}" if (trig or rec) else f"[{eid}]")
            else:
                resolved.append(f"[{eid}]")
    return resolved


def _obs_signature(obs_text: str) -> str:
    return hashlib.md5(obs_text.encode("utf-8")).hexdigest()


def format_search_v3_example(
    display_id: int,
    traj: Dict[str, Any],
    lookup: Dict[str, Dict[str, Any]],
    *,
    obs_cap: int = SEARCH_REFLECTOR_OBS_CAP,
) -> str:
    """Format one Search-QA fork contrast cleanly with lossless 2400-char passages
    and structural deduplication (no repeated anchor_obs, no redundant first-action lines,
    no <think> monologues)."""
    traj = traj or {}
    if not traj.get("fork_id"):
        pair = traj.get("paired_rollout") or {}
        with_exp = pair.get("with_experience") or {}
        without_exp = pair.get("without_experience") or {}
        ctx = format_search_observation(traj.get("anchor_obs") or "", max_chars=obs_cap)
        lines = [
            f"Example {display_id}:",
            f"Question: {traj.get('task', '')}",
        ]
        if ctx:
            lines.append(f"Context:\n  {ctx}")
        injected = _resolve_compact_experiences(with_exp.get("experience_ids"), lookup)
        if injected:
            lines.append("Injected experience(s): " + " | ".join(injected))
        lines.append(
            f"Rollout WITH experience (score={with_exp.get('score', '')}): "
            f"{strip_search_think_tags(with_exp.get('action', ''))}"
        )
        lines.append(
            f"Rollout WITHOUT experience (score={without_exp.get('score', '')}): "
            f"{strip_search_think_tags(without_exp.get('action', ''))}"
        )
        return "\n".join(lines) + "\n"

    fork_depth = int(traj.get("fork_depth") or 1)
    pair = traj.get("paired_rollout") or {}
    wo_dict = pair.get("without_experience") or {}
    wi_dict = pair.get("with_experience") or {}
    mat = analyze_paired_fork_material(traj)
    winner_side = mat["winner_side"]  # "left" or "right"

    # Fixed branch orientation across all 3 domains:
    # Branch A = no-card (LEFT), Branch B = with-card/alt (RIGHT).
    branch_a_dict = wo_dict
    branch_b_dict = wi_dict
    right_branch_label = "Branch B"
    a_rank_tag = "higher-return" if winner_side == "left" else "lower-return"
    b_rank_tag = "higher-return" if winner_side == "right" else "lower-return"
    a_turns = (traj.get("success_turns") or []) if winner_side == "left" else (traj.get("failed_turns") or [])
    b_turns = (traj.get("success_turns") or []) if winner_side == "right" else (traj.get("failed_turns") or [])

    def _branch_header(label: str, rank_tag: str, sd: Dict[str, Any]) -> str:
        succ = sd.get("success_leaves", sd.get("successes"))
        tot = sd.get("total")
        rv = sd.get("recursive_value", sd.get("score"))
        rv_str = f"{float(rv):.4f}" if rv is not None else "n/a"
        succ_str = f"{succ}/{tot}" if succ is not None else f"n/a/{tot}"
        return f"{label} ({rank_tag}, leaf_win={succ_str}, val={rv_str}):"

    lines = [
        f"Example {display_id}:",
        f"Question: {traj.get('task', '')}",
    ]

    common_exps = _resolve_compact_experiences(traj.get("common_task_experience"), lookup)
    if common_exps:
        lines.append("Shared prior task experience: " + " | ".join(common_exps))

    added_exps = _resolve_compact_experiences(
        traj.get("added_experiences") or wi_dict.get("experience_ids"), lookup
    )
    if added_exps:
        lines.append(f"Injected on {right_branch_label}: " + " | ".join(added_exps))

    if mat.get("both_sides_have_wins"):
        lines.append(
            f"Outcome note: both branches have winning leaves "
            f"({mat['left_exact_wins']}/{mat['left_total_leaves']} vs "
            f"{mat['right_exact_wins']}/{mat['right_total_leaves']})."
        )

    seen_obs: Dict[str, str] = {}

    if fork_depth >= 2:
        raw_history = traj.get("search_history") or []
        last_hist_obs_raw = ""
        if raw_history:
            lines.append("Pre-fork history:")
            for ti, h in enumerate(raw_history, start=1):
                if isinstance(h, (list, tuple)) and len(h) >= 2:
                    h_act = strip_search_think_tags(h[0])
                    h_obs_raw = str(h[1] or "")
                elif isinstance(h, dict):
                    h_act = strip_search_think_tags(h.get("action") or "")
                    h_obs_raw = str(h.get("observation") or "")
                else:
                    h_act = ""
                    h_obs_raw = str(h or "")
                last_hist_obs_raw = h_obs_raw
                h_obs = format_search_observation(h_obs_raw, max_chars=obs_cap)
                fork_tag = " [fork state]" if ti == len(raw_history) else ""
                if h_obs:
                    sig = _obs_signature(h_obs)
                    if sig in seen_obs:
                        lines.append(f"  T{ti}{fork_tag}: {h_act} -> [same passages as {seen_obs[sig]}]")
                    else:
                        seen_obs[sig] = f"T{ti}"
                        lines.append(f"  T{ti}{fork_tag}: {h_act}")
                        lines.append(f"    Passages: {h_obs}")
                else:
                    lines.append(f"  T{ti}{fork_tag}: {h_act}")

        anchor_raw = str(traj.get("anchor_obs") or "")
        if anchor_raw and anchor_raw != last_hist_obs_raw:
            a_obs = format_search_observation(anchor_raw, max_chars=obs_cap)
            if a_obs:
                sig = _obs_signature(a_obs)
                if sig not in seen_obs:
                    seen_obs[sig] = "fork state"
                    lines.append(f"Fork state passages:\n  {a_obs}")

    def _format_post_fork_turns(turns: Sequence[Dict[str, Any]], branch_prefix: str) -> List[str]:
        out_lines: List[str] = []
        branch_seen = dict(seen_obs)
        for t in (turns or []):
            if not isinstance(t, dict):
                continue
            d = int(t.get("depth") or fork_depth)
            if d < fork_depth:
                continue
            act = strip_search_think_tags(t.get("action") or "")
            obs_raw = str(t.get("observation") or "")
            if obs_raw.strip():
                obs = format_search_observation(obs_raw, max_chars=obs_cap)
                if obs:
                    sig = _obs_signature(obs)
                    if sig in branch_seen:
                        out_lines.append(f"  T{d}: {act} -> [same passages as {branch_seen[sig]}]")
                    else:
                        branch_seen[sig] = f"{branch_prefix}.T{d}"
                        out_lines.append(f"  T{d}: {act}")
                        out_lines.append(f"    Passages: {obs}")
                else:
                    out_lines.append(f"  T{d}: {act}")
            else:
                out_lines.append(f"  T{d}: {act}")
        return out_lines

    lines.append(_branch_header("Branch A", f"no-card, {a_rank_tag}", branch_a_dict))
    lines.extend(_format_post_fork_turns(a_turns, "A"))
    lines.append(_branch_header("Branch B", f"with-card/alt, {b_rank_tag}", branch_b_dict))
    lines.extend(_format_post_fork_turns(b_turns, "B"))
    return "\n".join(lines) + "\n"


def _build_bank_lookup(current_experiences: Optional[Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    lookup: Dict[str, Dict[str, Any]] = {}
    for pool in ("task_experiences", "step_experiences"):
        for exp in (current_experiences or {}).get(pool, []) or []:
            if isinstance(exp, dict) and exp.get("experience_id"):
                lookup[str(exp["experience_id"])] = exp
    return lookup


def build_search_v3_analysis_prompt(
    updater: Any,
    displayed_trajectories: Sequence[Dict[str, Any]],
    current_experiences: Optional[Dict[str, Any]],
    next_exp_idx: int,
    *,
    current_step: Optional[int] = None,
    protect_recent_steps: int = 0,
    min_exposures: Optional[int] = None,
) -> str:
    """Build the unified two-section Search-QA Reflector prompt with lossless 2400-char passages."""
    del next_exp_idx  # unused; IDs are assigned deterministically by ExperienceMemory on upsert
    _, task_trajs, step_trajs = partition_two_section_examples(
        displayed_trajectories, max_display=12
    )
    lookup = _build_bank_lookup(current_experiences)

    max_task = getattr(updater, "max_new_task_experiences", None)
    max_step = getattr(updater, "max_new_step_experiences", None)
    default_max = int(getattr(updater, "max_new_experiences_per_update", 6) or 6)
    max_task = int(max_task) if max_task is not None else min(2, default_max)
    max_step = int(max_step) if max_step is not None else min(4, default_max)

    task_blocks = [
        format_search_v3_example(i, t, lookup, obs_cap=SEARCH_REFLECTOR_OBS_CAP)
        for i, t in enumerate(task_trajs, start=1)
    ]
    step_start_id = len(task_trajs) + 1
    step_blocks = [
        format_search_v3_example(step_start_id + i, t, lookup, obs_cap=SEARCH_REFLECTOR_OBS_CAP)
        for i, t in enumerate(step_trajs)
    ]

    existing_text = format_existing_bank_for_prompt(
        updater,
        current_experiences,
        valid_task_types=SEARCH_TASK_TYPES,
        current_step=current_step,
        protect_recent_steps=protect_recent_steps,
        min_exposures=min_exposures,
        include_phase_scope=False,
    )

    def _render(t_list: List[str], s_list: List[str], ex_text: str) -> str:
        t_body = "\n".join(t_list) if t_list else "(none)\n"
        s_body = "\n".join(s_list) if s_list else "(none)\n"
        examples_block = (
            "## Task Candidates (Initial Question Forks, root=1)\n"
            + t_body
            + "\n## Step Candidates (Mid-Search Forks, internal>=2)\n"
            + s_body
        )
        return render_unified_reflector_prompt(
            domain="Search-QA",
            step_unit="search step",
            generalization_rule=SEARCH_GENERALIZATION_RULE,
            task_types_spec=SEARCH_TASK_TYPES_SPEC,
            max_task=max_task,
            max_step=max_step,
            examples_block=examples_block,
            existing_text=ex_text,
        )

    prompt = _render(task_blocks, step_blocks, existing_text)
    if len(prompt) > 180000:
        ex_lines = existing_text.splitlines()
        if len(ex_lines) > 40:
            trimmed_ex = "\n".join(ex_lines[-40:]) + f"\n... ({len(ex_lines) - 40} earlier entries omitted)"
            prompt = _render(task_blocks, step_blocks, trimmed_ex)
            existing_text = trimmed_ex
    t_trim, s_trim = list(task_blocks), list(step_blocks)
    while len(prompt) > 180000 and (len(t_trim) + len(s_trim)) > 1:
        if len(s_trim) >= len(t_trim) and s_trim:
            s_trim.pop()
        elif t_trim:
            t_trim.pop()
        prompt = _render(t_trim, s_trim, existing_text)
    if len(prompt) > 180000:
        raise ValueError("Search v3 Reflector prompt exceeds 180000 characters")
    if updater is not None:
        updater.last_prompt_chars = len(prompt)
    return prompt


def _collect_winning_answers(
    updater: Any,
    ordered_trajs: Sequence[Dict[str, Any]],
) -> tuple[Dict[int, set], set]:
    """Collect checkable winning-trajectory answers per 1-based example index."""
    extract_fn = getattr(updater, "_extract_answer", None)
    checkable_fn = getattr(updater, "_is_checkable_leak_answer", None)
    if extract_fn is None or checkable_fn is None:
        from agent_system.memory.experience_updater import ExperienceUpdater

        extract_fn = extract_fn or ExperienceUpdater._extract_answer
        checkable_fn = checkable_fn or ExperienceUpdater._is_checkable_leak_answer

    answers_by_example: Dict[int, set] = {}
    all_answers: set = set()
    for idx_1, traj in enumerate(ordered_trajs, start=1):
        ex_answers: set = set()
        pair = traj.get("paired_rollout") or {}
        winner_side = str(traj.get("winner_side") or "").strip().lower()
        if winner_side == "right":
            sides = ("with_experience",)
        elif winner_side == "left":
            sides = ("without_experience",)
        else:
            sides = ("with_experience", "without_experience")
        for side in sides:
            ans = extract_fn((pair.get(side) or {}).get("action", ""))
            if checkable_fn(ans):
                ex_answers.add(ans.lower())
        for t in traj.get("success_turns") or []:
            if not isinstance(t, dict):
                continue
            ans = extract_fn(t.get("action", "") or "")
            if checkable_fn(ans):
                ex_answers.add(ans.lower())
        answers_by_example[idx_1] = ex_answers
        all_answers.update(ex_answers)
    return answers_by_example, all_answers


def postprocess_search_v3_experiences(
    updater: Any,
    raw_experiences: Sequence[Dict[str, Any]],
    displayed_trajectories: Sequence[Dict[str, Any]],
    *,
    rejected_out: Optional[List[Dict[str, Any]]] = None,
) -> List[Dict[str, Any]]:
    """Validate and normalize Search-QA v3 Reflector proposals.

    Enforces:
    - strict integer `source_examples` + hard cross-section citation lock
      (`task` -> Task Candidates only, `step` -> Step Candidates only);
    - Search winning-answer verbatim leak filter (reusing `ExperienceUpdater` helpers);
    - clean surface text, `task_type` in `SEARCH_TASK_TYPES`, declarative `retrieval_text`,
      and `assemble_principle(recommended_action, avoid_action)`.
    """
    ordered_trajs, _, _ = partition_two_section_examples(displayed_trajectories, max_display=12)
    answers_by_example, all_answers = _collect_winning_answers(updater, ordered_trajs)

    if updater is not None:
        updater.last_answer_leak_dropped = 0
        updater.last_invalid_fork_type_dropped = 0

    kept: List[Dict[str, Any]] = []
    for raw_item in (raw_experiences or []):
        if not isinstance(raw_item, dict):
            continue
        exp = dict(raw_item)

        kind = str(exp.get("experience_type") or "").strip().lower()
        kind = _KIND_ALIASES.get(kind, kind)
        exp["experience_type"] = kind
        if kind not in ("task", "step"):
            if isinstance(rejected_out, list):
                rejected_out.append({"proposal": exp, "reason": "invalid_experience_type"})
            continue

        valid_src, source_traj_uids, _, cite_err = validate_two_section_citations(
            exp.get("source_examples"),
            ordered_trajs,
            experience_type=kind,
        )
        if cite_err is not None:
            if isinstance(rejected_out, list):
                rejected_out.append({"proposal": exp, "reason": cite_err})
            continue

        # Answer-leak check against winning answers of cited examples
        combined_text = (
            " ".join(
                str(exp.get(k, "")) for k in ("trigger", "recommended_action", "avoid_action", "retrieval_text")
            )
            + " "
            + " ".join(str(c) for c in (exp.get("state_cues") or []))
        ).lower()
        check_answers = (
            set().union(*(answers_by_example[ni] for ni in valid_src if ni in answers_by_example))
            if valid_src
            else all_answers
        )
        leaked = next(
            (a for a in check_answers if re.search(rf"(?<![a-z0-9]){re.escape(a)}(?![a-z0-9])", combined_text)),
            None,
        )
        if leaked is not None:
            if updater is not None:
                updater.last_answer_leak_dropped = int(getattr(updater, "last_answer_leak_dropped", 0)) + 1
            if isinstance(rejected_out, list):
                rejected_out.append({"proposal": exp, "reason": f"answer_leak:{leaked}"})
            continue

        # Clean surface text fields
        for fld in ("trigger", "recommended_action", "avoid_action", "retrieval_text"):
            if exp.get(fld) is not None:
                s = _THINK_BLOCK_RE.sub(" ", str(exp[fld]))
                s = _THINK_OR_ACTION_TAG_RE.sub("", s)
                s = _EXAMPLE_CITE_RE.sub(" ", s)
                exp[fld] = re.sub(r"\s+", " ", s).strip()
        if exp.get("avoid_action") is None:
            exp["avoid_action"] = ""

        if not exp.get("trigger") or not exp.get("recommended_action"):
            if isinstance(rejected_out, list):
                rejected_out.append({"proposal": exp, "reason": "missing_trigger_or_action"})
            continue

        # Validate task_type against SEARCH_TASK_TYPES
        tt = str(exp.get("task_type") or "").strip().lower()
        exp["task_type"] = tt if tt in SEARCH_TASK_TYPES else "general"

        # Normalize declarative retrieval_text
        rt = str(exp.get("retrieval_text") or exp.get("trigger") or "").strip()
        rt = _RETRIEVAL_IMPERATIVE_RE.sub("", rt).strip()
        if rt:
            exp["retrieval_text"] = rt[0].upper() + rt[1:]
        else:
            exp["retrieval_text"] = exp["trigger"]

        # Action / replaces_id normalization
        raw_action = str(exp.get("action") or "add").strip().lower()
        exp["action"] = "replace" if raw_action == "replace" else "add"
        raw_replaces = exp.get("replaces_id")
        if exp["action"] == "replace" and isinstance(raw_replaces, str) and raw_replaces.strip():
            exp["replaces_id"] = raw_replaces.strip()
        else:
            exp["action"] = "add"
            exp["replaces_id"] = None

        # Populate downstream ExperienceMemory / training.py fields cleanly
        exp["title"] = exp["trigger"]
        exp["when_to_apply"] = exp["trigger"]
        exp["principle"] = assemble_principle(exp["recommended_action"], exp["avoid_action"])
        exp["retrieval_obs"] = exp["retrieval_text"]
        exp["evidence"] = {
            "positive_gain_count": 0,
            "negative_gain_count": 0,
            "source_traj_uids": source_traj_uids,
            "source_examples": valid_src,
            "last_updated_step": None,
        }
        exp.pop("source_examples", None)
        kept.append(exp)

    if updater is not None and int(getattr(updater, "last_answer_leak_dropped", 0)):
        print(
            f"[ExperienceUpdater] dropped {updater.last_answer_leak_dropped} "
            "experiences that copied an example answer",
            flush=True,
        )
    return kept
