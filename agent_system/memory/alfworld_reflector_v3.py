"""ALFWorld v4 Reflector -- Unified Tree-EDGE two-section Task/Step prompt, current-phase slicing, and strict scope isolation."""
from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Set, Tuple

from agent_system.memory.unified_reflector import (
    assemble_principle,
    format_existing_bank_for_prompt,
    partition_two_section_examples,
    render_unified_reflector_prompt,
    validate_two_section_citations,
)

ALFWORLD_TASK_TYPES = (
    "general",
    "pick_and_place_simple",
    "pick_clean_then_place_in_recep",
    "pick_heat_then_place_in_recep",
    "pick_cool_then_place_in_recep",
    "look_at_obj_in_light",
    "pick_two_obj_and_place",
)

ALFWORLD_STEP_PHASE_SCOPES = ("pick", "process", "place", "any")

# Lossless observation cap (strictly kept at 400 chars).
ALFWORLD_REFLECTOR_OBS_CAP = 400
ALFWORLD_SUMMARY_OBS_CAP = 120

ALFWORLD_UNIFIED_DOMAIN = "ALFWorld household"
ALFWORLD_UNIFIED_STEP_UNIT = "milestone phase"
ALFWORLD_UNIFIED_GENERALIZATION_RULE = (
    "omit object numbers and incidental objects/destinations "
    "(keep required appliances like microwave/sinkbasin/fridge only when needed)."
)
ALFWORLD_UNIFIED_TASK_TYPES_SPEC = (
    "prefer specific: pick_and_place_simple, pick_clean_then_place_in_recep, "
    "pick_heat_then_place_in_recep, pick_cool_then_place_in_recep, "
    "look_at_obj_in_light, pick_two_obj_and_place, general"
)

_ENTITY_NUM_RE = re.compile(r"\b([a-z][a-z_]{1,24})\s+(\d{1,3})\b", re.I)
_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", re.I | re.S)
_XML_WRAPPER_RE = re.compile(r"</?(?:think|action)>", re.I)
_EXAMPLE_CITE_RE = re.compile(
    r"(?:\s*\((?:e\.g\.,?\s*)?(?:examples?|contrasts?)\s+#?\d+(?:\s*(?:,|and|&)\s*#?\d+)*\)|\b(?:in|as\s+in|from|see)\s+(?:examples?|contrasts?)\s+#?\d+(?:\s*(?:,|and|&)\s*#?\d+)*[:,]?\s*)",
    re.I,
)

_KEEP_NUMBER_PREFIXES = frozenset({
    "step", "steps", "turn", "turns", "phase", "phases", "depth", "d",
    "stage", "stages", "tier", "option", "top", "example", "examples",
    "rule", "rules", "item", "items", "object", "objects", "two", "one",
    "put", "take", "find", "pick", "carry", "hold", "place", "collect",
    "need", "only", "after", "before", "within", "first", "second", "third",
    "at", "in", "for", "of", "with", "both", "all", "more", "than", "least",
    "most", "check", "open", "visit", "search", "up", "to", "max", "min",
    "last", "next", "every", "get", "bring", "grab", "move", "heat", "cool",
    "clean", "use", "examine", "deliver", "locate", "require",
    "requires", "requiring", "has", "have", "having", "another", "extra",
    "about", "around", "over", "under", "between", "into", "onto", "from",
})


def strip_alfworld_instance_ids(text: str) -> str:
    """Remove ALFWorld instance IDs like 'microwave 1' -> 'microwave', 'cabinet 12' -> 'cabinet'."""
    if not text:
        return text

    def _repl(m: re.Match) -> str:
        if m.group(1).lower() in _KEEP_NUMBER_PREFIXES:
            return m.group(0)
        return m.group(1)

    return _ENTITY_NUM_RE.sub(_repl, text)


def clean_card_surface_text(text: str) -> str:
    """Strip residual XML wrappers, Example/Contrast citations, and instance IDs in place without dropping the card."""
    if not text:
        return ""
    s = _THINK_BLOCK_RE.sub(" ", str(text))
    s = _XML_WRAPPER_RE.sub("", s)
    s = _EXAMPLE_CITE_RE.sub(" ", s)
    s = strip_alfworld_instance_ids(s)
    return re.sub(r"\s+", " ", s).strip()


def _clean_turn_action(act: str) -> str:
    s = _THINK_BLOCK_RE.sub(" ", str(act or ""))
    s = _XML_WRAPPER_RE.sub("", s)
    return re.sub(r"\s+", " ", s).strip()


def _normalize_task_type(raw: Any) -> str:
    tt = str(raw or "general").strip().lower()
    if tt == "pick_and_place":
        return "pick_and_place_simple"
    return tt


def infer_alfworld_step_phase_scope(
    task_type: str,
    trigger: str = "",
    recommended_action: str = "",
    retrieval_text: str = "",
    explicit_scope: str = "",
    anchor_obs: str = "",
) -> str:
    """Deterministically derive Step `phase_scope` from ground-truth fork milestone first."""
    tt = _normalize_task_type(task_type)
    if tt == "general":
        return "any"

    anc = str(anchor_obs or "").strip()
    if anc.startswith("You pick up "):
        return "pick"
    if any(anc.startswith(p) for p in ("You heat ", "You clean ", "You cool ", "You turn on ")):
        return "process"
    if anc.startswith("You move "):
        return "place" if tt == "pick_two_obj_and_place" else "process"

    exp_s = str(explicit_scope or "").strip().lower()
    if exp_s in ("pick", "process", "place", "any"):
        if exp_s == "place" and tt != "pick_two_obj_and_place":
            return "process"
        return exp_s

    blob = f"{trigger} {retrieval_text}".lower()
    rec_low = str(recommended_action or "").lower()
    if tt == "pick_two_obj_and_place":
        if any(k in blob for k in ("first", "one matching", "already placed", "second", "another")):
            return "place"
        return "pick"
    if tt in ("pick_clean_then_place_in_recep", "pick_heat_then_place_in_recep", "pick_cool_then_place_in_recep"):
        if any(k in blob for k in ("confirmed", "already clean", "already heat", "already cool", "after clean", "after heat", "after cool", "heated", "cleaned", "cooled", "cold", "hot")):
            if not any(u in blob for u in ("unclean", "unheat", "uncool", "not yet")):
                return "process"
        if "move " in rec_low and not any(k in rec_low for k in ("clean ", "heat ", "cool ")):
            return "process"
        return "pick"
    return "pick"


def _is_noop_or_empty_turn(turn: Optional[Dict[str, Any]]) -> bool:
    """Audit Fix #3: only treat true no-ops ('Nothing happens.') or empty actions as collapsible; never collapse state-changing env_executed turns."""
    from agent_system.memory.reflector_material import format_turn_action_for_reflector

    if not isinstance(turn, dict):
        return False
    obs = str(turn.get("observation") or turn.get("obs") or "").strip()
    act = format_turn_action_for_reflector(turn)
    return (obs == "Nothing happens.") or act.startswith("[EMPTY_")


def _render_turns(
    turns: List[Dict[str, Any]],
    *,
    limit: int,
    obs_cap: int = ALFWORLD_REFLECTOR_OBS_CAP,
) -> List[str]:
    """Render turns cleanly while collapsing consecutive no-op/empty runs (keeping the first turn of each run)."""
    from agent_system.memory.reflector_material import clip_observation, format_turn_action_for_reflector

    if not turns:
        return ["  (no steps)"]
    lines: List[str] = []
    i = 0
    n = len(turns)
    emitted = 0
    while i < n and emitted < limit:
        t = turns[i]
        if not _is_noop_or_empty_turn(t):
            act = format_turn_action_for_reflector(t)
            obs, _ = clip_observation((t or {}).get("observation") or (t or {}).get("obs") or "", obs_cap)
            lines.append(f"  Step {i + 1}: {act} -> {obs}")
            emitted += 1
            i += 1
            continue

        j = i
        while j < n and _is_noop_or_empty_turn(turns[j]):
            j += 1
        run_len = j - i
        act = format_turn_action_for_reflector(t)
        obs, _ = clip_observation((t or {}).get("observation") or (t or {}).get("obs") or "", obs_cap)
        lines.append(f"  Step {i + 1}: {act} -> {obs}")
        emitted += 1
        if run_len > 1:
            lines.append(f"  ... [x{run_len - 1} more invalid/no-op steps omitted]")
        i = j

    if i < n:
        lines.append(f"  ... [{n - i} remaining steps truncated]")
    return lines


def _format_added_cards(traj: Dict[str, Any], lookup: Dict[str, Dict[str, Any]]) -> str:
    """Show added card ONLY if present in current bank lookup, else 'none'."""
    added_raw = traj.get("added_experiences") or []
    found = []
    for e in added_raw:
        eid = e if isinstance(e, str) else (e.get("experience_id") if isinstance(e, dict) else "")
        if eid and eid in lookup:
            card = lookup[eid]
            trig = card.get("trigger") or card.get("when_to_apply") or card.get("title") or ""
            rec = card.get("recommended_action") or card.get("principle") or card.get("content") or ""
            found.append(f"{eid}: {trig} -> {rec}")
    return "; ".join(found) if found else "none"


def _fmt_leaf_counts(wins: Optional[int], total: Optional[int]) -> str:
    if wins is not None and total is not None:
        return f"{wins}/{total}"
    return "n/a"


def _slice_phase_turns(
    turns: List[Dict[str, Any]], fork_depth: int
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    cur = [t for t in turns if t.get("depth") is None or int(t.get("depth")) == fork_depth]
    later = [t for t in turns if t.get("depth") is not None and int(t.get("depth")) > fork_depth]
    return cur, later


def _summarize_phase_and_downstream(
    label: str,
    cur_turns: List[Dict[str, Any]],
    later_turns: List[Dict[str, Any]],
    rep_solved: bool,
    wins_str: str,
    val: float,
) -> Tuple[str, str]:
    from agent_system.memory.reflector_material import clip_observation

    last_cur_obs = ""
    if cur_turns:
        last_cur_obs, _ = clip_observation(
            cur_turns[-1].get("observation") or cur_turns[-1].get("obs") or "", ALFWORLD_SUMMARY_OBS_CAP
        )
    if later_turns:
        phase_line = f'  {label}: REACHED next milestone in {len(cur_turns)} steps (receipt: "{last_cur_obs}")'
        max_d = max(int(t.get("depth") or 0) for t in later_turns)
        last_later_obs, _ = clip_observation(
            later_turns[-1].get("observation") or later_turns[-1].get("obs") or "", ALFWORLD_SUMMARY_OBS_CAP
        )
        rep_tag = "solved" if rep_solved else "failed"
        down_line = (
            f'  {label}: +{len(later_turns)} downstream steps (to depth {max_d}) -> rep {rep_tag} '
            f'(last: "{last_later_obs}"); final subtree wins={wins_str}, val={val:.2f}'
        )
    elif rep_solved:
        phase_line = f'  {label}: COMPLETED episode in this phase in {len(cur_turns)} steps (receipt: "{last_cur_obs}")'
        down_line = f"  {label}: episode solved in current phase; final subtree wins={wins_str}, val={val:.2f}"
    else:
        phase_line = f'  {label}: DID NOT reach next milestone ({len(cur_turns)} steps, last: "{last_cur_obs}")'
        down_line = f"  {label}: ended in current phase (rep failed); final subtree wins={wins_str}, val={val:.2f}"
    return phase_line, down_line


def format_alfworld_v3_task_candidate(index: int, traj: Dict[str, Any], lookup: Dict[str, Dict[str, Any]]) -> str:
    """Format a D1 (root=1) Task candidate: denoised whole-episode trajectories, objective outcomes."""
    from agent_system.memory.reflector_material import analyze_paired_fork_material, clip_observation

    mat = analyze_paired_fork_material(traj)
    task = str(traj.get("task") or "")
    task_type = str(traj.get("task_type") or traj.get("data_source") or "general")
    anchor, _ = clip_observation(traj.get("anchor_obs") or traj.get("fork_observation") or "", ALFWORLD_REFLECTOR_OBS_CAP)
    added_str = _format_added_cards(traj, lookup)
    l_cnt = _fmt_leaf_counts(mat["left_exact_wins"], mat["left_total_leaves"])
    r_cnt = _fmt_leaf_counts(mat["right_exact_wins"], mat["right_total_leaves"])
    lrate = mat["left_rate"]
    rrate = mat["right_rate"]
    winner = mat["winner_side"]

    lines = [
        f"### Example {index} [Task Candidate, root=1]",
        f"Task: {task} (task_type={task_type})",
        f"Initial observation: {anchor}",
        f"Added card to Branch B: {added_str}",
        f"Subtree outcomes: Branch A (no-card) wins={l_cnt}, val={lrate:.2f} | Branch B (with-card/alt) wins={r_cnt}, val={rrate:.2f}",
        f"Branch A (no-card) trajectory ({'solved' if winner == 'left' else 'failed'} rep, {len(mat['left_post_turns'])} steps):",
        *_render_turns(mat["left_post_turns"], limit=40),
        f"Branch B (with-card/alt) trajectory ({'solved' if winner == 'right' else 'failed'} rep, {len(mat['right_post_turns'])} steps):",
        *_render_turns(mat["right_post_turns"], limit=40),
    ]
    return "\n".join(lines)


def format_alfworld_v3_step_candidate(index: int, traj: Dict[str, Any], lookup: Dict[str, Dict[str, Any]]) -> str:
    """Format an internal>=2 Step candidate: current-phase slicing + explicit milestone outcome + 1-line downstream summary."""
    from agent_system.memory.reflector_material import analyze_paired_fork_material, clip_observation

    mat = analyze_paired_fork_material(traj)
    task = str(traj.get("task") or "")
    task_type = str(traj.get("task_type") or traj.get("data_source") or "general")
    fd = int(traj.get("fork_depth") or 2)
    anchor, _ = clip_observation(traj.get("anchor_obs") or traj.get("fork_observation") or "", ALFWORLD_REFLECTOR_OBS_CAP)
    phase_scope = infer_alfworld_step_phase_scope(task_type, anchor_obs=anchor)
    added_str = _format_added_cards(traj, lookup)
    l_cnt = _fmt_leaf_counts(mat["left_exact_wins"], mat["left_total_leaves"])
    r_cnt = _fmt_leaf_counts(mat["right_exact_wins"], mat["right_total_leaves"])
    lrate = mat["left_rate"]
    rrate = mat["right_rate"]
    winner = mat["winner_side"]

    pre_turns = mat["pre_turns"][-2:]
    l_cur, l_later = _slice_phase_turns(mat["left_post_turns"], fd)
    r_cur, r_later = _slice_phase_turns(mat["right_post_turns"], fd)

    l_phase_line, l_down_line = _summarize_phase_and_downstream(
        "Branch A (no-card)", l_cur, l_later, winner == "left", l_cnt, lrate
    )
    r_phase_line, r_down_line = _summarize_phase_and_downstream(
        "Branch B (with-card/alt)", r_cur, r_later, winner == "right", r_cnt, rrate
    )

    lines = [
        f"### Example {index} [Step Candidate, internal={fd}, phase_scope={phase_scope}]",
        f"Task: {task} (task_type={task_type})",
    ]
    if pre_turns:
        lines.append("Last 2 steps before fork:")
        lines.extend(_render_turns(pre_turns, limit=2))
    lines.extend([
        f"Fork observation: {anchor}",
        f"Added card to Branch B: {added_str}",
        f"Branch A (no-card) current-phase trajectory ({len(l_cur)} steps):",
        *_render_turns(l_cur, limit=30),
        f"Branch B (with-card/alt) current-phase trajectory ({len(r_cur)} steps):",
        *_render_turns(r_cur, limit=30),
        "Current-phase outcome:",
        l_phase_line,
        r_phase_line,
        "Downstream & final subtree outcome:",
        l_down_line,
        r_down_line,
    ])
    return "\n".join(lines)


def format_alfworld_v3_contrast(index: int, traj: Dict[str, Any], lookup: Dict[str, Dict[str, Any]]) -> str:
    """Dispatch paired fork contrast formatting by fork depth (root=1 -> Task, internal>=2 -> Step)."""
    if int(traj.get("fork_depth") or 1) == 1:
        return format_alfworld_v3_task_candidate(index, traj, lookup)
    return format_alfworld_v3_step_candidate(index, traj, lookup)


def format_alfworld_v3_zero_success(index: int, traj: Dict[str, Any]) -> str:
    task = str(traj.get("task") or "")
    task_type = str(traj.get("task_type") or traj.get("data_source") or "general")
    fail = traj.get("failed_turns") or []
    return (
        f"### Example {index} [Task Candidate, all-failed trace]\n"
        f"Task: {task} (task_type={task_type})\n"
        f"Failed trajectory:\n" + "\n".join(_render_turns(fail, limit=15))
    )


def build_alfworld_v3_analysis_prompt(
    updater,
    failed_trajectories: List[Dict[str, Any]],
    current_experiences: Dict[str, Any],
    next_exp_idx: int,
    *,
    current_step: Optional[int] = None,
    protect_recent_steps: int = 0,
    min_exposures: Optional[int] = None,
) -> str:
    """Build ALFWorld two-section prompt via shared `unified_reflector.py`."""
    lookup = updater._experience_lookup(current_experiences) if hasattr(updater, "_experience_lookup") else {}
    ordered, task_examples, step_examples = partition_two_section_examples(failed_trajectories, max_display=12)

    task_blocks: List[str] = []
    for idx, traj in enumerate(task_examples, start=1):
        if str(traj.get("contrast_source") or "") == "zero_success_failure":
            task_blocks.append(format_alfworld_v3_zero_success(idx, traj))
        else:
            task_blocks.append(format_alfworld_v3_task_candidate(idx, traj, lookup))

    step_blocks: List[str] = []
    step_start = len(task_examples) + 1
    for idx, traj in enumerate(step_examples, start=step_start):
        if str(traj.get("contrast_source") or "") == "zero_success_failure":
            step_blocks.append(format_alfworld_v3_zero_success(idx, traj))
        else:
            step_blocks.append(format_alfworld_v3_step_candidate(idx, traj, lookup))

    examples_block = (
        "## Task Candidates (Episode-Start Forks, root=1)\n"
        + ("\n\n".join(task_blocks) if task_blocks else "(none)")
        + "\n\n## Step Candidates (Milestone Entrance Forks, internal>=2)\n"
        + ("\n\n".join(step_blocks) if step_blocks else "(none)")
    )

    existing_text = format_existing_bank_for_prompt(
        updater,
        current_experiences,
        valid_task_types=ALFWORLD_TASK_TYPES,
        current_step=current_step,
        protect_recent_steps=protect_recent_steps,
        min_exposures=min_exposures,
        include_phase_scope=True,
    )

    max_t = getattr(updater, "max_new_task_experiences", None) or 2
    max_s = getattr(updater, "max_new_step_experiences", None) or 4
    return render_unified_reflector_prompt(
        domain=ALFWORLD_UNIFIED_DOMAIN,
        step_unit=ALFWORLD_UNIFIED_STEP_UNIT,
        generalization_rule=ALFWORLD_UNIFIED_GENERALIZATION_RULE,
        task_types_spec=ALFWORLD_UNIFIED_TASK_TYPES_SPEC,
        max_task=max_t,
        max_step=max_s,
        examples_block=examples_block,
        existing_text=existing_text,
    )


def postprocess_alfworld_v3_experiences(
    raw_experiences: List[Dict[str, Any]],
    failed_trajectories: List[Dict[str, Any]],
    *,
    rejected_out: Optional[List[Dict[str, Any]]] = None,
) -> List[Dict[str, Any]]:
    """Validate schema via `unified_reflector.py`, enforce single-task_type step isolation, clean surface text, and bind phase_scope."""
    ordered, _, _ = partition_two_section_examples(failed_trajectories, max_display=12)
    valid_types = set(ALFWORLD_TASK_TYPES)
    cleaned: List[Dict[str, Any]] = []

    def _reject(prop: Dict[str, Any], reason: str) -> None:
        if isinstance(rejected_out, list):
            rejected_out.append({"proposal": prop, "reason": reason})

    for item in raw_experiences or []:
        if not isinstance(item, dict):
            continue
        etype = str(item.get("experience_type") or "").strip().lower()
        etype = {"t": "task", "s": "step", "task-level": "task", "step-level": "step"}.get(etype, etype)
        if etype not in ("task", "step"):
            _reject(item, "invalid_experience_type")
            continue
        exp = dict(item)
        exp["experience_type"] = etype
        act = str(exp.get("action") or exp.get("operation") or "add").strip().lower()
        exp["action"] = act if act in ("add", "replace") else "add"

        raw_tt = str(exp.get("task_type") or "general").strip().lower()
        explicit_ps = str(exp.get("phase_scope") or "").strip().lower()
        if "@" in raw_tt:
            raw_tt, _ps = raw_tt.split("@", 1)
            explicit_ps = explicit_ps or _ps
        elif ":" in raw_tt:
            raw_tt, _ps = raw_tt.split(":", 1)
            explicit_ps = explicit_ps or _ps
        raw_tt = _normalize_task_type(raw_tt)
        if raw_tt not in valid_types:
            raw_tt = "general"
        exp["task_type"] = raw_tt

        blob = " ".join(
            str(exp.get(k, "")) for k in ("trigger", "recommended_action", "avoid_action", "retrieval_text")
        ).lower()
        if "<search>" in blob or "<answer>" in blob:
            _reject(exp, "cross_domain_xml_tag")
            continue

        for field in ("trigger", "recommended_action", "avoid_action", "retrieval_text"):
            if exp.get(field):
                exp[field] = clean_card_surface_text(str(exp[field]))

        if not exp.get("trigger") or not exp.get("recommended_action"):
            _reject(exp, "empty_trigger_or_action")
            continue

        valid_src, source_traj_uids, cited_trajs, cite_err = validate_two_section_citations(
            exp.get("source_examples"),
            ordered,
            experience_type=etype,
        )
        if cite_err is not None:
            _reject(exp, cite_err)
            continue

        unique_src_tts: Set[str] = set()
        unique_src_ps: Set[str] = set()
        src_anchor = ""
        for src_ex in cited_trajs:
            ex_tt = _normalize_task_type(src_ex.get("task_type") or src_ex.get("data_source") or "")
            if ex_tt in valid_types and ex_tt != "general":
                unique_src_tts.add(ex_tt)
            if int(src_ex.get("fork_depth") or 1) >= 2:
                ex_anchor = str(src_ex.get("anchor_obs") or src_ex.get("fork_observation") or "")
                if not src_anchor:
                    src_anchor = ex_anchor
                if ex_tt in valid_types and ex_tt != "general" and ex_anchor:
                    ex_ps = infer_alfworld_step_phase_scope(
                        ex_tt,
                        trigger="",
                        recommended_action="",
                        retrieval_text="",
                        explicit_scope="",
                        anchor_obs=ex_anchor,
                    )
                    if ex_ps and ex_ps != "any":
                        unique_src_ps.add(ex_ps)

        if etype == "step":
            # Audit Fix #1: reject step cards citing mixed specific task_types or mixed phase_scopes;
            # enforce hard task_type binding when sources are unanimous.
            if len(unique_src_tts) > 1:
                _reject(exp, "mixed_task_types_in_step_sources")
                continue
            if len(unique_src_ps) > 1:
                _reject(exp, "mixed_phase_scopes_in_step_sources")
                continue
            if len(unique_src_tts) == 1:
                src_tt = next(iter(unique_src_tts))
                if raw_tt == "general":
                    raw_tt = src_tt
                    exp["task_type"] = raw_tt
                elif raw_tt != src_tt:
                    _reject(exp, "mismatched_task_type_in_step_sources")
                    continue
            if raw_tt == "general":
                exp.pop("phase_scope", None)
            else:
                ps = infer_alfworld_step_phase_scope(
                    raw_tt,
                    trigger=str(exp.get("trigger") or ""),
                    recommended_action=str(exp.get("recommended_action") or ""),
                    retrieval_text=str(exp.get("retrieval_text") or ""),
                    explicit_scope=explicit_ps,
                    anchor_obs=src_anchor,
                )
                exp["phase_scope"] = ps
        else:
            exp.pop("phase_scope", None)

        exp["principle"] = assemble_principle(
            str(exp.get("recommended_action") or ""),
            str(exp.get("avoid_action") or ""),
        )
        exp["source_examples"] = valid_src
        exp["evidence"] = {
            "positive_gain_count": 0,
            "negative_gain_count": 0,
            "source_examples": valid_src,
            "source_traj_uids": source_traj_uids,
        }
        cleaned.append(exp)
    return cleaned
