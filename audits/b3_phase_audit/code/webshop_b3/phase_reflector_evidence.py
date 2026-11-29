"""Lossless, phase-aware evidence rendering for embodied/shopping Reflectors."""
from __future__ import annotations

import json
from typing import Dict, List


def _json(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def _experiences(items, lookup):
    resolved = []
    if isinstance(items, dict):
        items = list(items.values())
    for item in items or []:
        if isinstance(item, str):
            item = lookup.get(item, {"experience_id": item})
        if not isinstance(item, dict):
            continue
        resolved.append({
            "id": item.get("experience_id", ""),
            "when": item.get("trigger") or item.get("when_to_apply") or item.get("title") or "",
            "do": item.get("recommended_action") or item.get("principle") or item.get("content") or "",
            "avoid": item.get("avoid_action") or "",
        })
    return resolved


def format_phase_example(index: int, traj: Dict, lookup: Dict, *, domain: str) -> str:
    """Keep complete evidence; deduplicate exact repeated observations per example."""
    task = str(traj.get("task") or "")
    scope = str(traj.get("task_type") or traj.get("data_source") or "unknown")
    depth = int(traj.get("fork_depth") or 1)
    source = str(traj.get("contrast_source") or "")
    anchor = str(traj.get("anchor_obs") or traj.get("fork_observation") or "")
    observations = {}

    def obs_ref(value):
        value = str(value or "")
        if value in observations:
            return "[same observation " + observations[value] + "]"
        key = "O" + str(len(observations) + 1)
        observations[value] = key
        return f"[{key}] {value}"

    def render_turns(turns):
        lines = []
        previous_ids = None
        for i, t in enumerate(turns, 1):
            ids = list(t.get("experience_ids") or [])
            if ids != previous_ids:
                if ids or previous_ids is not None:
                    lines.append("  Active experience ids: " + _json(ids))
                    details = (t.get("task_experiences") or []) + (t.get("step_experiences") or [])
                    if details:
                        lines.append("  Active experience content: " + _json(details))
                previous_ids = ids
            lines.append(f"  Step {t.get('step', i)} [D{t.get('depth', '?')}]: {t.get('action') or ''} -> " +
                         obs_ref(t.get("observation") or t.get("obs") or ""))
        return lines or ["  (no recorded turns)"]

    lines = [f"\nExample {index}:", f"Task: {task} (scope={scope})", f"Fork ID: {traj.get('fork_id','')}",
             f"Fork depth: D{depth}"]
    if source == "zero_success_failure":
        lines += ["Evidence: all-failed diagnostic, not a verified successful alternative."]
        if anchor:
            lines.append("Recorded anchor: " + obs_ref(anchor))
        lines.append("Trajectory (complete):")
        lines += render_turns(traj.get("failed_turns") or [])
        return "\n".join(lines) + "\n"

    winner = str(traj.get("winner_side") or "").lower()
    lrate = float(traj.get("left_subtree_rate") or 0.0)
    rrate = float(traj.get("right_subtree_rate") or 0.0)
    terminal_delta = rrate - lrate
    comparison = traj.get("phase_comparison") if isinstance(traj.get("phase_comparison"), dict) else {}
    fallback_criterion = "not_recorded" if domain == "alfworld" and depth >= 2 else "terminal_subtree_value"
    criterion = str(comparison.get("criterion") or fallback_criterion)
    added_resolved = _experiences(traj.get("added_experiences"), lookup)
    has_added = bool(added_resolved or traj.get("right_experience_ids"))
    if not has_added or source == "noexp_fork":
        effect_label = "none (no experience added at this fork)"
    else:
        raw_effect = str(traj.get("effect") or "").strip().lower()
        if criterion == "local_phase":
            effect_label = "helped" if winner == "right" else ("harmed" if winner == "left" else (raw_effect or "neutral"))
        else:
            effect_label = raw_effect or ("helped" if terminal_delta > 0 else ("harmed" if terminal_delta < 0 else "neutral"))

    raw_better = traj.get("success_turns") or []
    raw_worse = traj.get("failed_turns") or []
    common = [t for t in (raw_better or raw_worse) if t.get("depth") is not None and int(t["depth"]) < depth]
    better = [t for t in raw_better if t.get("depth") is None or int(t["depth"]) >= depth]
    worse = [t for t in raw_worse if t.get("depth") is None or int(t["depth"]) >= depth]
    lines += ["Common earlier task experience: " + _json(_experiences(traj.get("common_task_experience"), lookup)),
              "Experiences added to RIGHT at this fork: " + _json(added_resolved)]
    if common:
        lines += ["History before fork:"] + render_turns(common)
    phase_scope = traj.get("phase_scope")
    if not phase_scope and domain == "alfworld":
        if anchor.startswith("You pick up "):
            phase_scope = "pick"
        elif anchor.startswith(("You heat ", "You clean ", "You cool ", "You turn on ")):
            phase_scope = "process"
        elif anchor.startswith("You move "):
            phase_scope = "place"
    if phase_scope:
        lines.append("phase_scope=" + str(phase_scope))
    lines += ["Observation at fork: " + obs_ref(anchor)]
    if traj.get("admissible_actions") is not None:
        lines.append("Admissible actions at fork: " + _json(traj["admissible_actions"]))

    if criterion == "local_phase":
        lines += [
            "Evidence criterion: " + _json(comparison),
            (
                f"Current phase outcome (PRIMARY): "
                f"LEFT completed={comparison.get('left_phase_completed')} ({comparison.get('left_phase_steps')} steps); "
                f"RIGHT completed={comparison.get('right_phase_completed')} ({comparison.get('right_phase_steps')} steps)"
            ),
            f"Better branch under the stated criterion: {winner.upper()}",
            f"Added experience effect (under local_phase): {effect_label}",
            f"Terminal subtree values (supplementary context only; does NOT override local_phase): LEFT terminal subtree value={lrate:.4f}; RIGHT terminal subtree value={rrate:.4f}; terminal_delta={terminal_delta:+.4f}",
        ]
    elif criterion == "not_recorded":
        lines += [
            "Evidence criterion: " + _json({"criterion": "not_recorded"}),
            "Missing local phase metadata: do NOT fabricate local phase win/loss from terminal reward.",
            f"LEFT terminal subtree value={lrate:.4f}; RIGHT terminal subtree value={rrate:.4f}; terminal_delta={terminal_delta:+.4f}",
            f"Better branch under the stated criterion: {winner.upper()}",
            f"Added experience effect: {effect_label}",
        ]
    else:
        lines += [
            "Evidence criterion: " + _json(comparison or {"criterion": criterion}),
            f"LEFT terminal subtree value={lrate:.4f}; RIGHT terminal subtree value={rrate:.4f}; terminal_delta={terminal_delta:+.4f}",
            f"Better branch under the stated criterion: {winner.upper()}",
            f"Added experience effect: {effect_label}",
        ]

    lines += [
        "LEFT first differing action: " + str(traj.get("left_action") or ""),
        "RIGHT first differing action: " + str(traj.get("right_action") or ""),
    ]
    for name, turns in (("Better trajectory (from fork onward)", better), ("Worse trajectory (from fork onward)", worse)):
        if criterion == "local_phase":
            phase = [t for t in turns if int(t.get("depth") or depth) == depth]
            later = [t for t in turns if int(t.get("depth") or depth) > depth]
            lines += [name + " — current phase:"] + render_turns(phase)
            if later:
                lines += ["Later phases (context only; not evidence of the current phase's outcome):"] + render_turns(later)
        else:
            lines += [name + ":"] + render_turns(turns)
    return "\n".join(lines) + "\n"


def validated_source_indices(item: Dict, examples: List[Dict]) -> List[int]:
    """Every cited source must be a real, displayed example; no guessed indices."""
    sources = item.get("source_examples")
    if not isinstance(sources, list) or not sources:
        return []
    if any(type(n) is not int or not 1 <= n <= len(examples) for n in sources):
        return []
    return list(dict.fromkeys(sources))
