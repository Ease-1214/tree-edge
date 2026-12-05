"""Unified Tree-EDGE Reflector core shared across ALFWorld, WebShop, and Search-QA.

Provides:
1. One ~175-word static prompt template (`UNIFIED_REFLECTOR_PROMPT_TEMPLATE`) aligned
   with EDGE simplicity and CoSAC two-section Task/Step synthesis;
2. Single-source-of-truth two-section ordering (`partition_two_section_examples`) so
   prompt example numbering and postprocess `source_examples` resolution never drift;
3. Shared Existing Bank formatting (`format_existing_bank_for_prompt`) synchronized
   with `updater.format_utility_for_prompt`;
4. Shared `assemble_principle` (preventing "Avoid Do not ..." double negatives) and
   `validate_two_section_citations` (strict integer indices + hard cross-section rejection).
"""
from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Sequence, Tuple

from agent_system.memory.reflector_material import parse_strict_example_index

UNIFIED_REFLECTOR_PROMPT_TEMPLATE = """You maintain an experience bank for a {domain} agent.
Compare Branch A and Branch B's actions and outcomes at each fork. Propose an experience only for reusable cross-task decisions; if incidental or noisy, return `{{"experiences": []}}`.

Rules:
1. Generalize: {generalization_rule}
2. Keep each card concise and single-focus (1-2 short sentences).
3. `task` cards MUST cite only `Task Candidates` and give an episode plan from the initial goal (even if the decisive difference occurs later); `step` cards MUST cite only `Step Candidates` and guide only the current {step_unit} (ignore purely later-stage differences).
4. Use `add` for distinct rules; `replace` ONLY sharpens a negative-utility (`u < 0`) card in the same pool and scope (never overwrite protected/new/positive cards).
5. Return ONLY JSON `{{"experiences": [...]}}`: `action`, `replaces_id`, `experience_type` ("task"|"step"), `task_type` ({task_types_spec}), `trigger`, `recommended_action`, `avoid_action`, `retrieval_text` (declarative goal pattern or {step_unit} state), `source_examples` (integer list, e.g. [1]).

Budget: 0-{max_task} task, 0-{max_step} step (independent).

{examples_block}

## Existing Bank
{existing_text}
"""

_AVOID_LEAD_RE = re.compile(r"^(?:avoid|do\s+not|don['’]t|never)\b", re.I)


def is_task_level_example(traj: Optional[Dict[str, Any]]) -> bool:
    """Return True iff `traj` belongs in `Task Candidates` (root=1, including D1 failure-only)."""
    if not isinstance(traj, dict):
        return True
    try:
        depth = int(traj.get("fork_depth") or 1)
    except (TypeError, ValueError):
        depth = 1
    return depth <= 1


def partition_two_section_examples(
    trajectories: Optional[Sequence[Dict[str, Any]]],
    *,
    max_display: Optional[int] = None,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Deterministically partition displayed examples into Task (root=1) then Step (internal>=2).

    Returns `(ordered_examples, task_examples, step_examples)` where
    `ordered_examples == task_examples + step_examples`.
    1-based indices `1..len(task_examples)` are Task Candidates, and
    `len(task_examples)+1..len(ordered_examples)` are Step Candidates.
    """
    items = [t for t in (trajectories or []) if isinstance(t, dict)]
    if max_display is not None and max_display > 0:
        items = items[: int(max_display)]
    task_examples = [t for t in items if is_task_level_example(t)]
    step_examples = [t for t in items if not is_task_level_example(t)]
    ordered = task_examples + step_examples
    return ordered, task_examples, step_examples


def render_unified_reflector_prompt(
    *,
    domain: str,
    step_unit: str,
    generalization_rule: str,
    task_types_spec: str,
    max_task: int,
    max_step: int,
    examples_block: str,
    existing_text: str,
) -> str:
    """Render the shared ~175-word unified Reflector prompt."""
    return UNIFIED_REFLECTOR_PROMPT_TEMPLATE.format(
        domain=domain,
        step_unit=step_unit,
        generalization_rule=generalization_rule,
        task_types_spec=task_types_spec,
        max_task=int(max_task),
        max_step=int(max_step),
        examples_block=examples_block,
        existing_text=existing_text,
    )


def format_existing_bank_for_prompt(
    updater: Any,
    current_experiences: Optional[Dict[str, Any]],
    *,
    valid_task_types: Optional[Sequence[str]] = None,
    current_step: Optional[int] = None,
    protect_recent_steps: int = 0,
    min_exposures: Optional[int] = None,
    include_phase_scope: bool = False,
) -> str:
    """Format existing task/step bank entries uniformly using `updater.format_utility_for_prompt`."""
    valid_set = {str(x).strip().lower() for x in (valid_task_types or ())}
    lines: List[str] = []
    for pool_name, pool_tag in (("task_experiences", "task"), ("step_experiences", "step")):
        for exp in (current_experiences or {}).get(pool_name, []) or []:
            if not isinstance(exp, dict):
                continue
            eid = str(exp.get("experience_id") or "unknown-id")
            if hasattr(updater, "format_utility_for_prompt"):
                u_str = updater.format_utility_for_prompt(
                    exp,
                    current_step=current_step,
                    protect_recent_steps=protect_recent_steps,
                    min_exposures=min_exposures,
                )
            else:
                u_val = float(exp.get("utility", 0.0) or 0.0)
                u_str = f"u={u_val:+.3f}" if abs(u_val) >= 0.005 else "u=0.000"
            tt = str(exp.get("task_type") or "general").strip().lower()
            if tt == "pick_and_place":
                tt = "pick_and_place_simple"
            if valid_set and tt not in valid_set:
                tt = "general"
            ps = (
                f"@{exp['phase_scope']}"
                if (include_phase_scope and pool_tag == "step" and exp.get("phase_scope"))
                else ""
            )
            trig = str(exp.get("trigger") or exp.get("when_to_apply") or exp.get("title") or "").strip()
            rec = str(exp.get("recommended_action") or exp.get("principle") or exp.get("content") or "").strip()
            lines.append(f"- [{eid}; {tt}{ps} | {u_str}] ({pool_tag}) {trig} -> {rec}")
    return "\n".join(lines) if lines else "(none)"


def assemble_principle(recommended_action: str, avoid_action: str = "") -> str:
    """Combine recommended_action and avoid_action without 'Avoid Do not ...' double negatives."""
    rec = str(recommended_action or "").strip()
    avoid = str(avoid_action or "").strip()
    if not avoid:
        return rec
    if avoid.lower() in rec.lower():
        return rec
    if rec and rec[-1] not in ".!?":
        rec = rec + "."
    if _AVOID_LEAD_RE.match(avoid):
        return f"{rec} {avoid}".strip()
    return f"{rec} Avoid: {avoid}".strip()


def validate_two_section_citations(
    raw_src_list: Any,
    displayed_trajectories: Sequence[Dict[str, Any]],
    *,
    experience_type: str,
) -> Tuple[List[int], List[str], List[Dict[str, Any]], Optional[str]]:
    """Strictly parse integer `source_examples` and reject cross-section citations.

    Assumes `displayed_trajectories` is already ordered via `partition_two_section_examples`
    (Task Candidates first, Step Candidates second).
    """
    ordered = list(displayed_trajectories or [])
    if not ordered:
        return [], [], [], None
    if not isinstance(raw_src_list, list) or not raw_src_list:
        return [], [], [], "missing_or_unresolvable_source_examples"

    n_task = sum(1 for t in ordered if is_task_level_example(t))
    valid_src: List[int] = []
    cited_trajs: List[Dict[str, Any]] = []
    source_traj_uids: List[str] = []
    seen_uids = set()

    for n in raw_src_list:
        ni = parse_strict_example_index(n, len(ordered))
        if ni is None:
            return [], [], [], "missing_or_unresolvable_source_examples"
        if experience_type == "task" and ni > n_task:
            return [], [], [], "cross_section_citation_for_task"
        if experience_type == "step" and ni <= n_task:
            return [], [], [], "cross_section_citation_for_step"
        if ni not in valid_src:
            valid_src.append(ni)
            src_ex = ordered[ni - 1]
            cited_trajs.append(src_ex)
            for lid in (
                src_ex.get("source_leaf_ids")
                or [src_ex.get("fork_id") or src_ex.get("uid") or src_ex.get("traj_uid")]
            ):
                if lid and str(lid) not in seen_uids:
                    seen_uids.add(str(lid))
                    source_traj_uids.append(str(lid))

    if not valid_src:
        return [], [], [], "missing_or_unresolvable_source_examples"
    return valid_src, source_traj_uids, cited_trajs, None
