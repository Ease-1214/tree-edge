"""ALFWorld v3 Reflector 鈥?Search-QA 4-rule skeleton + non-platitude & deterministic phase-scope guards."""
from __future__ import annotations

import json
import re
from typing import Any, Dict, List, Optional
from .phase_reflector_evidence import format_phase_example, validated_source_indices

ALFWORLD_TASK_TYPES = (
    "general",
    "pick_and_place_simple",
    "pick_clean_then_place_in_recep",
    "pick_heat_then_place_in_recep",
    "pick_cool_then_place_in_recep",
    "look_at_obj_in_light",
    "pick_two_obj_and_place",
)

ALFWORLD_STEP_PHASE_SCOPES = ("pick", "process", "place")

_ENTITY_NUM_RE = re.compile(r"\b([a-z][a-z_]{1,24})\s+(\d{1,3})\b", re.I)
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


def infer_alfworld_step_phase_scope(
    task_type: str,
    trigger: str = "",
    recommended_action: str = "",
    retrieval_text: str = "",
    explicit_scope: str = "",
    anchor_obs: str = "",
) -> str:
    """Identify a declared phase or a factual fork milestone; never infer from prose."""
    explicit = str(explicit_scope or "").strip().lower()
    if explicit:
        return explicit if explicit in ("pick", "process", "place") else ""
    anc = str(anchor_obs or "").strip()
    if anc.startswith("You pick up "):
        return "pick"
    if anc.startswith(("You heat ", "You clean ", "You cool ", "You turn on ")):
        return "process"
    if anc.startswith("You move "):
        return "place"
    return ""


def format_alfworld_v3_contrast(index: int, traj: Dict, lookup: Dict[str, Dict]) -> str:
    return format_phase_example(index, traj, lookup, domain="alfworld")


def format_alfworld_v3_zero_success(index: int, traj: Dict) -> str:
    return format_phase_example(index, traj, {}, domain="alfworld")


def build_alfworld_v3_analysis_prompt(
    updater,
    failed_trajectories: List[Dict],
    current_experiences: Dict,
    next_exp_idx: int,
    *,
    current_step: Optional[int] = None,
    protect_recent_steps: int = 0,
    min_exposures: Optional[int] = None,
) -> str:
    """Search-QA aligned 4-rule prompt + anti-platitude & appliance-fidelity guardrails."""
    lookup = updater._experience_lookup(current_experiences)
    examples = []
    for i, traj in enumerate(failed_trajectories, start=1):
        if str(traj.get("contrast_source") or "") == "zero_success_failure":
            examples.append(format_alfworld_v3_zero_success(i, traj))
        else:
            examples.append(format_alfworld_v3_contrast(i, traj, lookup))

    existing = []
    _cov_t, _cov_s = {}, {}
    for pool_name, pool_tag in (("task_experiences", "task"), ("step_experiences", "step")):
        for exp in (current_experiences or {}).get(pool_name, []) or []:
            eid = exp.get("experience_id", "unknown-id")
            u_str = updater.format_utility_for_prompt(
                exp, current_step=current_step, protect_recent_steps=protect_recent_steps, min_exposures=min_exposures
            )
            tt = str(exp.get("task_type") or "general").strip().lower()
            if tt == "pick_and_place":
                tt = "pick_and_place_simple"
            ps = f"@{exp['phase_scope']}" if (pool_tag == "step" and exp.get("phase_scope")) else ""
            trig = exp.get("trigger") or exp.get("when_to_apply") or exp.get("title") or ""
            rec = exp.get("recommended_action") or exp.get("principle") or exp.get("content") or ""
            existing.append(f"- [{eid}; {tt}{ps} | {u_str}] ({pool_tag}) {trig} -> {rec}")
            if pool_tag == "task":
                _cov_t[tt] = _cov_t.get(tt, 0) + 1
            else:
                _cov_s[tt] = _cov_s.get(tt, 0) + 1

    _all_scopes = ("general",) + tuple(s for s in ALFWORLD_TASK_TYPES if s != "general")
    coverage_summary = (
        "Task coverage: " + ", ".join(f"{k}:{_cov_t.get(k, 0)}" for k in _all_scopes) + "\n"
        "Step coverage: " + ", ".join(f"{k}:{_cov_s.get(k, 0)}" for k in _all_scopes)
    )
    existing_text = "\n".join(existing) if existing else "(none)"
    examples_block = "".join(examples) if examples else "(none)\n"
    cov_inline = coverage_summary.replace("\n", " | ")

    max_t = getattr(updater, "max_new_task_experiences", None) or 1
    max_s = getattr(updater, "max_new_step_experiences", None) or 2
    budget_line = (
        f"Generate 0-{max_t} task experiences AND 0-{max_s} step experiences "
        f"(the task and step budgets are independent -- do not let one crowd out the other; "
        f"emit fewer or 0 if no clear non-trivial pattern exists)."
    )

    return f"""You are maintaining an experience bank for an embodied household agent in ALFWorld.
The agent reasons inside <think>...</think> and executes admissible household commands inside <action>...</action> (`go to`, `open`, `close`, `take ... from ...`, `move ... to ...`, `heat ... with microwave`, `clean ... with sinkbasin`, `cool ... with fridge`, `use ...`, `examine ...`).

Extract concise, reusable, actionable experiences from the contrasted trajectories. Task experiences guide the entire episode; Step experiences guide the current semantic phase and may address one or several decisions within it. Use the recorded comparison criterion and distinguish common guidance from newly added guidance. For local_phase comparisons, judge the strategy from the actual current-phase actions and observations (do not mechanically equate fewer steps with a better strategy), and treat terminal outcomes as supplementary context only. For all-failed traces, propose only concrete corrections supported by the visible failure. Cite the supporting examples.

Guidelines:
1. Generalize without platitudes:
   - Strip numeric instance IDs (`apple 1` -> `apple`, `cabinet 12` -> `cabinet`), do not overfit to one episode's specific movable noun (`"the target object"` instead of `"laptop"` unless contrasting look-alikes like `mug` vs `cup` or `pan` vs `pot`), and avoid binding advice to an episode-specific layout unless the goal and evidence support a transferable condition.
   - NEVER restate obvious task instructions (do NOT write generic summaries like `"find the target, heat/clean/cool it, and place it in the receptacle"` or `"check if processing remains, then place"`). Only emit a rule that resolves a concrete failure trap (e.g., opening closed containers before judging them empty, look-alike object disambiguation, handling an unprocessed target found inside the destination, operating `microwave`/`fridge` preconditions, calling `use desklamp` while holding the target even when the lamp is already on, or leaving the first placed copy untouched in `pick_two`).
2. Actionable & appliance-faithful:
   - Match processing strictly to the task (`pick_clean` ONLY uses `sinkbasin`; `pick_heat` ONLY uses `microwave`; `pick_cool` ONLY uses `fridge` 鈥?never mix cleaning into cooling/heating). For step rules, guide the current phase using an actionable conditional strategy; advice may cover several decisions within that phase.
3. Expand or sharpen the bank (`task_type` is a HARD retrieval isolation scope across {list(ALFWORLD_TASK_TYPES)}):
   - Only replace an existing rule with materially negative utility u < 0 (`action="replace"`, `replaces_id="<id>"`, keeping the same `experience_type`) when the examples show a flaw you can fix.
   - Otherwise add (`action="add"`, `replaces_id=null`) only genuinely distinct failure-trap rules. Multiple distinct situational `step` cards per scope are encouraged when they address different traps.
4. Classify `experience_type` ("task" or "step"):
   - "task": applicability is recognizable from the initial household goal alone; root examples are especially useful.
   - "step": applicability requires mid-episode physical progress or observations. Internal examples are especially useful.
   - Classify by actual applicability, not source depth. Root and internal examples may support either type.
   - For task_type, use "general" only when the strategy genuinely transfers across task families. For every step rule, including general, explicitly specify its applicable phase_scope. "pick" means after pickup, "process" after a confirmed processing or lamp event, "place" after first placement in a two-object task. Never use general to bypass phase constraints.

EXAMPLES:
{examples_block}
EXISTING EXPERIENCES ({cov_inline}):
{existing_text}

{budget_line} Return ONLY a valid JSON object with key `"experiences"` containing rule objects with these fields:
- action: "replace" or "add"
- replaces_id: existing experience_id when action="replace", or null when action="add"
- experience_type: "task" or "step"
- task_type: one of {list(ALFWORLD_TASK_TYPES)}
- phase_scope: required for step, one of {list(ALFWORLD_STEP_PHASE_SCOPES)}; omit for task
- trigger: one short sentence describing the specific trap/state when this applies
- recommended_action: concise, actionable advice for one or more decisions within the applicable episode or phase
- avoid_action: one short phrase on the specific mistake to avoid
- retrieval_text: one short purely declarative sentence describing the goal structure (for task) or current milestone + observation state (for step)鈥攏o imperative verbs
- source_examples: list of integer Example numbers (e.g., [1])

Use exactly one top-level JSON key, "experiences". Each rule must contain its own retrieval_text and source_examples. Example of a single Step item (illustrative format, not an additional source):
{{"experiences":[{{"action":"add","replaces_id":null,"experience_type":"step","task_type":"general","phase_scope":"pick","trigger":"<applicable condition>","recommended_action":"<supported advice>","avoid_action":"<specific mistake>","retrieval_text":"<phase-entry state>","source_examples":[1]}}]}}
If there is no useful experience, return {{"experiences":[]}}.
"""





def postprocess_alfworld_v3_experiences(
    raw_experiences: List[Dict],
    failed_trajectories: List[Dict],
) -> List[Dict]:
    """Validate schema, deterministically bind step `phase_scope` from fork anchor, and filter hallucinations."""
    valid_types = set(ALFWORLD_TASK_TYPES)
    cleaned: List[Dict] = []
    for item in raw_experiences or []:
        if not isinstance(item, dict):
            continue
        etype = str(item.get("experience_type") or "").strip().lower()
        if etype not in ("task", "step"):
            continue
        exp = dict(item)
        exp["experience_type"] = etype
        act = str(exp.get("action") or exp.get("operation") or "add").strip().lower()
        exp["action"] = act if act in ("add", "replace") else "add"

        raw_tt = str(exp.get("task_type") or "").strip().lower()
        explicit_ps = str(exp.get("phase_scope") or "").strip().lower()
        if "@" in raw_tt:
            raw_tt, _ps = raw_tt.split("@", 1)
            explicit_ps = explicit_ps or _ps
        elif ":" in raw_tt:
            raw_tt, _ps = raw_tt.split(":", 1)
            explicit_ps = explicit_ps or _ps
        if raw_tt == "pick_and_place":
            raw_tt = "pick_and_place_simple"
        if raw_tt not in valid_types:
            continue
        exp["task_type"] = raw_tt

        for field in ("trigger", "recommended_action", "avoid_action", "retrieval_text"):
            if exp.get(field):
                exp[field] = strip_alfworld_instance_ids(str(exp[field]).strip())

        blob = " ".join(str(exp.get(k, "")) for k in ("trigger", "recommended_action", "avoid_action", "retrieval_text")).lower()
        if "<search>" in blob or "<answer>" in blob:
            continue
        if not exp.get("trigger") or not exp.get("recommended_action"):
            continue
        valid_src = validated_source_indices(exp, failed_trajectories)
        if not valid_src:
            continue
        source_traj_uids, seen_uids = [], set()
        source_phases = set()
        for ni in valid_src:
            src_ex = failed_trajectories[ni - 1]
            if int(src_ex.get("fork_depth") or 1) >= 2:
                observed = infer_alfworld_step_phase_scope(
                    raw_tt, anchor_obs=src_ex.get("anchor_obs") or src_ex.get("fork_observation") or ""
                )
                if observed:
                    source_phases.add(observed)
            for lid in (src_ex.get("source_leaf_ids") or [src_ex.get("fork_id")]):
                if lid and lid not in seen_uids:
                    seen_uids.add(lid)
                    source_traj_uids.append(str(lid))

        if not source_traj_uids:
            continue

        if etype == "step":
            # The reflector declares applicability, independently of provenance.
            # Unanimous observed phases support old responses without an explicit label.
            ps = explicit_ps
            if not ps and len(source_phases) == 1:
                ps = next(iter(source_phases))
            if ps not in ("pick", "process", "place"):
                continue
            if ps == "place" and raw_tt not in ("general", "pick_two_obj_and_place"):
                continue
            if ps == "process" and raw_tt in ("pick_and_place_simple", "pick_two_obj_and_place"):
                continue
            exp["phase_scope"] = ps
        else:
            exp.pop("phase_scope", None)

        exp["source_examples"] = valid_src
        exp["evidence"] = {
            "positive_gain_count": 0,
            "negative_gain_count": 0,
            "source_examples": valid_src,
            "source_traj_uids": source_traj_uids,
        }
        cleaned.append(exp)
    return cleaned
