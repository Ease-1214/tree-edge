"""WebShop v4 Unified Reflector -- lossless deduplication, two-section Task/Step split, and hard scope binding."""
from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Tuple

from agent_system.memory.reflector_material import (
    analyze_paired_fork_material,
    clean_action_text,
    clip_observation,
    extract_webshop_receipt_score,
)
from agent_system.memory.unified_reflector import (
    assemble_principle,
    format_existing_bank_for_prompt,
    is_task_level_example,
    partition_two_section_examples,
    render_unified_reflector_prompt,
    validate_two_section_citations,
)

WEBSHOP_TASK_TYPES = (
    "general",
    "init",
    "search_results",
    "item_page",
)

WEBSHOP_REFLECTOR_OBS_CAP = 1200

_ASIN_RE = re.compile(r"\bb0[a-z0-9]{8}\b", re.I)
_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", re.I | re.S)
_XML_WRAPPER_RE = re.compile(r"</?(?:think|action)>", re.I)
_EXAMPLE_CITE_RE = re.compile(
    r"(?:\s*\((?:e\.g\.,?\s*)?(?:examples?|contrasts?|candidates?)\s+#?\d+(?:\s*(?:,|and|&)\s*#?\d+)*\)|\b(?:in|as\s+in|from|see)\s+(?:examples?|contrasts?|candidates?)\s+#?\d+(?:\s*(?:,|and|&)\s*#?\d+)*[:,]?\s*)",
    re.I,
)
_CROSS_DOMAIN_LEAK_RE = re.compile(r"</?(?:search|answer|information)\b", re.I)

_RECEIPT_ASIN_RE = re.compile(r"Purchased\s*\[SEP\]\s*asin\s*\[SEP\]\s*([A-Z0-9]+)", re.I)
_RECEIPT_OPTS_RE = re.compile(r"options\s*\[SEP\]\s*(\{.*?\})\s*\[SEP\]", re.I)
_RECEIPT_SCORE_RE = re.compile(
    r"Your score\s*\(min\s*0(?:\.0)?,\s*max\s*1(?:\.0)?\)\s*\[SEP\]\s*([0-9]+(?:\.[0-9]+)?)",
    re.I,
)
_SR_ITEM_RE = re.compile(r"'([B][0-9A-Z]{9})'\s*\[SEP\]\s*'([^']+)'\s*\[SEP\]\s*'(\$[^']+)'")
_ITEM_TITLE_PRICE_RE = re.compile(r"'([^']{8,})'\s*\[SEP\]\s*'Price:\s*(\$[^']+)'")


def strip_webshop_asins(text: str) -> str:
    """Replace product-specific ASINs (`b0...`) while preserving dollar amounts in prose."""
    if not text:
        return text
    return _ASIN_RE.sub("<product>", text)


def clean_webshop_surface_text(text: str) -> str:
    """Strip XML wrappers, Example/Contrast citations, and product ASINs in place without dropping the card."""
    if not text:
        return ""
    s = _THINK_BLOCK_RE.sub(" ", str(text))
    s = _XML_WRAPPER_RE.sub("", s)
    s = _EXAMPLE_CITE_RE.sub(" ", s)
    s = strip_webshop_asins(s)
    return re.sub(r"\s+", " ", s).strip()


def _normalize_ws(text: Any) -> str:
    return re.sub(r"\s+", " ", str(text or "").replace("\n", " ")).strip()


def _is_receipt(obs: str) -> bool:
    return "Thank you for shopping with us!" in obs and "Purchased [SEP] asin" in obs


def _page_kind(obs: str) -> str:
    s = _normalize_ws(obs)
    if not s:
        return "empty"
    if _is_receipt(s):
        return "receipt"
    if s in ("'Search'", "Search"):
        return "init"
    if "'Page " in s and "(Total results:" in s:
        return "search_results"
    if "'Price:" in s and "'Buy Now'" in s:
        return "item_page"
    if s.startswith("'Back to Search' [SEP] '< Prev'"):
        return "subpage"
    return "other"


def _extract_item_title_price(obs: str) -> Tuple[str, str]:
    m = _ITEM_TITLE_PRICE_RE.search(_normalize_ws(obs))
    if m:
        return m.group(1).strip(), m.group(2).strip()
    return "", ""


def _build_title_map(turns: List[Dict], anchor_obs: str = "") -> Dict[str, str]:
    titles: Dict[str, str] = {}
    all_obs = [anchor_obs] + [str((t or {}).get("observation") or (t or {}).get("obs") or "") for t in (turns or [])]
    for obs in all_obs:
        s = _normalize_ws(obs)
        for m in _SR_ITEM_RE.finditer(s):
            titles[m.group(1).upper()] = m.group(2).strip()
    for t in (turns or []):
        if not isinstance(t, dict):
            continue
        act = clean_action_text(t.get("executed_env_action") or t.get("parsed_action") or t.get("action") or "")
        m_act = re.search(r"click\[(b0[a-z0-9]{8})\]", act, re.I)
        if m_act:
            asin = m_act.group(1).upper()
            title, _ = _extract_item_title_price(str(t.get("observation") or t.get("obs") or ""))
            if title:
                titles[asin] = title
    return titles


def _format_receipt_line(obs: str, title_map: Dict[str, str]) -> str:
    s = _normalize_ws(obs)
    m_asin = _RECEIPT_ASIN_RE.search(s)
    m_opts = _RECEIPT_OPTS_RE.search(s)
    m_score = _RECEIPT_SCORE_RE.search(s)
    asin = m_asin.group(1).upper() if m_asin else "unknown"
    opts = m_opts.group(1) if m_opts else "{}"
    score = m_score.group(1) if m_score else "n/a"
    try:
        score = f"{float(score):.4f}".rstrip("0").rstrip(".") if "." in str(score) else str(score)
        if score in ("0", "1"):
            score += ".0"
    except ValueError:
        pass
    title = title_map.get(asin, "")
    if title:
        if len(title) > 100:
            title = title[:97] + "..."
        return f"Purchased: ASIN={asin} ({title}) | options={opts} | score={score}"
    return f"Purchased: ASIN={asin} | options={opts} | score={score}"


def _short_action(turn: Optional[Dict]) -> str:
    if not isinstance(turn, dict):
        return "[empty]"
    act = clean_action_text(turn.get("action") or "")
    valid = turn.get("valid")
    exec_act = clean_action_text(turn.get("executed_env_action") or turn.get("parsed_action") or "")
    if isinstance(valid, str):
        is_invalid = valid.strip().lower() in ("0", "false", "no")
    else:
        is_invalid = valid is not None and not bool(valid)
    if is_invalid or not act:
        if exec_act:
            return f"{exec_act} [fmt-warn]"
        raw = _normalize_ws(turn.get("raw_response") or "")[:60]
        return f"[invalid: {raw}]" if raw else "[empty]"
    return act


def _render_dedup_turns(
    turns: List[Dict],
    title_map: Dict[str, str],
    *,
    seen_pages: Optional[Dict[str, str]] = None,
    obs_cap: int = WEBSHOP_REFLECTOR_OBS_CAP,
    max_turns: int = 15,
    start_step: int = 1,
) -> List[str]:
    if seen_pages is None:
        seen_pages = {}
    raw_steps: List[Tuple[int, str, str]] = []
    for idx, t in enumerate((turns or [])[:max_turns]):
        step_no = start_step + idx
        act = _short_action(t)
        obs_raw = _normalize_ws((t or {}).get("observation") or (t or {}).get("obs") or "")
        kind = _page_kind(obs_raw)
        if kind == "receipt":
            obs_str = _format_receipt_line(obs_raw, title_map)
        elif kind == "init":
            obs_str = "'Search'"
        elif obs_raw in seen_pages:
            obs_str = seen_pages[obs_raw]
        else:
            if kind == "item_page":
                seen_pages[obs_raw] = "(same item page)"
            elif kind == "search_results":
                seen_pages[obs_raw] = "(same search_results page)"
            elif kind == "subpage":
                seen_pages[obs_raw] = "(same subpage)"
            else:
                seen_pages[obs_raw] = "(same page)"
            cap = min(600, obs_cap) if kind == "subpage" else obs_cap
            obs_str, _ = clip_observation(obs_raw, cap)
        raw_steps.append((step_no, act, obs_str))

    # Losslessly collapse consecutive identical no-op repeats on the exact same page
    lines: List[str] = []
    i = 0
    while i < len(raw_steps):
        step_no, act, obs_str = raw_steps[i]
        j = i + 1
        while (
            j < len(raw_steps)
            and raw_steps[j][1] == act
            and raw_steps[j][2] == obs_str
            and obs_str.startswith("(same ")
        ):
            j += 1
        count = j - i
        if count > 1:
            end_step = raw_steps[j - 1][0]
            lines.append(f"  s{step_no}-s{end_step}: {act} (x{count}) -> {obs_str}")
        else:
            lines.append(f"  s{step_no}: {act} -> {obs_str}")
        i = j
    return lines


def _downstream_summary(post_turns: List[Dict], title_map: Dict[str, str]) -> str:
    for t in reversed(post_turns or []):
        if not isinstance(t, dict):
            continue
        obs = _normalize_ws(t.get("observation") or t.get("obs") or "")
        if _is_receipt(obs):
            return _format_receipt_line(obs, title_map)
    return f"No purchase (ended after {len(post_turns or [])} post-fork steps)"


def _format_added_exp(traj: Dict, lookup: Dict[str, Dict]) -> str:
    added = traj.get("added_experiences") or []
    shown = []
    for e in added:
        eid = e.get("experience_id") if isinstance(e, dict) else str(e)
        if eid and eid in lookup:
            card = lookup[eid]
            trig = card.get("trigger") or card.get("when_to_apply") or card.get("title") or ""
            rec = card.get("recommended_action") or card.get("principle") or ""
            shown.append(f"[{eid}] {trig} -> {rec}")
    return "; ".join(shown) if shown else "none"


def _resolve_step_page_scope(traj: Dict[str, Any]) -> str:
    scope = str(traj.get("task_type") or traj.get("data_source") or "").strip().lower()
    if scope in ("search_results", "item_page", "init"):
        return scope
    kind = _page_kind(str(traj.get("anchor_obs") or traj.get("fork_observation") or ""))
    if kind in ("search_results", "item_page", "init"):
        return kind
    return "general"


def format_webshop_v3_example(index: int, traj: Dict, lookup: Dict[str, Dict]) -> str:
    """Format a single WebShop Task or Step candidate with lossless deduplication."""
    task = str(traj.get("task") or "")
    is_task = is_task_level_example(traj)
    depth = int(traj.get("fork_depth") or 1)
    scope = "init" if is_task else _resolve_step_page_scope(traj)
    source = str(traj.get("contrast_source") or "")
    tag = "TASK" if is_task else "STEP"

    if source == "zero_success_failure":
        fail = traj.get("failed_turns") or []
        tmap = _build_title_map(fail, str(traj.get("anchor_obs") or ""))
        env_score = extract_webshop_receipt_score(traj)
        env_str = f"{env_score:.4f}" if env_score is not None else "n/a"
        n_tot = (
            traj.get("left_subtree_leaves")
            or (traj.get("paired_rollout", {}).get("without_experience", {}) or {}).get("total")
            or "n/a"
        )
        lines = [
            f"### Candidate #{index} [{tag} | FAILURE-ONLY | Stage D{depth} | page_scope={scope} | exact_wins=0/{n_tot} | env_score={env_str}]",
            f"Goal: {task}",
            "Trace:",
        ]
        lines.extend(_render_dedup_turns(fail, tmap, obs_cap=WEBSHOP_REFLECTOR_OBS_CAP))
        return "\n".join(lines) + "\n"

    mat = analyze_paired_fork_material(traj)
    lrate = mat["left_rate"]
    rrate = mat["right_rate"]
    winner = mat["winner_side"]
    l_cnt = (
        f"{mat['left_exact_wins']}/{mat['left_total_leaves']}"
        if mat["left_exact_wins"] is not None and mat["left_total_leaves"] is not None
        else "n/a"
    )
    r_cnt = (
        f"{mat['right_exact_wins']}/{mat['right_total_leaves']}"
        if mat["right_exact_wins"] is not None and mat["right_total_leaves"] is not None
        else "n/a"
    )
    added_str = _format_added_exp(traj, lookup)
    higher_label = "Branch A" if winner == "left" else "Branch B"

    if is_task:
        left_turns = mat["left_post_turns"]
        right_turns = mat["right_post_turns"]
        tmap = _build_title_map(left_turns + right_turns, str(traj.get("anchor_obs") or ""))
        lines = [
            f"### Candidate #{index} [TASK | Stage D1 | page_scope=init]",
            f"Goal: {task}",
            f"Outcomes: Branch A (exact_wins={l_cnt}, subtree={lrate:.2f}) vs Branch B (exact_wins={r_cnt}, subtree={rrate:.2f}) | higher={higher_label} ({rrate - lrate:+.2f}) | added_exp_on_B={added_str}",
            "Branch A:",
        ]
        lines.extend(_render_dedup_turns(left_turns, tmap, obs_cap=WEBSHOP_REFLECTOR_OBS_CAP))
        lines.append("Branch B:")
        lines.extend(_render_dedup_turns(right_turns, tmap, obs_cap=WEBSHOP_REFLECTOR_OBS_CAP))
        return "\n".join(lines) + "\n"

    # Step candidate (Stages D2-D4): single pre-fork summary + fork page + current-page actions + 1-line downstream summary
    pre_turns = mat["pre_turns"]
    left_post = mat["left_post_turns"]
    right_post = mat["right_post_turns"]
    anchor_raw = _normalize_ws(traj.get("anchor_obs") or traj.get("fork_observation") or "")
    tmap = _build_title_map(pre_turns + left_post + right_post, anchor_raw)
    anchor_str, _ = clip_observation(anchor_raw, WEBSHOP_REFLECTOR_OBS_CAP)
    pre_acts = " -> ".join(f"s{i + 1}: {_short_action(t)}" for i, t in enumerate(pre_turns)) if pre_turns else "(none)"

    lines = [
        f"### Candidate #{index} [STEP | Stage D{depth} | page_scope={scope}]",
        f"Goal: {task}",
        f"Pre-fork actions: {pre_acts}",
        f"Fork page ({scope}): {anchor_str}",
        f"Outcomes: Branch A (exact_wins={l_cnt}, subtree={lrate:.2f}) vs Branch B (exact_wins={r_cnt}, subtree={rrate:.2f}) | higher={higher_label} ({rrate - lrate:+.2f}) | added_exp_on_B={added_str}",
    ]
    for label, post in (("Branch A", left_post), ("Branch B", right_post)):
        cur_turns = [t for t in post if isinstance(t, dict) and t.get("depth") is not None and int(t.get("depth")) == depth]
        if not cur_turns and post:
            cur_turns = [post[0]]
        seen = {anchor_raw: f"(same {'item' if scope == 'item_page' else scope} page)"} if anchor_raw else {}
        lines.append(f"{label} current-page actions:")
        lines.extend(
            _render_dedup_turns(
                cur_turns,
                tmap,
                seen_pages=seen,
                obs_cap=WEBSHOP_REFLECTOR_OBS_CAP,
                start_step=len(pre_turns) + 1,
            )
        )
        cur_ended_receipt = bool(
            cur_turns and _is_receipt(_normalize_ws(cur_turns[-1].get("observation") or cur_turns[-1].get("obs") or ""))
        )
        if not cur_ended_receipt:
            lines.append(f"  Downstream: {_downstream_summary(post, tmap)}")
    return "\n".join(lines) + "\n"


def build_webshop_v3_analysis_prompt(
    updater,
    failed_trajectories: List[Dict],
    current_experiences: Dict,
    next_exp_idx: int,
    *,
    current_step: Optional[int] = None,
    protect_recent_steps: int = 0,
    min_exposures: Optional[int] = None,
) -> str:
    lookup = updater._experience_lookup(current_experiences) if hasattr(updater, "_experience_lookup") else {}
    _, task_items, step_items = partition_two_section_examples(failed_trajectories, max_display=10)

    sections = ["## Task Candidates (Episode-Start Search Forks, Stage D1 / init)"]
    gid = 1
    if task_items:
        for traj in task_items:
            sections.append(format_webshop_v3_example(gid, traj, lookup))
            gid += 1
    else:
        sections.append("(none)\n")

    sections.append("## Step Candidates (Page-Level Decision Forks, Stages D2-D4)")
    if step_items:
        for traj in step_items:
            sections.append(format_webshop_v3_example(gid, traj, lookup))
            gid += 1
    else:
        sections.append("(none)\n")

    examples_block = "\n".join(sections)
    existing_text = format_existing_bank_for_prompt(
        updater,
        current_experiences,
        valid_task_types=WEBSHOP_TASK_TYPES,
        current_step=current_step,
        protect_recent_steps=protect_recent_steps,
        min_exposures=min_exposures,
        include_phase_scope=False,
    )

    raw_max_t = getattr(updater, "max_new_task_experiences", None)
    raw_max_s = getattr(updater, "max_new_step_experiences", None)
    max_t = int(raw_max_t) if raw_max_t is not None else 2
    max_s = int(raw_max_s) if raw_max_s is not None else 4

    return render_unified_reflector_prompt(
        domain="WebShop shopping",
        step_unit="visible page",
        generalization_rule="replace ASINs with <product> and omit episode-specific category, brand, size, color, or fit details.",
        task_types_spec="init, search_results, item_page, general",
        max_task=max_t,
        max_step=max_s,
        examples_block=examples_block,
        existing_text=existing_text,
    )


def postprocess_webshop_v3_experiences(
    raw_experiences: List[Dict],
    failed_trajectories: List[Dict],
    *,
    rejected_out: Optional[List[Dict]] = None,
) -> List[Dict]:
    cleaned: List[Dict] = []
    ordered_trajectories, _, _ = partition_two_section_examples(failed_trajectories, max_display=10)
    for exp in raw_experiences or []:
        if not isinstance(exp, dict):
            continue
        item = dict(exp)
        exp_type = str(item.get("experience_type") or "step").strip().lower()
        exp_type = {
            "t": "task",
            "s": "step",
            "task-level": "task",
            "step-level": "step",
            "task_experience": "task",
            "step_experience": "step",
        }.get(exp_type, exp_type)
        if exp_type not in ("task", "step"):
            if isinstance(rejected_out, list):
                rejected_out.append({"proposal": item, "reason": "invalid_experience_type"})
            continue
        item["experience_type"] = exp_type

        combined_check = " ".join(
            str(item.get(k) or "")
            for k in ("trigger", "recommended_action", "avoid_action", "principle", "title", "retrieval_text")
        )
        if _CROSS_DOMAIN_LEAK_RE.search(combined_check):
            if isinstance(rejected_out, list):
                rejected_out.append({"proposal": item, "reason": "cross_domain_leak"})
            continue

        for fld in (
            "trigger",
            "recommended_action",
            "avoid_action",
            "title",
            "principle",
            "when_to_apply",
            "retrieval_text",
            "retrieval_obs",
        ):
            if item.get(fld):
                item[fld] = clean_webshop_surface_text(str(item[fld]))

        trig = (item.get("trigger") or item.get("when_to_apply") or item.get("title") or "").strip()
        rec = (item.get("recommended_action") or item.get("principle") or "").strip()
        avoid = (item.get("avoid_action") or "").strip()
        if not trig or not rec:
            if isinstance(rejected_out, list):
                rejected_out.append({"proposal": item, "reason": "missing_trigger_or_rec"})
            continue

        valid_src, src_uids, cited_trajs, cite_err = validate_two_section_citations(
            item.get("source_examples"),
            ordered_trajectories,
            experience_type=exp_type,
        )
        if ordered_trajectories and cite_err is not None:
            if isinstance(rejected_out, list):
                rejected_out.append({"proposal": item, "reason": cite_err})
            continue

        if exp_type == "task":
            bound_scope = "init"
        else:
            if cited_trajs:
                cited_scopes = {_resolve_step_page_scope(t) for t in cited_trajs}
                if len(cited_scopes) > 1:
                    if isinstance(rejected_out, list):
                        rejected_out.append(
                            {
                                "proposal": item,
                                "reason": "mixed_step_page_scopes",
                                "cited_scopes": sorted(cited_scopes),
                            }
                        )
                    continue
                bound_scope = next(iter(cited_scopes))
            else:
                tt = str(item.get("task_type") or "general").strip().lower()
                bound_scope = tt if tt in WEBSHOP_TASK_TYPES else "general"

        retrieval_obs = (item.get("retrieval_text") or item.get("retrieval_obs") or trig).strip()

        item["task_type"] = bound_scope
        item["title"] = item.get("title") or trig[:120]
        item["when_to_apply"] = trig
        item["trigger"] = trig
        item["recommended_action"] = rec
        item["avoid_action"] = avoid
        item["principle"] = assemble_principle(rec, avoid)
        item["retrieval_text"] = retrieval_obs
        item["retrieval_obs"] = retrieval_obs
        item["source_examples"] = valid_src

        ev = dict(item.get("evidence") or {})
        ev["source_examples"] = valid_src
        ev["source_traj_uids"] = src_uids
        item["evidence"] = ev
        cleaned.append(item)
    return cleaned
