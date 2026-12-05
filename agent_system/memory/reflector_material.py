"""Shared factual alignment helpers for Tree-EDGE Reflector records across all 3 domains.

Ensures every paired fork record and failure-only diagnostic record exposes:
1. Card-injection fork anchor observation & shared prior vs newly-added experience IDs;
2. Actual Step-0 actions on LEFT and RIGHT + their immediate post-action receipts;
3. Exact equal-action prefix length `k`, first diverging step actions, pre-divergence
   observations, and post-divergence receipts (preventing Step-k actions from being
   misattributed to the Step-0 fork observation);
4. Exact subtree leaf counts (`exact_wins / total_leaves`) alongside recursive subtree
   values (never mislabeling a mixed e.g. `1/2` branch as a total branch failure);
5. Actual fractional environment score on zero-exact-win diagnostic records (`N/A` counterfactual side).
"""
from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Tuple

_THINK_RE = re.compile(r"<think>.*?</think>", re.I | re.S)
_WRAP_RE = re.compile(r"</?(?:think|action)>", re.I)
_WS_SCORE_RE = re.compile(
    r"Your score\s*\(min\s*0(?:\.0)?,\s*max\s*1(?:\.0)?\)\s*(?:,\s*is\s*|(?:\[SEP\]\s*))?['\"]?\s*(\d+(?:\.\d+)?)",
    re.I,
)


def clean_action_text(act: Any) -> str:
    s = _THINK_RE.sub(" ", str(act or ""))
    s = _WRAP_RE.sub("", s)
    return re.sub(r"\s+", " ", s).strip()


def parse_strict_example_index(val: Any, max_index: Optional[int] = None) -> Optional[int]:
    """Accept ONLY strict positive integers or pure ASCII digit strings (rejecting bool, float like 1.9, '1.9')."""
    if isinstance(val, bool):
        return None
    if isinstance(val, int):
        ni = val
    elif isinstance(val, str):
        s = val.strip()
        if not s or len(s) > 12 or not s.isascii() or not s.isdigit():
            return None
        try:
            ni = int(s)
        except (TypeError, ValueError):
            return None
    else:
        return None
    if ni < 1:
        return None
    if max_index is not None and ni > max_index:
        return None
    return ni


def format_turn_action_for_reflector(turn: Optional[Dict[str, Any]], fallback_act: Any = "") -> str:
    """Format turn action while surfacing malformed responses that still executed an env action."""
    if not isinstance(turn, dict):
        cleaned_fb = clean_action_text(fallback_act)
        return cleaned_fb if cleaned_fb else "[EMPTY_OR_UNRECORDED_ACTION]"
    act = clean_action_text(turn.get("action") or "")
    valid = turn.get("valid")
    exec_act = clean_action_text(turn.get("executed_env_action") or turn.get("parsed_action") or "")
    raw_snip = re.sub(r"\s+", " ", str(turn.get("raw_response") or "")).strip()[:120]
    if isinstance(valid, str):
        is_invalid = valid.strip().lower() in ("0", "false", "no")
    else:
        is_invalid = valid is not None and not bool(valid)
    if is_invalid or not act:
        if exec_act:
            return f"[INVALID_FORMAT; env_executed={exec_act}]"
        if raw_snip:
            return f"[INVALID_FORMAT; no_env_action; raw={raw_snip}]"
        return "[EMPTY_OR_UNRECORDED_ACTION]"
    return act


def clip_observation(raw: Any, cap: int) -> Tuple[str, int]:
    """Single-line normalized observation clipped at `cap` with explicit omission count."""
    s = re.sub(r"\s+", " ", str(raw or "").replace("\n", " ")).strip()
    if cap <= 0 or len(s) <= cap:
        return s, 0
    omitted = len(s) - cap
    return f"{s[:cap]} [... truncated {omitted} chars]", omitted


def extract_webshop_receipt_score(traj: Dict[str, Any]) -> Optional[float]:
    traj = traj or {}
    if traj.get("representative_env_score") is not None:
        try:
            return float(traj["representative_env_score"])
        except (TypeError, ValueError):
            pass
    turns = [t for t in (traj.get("failed_turns") or []) if isinstance(t, dict)]
    for t in reversed(turns):
        obs = str(t.get("observation") or t.get("obs") or "")
        m = _WS_SCORE_RE.search(obs)
        if m:
            try:
                return float(m.group(1))
            except (TypeError, ValueError):
                pass
    return None


def _norm_act_key(act: Any) -> str:
    return clean_action_text(act).casefold()


def analyze_paired_fork_material(traj: Dict[str, Any]) -> Dict[str, Any]:
    """Reconstruct exact Step-0 vs first-diverging step timing, receipts, and subtree counts."""
    traj = traj or {}
    lrate = float(traj.get("left_subtree_rate") or 0.0)
    rrate = float(traj.get("right_subtree_rate") or 0.0)
    winner = str(traj.get("winner_side") or ("right" if rrate > lrate else "left")).strip().lower()
    fork_depth = int(traj.get("fork_depth") or 1)
    anchor_obs = str(traj.get("anchor_obs") or traj.get("fork_observation") or "")

    pair = traj.get("paired_rollout") or {}
    wo = pair.get("without_experience") or {}
    wi = pair.get("with_experience") or {}
    l_succ = traj.get("left_subtree_successes", wo.get("success_leaves", wo.get("successes")))
    r_succ = traj.get("right_subtree_successes", wi.get("success_leaves", wi.get("successes")))
    l_tot = traj.get("left_subtree_leaves", wo.get("total"))
    r_tot = traj.get("right_subtree_leaves", wi.get("total"))

    succ_turns = [t for t in (traj.get("success_turns") or []) if isinstance(t, dict)]
    fail_turns = [t for t in (traj.get("failed_turns") or []) if isinstance(t, dict)]
    left_all, right_all = (succ_turns, fail_turns) if winner == "left" else (fail_turns, succ_turns)

    # Split shared pre-fork prefix vs post-fork turns
    has_node_ids = bool(left_all and right_all and left_all[0].get("node_id") and right_all[0].get("node_id"))
    if has_node_ids:
        j = 0
        while j < min(len(left_all), len(right_all)) and left_all[j].get("node_id") == right_all[j].get("node_id"):
            j += 1
        pre_turns = left_all[:j]
        left_post = left_all[j:]
        right_post = right_all[j:]
    else:
        has_depths = any(t.get("depth") is not None for t in left_all + right_all)
        if has_depths and fork_depth > 1:
            pre_turns = [t for t in succ_turns if t.get("depth") is not None and int(t.get("depth")) < fork_depth] or [
                t for t in fail_turns if t.get("depth") is not None and int(t.get("depth")) < fork_depth
            ]
            left_post = [t for t in left_all if t.get("depth") is None or int(t.get("depth")) >= fork_depth]
            right_post = [t for t in right_all if t.get("depth") is None or int(t.get("depth")) >= fork_depth]
        else:
            pre_turns = []
            left_post = left_all
            right_post = right_all

    # Collect prior shared experience IDs visible before this fork
    prior_exp_ids: List[str] = []
    for ct in (traj.get("common_task_experience") or []):
        eid = ct.get("experience_id") if isinstance(ct, dict) else str(ct)
        if eid and eid not in prior_exp_ids:
            prior_exp_ids.append(eid)
    for t in pre_turns:
        for eid in (t.get("experience_ids") or ()):
            if eid and str(eid) not in prior_exp_ids:
                prior_exp_ids.append(str(eid))

    # Step-0 actions & receipts right at the fork
    l_step0_act = format_turn_action_for_reflector(left_post[0], traj.get("left_action")) if left_post else clean_action_text(traj.get("left_action"))
    r_step0_act = format_turn_action_for_reflector(right_post[0], traj.get("right_action")) if right_post else clean_action_text(traj.get("right_action"))
    l_step0_obs = str((left_post[0].get("observation") or left_post[0].get("obs") or "") if left_post else "")
    r_step0_obs = str((right_post[0].get("observation") or right_post[0].get("obs") or "") if right_post else "")

    # Exact equal-action prefix length k within the forked phase
    k = 0
    while k < min(len(left_post), len(right_post)):
        ld = left_post[k].get("depth")
        rd = right_post[k].get("depth")
        if ld is not None and int(ld) != fork_depth:
            break
        if rd is not None and int(rd) != fork_depth:
            break
        if _norm_act_key(left_post[k].get("action")) != _norm_act_key(right_post[k].get("action")):
            break
        k += 1

    def _at_diff(post_turns: List[Dict[str, Any]], fallback_act: str) -> Tuple[str, str, str]:
        obs_before = str((post_turns[k - 1].get("observation") or post_turns[k - 1].get("obs") or "") if k > 0 and k - 1 < len(post_turns) else anchor_obs)
        if k < len(post_turns):
            td = post_turns[k].get("depth")
            if td is None or int(td) == fork_depth:
                act_k = format_turn_action_for_reflector(post_turns[k], fallback_act if k == 0 else "")
                obs_after = str(post_turns[k].get("observation") or post_turns[k].get("obs") or "")
                return obs_before, act_k, obs_after
            return obs_before, "<phase_end>", ""
        if not post_turns:
            return anchor_obs, clean_action_text(fallback_act), ""
        return obs_before, "<phase_end>", ""

    l_obs_before_diff, l_diff_act, l_obs_after_diff = _at_diff(left_post, traj.get("left_action") or "")
    r_obs_before_diff, r_diff_act, r_obs_after_diff = _at_diff(right_post, traj.get("right_action") or "")

    both_have_wins = (
        l_succ is not None and r_succ is not None and int(l_succ) > 0 and int(r_succ) > 0
    )
    return {
        "winner_side": winner,
        "left_rate": lrate,
        "right_rate": rrate,
        "left_exact_wins": int(l_succ) if l_succ is not None else None,
        "right_exact_wins": int(r_succ) if r_succ is not None else None,
        "left_total_leaves": int(l_tot) if l_tot is not None else None,
        "right_total_leaves": int(r_tot) if r_tot is not None else None,
        "both_sides_have_wins": bool(both_have_wins),
        "prior_shared_experience_ids": prior_exp_ids,
        "pre_turns": pre_turns,
        "left_post_turns": left_post,
        "right_post_turns": right_post,
        "equal_action_prefix_length": k,
        "left_step0_action": l_step0_act,
        "right_step0_action": r_step0_act,
        "left_step0_obs_after": l_step0_obs,
        "right_step0_obs_after": r_step0_obs,
        "left_obs_before_diff": l_obs_before_diff,
        "right_obs_before_diff": r_obs_before_diff,
        "left_first_diff_action": l_diff_act,
        "right_first_diff_action": r_diff_act,
        "left_obs_after_diff": l_obs_after_diff,
        "right_obs_after_diff": r_obs_after_diff,
    }
