import json
import random
import re
import sys
from collections import Counter
from pathlib import Path

REPO = Path(r"C:\Users\12538\Documents\Codex\2026-11-30\ai-1-2-3-4-5\work\tree-edge-unified")
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

# Load exact verbatim detect_phase_milestone + helpers from alfworld_phase_runner.py without heavy torch/verl imports
_alf_src = (REPO / "agent_system/tree/alfworld_phase_runner.py").read_text(encoding="utf-8")
_s_idx = _alf_src.index("PICK_MILESTONE_PREFIXES")
_e_idx = _alf_src.index("\ndef parse_alfworld_task_type")
_ns = {"re": re, "Optional": object, "Tuple": tuple, "List": list, "Dict": dict, "Set": set, "Any": object}
exec("from typing import Any, Dict, List, Optional, Set, Tuple\n" + _alf_src[_s_idx:_e_idx], _ns)
detect_phase_milestone = _ns["detect_phase_milestone"]

DIR = Path(r"C:\Users\12538\Documents\Codex\2026-11-30\ai-1-2-3-4-5\work\tree-edge-hub\external_reviews\exp009_all_fail_diagnosis")
SEED = 20261206
DOMAIN_CPT = {"webshop": 2.37, "alfworld": 2.502, "search_qa": 3.575}


def norm_executed_action(turn: dict) -> str:
    """Return normalized real executed action WITH parameters (e.g. target object, ASIN, query)."""
    valid = turn.get("valid", True)
    exec_a = str(turn.get("executed_env_action") or "").strip()
    parsed_a = str(turn.get("parsed_action") or "").strip()
    act_a = str(turn.get("action") or "").strip()
    base = exec_a or parsed_a or act_a
    base = re.sub(r"</?action>", "", base, flags=re.I)
    base = re.sub(r"\s+", " ", base).strip().lower()
    if not base or (valid is False and not exec_a):
        return "__invalid_noop__"
    return base


def collapse_consecutive(seq: list) -> list:
    """Collapse consecutive identical actions ONLY for distance computation."""
    out = []
    for x in seq:
        if not out or out[-1] != x:
            out.append(x)
    return out


def lcs_len(a: list, b: list) -> int:
    if not a or not b:
        return 0
    m, n = len(a), len(b)
    dp = [0] * (n + 1)
    for i in range(1, m + 1):
        prev = 0
        ai = a[i - 1]
        for j in range(1, n + 1):
            cur = dp[j]
            if ai == b[j - 1]:
                dp[j] = prev + 1
            else:
                if dp[j - 1] > dp[j]:
                    dp[j] = dp[j - 1]
            prev = cur
    return dp[n]


def normalized_lcs_distance(seq_a: list, seq_b: list) -> float:
    """D(A, B) = 1 - 2 * LCS(A, B) / (len(A) + len(B)) on consecutive-collapsed action sequences."""
    ca = collapse_consecutive(seq_a)
    cb = collapse_consecutive(seq_b)
    if not ca and not cb:
        return 0.0
    if not ca or not cb:
        return 1.0
    l = lcs_len(ca, cb)
    return round(1.0 - (2.0 * l) / (len(ca) + len(cb)), 4)


def parse_webshop_settlement(traj: dict):
    """Distinguish real settled partial score (including 0.0) vs unsettled (no purchase receipt)."""
    turns = traj.get("turns") or []
    if not turns:
        return None, "no_turns"
    last_obs = str(turns[-1].get("obs") or turns[-1].get("observation") or "")
    m = re.search(r"Your score \(min 0\.0, max 1\.0\)\s*\[SEP\]\s*([0-9.]+)", last_obs)
    if m:
        return float(m.group(1)), "settled_receipt"
    if "Thank you for shopping with us!" in last_obs:
        return None, "purchased_no_score_field"
    return None, "unsettled_no_purchase"


def count_webshop_browsing(traj: dict) -> int:
    turns = traj.get("turns") or []
    item_visits = sum(1 for t in turns if str(t.get("page_scope") or "") == "item_page")
    valid_clicks = sum(1 for t in turns if "click[" in norm_executed_action(t) and t.get("valid", True))
    return item_visits * 10 + valid_clicks


def replay_alfworld_milestones(traj: dict, task_desc: str, task_type: str):
    """Replay real detect_phase_milestone along trajectory's real obs sequence (NEVER using fork_depth)."""
    turns = traj.get("turns") or []
    seen_keys = []
    milestones = []
    for ti, t in enumerate(turns, 1):
        obs = str(t.get("obs") or t.get("observation") or "")
        cat = detect_phase_milestone(
            obs,
            won=False,
            task_desc=task_desc,
            task_type=task_type,
            seen_milestone_keys=tuple(seen_keys),
            check_target_object=True,
        )
        if cat is not None:
            # Extract object instance for dedup key (matches runner guard #4)
            m_obj = re.search(r"(?:pick up|heat|clean|cool|move|turn on) the ([a-z0-9_ ]+?)(?:\s+(?:from|using|with|to)\b|\.)", obs, flags=re.I)
            obj_inst = m_obj.group(1).strip().lower() if m_obj else f"step{ti}"
            key = f"{cat}:{obj_inst}"
            if key not in seen_keys:
                seen_keys.append(key)
                milestones.append((ti, cat, obj_inst))
    return milestones


def search_qa_has_search_evidence(traj: dict) -> bool:
    for t in (traj.get("turns") or []):
        act = str(t.get("action") or "")
        obs = str(t.get("obs") or t.get("observation") or "")
        if "<search>" in act.lower() and len(obs.strip()) > 20:
            return True
    return False


def traj_action_seq(traj: dict) -> list:
    return [norm_executed_action(t) for t in (traj.get("turns") or [])]


def select_abcd(domain: str, task_desc: str, task_type: str, trajs: list, seed: int = SEED):
    """Execute methods A, B, C, D on valid failed trajectories of one confirmed all-fail task."""
    valid_trajs = [t for t in trajs if len(t.get("turns") or []) > 0]
    if not valid_trajs:
        return {"error": "no_valid_trajectories"}

    rng = random.Random(seed)
    seqs = {t["leaf_id"]: traj_action_seq(t) for t in valid_trajs}

    # Precompute domain progress metadata
    meta = {}
    for t in valid_trajs:
        lid = t["leaf_id"]
        eids = sorted({str(e) for tn in (t.get("turns") or []) for e in (tn.get("exp_ids") or [])})
        if domain == "webshop":
            sc, status = parse_webshop_settlement(t)
            browse = count_webshop_browsing(t)
            meta[lid] = {"len": len(t["turns"]), "source": t.get("source"), "score": sc, "status": status, "browse": browse, "exp_ids": eids}
        elif domain == "alfworld":
            ms = replay_alfworld_milestones(t, task_desc, task_type)
            meta[lid] = {"len": len(t["turns"]), "source": t.get("source"), "milestones": ms, "n_milestones": len(ms), "exp_ids": eids}
        else:
            has_ev = search_qa_has_search_evidence(t)
            meta[lid] = {"len": len(t["turns"]), "source": t.get("source"), "has_search_evidence": has_ev, "exp_ids": eids}

    # --- Method A: shortest valid failed trajectory ---
    sel_a = [min(valid_trajs, key=lambda t: (len(t["turns"]), t["leaf_id"]))]

    # --- Method B: random 2 distinct valid failed trajectories ---
    pool_b = list(valid_trajs)
    rng.shuffle(pool_b)
    sel_b = [pool_b[0]]
    for cand in pool_b[1:]:
        if collapse_consecutive(seqs[cand["leaf_id"]]) != collapse_consecutive(seqs[sel_b[0]["leaf_id"]]):
            sel_b.append(cand)
            break

    # --- Method C: domain-informed representative failed trajectory ---
    rng_c = random.Random(seed + 11)
    if domain == "webshop":
        settled = [t for t in valid_trajs if meta[t["leaf_id"]]["score"] is not None]
        if settled:
            max_sc = max(meta[t["leaf_id"]]["score"] for t in settled)
            top = [t for t in settled if abs(meta[t["leaf_id"]]["score"] - max_sc) < 1e-6]
            rng_c.shuffle(top)
            # Prefer non-trivial browsing on ties
            top.sort(key=lambda t: -meta[t["leaf_id"]]["browse"])
            first_c = top[0]
            c_reason = f"max_partial_score={max_sc:.3f} (settled_count={len(settled)}/{len(valid_trajs)})"
        else:
            browsed = [t for t in valid_trajs if meta[t["leaf_id"]]["browse"] > 0]
            cand_pool = browsed if browsed else list(valid_trajs)
            rng_c.shuffle(cand_pool)
            first_c = cand_pool[0]
            c_reason = f"fallback_browsed_random (settled=0, browsed={len(browsed)})"
    elif domain == "alfworld":
        max_m = max(meta[t["leaf_id"]]["n_milestones"] for t in valid_trajs)
        if max_m > 0:
            top = [t for t in valid_trajs if meta[t["leaf_id"]]["n_milestones"] == max_m]
            rng_c.shuffle(top)
            first_c = top[0]
            c_reason = f"max_milestones={max_m} (tied={len(top)}/{len(valid_trajs)})"
        else:
            cand_pool = list(valid_trajs)
            rng_c.shuffle(cand_pool)
            first_c = cand_pool[0]
            c_reason = "fallback_random (all trajectories 0 milestones)"
    else:
        ev_pool = [t for t in valid_trajs if meta[t["leaf_id"]]["has_search_evidence"]]
        cand_pool = ev_pool if ev_pool else list(valid_trajs)
        rng_c.shuffle(cand_pool)
        first_c = cand_pool[0]
        c_reason = f"search_evidence_random (with_ev={len(ev_pool)}/{len(valid_trajs)})"
    sel_c = [first_c]

    # --- Method D: same 1st as C, + 2nd maximizing normalized LCS distance ---
    first_lid = first_c["leaf_id"]
    others = [t for t in valid_trajs if t["leaf_id"] != first_lid]
    scored_others = []
    for t in others:
        dist = normalized_lcs_distance(seqs[first_lid], seqs[t["leaf_id"]])
        if dist > 0.0:
            scored_others.append((dist, t))
    if scored_others:
        max_d = max(x[0] for x in scored_others)
        best_ties = [t for dist, t in scored_others if abs(dist - max_d) < 1e-6]
        rng_d = random.Random(seed + 23)
        rng_d.shuffle(best_ties)
        sel_d = [first_c, best_ties[0]]
        d_dist = max_d
    else:
        sel_d = [first_c]
        d_dist = 0.0

    b_dist = normalized_lcs_distance(seqs[sel_b[0]["leaf_id"]], seqs[sel_b[1]["leaf_id"]]) if len(sel_b) == 2 else 0.0
    return {
        "meta": meta,
        "A": {"trajs": sel_a, "reason": f"shortest_len={len(sel_a[0]['turns'])}"},
        "B": {"trajs": sel_b, "lcs_dist": b_dist, "reason": "random_2_distinct"},
        "C": {"trajs": sel_c, "reason": c_reason},
        "D": {"trajs": sel_d, "lcs_dist": d_dist, "reason": f"{c_reason} + max_LCS_dist={d_dist:.4f}"},
    }


def format_allfail_block_exp008(domain: str, uid: str, task: str, task_type: str, sel_trajs: list, exp_map: dict) -> str:
    """Format selected failed trajectories using EXP-008 lossless skeleton + exact-text obs dedup."""
    obs_to_id = {}
    obs_list = []

    def reg_obs(s):
        s = str(s or "")
        if not s:
            return None, False
        if s in obs_to_id:
            return obs_to_id[s], False
        oid = f"O{len(obs_list) + 1}"
        obs_to_id[s] = oid
        obs_list.append((oid, s))
        return oid, True

    lines = [
        f"### All-Fail Diagnostic Case (uid={uid} | task_type={task_type or 'webshop'} | all natural & tree rollouts failed)",
        f"Task: {task}",
    ]
    shown_exps = set()
    for ti_idx, tr in enumerate(sel_trajs, 1):
        turns = tr.get("turns") or []
        sc_str = ""
        if domain == "webshop":
            sc, st = parse_webshop_settlement(tr)
            sc_str = f", partial_score={sc:.3f} ({st})" if sc is not None else f", partial_score=none ({st})"
        lines.append(f"  Failed Trajectory #{ti_idx} (leaf_id={tr['leaf_id']}, source={tr.get('source')}, steps={len(turns)}, reward={tr.get('reward')}{sc_str}):")
        prev_eids = None
        i = 0
        recs = []
        for idx, t in enumerate(turns, 1):
            valid = bool(t.get("valid", True))
            exec_a = str(t.get("executed_env_action") or t.get("parsed_action") or "").strip()
            act_a = str(t.get("action") or "").strip()
            obs = str(t.get("obs") or t.get("observation") or "")
            oid, is_first = reg_obs(obs)
            if valid:
                act_disp = act_a or exec_a or "<empty>"
            elif exec_a and obs and obs.strip().lower() != "nothing happens.":
                act_disp = f"{exec_a} [format_warn: valid=False; executed]"
            else:
                raw_snip = re.sub(r"\s+", " ", str(t.get("raw_response") or act_a or exec_a)).strip()
                act_disp = f"[INVALID_ACTION] {raw_snip}"
            eids = tuple(str(e) for e in (t.get("exp_ids") or []))
            recs.append((idx, act_disp, valid, oid, is_first, eids))

        while i < len(recs):
            idx, act_disp, valid, oid, is_first, eids = recs[i]
            if eids != prev_eids:
                if eids:
                    parts = []
                    for eid in eids:
                        if eid not in shown_exps:
                            shown_exps.add(eid)
                            parts.append(f"[{eid}] {exp_map.get(eid, '[snapshot_missing]')}")
                        else:
                            parts.append(f"[{eid}] (shown above)")
                    lines.append(f"    @step {idx} injected_exp: " + " ; ".join(parts))
                else:
                    if prev_eids:
                        lines.append(f"    @step {idx} injected_exp: none")
                prev_eids = eids
            j = i + 1
            while j < len(recs):
                _, a2, v2, o2, f2, e2 = recs[j]
                if a2 == act_disp and v2 == valid and o2 == oid and (not f2) and e2 == eids:
                    j += 1
                else:
                    break
            cnt = j - i
            slbl = f"s{idx}" if cnt == 1 else f"s{idx}-s{recs[j-1][0]} (x{cnt})"
            if oid is None:
                opart = "(no observation)"
            elif is_first:
                opart = f"[{oid}] {obs_list[int(oid[1:])-1][1]}"
            else:
                opart = f"[same displayed text as {oid}]"
            lines.append(f"    {slbl}: {act_disp} -> {opart}")
            i = j
    return "\n".join(lines)


def run_edge_case_tests():
    # 1. Empty sequences
    assert normalized_lcs_distance([], []) == 0.0
    assert normalized_lcs_distance(["click[a]"], []) == 1.0
    # 2. All-identical repeated actions collapse
    assert normalized_lcs_distance(["click[a]"] * 10, ["click[a]"]) == 0.0
    # 3. Parameters preserved (different target objects/ASINs -> distance 1.0, NOT 0.0)
    assert normalized_lcs_distance(["click[b01]"], ["click[b02]"]) == 1.0
    assert normalized_lcs_distance(["go to desk 1"], ["go to shelf 2"]) == 1.0
    # 4. Single valid failed trajectory -> D gracefully returns 1 trajectory
    one_t = [{"leaf_id": "L1", "source": "natural", "reward": 0.0, "turns": [{"action": "go to desk 1", "obs": "ok", "valid": True}]}]
    res1 = select_abcd("alfworld", "put cup on desk", "pick_and_place_simple", one_t, seed=42)
    assert len(res1["A"]["trajs"]) == 1 and len(res1["B"]["trajs"]) == 1 and len(res1["D"]["trajs"]) == 1
    # 5. All trajectories identical -> B & D gracefully return 1 trajectory (no duplicate pair)
    dup_t = [
        {"leaf_id": "L1", "source": "natural", "reward": 0.0, "turns": [{"action": "go to desk 1", "obs": "ok", "valid": True}]},
        {"leaf_id": "L2", "source": "tree", "reward": 0.0, "turns": [{"action": "go to desk 1", "obs": "ok", "valid": True}]},
    ]
    res_dup = select_abcd("alfworld", "put cup on desk", "pick_and_place_simple", dup_t, seed=42)
    assert len(res_dup["B"]["trajs"]) == 1 and len(res_dup["D"]["trajs"]) == 1 and res_dup["D"]["lcs_dist"] == 0.0
    # 6. Search-QA evidence preference
    sqa_t = [
        {"leaf_id": "S1", "source": "natural", "reward": 0.0, "turns": [{"action": "<answer>foo</answer>", "obs": "", "valid": True}]},
        {"leaf_id": "S2", "source": "natural", "reward": 0.0, "turns": [{"action": "<search>bar</search>", "obs": "Doc 1: long evidence passage here...", "valid": True}]},
    ]
    res_sqa = select_abcd("search_qa", "who is bar?", "nq", sqa_t, seed=42)
    assert res_sqa["C"]["trajs"][0]["leaf_id"] == "S2"
    print("[EDGE TESTS] ALL 6 EDGE-CASE SUITES PASSED (100%).")


def main():
    run_edge_case_tests()
    ws_data = json.loads((DIR / "raw_ws_allfail.json").read_text(encoding="utf-8-sig"))
    alf_data = json.loads((DIR / "raw_alf_allfail.json").read_text(encoding="utf-8-sig"))
    all_cases = ws_data + alf_data

    stage1_out = []
    for case in all_cases:
        dom = case["domain"]
        res = select_abcd(dom, case["task"], case["task_type"], case["trajectories"], seed=SEED)
        print("\n" + "=" * 90)
        print(f"CASE: {dom.upper()} | win=S{case['window']} | uid={case['uid']} | n_trajs={len(case['trajectories'])} (4 nat + {case['expected_tree_leaves']} tree)")
        print(f"  Task: {case['task'][:120]}")
        case_summary = {
            "domain": dom, "window": case["window"], "step": case["step"], "uid": case["uid"],
            "task": case["task"], "task_type": case["task_type"], "n_trajs": len(case["trajectories"]),
            "methods": {},
        }
        for mname in ("A", "B", "C", "D"):
            m = res[mname]
            blk = format_allfail_block_exp008(dom, case["uid"], case["task"], case["task_type"], m["trajs"], case["exp_map"])
            tok_est = int(round(len(blk) / DOMAIN_CPT[dom]))
            lids = [t["leaf_id"] for t in m["trajs"]]
            infos = [res["meta"][lid] for lid in lids]
            print(f"  [{mname}] reason={m['reason']} | lcs={m.get('lcs_dist', '-')} | chars={len(blk)} (~{tok_est} tok)")
            for lid, inf in zip(lids, infos):
                print(f"       -> {lid} | {inf}")
            case_summary["methods"][mname] = {
                "leaf_ids": lids, "infos": infos, "reason": m["reason"],
                "lcs_dist": m.get("lcs_dist"), "chars": len(blk), "est_tokens": tok_est,
                "formatted_block": blk,
            }
        stage1_out.append(case_summary)

    (DIR / "exp009_stage1_results.json").write_text(json.dumps(stage1_out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nSaved Stage 1 results -> {DIR / 'exp009_stage1_results.json'}")


if __name__ == "__main__":
    main()
