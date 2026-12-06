import json
import re
from collections import Counter
from pathlib import Path

EXP007_DIR = Path(r"C:\Users\12538\Documents\Codex\2026-11-30\ai-1-2-3-4-5\work\tree-edge-hub\external_reviews\exp007_reflector_ab")
OUT_DIR = Path(r"C:\Users\12538\Documents\Codex\2026-11-30\ai-1-2-3-4-5\work\tree-edge-hub\external_reviews\exp008_reflector_material")
OUT_DIR.mkdir(parents=True, exist_ok=True)

inputs = json.loads((EXP007_DIR / "exp007_inputs.json").read_text(encoding="utf-8"))
exp007_raw = json.loads((EXP007_DIR / "exp007_raw_results.json").read_text(encoding="utf-8"))

# Exact prompt_tokens from EXP-007 Version B calls (= EXP-008 Version A!)
exact_a_tokens = {}
domain_cpt_acc = {}
for r in exp007_raw["results"]:
    if r["version"] == "B":
        u = r.get("usage") or {}
        pt = u.get("prompt_tokens")
        pc = r["request_meta"]["prompt_chars"]
        if pt:
            exact_a_tokens[r["window_id"]] = int(pt)
            dom = r["domain"]
            domain_cpt_acc.setdefault(dom, []).append(pc / pt)

DOMAIN_CPT = {dom: sum(vs) / len(vs) for dom, vs in domain_cpt_acc.items()}
print("Domain calibrated chars/token (from exact gpt-6.1-sol usage in EXP-007):", {k: round(v, 3) for k, v in DOMAIN_CPT.items()})


def est_tokens(text: str, domain: str) -> int:
    cpt = DOMAIN_CPT.get(domain, 3.8)
    return int(round(len(text) / cpt))


def clean_action_display(turn: dict) -> str:
    """Return an unambiguous, lossless action representation preserving distinct invalid actions."""
    valid = turn.get("valid", True)
    act = str(turn.get("action") or "").strip()
    parsed = str(turn.get("parsed_action") or "").strip()
    exec_act = str(turn.get("executed_env_action") or "").strip()
    raw_resp = str(turn.get("raw_response") or "").strip()

    # Prefer exact action string; if empty fall back to parsed/executed/raw_response
    base = act or parsed or exec_act or raw_resp or "<empty_action>"
    base = re.sub(r"\s+", " ", base).strip()
    if valid is False:
        # Preserve exact raw/executed text so distinct invalid actions never collide
        extra = ""
        exec_norm = re.sub(r"\s+", " ", exec_act).strip()
        if exec_norm and exec_norm not in base:
            extra = f" | env_exec={exec_norm}"
        return f"[INVALID] {base}{extra}"
    return base


def extract_turn_exp_map(turn: dict) -> dict:
    """Extract id -> concise snapshot text from turn's saved task_experiences & step_experiences."""
    out = {}
    for field in ("task_experiences", "step_experiences"):
        for item in (turn.get(field) or []):
            if isinstance(item, dict):
                eid = str(item.get("experience_id") or item.get("id") or "").strip()
                if eid:
                    trig = str(item.get("trigger") or "").strip()
                    rec = str(item.get("recommended_action") or "").strip()
                    out[eid] = f"{trig} -> {rec}" if (trig or rec) else json.dumps(item, ensure_ascii=False)
            elif isinstance(item, str) and item.strip():
                out[item.strip()] = item.strip()
    return out


def parse_webshop_terminal_score(turns: list):
    if not turns:
        return None, "no_turns"
    last_obs = str(turns[-1].get("observation") or "")
    m = re.search(r"Your score \(min 0\.0, max 1\.0\)\s*\[SEP\]\s*([0-9.]+)", last_obs)
    if m:
        return float(m.group(1)), "parsed_from_purchase_obs"
    if "Thank you for shopping with us!" in last_obs:
        return None, "purchased_score_field_missing"
    return 0.0, "no_purchase_max_steps"


def get_rep_reward_str(domain: str, is_success_rep: bool, turns: list, paired_side: dict) -> str:
    if domain == "webshop":
        sc, src = parse_webshop_terminal_score(turns)
        if sc is not None:
            return f"{sc:.3f} ({src})"
        return f"unrecorded ({src})"
    # For ALFWorld & Search-QA: success_turns is winning rep, failed_turns is losing rep
    # Verify against paired_side successes/total so we don't guess when ambiguous
    succ = paired_side.get("success_leaves", paired_side.get("successes"))
    tot = paired_side.get("total")
    if is_success_rep:
        if succ is not None and succ > 0:
            return "1.0 (rep=winning_leaf)"
        return "unrecorded (branch_success_leaves=0)"
    else:
        if succ is not None and tot is not None and succ < tot:
            return "0.0 (rep=losing_leaf)"
        return "unrecorded (branch_all_leaves_succeeded)"


def split_prompt_a_parts(prompt_a: str):
    """Split EXP-007 Version B prompt into (instruction_header, candidates_block, existing_bank_block)."""
    idx_first_h2 = prompt_a.find("\n## ")
    assert idx_first_h2 != -1
    instr = prompt_a[:idx_first_h2].strip()
    rest = prompt_a[idx_first_h2 + 1 :]
    idx_bank = rest.find("\n## Existing Bank")
    assert idx_bank != -1
    cands = rest[:idx_bank].strip()
    bank = rest[idx_bank + 1 :].strip()
    return instr, cands, bank


def get_candidate_header_from_a(domain: str, cands_a: str, idx: int) -> str:
    if domain == "webshop":
        m = re.search(rf"^(### Candidate #{idx}\b.*)$", cands_a, flags=re.M)
    elif domain == "alfworld":
        m = re.search(rf"^(### Example {idx}\b.*)$", cands_a, flags=re.M)
    else:
        m = re.search(rf"^(Example {idx}:)$", cands_a, flags=re.M)
    assert m, f"Header not found for {domain} #{idx}"
    return m.group(1)


def extract_a_candidate_block(domain: str, cands_a: str, idx: int) -> str:
    if domain == "webshop":
        pat = rf"(### Candidate #{idx}\b.*?)(?=\n### Candidate #|\n## |\Z)"
    elif domain == "alfworld":
        pat = rf"(### Example {idx}\b.*?)(?=\n### Example |\n## |\Z)"
    else:
        pat = rf"(Example {idx}:\n.*?)(?=\nExample \d+:|\n## |\Z)"
    m = re.search(pat, cands_a, flags=re.S)
    assert m, f"Block not found for {domain} #{idx}"
    return m.group(1).strip()


def format_candidate_b(domain: str, idx: int, header_line: str, ex: dict, bank_snapshot_map: dict):
    """Build Version B lossless behavioral skeleton + exact-text observation dedup for 1 candidate."""
    fd = int(ex["fork_depth"])
    winner = ex["winner_side"]  # "left" or "right"
    st = ex.get("success_turns") or []
    ft = ex.get("failed_turns") or []

    # Map left (Branch A / no-card) and right (Branch B / with-card)
    if winner == "left":
        left_turns, right_turns = st, ft
        left_is_succ, right_is_succ = True, False
    else:
        left_turns, right_turns = ft, st
        left_is_succ, right_is_succ = False, True

    pr = ex.get("paired_rollout") or {}
    pr_l = pr.get("without_experience") or {}
    pr_r = pr.get("with_experience") or {}

    # Shared prefix by identical node_id
    k = 0
    while k < len(left_turns) and k < len(right_turns) and left_turns[k].get("node_id") == right_turns[k].get("node_id"):
        k += 1
    shared_turns = left_turns[:k]
    left_post = left_turns[k:]
    right_post = right_turns[k:]

    # Build snapshot lookup for experiences (Rule 11: prioritize saved snapshots!)
    exp_snap = dict(bank_snapshot_map)
    cte = ex.get("common_task_experience")
    if isinstance(cte, dict) and cte.get("experience_id"):
        eid = str(cte["experience_id"])
        exp_snap[eid] = f"{cte.get('trigger', '')} -> {cte.get('recommended_action', '')}"
    for ae in (ex.get("added_experiences") or []):
        if isinstance(ae, dict) and ae.get("experience_id"):
            eid = str(ae["experience_id"])
            exp_snap[eid] = f"{ae.get('trigger', '')} -> {ae.get('recommended_action', '')}"
    for t in (shared_turns + left_post + right_post):
        exp_snap.update(extract_turn_exp_map(t))

    # Per-candidate exact-text observation registry (Rule 3 & Rule 4)
    obs_to_id = {}
    obs_list = []
    raw_obs_count = 0
    raw_obs_chars = 0

    def register_obs(obs_text: str):
        nonlocal raw_obs_count, raw_obs_chars
        if obs_text is None:
            return None, False
        s = str(obs_text)
        if not s:
            return None, False
        raw_obs_count += 1
        raw_obs_chars += len(s)
        if s in obs_to_id:
            return obs_to_id[s], False
        oid = f"O{len(obs_list) + 1}"
        obs_to_id[s] = oid
        obs_list.append((oid, s))
        return oid, True

    def format_turn_sequence(turns_seq: list, start_step_num: int, shown_exp_ids: set):
        """Format turns with lossless run-length merging ONLY when (action, obs_id, valid, exp_ids) all match."""
        # First assign obs_id & normalized record for each turn
        records = []
        for offset, t in enumerate(turns_seq):
            step_num = start_step_num + offset
            act_disp = clean_action_display(t)
            valid_flag = bool(t.get("valid", True))
            obs_raw = str(t.get("observation") or "")
            oid, is_first = register_obs(obs_raw)
            te_ids = tuple(str(x) for x in (t.get("task_experience_ids") or []))
            se_ids = tuple(str(x) for x in (t.get("step_experience_ids") or []))
            exp_tuple = (te_ids, se_ids)
            records.append({
                "step_num": step_num,
                "act_disp": act_disp,
                "valid": valid_flag,
                "obs_raw": obs_raw,
                "obs_id": oid,
                "obs_is_first": is_first,
                "exp_tuple": exp_tuple,
            })

        # Run-length merge consecutive identical records (never merge first-time obs definitions or distinct invalid actions)
        lines = []
        prev_exp_tuple = None
        i = 0
        while i < len(records):
            r = records[i]
            # Check experience intervention change
            if r["exp_tuple"] != prev_exp_tuple:
                te_ids, se_ids = r["exp_tuple"]
                all_ids = list(te_ids) + list(se_ids)
                if all_ids:
                    parts = []
                    for eid in all_ids:
                        if eid not in shown_exp_ids:
                            shown_exp_ids.add(eid)
                            parts.append(f"{eid}: {exp_snap.get(eid, '[snapshot_missing]')}")
                        else:
                            parts.append(f"{eid} (shown above)")
                    lines.append(f"    @step {r['step_num']} injected_exp: " + " ; ".join(parts))
                prev_exp_tuple = r["exp_tuple"]

            # Determine run length: only merge if obs_is_first is False for subsequent items AND exact match
            j = i + 1
            while j < len(records):
                rn = records[j]
                if (
                    rn["act_disp"] == r["act_disp"]
                    and rn["valid"] == r["valid"]
                    and rn["obs_id"] == r["obs_id"]
                    and not rn["obs_is_first"]
                    and rn["exp_tuple"] == r["exp_tuple"]
                ):
                    j += 1
                else:
                    break
            count = j - i
            step_lbl = f"s{r['step_num']}" if count == 1 else f"s{r['step_num']}-s{records[j-1]['step_num']} (x{count})"
            if r["obs_id"] is None:
                obs_part = "(no observation)"
            elif r["obs_is_first"]:
                obs_part = f"[{r['obs_id']}] {r['obs_raw']}"
            else:
                obs_part = f"[same displayed text as {r['obs_id']}]"
            lines.append(f"    {step_lbl}: {r['act_disp']} -> {obs_part}")
            i = j
        return lines, [r["act_disp"] for r in records]

    # Assemble candidate block
    meta_lines = [header_line]
    meta_lines.append(f"Task: {ex.get('task', '')}")
    if ex.get("task_type"):
        meta_lines.append(f"Task/Page scope tag: {ex.get('task_type')} | Fork ID: {ex.get('fork_id')} | Fork depth: {fd}")

    # Outcomes (subtree + representative terminal reward)
    l_rew = get_rep_reward_str(domain, left_is_succ, left_turns, pr_l)
    r_rew = get_rep_reward_str(domain, right_is_succ, right_turns, pr_r)
    meta_lines.append(
        f"Outcomes: Branch A (no-card/left: subtree_val={ex.get('left_subtree_rate')}, "
        f"success_leaves={pr_l.get('success_leaves', pr_l.get('successes'))}/{pr_l.get('total')}, rep_reward={l_rew}) "
        f"vs Branch B (with-card/right: subtree_val={ex.get('right_subtree_rate')}, "
        f"success_leaves={pr_r.get('success_leaves', pr_r.get('successes'))}/{pr_r.get('total')}, rep_reward={r_rew}) "
        f"| delta={ex.get('delta')} | winner={winner} | source={ex.get('contrast_source')}"
    )

    shown_exp_ids = set()
    # Common task experience
    if isinstance(cte, dict) and cte.get("experience_id"):
        eid = str(cte["experience_id"])
        shown_exp_ids.add(eid)
        meta_lines.append(f"Common task experience (both branches): [{eid}] {exp_snap[eid]}")
    # Fork added experiences
    added = ex.get("added_experiences") or []
    if added:
        add_strs = []
        for ae in added:
            eid = str(ae.get("experience_id", ""))
            if eid:
                shown_exp_ids.add(eid)
                add_strs.append(f"[{eid}] {exp_snap.get(eid, '[snapshot_missing]')}")
        meta_lines.append("Fork added experience on Branch B: " + " ; ".join(add_strs))
    else:
        meta_lines.append("Fork added experience on Branch B: none (depth-1 or policy-only fork)")

    # Shared prefix section
    prefix_lines = []
    # Check initial observation before turn 1 (e.g. ALFWorld room layout in search_history[0][0])
    sh = ex.get("search_history") or []
    init_obs_text = None
    if domain == "alfworld" and sh and isinstance(sh[0], list) and sh[0]:
        init_obs_text = str(sh[0][0])
    elif domain == "webshop" and sh and isinstance(sh[0], list) and sh[0] and str(sh[0][0]).strip() not in ("'Search'", "Search", ""):
        init_obs_text = str(sh[0][0])

    if init_obs_text:
        oid0, is_first0 = register_obs(init_obs_text)
        prefix_lines.append(f"  Initial observation: [{oid0}] {init_obs_text}")

    if shared_turns:
        prefix_lines.append(f"  Shared prefix ({len(shared_turns)} steps before fork, shown once):")
        p_turn_lines, shared_acts = format_turn_sequence(shared_turns, 1, shown_exp_ids)
        prefix_lines.extend(p_turn_lines)
    else:
        shared_acts = []
        prefix_lines.append("  Shared prefix: (none; fork at episode start, depth=1)")

    # Fork state
    anchor_obs = str(ex.get("anchor_obs") or "")
    if anchor_obs:
        a_oid, a_first = register_obs(anchor_obs)
        if a_first:
            prefix_lines.append(f"  Fork state observation (depth={fd}): [{a_oid}] {anchor_obs}")
        else:
            prefix_lines.append(f"  Fork state observation (depth={fd}): [same displayed text as {a_oid}]")

    # Branch A & Branch B post-fork
    branch_lines = []
    branch_lines.append(f"  Branch A (no-card/left, {len(left_post)} post-fork steps):")
    la_lines, left_acts = format_turn_sequence(left_post, k + 1, set(shown_exp_ids))
    branch_lines.extend(la_lines)

    branch_lines.append(f"  Branch B (with-card/right, {len(right_post)} post-fork steps):")
    rb_lines, right_acts = format_turn_sequence(right_post, k + 1, set(shown_exp_ids))
    branch_lines.extend(rb_lines)

    full_block = "\n".join(meta_lines + prefix_lines + branch_lines)

    # Verify lossless action alignment by parsing emitted step lines back!
    def parse_emitted_actions(emitted_lines):
        rec_acts = []
        for ln in emitted_lines:
            s = ln.strip()
            if s.startswith("@step"):
                continue
            m = re.match(r"^s\d+(?:-s\d+\s+\(x(\d+)\))?:\s+(.*?)\s+->\s+", s)
            assert m, f"Failed to parse emitted line: {s[:120]}"
            cnt = int(m.group(1)) if m.group(1) else 1
            act = m.group(2)
            rec_acts.extend([act] * cnt)
        return rec_acts

    rec_shared = parse_emitted_actions([ln for ln in prefix_lines if ln.startswith("    s")])
    rec_left = parse_emitted_actions(la_lines)
    rec_right = parse_emitted_actions(rb_lines)
    assert rec_shared == shared_acts, f"Shared action mismatch in {ex.get('fork_id')}"
    assert rec_left == left_acts, f"Left action mismatch in {ex.get('fork_id')}"
    assert rec_right == right_acts, f"Right action mismatch in {ex.get('fork_id')}"

    # Compute raw uncompressed observation+action size (if shared prefix repeated on both sides & no obs dedup)
    raw_uncomp_obs_chars = sum(len(str(t.get("observation") or "")) for t in (left_turns + right_turns))
    if init_obs_text:
        raw_uncomp_obs_chars += 2 * len(init_obs_text)
    dedup_obs_chars = sum(len(s) for _, s in obs_list)

    stats = {
        "index": idx,
        "fork_id": ex.get("fork_id"),
        "fork_depth": fd,
        "shared_steps": len(shared_turns),
        "left_post_steps": len(left_post),
        "right_post_steps": len(right_post),
        "total_raw_actions_both_sides": len(left_turns) + len(right_turns),
        "total_unique_actions_skeleton": len(shared_turns) + len(left_post) + len(right_post),
        "emitted_action_lines": sum(1 for ln in (prefix_lines + la_lines + rb_lines) if ln.startswith("    s")),
        "raw_obs_occurrences": raw_obs_count,
        "unique_obs_count": len(obs_list),
        "raw_uncomp_obs_chars": raw_uncomp_obs_chars,
        "dedup_obs_chars": dedup_obs_chars,
        "meta_chars": len("\n".join(meta_lines)),
        "prefix_chars": len("\n".join(prefix_lines)),
        "branches_chars": len("\n".join(branch_lines)),
        "block_b_chars": len(full_block),
        "actions_aligned": True,
    }
    return full_block, stats


def build_all():
    exp008_windows = []
    audit_rows = []

    for w in inputs:
        wid = w["window_id"]
        dom = w["domain"]
        prompt_a = w["prompt_b"]  # EXP-007 Version B = EXP-008 Version A (decoupled rules + V0 material)
        instr_a, cands_a, bank_a = split_prompt_a_parts(prompt_a)

        # Parse bank snapshot map from bank_a text as fallback
        bank_snap = {}
        for ln in bank_a.splitlines():
            m = re.match(r"^- \[([^;\]]+);[^\]]+\]\s*\([^)]+\)\s*(.*)$", ln.strip())
            if m:
                bank_snap[m.group(1).strip()] = m.group(2).strip()

        # Reconstruct section headings from cands_a while replacing candidate bodies with B format
        # Keep exact candidate order (1..N)
        b_blocks = []
        cand_stats = []
        # Add concise note in Version B explaining [O#] exact-text dedup notation (purely structural, no rule change!)
        struct_note = (
            "## Candidate Trajectories (Full Behavioral Skeleton + Exact-Text Observation Dedup)\n"
            "Note: `[O#]` defines the exact full observation text on first appearance in a candidate; "
            "`[same displayed text as O#]` means the environment returned byte-identical observation text "
            "(it does NOT imply hidden internal state is unchanged). `sX-sY (xN)` denotes N consecutive identical steps."
        )
        for idx, ex in enumerate(w["edge_examples"], 1):
            hdr = get_candidate_header_from_a(dom, cands_a, idx)
            blk_b, st = format_candidate_b(dom, idx, hdr, ex, bank_snap)
            b_blocks.append(blk_b)
            cand_stats.append(st)

        cands_b = struct_note + "\n\n" + "\n\n".join(b_blocks)
        prompt_b = instr_a + "\n\n" + cands_b + "\n\n" + bank_a

        # Component stats
        a_chars = len(prompt_a)
        b_chars = len(prompt_b)
        a_tok = exact_a_tokens.get(wid, est_tokens(prompt_a, dom))
        b_tok_est = est_tokens(prompt_b, dom)

        raw_uncomp_obs = sum(s["raw_uncomp_obs_chars"] for s in cand_stats)
        dedup_obs = sum(s["dedup_obs_chars"] for s in cand_stats)
        raw_obs_occ = sum(s["raw_obs_occurrences"] for s in cand_stats)
        uniq_obs = sum(s["unique_obs_count"] for s in cand_stats)
        tot_raw_acts = sum(s["total_raw_actions_both_sides"] for s in cand_stats)
        tot_skel_acts = sum(s["total_unique_actions_skeleton"] for s in cand_stats)
        tot_emit_lines = sum(s["emitted_action_lines"] for s in cand_stats)
        prefix_chars = sum(s["prefix_chars"] for s in cand_stats)
        branches_chars = sum(s["branches_chars"] for s in cand_stats)
        meta_chars = sum(s["meta_chars"] for s in cand_stats)
        # Uncompressed B estimate (without prefix sharing & without obs dedup)
        uncomp_b_chars = b_chars + (raw_uncomp_obs - dedup_obs)
        comp_ratio = round(b_chars / uncomp_b_chars, 3) if uncomp_b_chars else 1.0

        row = {
            "window_id": wid,
            "domain": dom,
            "step": w["step"],
            "num_candidates": len(cand_stats),
            "tot_raw_actions_both_sides": tot_raw_acts,
            "tot_skeleton_actions": tot_skel_acts,
            "tot_emitted_action_lines": tot_emit_lines,
            "raw_obs_occurrences": raw_obs_occ,
            "unique_obs_count": uniq_obs,
            "obs_dedup_pct": round(100 * (1 - uniq_obs / raw_obs_occ), 1) if raw_obs_occ else 0.0,
            "obs_char_compression_pct": round(100 * (1 - dedup_obs / raw_uncomp_obs), 1) if raw_uncomp_obs else 0.0,
            "uncomp_b_chars": uncomp_b_chars,
            "b_vs_uncomp_ratio": comp_ratio,
            "a_chars": a_chars,
            "a_tokens_exact": a_tok,
            "b_chars": b_chars,
            "b_tokens_est": b_tok_est,
            "b_over_a_ratio": round(b_chars / a_chars, 2),
            "instr_chars": len(instr_a),
            "bank_chars": len(bank_a),
            "prefix_chars": prefix_chars,
            "branches_chars": branches_chars,
            "meta_chars": meta_chars,
            "all_actions_aligned": all(s["actions_aligned"] for s in cand_stats),
        }
        audit_rows.append(row)
        exp008_windows.append({
            "window_id": wid,
            "domain": dom,
            "step": w["step"],
            "historical_empty": w["historical_empty"],
            "candidate_meta": w["candidate_meta"],
            "prompt_a": prompt_a,
            "prompt_b": prompt_b,
            "audit": row,
            "cand_stats": cand_stats,
        })
        print(
            f"[{wid:14s}] cands={row['num_candidates']:2d} acts={tot_raw_acts:3d}->{tot_skel_acts:3d}(lines={tot_emit_lines:3d}) "
            f"obs={raw_obs_occ:3d}->{uniq_obs:3d} (-{row['obs_dedup_pct']:4.1f}%) "
            f"A={a_chars:6d}ch/{a_tok:5d}tok | B={b_chars:6d}ch/~{b_tok_est:5d}tok ({row['b_over_a_ratio']:.2f}x A) "
            f"aligned={row['all_actions_aligned']}"
        )

    (OUT_DIR / "exp008_inputs.json").write_text(json.dumps(exp008_windows, ensure_ascii=False, indent=2), encoding="utf-8")
    (OUT_DIR / "exp008_stage1_audit.json").write_text(json.dumps({"domain_cpt": DOMAIN_CPT, "windows": audit_rows}, ensure_ascii=False, indent=2), encoding="utf-8")

    # Build the 3 mandatory full side-by-side case studies
    targets = [
        ("alfworld_S120", 4, "ALFWorld S120 Example 4"),
        ("webshop_S50", 5, "WebShop S50 Candidate #5"),
        ("search_qa_S10", 5, "Search-QA S10 Example 5"),
    ]
    case_md = ["# EXP-008 第一阶段：三个必选完整对照样例", ""]
    for wid, idx, title in targets:
        w = next(x for x in inputs if x["window_id"] == wid)
        w8 = next(x for x in exp008_windows if x["window_id"] == wid)
        dom = w["domain"]
        ex = w["edge_examples"][idx - 1]
        _, cands_a, _ = split_prompt_a_parts(w8["prompt_a"])
        blk_a = extract_a_candidate_block(dom, cands_a, idx)
        blk_b = extract_a_candidate_block(dom, w8["prompt_b"], idx)
        st = w8["cand_stats"][idx - 1]

        # Build concise lossless raw trajectory dump (all steps of left & right)
        winner = ex["winner_side"]
        l_turns = ex["success_turns"] if winner == "left" else ex["failed_turns"]
        r_turns = ex["failed_turns"] if winner == "left" else ex["success_turns"]

        case_md.append(f"## {title} (`{wid}`, `fork_id={ex['fork_id']}`, `depth={ex['fork_depth']}`)")
        case_md.append("")
        case_md.append(f"- **A 版字符 / 估算 Token**：`{len(blk_a)}` chars / `~{est_tokens(blk_a, dom)}` tokens")
        case_md.append(f"- **B 版字符 / 估算 Token**：`{len(blk_b)}` chars / `~{est_tokens(blk_b, dom)}` tokens（相对 A `{len(blk_b)/len(blk_a):.2f}x`）")
        case_md.append(f"- **B 版去重统计**：原始双分支动作 `{st['total_raw_actions_both_sides']}` 步 → 共享前缀去重后 `{st['total_unique_actions_skeleton']}` 步 → 连续重复段合并后 `{st['emitted_action_lines']}` 行；原始观测 `{st['raw_obs_occurrences']}` 次 → 精确文本去重后 `{st['unique_obs_count']}` 个唯一观测（观测字符 `{st['raw_uncomp_obs_chars']}` → `{st['dedup_obs_chars']}`，压缩 `{100*(1-st['dedup_obs_chars']/max(1,st['raw_uncomp_obs_chars'])):.1f}%`）。")
        case_md.append("")
        case_md.append("### 1) 原始历史轨迹骨架（全部原始步数与动作、观测长度）")
        case_md.append(f"- Left (Branch A, no-card): `{len(l_turns)}` steps | Right (Branch B, with-card): `{len(r_turns)}` steps | Shared prefix: `{st['shared_steps']}` steps")
        case_md.append("```text")
        case_md.append(f"LEFT ({len(l_turns)} steps):")
        for ti, t in enumerate(l_turns, 1):
            obs_s = str(t.get("observation") or "").replace("\n", " ")
            case_md.append(f"  L s{ti:02d} [d={t.get('depth')} valid={t.get('valid')} exp={t.get('experience_ids')}]: {t.get('action')} -> (len={len(obs_s)}) {obs_s[:140]}{'...' if len(obs_s)>140 else ''}")
        case_md.append(f"RIGHT ({len(r_turns)} steps):")
        for ti, t in enumerate(r_turns, 1):
            obs_s = str(t.get("observation") or "").replace("\n", " ")
            case_md.append(f"  R s{ti:02d} [d={t.get('depth')} valid={t.get('valid')} exp={t.get('experience_ids')}]: {t.get('action')} -> (len={len(obs_s)}) {obs_s[:140]}{'...' if len(obs_s)>140 else ''}")
        case_md.append("```")
        case_md.append("")
        case_md.append("### 2) A 版实际展示素材（现役 V0 格式化）")
        case_md.append("```text")
        case_md.append(blk_a)
        case_md.append("```")
        case_md.append("")
        case_md.append("### 3) B 版完整展示素材（完整行为骨架 + 结构性观测去重）")
        case_md.append("```text")
        case_md.append(blk_b)
        case_md.append("```")
        case_md.append("")

    (OUT_DIR / "exp008_three_cases.md").write_text("\n".join(case_md) + "\n", encoding="utf-8")
    print(f"\nSaved inputs + Stage 1 audit + 3 mandatory cases to {OUT_DIR}")


if __name__ == "__main__":
    build_all()
