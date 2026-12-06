import json
from collections import Counter, defaultdict
from pathlib import Path

BASE11 = Path(r"C:\Users\12538\Documents\Codex\2026-11-30\ai-1-2-3-4-5\work\tree-edge-hub\external_reviews\exp011_repr_comparison")
BASE10 = Path(r"C:\Users\12538\Documents\Codex\2026-11-30\ai-1-2-3-4-5\work\tree-edge-hub\external_reviews\exp010_retrieval_repr")
OUT12 = Path(r"C:\Users\12538\Documents\Codex\2026-11-30\ai-1-2-3-4-5\work\tree-edge-hub\external_reviews\exp012_oracle_coverage")

rankings = json.loads((BASE11 / "exp011_rankings.json").read_text(encoding="utf-8-sig"))
labels11 = json.loads((BASE11 / "exp011_blind_labels.json").read_text(encoding="utf-8-sig"))
new_labels = json.loads((OUT12 / "exp012_new_and_reverified_labels.json").read_text(encoding="utf-8-sig"))
pairs_meta = {p["pair_key"]: p for p in json.loads((OUT12 / "exp012_pairs_to_label.json").read_text(encoding="utf-8-sig"))}

# Merge: start from EXP-011 labels, overwrite re-verified pairs and add new 589 pairs
labels12 = dict(labels11)
for k, v in new_labels.items():
    labels12[k] = v
(OUT12 / "exp012_merged_blind_labels.json").write_text(json.dumps(labels12, ensure_ascii=False, indent=2), encoding="utf-8")

def norm_scope(task_type):
    t = str(task_type or "").strip().lower()
    if t == "pick_and_place":
        return "pick_and_place_simple"
    if t in ("", "general", "unknown", "all", "alfworld_general", "alfworld_unknown"):
        return "general"
    return t

def scope_match(raw_q_scope, item_obj):
    if not raw_q_scope:
        return True
    raw_q_scope = str(raw_q_scope).strip().lower()
    if "@" in raw_q_scope:
        q_base, q_phase = raw_q_scope.split("@", 1)
        q_scope = norm_scope(q_base)
    else:
        q_scope, q_phase = norm_scope(raw_q_scope), ""
    it_scope = norm_scope(item_obj.get("task_type"))
    if q_scope != "general" and it_scope != "general" and it_scope != q_scope:
        return False
    it_phase = str(item_obj.get("phase_scope") or "").strip().lower()
    if q_phase:
        if it_phase and it_phase not in ("any", q_phase):
            return False
    elif q_scope == "general" and it_phase and it_phase != "any":
        return False
    return True

banks_by_dom = {
    dom: json.loads((BASE10 / f"data_{dom}.json").read_text(encoding="utf-8-sig"))["banks"]
    for dom in ("webshop", "alfworld", "search_qa")
}

# 1. Re-verification audit diff (195 pairs)
reverify_diff = Counter()
reverify_by_dom = defaultdict(Counter)
reverify_examples = []
for pkey, p in pairs_meta.items():
    if p["tag"] != "reverify_full_context":
        continue
    old_l = labels11[pkey]["label"]
    new_l = labels12[pkey]["label"]
    reverify_diff[f"{old_l}->{new_l}"] += 1
    reverify_by_dom[f"{p['domain']}/{p['pool']}"][f"{old_l}->{new_l}"] += 1
    if old_l != new_l and len(reverify_examples) < 15:
        reverify_examples.append({
            "pair_key": pkey,
            "slice": f"{p['domain']}/{p['pool']}",
            "old_label": old_l,
            "new_label": new_l,
            "old_reason": labels11[pkey].get("reason", ""),
            "new_reason": labels12[pkey].get("reason", ""),
        })

# 2. Classify every query into Oracle state + active A retrieval state + 5-way failure decomposition
query_records = []
still_unlabeled_after_reverify = []

for dom in ("webshop", "alfworld", "search_qa"):
    for pool in ("task", "step"):
        pk = "task_experiences" if pool == "task" else "step_experiences"
        for q in rankings["domains"][dom][pool]:
            qid = q["query_id"]
            pool_items = banks_by_dom[dom][str(q["bank_step"])][pk]
            q_scope = "" if dom == "search_qa" else (q.get("scope") or "")
            elig = [it for it in pool_items if scope_match(q_scope, it)]

            elig_lbls = []
            unlab_eids = []
            oracle_eids = []
            for it in elig:
                eid = it["experience_id"]
                k = f"{qid}||{eid}"
                if k in labels12:
                    v = labels12[k]["label"]
                    elig_lbls.append(v)
                    if v == 2:
                        oracle_eids.append(eid)
                else:
                    unlab_eids.append(eid)

            if not elig:
                oracle_status = "empty_pool"
            elif 2 in elig_lbls:
                oracle_status = "oracle_has_2"
            elif unlab_eids:
                # Happens only if a previously oracle_2 query lost its 2 during re-verification and has unlabeled cards left
                oracle_status = "incomplete_after_reverify"
                still_unlabeled_after_reverify.append((qid, len(unlab_eids), unlab_eids))
            elif -1 in elig_lbls:
                oracle_status = "insufficient_info"
            elif 1 in elig_lbls:
                oracle_status = "only_partial_1"
            else:
                oracle_status = "confirmed_none_0"

            # Active A representation
            mA = q["methods"]["A"]
            a_ung = mA["sem_top3"]
            a_gat = mA["sem_gated_top3"]
            a_top1_ung_lbl = labels12[f"{qid}||{a_ung[0]['exp_id']}"]["label"] if a_ung else None
            a_top3_ung_cov2 = any(labels12[f"{qid}||{x['exp_id']}"]["label"] == 2 for x in a_ung)
            a_top1_gat_lbl = labels12[f"{qid}||{a_gat[0]['exp_id']}"]["label"] if a_gat else None
            a_top3_gat_cov2 = any(labels12[f"{qid}||{x['exp_id']}"]["label"] == 2 for x in a_gat)

            # Mutually exclusive 6-way decomposition (Success + 5 Failure Modes) for Active A (Real Threshold Top-1)
            if oracle_status == "empty_pool":
                decomp = "fail_empty_pool"
            elif a_top1_gat_lbl == 2:
                decomp = "success_top1_gated"
            elif oracle_status in ("only_partial_1", "confirmed_none_0"):
                decomp = "fail_no_applicable_in_bank"
            elif oracle_status == "insufficient_info":
                decomp = "fail_insufficient_info"
            elif oracle_status == "oracle_has_2":
                if a_top1_ung_lbl == 2:
                    decomp = "fail_thresh_reject_top1"
                else:
                    decomp = "fail_rank_top1"
            else:
                decomp = "incomplete"

            query_records.append({
                "query_id": qid,
                "domain": dom,
                "pool": pool,
                "era": q.get("era"),
                "bank_step": q.get("bank_step"),
                "scope": q_scope,
                "n_eligible": len(elig),
                "n_oracle_2": len(oracle_eids),
                "oracle_eids": oracle_eids,
                "oracle_status": oracle_status,
                "a_top1_ung_eid": a_ung[0]["exp_id"] if a_ung else None,
                "a_top1_ung_sim": a_ung[0]["sim"] if a_ung else None,
                "a_top1_ung_lbl": a_top1_ung_lbl,
                "a_top3_ung_cov2": a_top3_ung_cov2,
                "a_top1_gat_lbl": a_top1_gat_lbl,
                "a_top3_gat_cov2": a_top3_gat_cov2,
                "decomp": decomp,
                "threshold": q.get("threshold"),
                "query_text": q.get("query_text", "")[:240],
            })

def summarize(recs):
    n = len(recs)
    st = Counter(r["oracle_status"] for r in recs)
    dc = Counter(r["decomp"] for r in recs)
    n_ora = st["oracle_has_2"]
    a_t1_ung = sum(1 for r in recs if r["a_top1_ung_lbl"] == 2)
    a_t3_ung = sum(1 for r in recs if r["a_top3_ung_cov2"])
    a_t1_gat = sum(1 for r in recs if r["a_top1_gat_lbl"] == 2)
    a_t3_gat = sum(1 for r in recs if r["a_top3_gat_cov2"])
    pct = lambda x, d: round(100.0 * x / d, 1) if d else 0.0
    return {
        "n": n,
        "empty_pool": st["empty_pool"], "empty_pool_pct": pct(st["empty_pool"], n),
        "oracle_cov": n_ora, "oracle_cov_pct": pct(n_ora, n),
        "only_partial": st["only_partial_1"], "only_partial_pct": pct(st["only_partial_1"], n),
        "confirmed_none": st["confirmed_none_0"], "confirmed_none_pct": pct(st["confirmed_none_0"], n),
        "insufficient": st["insufficient_info"], "insufficient_pct": pct(st["insufficient_info"], n),
        "a_top1_ung_pct": pct(a_t1_ung, n),
        "a_top3_ung_pct": pct(a_t3_ung, n),
        "a_top1_gat_pct": pct(a_t1_gat, n),
        "a_top3_gat_pct": pct(a_t3_gat, n),
        "cond_top1_ung_given_oracle_pct": pct(a_t1_ung, n_ora),
        "cond_top3_ung_given_oracle_pct": pct(a_t3_ung, n_ora),
        "cond_top1_gat_given_oracle_pct": pct(a_t1_gat, n_ora),
        "cond_top3_gat_given_oracle_pct": pct(a_t3_gat, n_ora),
        "decomp_counts": dict(dc),
        "decomp_pct": {k: pct(dc[k], n) for k in ("success_top1_gated", "fail_empty_pool", "fail_no_applicable_in_bank", "fail_rank_top1", "fail_thresh_reject_top1", "fail_insufficient_info")},
    }

summary = {
    "still_unlabeled_after_reverify": still_unlabeled_after_reverify,
    "reverify_diff": dict(reverify_diff),
    "reverify_by_dom": {k: dict(v) for k, v in reverify_by_dom.items()},
    "reverify_examples": reverify_examples,
    "by_slice": {},
    "by_era": {},
    "by_slice_era": {},
    "query_records": query_records,
}

slices = [
    ("webshop/task", [r for r in query_records if r["domain"] == "webshop" and r["pool"] == "task"]),
    ("webshop/step", [r for r in query_records if r["domain"] == "webshop" and r["pool"] == "step"]),
    ("alfworld/task", [r for r in query_records if r["domain"] == "alfworld" and r["pool"] == "task"]),
    ("alfworld/step", [r for r in query_records if r["domain"] == "alfworld" and r["pool"] == "step"]),
    ("search_qa/task", [r for r in query_records if r["domain"] == "search_qa" and r["pool"] == "task"]),
    ("search_qa/step", [r for r in query_records if r["domain"] == "search_qa" and r["pool"] == "step"]),
    ("AGG/task_90", [r for r in query_records if r["pool"] == "task"]),
    ("AGG/step_89", [r for r in query_records if r["pool"] == "step"]),
    ("AGG/all_179", query_records),
]
for name, recs in slices:
    summary["by_slice"][name] = summarize(recs)
    for era in ("early", "mid", "late"):
        summary["by_slice_era"][f"{name}|{era}"] = summarize([r for r in recs if r["era"] == era])

for era in ("early", "mid", "late"):
    summary["by_era"][era] = summarize([r for r in query_records if r["era"] == era])

(OUT12 / "exp012_metrics.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

print("STILL UNLABELED AFTER REVERIFY:", still_unlabeled_after_reverify)
print("\n=== RE-VERIFICATION DIFF (195 pairs: old_truncated -> new_full_context) ===")
print("  ALL:", dict(reverify_diff))
for k, v in reverify_by_dom.items():
    print(f"  {k}: {dict(v)}")

print("\n=== ORACLE COVERAGE & ACTIVE-A RETRIEVAL BY SLICE ===")
print("Slice          | N  | Empty | OraCov | Part1 | None0 | Insuf | A_T1u | A_T3u | A_T1g | T1u|Ora | T3u|Ora | T1g|Ora")
for name, _ in slices:
    s = summary["by_slice"][name]
    print(f"{name:14s} | {s['n']:2d} | {s['empty_pool_pct']:4.1f}% | {s['oracle_cov_pct']:5.1f}% | {s['only_partial_pct']:4.1f}% | {s['confirmed_none_pct']:4.1f}% | {s['insufficient_pct']:4.1f}% | {s['a_top1_ung_pct']:4.1f}% | {s['a_top3_ung_pct']:4.1f}% | {s['a_top1_gat_pct']:4.1f}% | {s['cond_top1_ung_given_oracle_pct']:6.1f}% | {s['cond_top3_ung_given_oracle_pct']:6.1f}% | {s['cond_top1_gat_given_oracle_pct']:6.1f}%")

print("\n=== 5-WAY FAILURE DECOMPOSITION (Active A Real Threshold Top-1) ===")
print("Slice          | Succ  | Empty | NoApp | RankF | ThrRej| Insuf")
for name, _ in slices:
    d = summary["by_slice"][name]["decomp_pct"]
    print(f"{name:14s} | {d['success_top1_gated']:4.1f}% | {d['fail_empty_pool']:4.1f}% | {d['fail_no_applicable_in_bank']:4.1f}% | {d['fail_rank_top1']:4.1f}% | {d['fail_thresh_reject_top1']:4.1f}% | {d['fail_insufficient_info']:4.1f}%")

print("\n=== BY ERA (ALL 179) ===")
for era in ("early", "mid", "late"):
    s = summary["by_era"][era]
    d = s["decomp_pct"]
    print(f"  {era:5s} (N={s['n']:2d}): Empty={s['empty_pool_pct']:4.1f}% OraCov={s['oracle_cov_pct']:5.1f}% Part1={s['only_partial_pct']:4.1f}% None0={s['confirmed_none_pct']:4.1f}% Ins={s['insufficient_pct']:4.1f}% | A_T1g={s['a_top1_gat_pct']:4.1f}% | T1u|Ora={s['cond_top1_ung_given_oracle_pct']:5.1f}% T1g|Ora={s['cond_top1_gat_given_oracle_pct']:5.1f}% | RankF={d['fail_rank_top1']:4.1f}% ThrRej={d['fail_thresh_reject_top1']:4.1f}%")
