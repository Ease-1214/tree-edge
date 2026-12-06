import json
import math
import random
from collections import Counter, defaultdict
from pathlib import Path

OUT12 = Path(r"C:\Users\12538\Documents\Codex\2026-11-30\ai-1-2-3-4-5\work\tree-edge-hub\external_reviews\exp012_oracle_coverage")
OUT14 = Path(r"C:\Users\12538\Documents\Codex\2026-11-30\ai-1-2-3-4-5\work\tree-edge-hub\external_reviews\exp014_discriminator")

pairs = json.loads((OUT14 / "exp014_all_1356_pairs.json").read_text(encoding="utf-8-sig"))
lbl12 = json.loads((OUT12 / "exp012_merged_blind_labels.json").read_text(encoding="utf-8-sig"))
rem190 = json.loads((OUT14 / "exp014_remaining_190_labels.json").read_text(encoding="utf-8-sig"))
b_scores = json.loads((OUT14 / "exp014_group_b_scores.json").read_text(encoding="utf-8-sig"))
c_data = json.loads((OUT14 / "exp014_group_c_scores.json").read_text(encoding="utf-8-sig"))
d_data = json.loads((OUT14 / "exp014_group_d_scores.json").read_text(encoding="utf-8-sig"))
c_scores = c_data["scores"]
d_scores = d_data["scores"]

# Merge full 1,356 reference labels
ref_labels = dict(lbl12)
ref_labels.update(rem190)
(OUT14 / "exp014_full_1356_reference_labels.json").write_text(json.dumps(ref_labels, ensure_ascii=False, indent=2), encoding="utf-8")

# Attach all 4 groups' scores + ref label to every pair
rows = []
for p in pairs:
    pk = p["pair_key"]
    r_rec = ref_labels[pk]
    c_rec = c_scores[pk]
    d_rec = d_scores[pk]
    rows.append({
        **p,
        "ref_label": int(r_rec["label"]),
        "ref_reason": r_rec.get("reason", ""),
        "b_sim": float(b_scores[pk]),
        "c_prob_yes": float(c_rec["prob_yes"]),
        "c_logit_diff": float(c_rec["logit_diff"]),
        "d_pred_label": int(d_rec["pred_label"]),
        "d_prob_2": float(d_rec["prob_2"]),
        "d_logit_2_minus_0": float(d_rec["logit_2_minus_0"]),
        "d_reason": d_rec.get("reason", ""),
    })

(OUT14 / "exp014_full_1356_scored_table.json").write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")


def roc_auc(pos, neg):
    if not pos or not neg:
        return None
    w = 0.0
    for a in pos:
        for b in neg:
            if a > b:
                w += 1.0
            elif a == b:
                w += 0.5
    return round(w / (len(pos) * len(neg)), 4)


def pr_auc(sy):
    n_pos = sum(1 for _, y in sy if y == 1)
    if n_pos == 0:
        return None
    ordered = sorted(sy, key=lambda x: (-x[0], -x[1]))
    tp = 0
    ap = 0.0
    for i, (_, y) in enumerate(ordered, start=1):
        if y == 1:
            tp += 1
            ap += tp / i
    return round(ap / n_pos, 4)


def recall_at_precision(sy, target_prec):
    """Find max recall achievable at Precision >= target_prec on diagnostic PR curve."""
    n_pos = sum(1 for _, y in sy if y == 1)
    if n_pos == 0:
        return None
    ordered = sorted(sy, key=lambda x: (-x[0], -x[1]))
    tp = 0
    best = None
    # Group ties by score so we evaluate valid threshold cutoffs
    i = 0
    n = len(ordered)
    while i < n:
        sc = ordered[i][0]
        j = i
        while j < n and ordered[j][0] == sc:
            if ordered[j][1] == 1:
                tp += 1
            j += 1
        prec = tp / j
        rec = tp / n_pos
        if prec >= target_prec:
            best = {"recall_pct": round(100.0 * rec, 1), "n_tp": tp, "n_pred_pos": j, "prec_pct": round(100.0 * prec, 1), "cutoff": round(sc, 4)}
        i = j
    return best


def within_query_2v0(sub_rows, score_fn):
    by_q = defaultdict(list)
    for r in sub_rows:
        by_q[r["query_id"]].append(r)
    concs = []
    invs = 0
    n_q = 0
    for qid, qrs in by_q.items():
        ps = [score_fn(x) for x in qrs if x["ref_label"] == 2]
        ns = [score_fn(x) for x in qrs if x["ref_label"] == 0]
        if not ps or not ns:
            continue
        n_q += 1
        w = 0.0
        for a in ps:
            for b in ns:
                if a > b:
                    w += 1.0
                elif a == b:
                    w += 0.5
        concs.append(w / (len(ps) * len(ns)))
        if max(ns) > max(ps):
            invs += 1
    if not n_q:
        return {"n_q": 0, "conc": None, "inv_pct": None}
    return {
        "n_q": n_q,
        "conc": round(sum(concs) / n_q, 4),
        "inv_pct": round(100.0 * invs / n_q, 1),
    }


def op_point_metrics(sub_rows, pred_pos_fn):
    valid = [r for r in sub_rows if r["ref_label"] in (2, 1, 0)]
    tp = sum(1 for r in valid if r["ref_label"] == 2 and pred_pos_fn(r))
    fn = sum(1 for r in valid if r["ref_label"] == 2 and not pred_pos_fn(r))
    fp_rest = sum(1 for r in valid if r["ref_label"] in (1, 0) and pred_pos_fn(r))
    tn_rest = sum(1 for r in valid if r["ref_label"] in (1, 0) and not pred_pos_fn(r))
    fp_0 = sum(1 for r in valid if r["ref_label"] == 0 and pred_pos_fn(r))
    tn_0 = sum(1 for r in valid if r["ref_label"] == 0 and not pred_pos_fn(r))
    prec = round(100.0 * tp / (tp + fp_rest), 1) if (tp + fp_rest) else None
    rec = round(100.0 * tp / (tp + fn), 1) if (tp + fn) else None
    fpr_rest = round(100.0 * fp_rest / (fp_rest + tn_rest), 1) if (fp_rest + tn_rest) else None
    fpr_0 = round(100.0 * fp_0 / (fp_0 + tn_0), 1) if (fp_0 + tn_0) else None
    fnr = round(100.0 * fn / (tp + fn), 1) if (tp + fn) else None
    return {
        "prec_pct": prec,
        "rec_pct": rec,
        "wrong_accept_rest_pct": fpr_rest,
        "wrong_accept_0_pct": fpr_0,
        "app_reject_pct": fnr,
        "tp": tp, "fn": fn, "fp_rest": fp_rest, "fp_0": fp_0,
    }


def query_level_eval(all_qids_in_slice, rows_by_q, select_fn):
    """select_fn(qrs) -> chosen row or None (reject). Evaluates over ALL queries including empty-pool queries."""
    n = len(all_qids_in_slice)
    corr = 0
    wrong0 = 0
    non2 = 0
    rej = 0
    n_ora = 0
    corr_ora = 0
    n_noora = 0
    rej_noora = 0
    for qid in all_qids_in_slice:
        qrs = rows_by_q.get(qid, [])
        has_ora = any(r["ref_label"] == 2 for r in qrs)
        if has_ora:
            n_ora += 1
        else:
            n_noora += 1
        chosen = select_fn(qrs)
        if chosen is None:
            rej += 1
            if not has_ora:
                rej_noora += 1
        else:
            if chosen["ref_label"] == 2:
                corr += 1
                if has_ora:
                    corr_ora += 1
            else:
                non2 += 1
                if chosen["ref_label"] == 0:
                    wrong0 += 1
    pct = lambda v, d: round(100.0 * v / d, 1) if d else 0.0
    return {
        "n_q": n,
        "n_ora": n_ora,
        "n_noora": n_noora,
        "correct_supply_pct": pct(corr, n),
        "wrong0_inject_pct": pct(wrong0, n),
        "non2_inject_pct": pct(non2, n),
        "reject_pct": pct(rej, n),
        "cond_supply_given_ora_pct": pct(corr_ora, n_ora),
        "correct_reject_when_noora_pct": pct(rej_noora, n_noora),
    }


# Load all 179 query metadata (including 14 empty-pool queries!)
BASE11 = Path(r"C:\Users\12538\Documents\Codex\2026-11-30\ai-1-2-3-4-5\work\tree-edge-hub\external_reviews\exp011_repr_comparison")
r11 = json.loads((BASE11 / "exp011_rankings.json").read_text(encoding="utf-8-sig"))
all_qmeta = {}
for dom in ("webshop", "alfworld", "search_qa"):
    for pool in ("task", "step"):
        for q in r11["domains"][dom][pool]:
            all_qmeta[q["query_id"]] = {
                "query_id": q["query_id"],
                "domain": dom,
                "pool": pool,
                "question_cluster": q.get("question_cluster") or q["query_id"],
                "threshold": q.get("threshold"),
            }

rows_by_q = defaultdict(list)
for r in rows:
    rows_by_q[r["query_id"]].append(r)

# Question-clustered 50/50 Calibration / Test split (stratified by domain x pool)
rng = random.Random(2026014)
calib_qids = set()
test_qids = set()
for dom in ("webshop", "alfworld", "search_qa"):
    for pool in ("task", "step"):
        cl_map = defaultdict(list)
        for qid, qm in all_qmeta.items():
            if qm["domain"] == dom and qm["pool"] == pool:
                cl_map[qm["question_cluster"]].append(qid)
        cls = sorted(cl_map.keys())
        rng.shuffle(cls)
        half = len(cls) // 2
        for cl in cls[:half]:
            calib_qids.update(cl_map[cl])
        for cl in cls[half:]:
            test_qids.update(cl_map[cl])

def best_f1_threshold(sub_rows, score_fn):
    valid = [(score_fn(r), 1 if r["ref_label"] == 2 else 0) for r in sub_rows if r["ref_label"] in (2, 1, 0)]
    if not valid:
        return 0.5
    cands = sorted(set(s for s, _ in valid))
    best_th, best_f1 = cands[len(cands) // 2], -1.0
    for th in cands:
        tp = sum(1 for s, y in valid if s >= th and y == 1)
        fp = sum(1 for s, y in valid if s >= th and y == 0)
        fn = sum(1 for s, y in valid if s < th and y == 1)
        f1 = (2 * tp) / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0
        if f1 > best_f1:
            best_f1 = f1
            best_th = th
    return round(best_th, 4)

calib_rows = [r for r in rows if r["query_id"] in calib_qids]
test_rows = [r for r in rows if r["query_id"] in test_qids]
th_cal_C = best_f1_threshold(calib_rows, lambda r: r["c_prob_yes"])
th_cal_D = best_f1_threshold(calib_rows, lambda r: r["d_prob_2"])
th_cal_B = best_f1_threshold(calib_rows, lambda r: r["b_sim"])

# Define methods
METHODS = {
    "A_orig_embed": {
        "score": lambda r: r["a_sim"],
        "pred_pos": lambda r: r["a_sim"] >= r["threshold"],
        "select": lambda qrs: max([r for r in qrs if r["a_sim"] >= r["threshold"]], key=lambda r: (r["a_sim"], -r["a_rank"]), default=None),
    },
    "B_fullctx_embed": {
        "score": lambda r: r["b_sim"],
        "pred_pos": lambda r: r["b_sim"] >= r["threshold"],
        "select": lambda qrs: max([r for r in qrs if r["b_sim"] >= r["threshold"]], key=lambda r: r["b_sim"], default=None),
    },
    "C_reranker_0.6B": {
        "score": lambda r: r["c_prob_yes"],
        "pred_pos": lambda r: r["c_prob_yes"] >= 0.5,
        "select": lambda qrs: max([r for r in qrs if r["c_prob_yes"] >= 0.5], key=lambda r: r["c_prob_yes"], default=None),
    },
    "D_instruct_7B_prob2": {
        "score": lambda r: r["d_prob_2"],
        "pred_pos": lambda r: r["d_pred_label"] == 2,
        "select": lambda qrs: max([r for r in qrs if r["d_pred_label"] == 2], key=lambda r: (r["d_prob_2"], r["d_logit_2_minus_0"]), default=None),
    },
}

slice_defs = [
    ("webshop/task", lambda x: x["domain"] == "webshop" and x["pool"] == "task"),
    ("webshop/step", lambda x: x["domain"] == "webshop" and x["pool"] == "step"),
    ("alfworld/task", lambda x: x["domain"] == "alfworld" and x["pool"] == "task"),
    ("alfworld/step", lambda x: x["domain"] == "alfworld" and x["pool"] == "step"),
    ("search_qa/task", lambda x: x["domain"] == "search_qa" and x["pool"] == "task"),
    ("search_qa/step", lambda x: x["domain"] == "search_qa" and x["pool"] == "step"),
    ("AGG/task", lambda x: x["pool"] == "task"),
    ("AGG/step", lambda x: x["pool"] == "step"),
    ("AGG/all", lambda x: True),
]

out = {
    "ref_label_counts": dict(Counter(r["ref_label"] for r in rows)),
    "info_quality_counts": dict(Counter(r["info_quality"] for r in rows)),
    "cost_C": c_data["cost"],
    "cost_D": d_data["cost"],
    "calib_test_split": {
        "n_calib_q": len(calib_qids), "n_test_q": len(test_qids),
        "n_calib_pairs": len(calib_rows), "n_test_pairs": len(test_rows),
        "th_cal_B": th_cal_B, "th_cal_C": th_cal_C, "th_cal_D": th_cal_D,
        "test_pairwise": {
            "A_active": op_point_metrics(test_rows, lambda r: r["a_sim"] >= r["threshold"]),
            "B_cal": op_point_metrics(test_rows, lambda r: r["b_sim"] >= th_cal_B),
            "C_cal": op_point_metrics(test_rows, lambda r: r["c_prob_yes"] >= th_cal_C),
            "D_discrete": op_point_metrics(test_rows, lambda r: r["d_pred_label"] == 2),
            "D_cal": op_point_metrics(test_rows, lambda r: r["d_prob_2"] >= th_cal_D),
        },
        "test_query_level": {
            "A_active": query_level_eval(sorted(test_qids), rows_by_q, METHODS["A_orig_embed"]["select"]),
            "B_cal": query_level_eval(sorted(test_qids), rows_by_q, lambda qrs: max([r for r in qrs if r["b_sim"] >= th_cal_B], key=lambda r: r["b_sim"], default=None)),
            "C_cal": query_level_eval(sorted(test_qids), rows_by_q, lambda qrs: max([r for r in qrs if r["c_prob_yes"] >= th_cal_C], key=lambda r: r["c_prob_yes"], default=None)),
            "D_discrete": query_level_eval(sorted(test_qids), rows_by_q, METHODS["D_instruct_7B_prob2"]["select"]),
            "D_cal": query_level_eval(sorted(test_qids), rows_by_q, lambda qrs: max([r for r in qrs if r["d_prob_2"] >= th_cal_D], key=lambda r: r["d_prob_2"], default=None)),
        },
    },
    "slices": {},
}

for sname, pred in slice_defs:
    s_rows = [r for r in rows if pred(r)]
    s_qids = [qid for qid, qm in all_qmeta.items() if pred(qm)]
    s_res = {
        "n_pairs": len(s_rows),
        "n_queries": len(s_qids),
        "ref_counts": dict(Counter(r["ref_label"] for r in s_rows)),
        "methods": {},
    }
    for mname, mcfg in METHODS.items():
        sc = mcfg["score"]
        p2 = [sc(r) for r in s_rows if r["ref_label"] == 2]
        p0 = [sc(r) for r in s_rows if r["ref_label"] == 0]
        prest = [sc(r) for r in s_rows if r["ref_label"] in (1, 0)]
        sy = [(sc(r), 1 if r["ref_label"] == 2 else 0) for r in s_rows if r["ref_label"] in (2, 1, 0)]
        s_res["methods"][mname] = {
            "roc_auc_2v0": roc_auc(p2, p0),
            "roc_auc_2vrest": roc_auc(p2, prest),
            "pr_auc": pr_auc(sy),
            "within_q_2v0": within_query_2v0(s_rows, sc),
            "op_point": op_point_metrics(s_rows, mcfg["pred_pos"]),
            "rec_at_p80": recall_at_precision(sy, 0.80),
            "rec_at_p90": recall_at_precision(sy, 0.90),
            "rec_at_p95": recall_at_precision(sy, 0.95),
            "query_level": query_level_eval(s_qids, rows_by_q, mcfg["select"]),
        }
    out["slices"][sname] = s_res

# Stratified audit sample (high-confidence errors & C vs D disagreements)
audit_cases = []
for r in rows:
    if (r["ref_label"] == 0 and (r["c_prob_yes"] >= 0.85 or r["d_pred_label"] == 2)) or \
       (r["ref_label"] == 2 and (r["c_prob_yes"] <= 0.15 or r["d_pred_label"] == 0)):
        audit_cases.append({
            "pair_key": r["pair_key"], "domain": r["domain"], "pool": r["pool"],
            "ref": r["ref_label"], "a_sim": r["a_sim"], "b_sim": r["b_sim"],
            "c_p": r["c_prob_yes"], "d_pred": r["d_pred_label"], "d_p2": r["d_prob_2"],
            "ref_reason": r["ref_reason"], "d_reason": r["d_reason"],
            "trigger": r["card_orig_trigger"][:120],
            "ctx": r["full_pre_decision_context"].replace("\n", " | ")[:220],
        })
out["stratified_audit_candidates_count"] = len(audit_cases)
out["stratified_audit_sample"] = audit_cases[:30]

(OUT14 / "exp014_metrics.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")

print("=== FULL 1,356 REFERENCE LABELS ===", out["ref_label_counts"])
print("=== PAIRWISE DISCRIMINABILITY (AUC_2v0 | AUC_2vR | PR-AUC | WQ_Conc | Inv% | P / R / FPR0) ===")
for sname, _ in slice_defs:
    print(f"\n[{sname}] (n_pairs={out['slices'][sname]['n_pairs']}, ref={out['slices'][sname]['ref_counts']})")
    for mname in METHODS:
        m = out["slices"][sname]["methods"][mname]
        op = m["op_point"]
        wq = m["within_q_2v0"]
        r80 = m["rec_at_p80"]["recall_pct"] if m["rec_at_p80"] else "N/A"
        r90 = m["rec_at_p90"]["recall_pct"] if m["rec_at_p90"] else "N/A"
        r95 = m["rec_at_p95"]["recall_pct"] if m["rec_at_p95"] else "N/A"
        print(f"  {mname:20s}: AUC2v0={str(m['roc_auc_2v0']):6s} AUC2vR={str(m['roc_auc_2vrest']):6s} PR={str(m['pr_auc']):6s} | WQ={str(wq['conc']):6s} Inv={str(wq['inv_pct']):5s}% | P={str(op['prec_pct']):5s} R={str(op['rec_pct']):5s} FPR0={str(op['wrong_accept_0_pct']):5s} | R@P80/90/95={r80}/{r90}/{r95}")

print("\n=== QUERY-LEVEL FULL-POOL EVALUATION (Sup | W0Inj | Non2Inj | Rej | Sup|Ora | CorrRej|NoOra) ===")
for sname, _ in slice_defs:
    print(f"\n[{sname}]")
    for mname in METHODS:
        q = out["slices"][sname]["methods"][mname]["query_level"]
        print(f"  {mname:20s}: Sup={q['correct_supply_pct']:5.1f}% | W0={q['wrong0_inject_pct']:5.1f}% Non2={q['non2_inject_pct']:5.1f}% | Rej={q['reject_pct']:5.1f}% | Sup|Ora={q['cond_supply_given_ora_pct']:5.1f}% | CorrRej|NoOra={q['correct_reject_when_noora_pct']:5.1f}%")

print("\n=== CALIBRATION / HELD-OUT TEST SPLIT (50/50 by question_cluster) ===")
cs = out["calib_test_split"]
print(f"  Calib Q={cs['n_calib_q']} ({cs['n_calib_pairs']} pairs) -> Test Q={cs['n_test_q']} ({cs['n_test_pairs']} pairs) | th_cal: B={cs['th_cal_B']}, C={cs['th_cal_C']}, D={cs['th_cal_D']}")
for k, v in cs["test_query_level"].items():
    p = cs["test_pairwise"][k]
    print(f"  TEST {k:12s}: Pair(P={p['prec_pct']}%, R={p['rec_pct']}%, FPR0={p['wrong_accept_0_pct']}%) | Query(Sup={v['correct_supply_pct']}%, W0={v['wrong0_inject_pct']}%, Rej={v['reject_pct']}%, Sup|Ora={v['cond_supply_given_ora_pct']}%, CorrRej|NoOra={v['correct_reject_when_noora_pct']}%)")
