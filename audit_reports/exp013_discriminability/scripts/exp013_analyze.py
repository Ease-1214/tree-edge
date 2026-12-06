import json
import math
import random
from collections import Counter, defaultdict
from pathlib import Path

BASE11 = Path(r"C:\Users\12538\Documents\Codex\2026-11-30\ai-1-2-3-4-5\work\tree-edge-hub\external_reviews\exp011_repr_comparison")
OUT12 = Path(r"C:\Users\12538\Documents\Codex\2026-11-30\ai-1-2-3-4-5\work\tree-edge-hub\external_reviews\exp012_oracle_coverage")
OUT13 = Path(r"C:\Users\12538\Documents\Codex\2026-11-30\ai-1-2-3-4-5\work\tree-edge-hub\external_reviews\exp013_discriminability")

r11 = json.loads((BASE11 / "exp011_rankings.json").read_text(encoding="utf-8-sig"))
labels12 = json.loads((OUT12 / "exp012_merged_blind_labels.json").read_text(encoding="utf-8-sig"))
all_sims = json.loads((OUT13 / "exp013_all_pair_scores.json").read_text(encoding="utf-8-sig"))

qfull_by_id = {}
for dom in ("webshop", "alfworld", "search_qa"):
    qd = json.loads((BASE11 / f"queries_{dom}.json").read_text(encoding="utf-8-sig"))
    for pk in ("task_queries", "step_queries"):
        for q in qd[pk]:
            qfull_by_id[q["query_id"]] = q


def quantiles(vals):
    if not vals:
        return {"n": 0}
    s = sorted(vals)
    n = len(s)
    mean = sum(s) / n
    var = sum((x - mean) ** 2 for x in s) / n
    def q(p):
        idx = p * (n - 1)
        lo = int(math.floor(idx))
        hi = int(math.ceil(idx))
        if lo == hi:
            return round(s[lo], 4)
        return round(s[lo] + (idx - lo) * (s[hi] - s[lo]), 4)
    return {
        "n": n,
        "mean": round(mean, 4),
        "median": q(0.5),
        "std": round(math.sqrt(var), 4),
        "p10": q(0.10),
        "p25": q(0.25),
        "p75": q(0.75),
        "p90": q(0.90),
    }


def roc_auc(pos_scores, neg_scores):
    if not pos_scores or not neg_scores:
        return None
    wins = 0.0
    for p in pos_scores:
        for n in neg_scores:
            if p > n:
                wins += 1.0
            elif p == n:
                wins += 0.5
    return round(wins / (len(pos_scores) * len(neg_scores)), 4)


def pr_auc(scores_and_y):
    """Exact Average Precision over (score, binary_y) pairs."""
    n_pos = sum(1 for _, y in scores_and_y if y == 1)
    if n_pos == 0:
        return None
    ordered = sorted(scores_and_y, key=lambda x: (-x[0], -x[1]))
    tp = 0
    ap = 0.0
    for i, (_, y) in enumerate(ordered, start=1):
        if y == 1:
            tp += 1
            ap += tp / i
    return round(ap / n_pos, 4)


def pr_curve_points(scores_and_y):
    n_pos = sum(1 for _, y in scores_and_y if y == 1)
    if n_pos == 0:
        return []
    ordered = sorted(scores_and_y, key=lambda x: (-x[0], -x[1]))
    tp = 0
    pts = []
    for i, (sc, y) in enumerate(ordered, start=1):
        if y == 1:
            tp += 1
        pts.append({"sim": round(sc, 4), "prec": round(tp / i, 4), "rec": round(tp / n_pos, 4)})
    return pts


def bootstrap_mean_ci(cluster_vals, n_boot=5000, seed=2026013):
    """cluster_vals: dict[cluster_id] -> list[float] (each float is one query metric)."""
    clusters = list(cluster_vals.values())
    n_cl = len(clusters)
    if n_cl == 0:
        return None, None, None
    all_v = [v for cl in clusters for v in cl]
    obs = sum(all_v) / len(all_v)
    rng = random.Random(seed)
    boots = []
    for _ in range(n_boot):
        s_val = 0.0
        s_cnt = 0
        for _j in range(n_cl):
            cl = clusters[rng.randrange(n_cl)]
            s_val += sum(cl)
            s_cnt += len(cl)
        boots.append(s_val / max(1, s_cnt))
    boots.sort()
    return round(obs, 4), round(boots[int(0.025 * n_boot)], 4), round(boots[int(0.975 * n_boot)], 4)


# Build per-query & per-pair tables
labeled_pairs = []
query_meta = {}

for dom in ("webshop", "alfworld", "search_qa"):
    for pool in ("task", "step"):
        for q in r11["domains"][dom][pool]:
            qid = q["query_id"]
            scored = all_sims.get(qid, [])
            n_elig = len(scored)
            n_lab = sum(1 for x in scored if f"{qid}||{x['exp_id']}" in labels12)
            pool_complete = (n_lab == n_elig)
            query_meta[qid] = {
                "query_id": qid,
                "domain": dom,
                "pool": pool,
                "era": q.get("era"),
                "question_cluster": q.get("question_cluster") or qid,
                "scope": q.get("scope", ""),
                "threshold": q.get("threshold"),
                "n_eligible": n_elig,
                "n_labeled": n_lab,
                "pool_complete": pool_complete,
                "query_text": q.get("query_text", ""),
                "obs_full": qfull_by_id[qid].get("obs_full", ""),
            }
            for x in scored:
                pk = f"{qid}||{x['exp_id']}"
                if pk in labels12:
                    lbl = labels12[pk]["label"]
                    labeled_pairs.append({
                        "pair_key": pk,
                        "query_id": qid,
                        "domain": dom,
                        "pool": pool,
                        "era": q.get("era"),
                        "exp_id": x["exp_id"],
                        "sim": x["sim"],
                        "rank": x["rank"],
                        "threshold": q.get("threshold"),
                        "pass_thresh": x["sim"] >= q.get("threshold"),
                        "label": lbl,
                        "reason": labels12[pk].get("reason", ""),
                        "pool_complete": pool_complete,
                        "a_text": x["a_text"],
                        "orig_trigger": x["orig_trigger"],
                    })

(OUT13 / "exp013_labeled_pairs_with_sim.json").write_text(json.dumps(labeled_pairs, ensure_ascii=False, indent=2), encoding="utf-8")


def analyze_slice(slice_name, pairs_sub, qids_sub):
    # Exclude -1 (if any) from binary metrics, though we report count
    cnt = Counter(p["label"] for p in pairs_sub)
    s2 = [p["sim"] for p in pairs_sub if p["label"] == 2]
    s1 = [p["sim"] for p in pairs_sub if p["label"] == 1]
    s0 = [p["sim"] for p in pairs_sub if p["label"] == 0]
    s10 = s1 + s0

    # Absolute metrics
    auc_2v0 = roc_auc(s2, s0)
    auc_2vrest = roc_auc(s2, s10)
    sy_2vrest = [(p["sim"], 1 if p["label"] == 2 else 0) for p in pairs_sub if p["label"] in (2, 1, 0)]
    ap_2vrest = pr_auc(sy_2vrest)
    pos_rate = round(100.0 * len(s2) / len(sy_2vrest), 1) if sy_2vrest else 0.0

    # Active threshold Precision, Recall, FPR over labeled (2 vs {1,0}) and FPR_0 (over 0 alone)
    tp = sum(1 for p in pairs_sub if p["label"] == 2 and p["pass_thresh"])
    fn = sum(1 for p in pairs_sub if p["label"] == 2 and not p["pass_thresh"])
    fp_rest = sum(1 for p in pairs_sub if p["label"] in (1, 0) and p["pass_thresh"])
    tn_rest = sum(1 for p in pairs_sub if p["label"] in (1, 0) and not p["pass_thresh"])
    fp_0 = sum(1 for p in pairs_sub if p["label"] == 0 and p["pass_thresh"])
    tn_0 = sum(1 for p in pairs_sub if p["label"] == 0 and not p["pass_thresh"])

    prec = round(100.0 * tp / (tp + fp_rest), 1) if (tp + fp_rest) else None
    rec = round(100.0 * tp / (tp + fn), 1) if (tp + fn) else None
    fpr_rest = round(100.0 * fp_rest / (fp_rest + tn_rest), 1) if (fp_rest + tn_rest) else None
    fpr_0 = round(100.0 * fp_0 / (fp_0 + tn_0), 1) if (fp_0 + tn_0) else None

    # Section 4: Within-query relative discriminability (2 vs 0, and separately 2 vs 1)
    by_q = defaultdict(list)
    for p in pairs_sub:
        by_q[p["query_id"]].append(p)

    def within_query_stats(pos_lbl, neg_lbl):
        all_cl_conc = defaultdict(list)
        all_margins = []
        comp_margins = []
        incomp_margins = []
        n_q_valid = 0
        n_comp = 0
        n_incomp = 0
        for qid in qids_sub:
            ps = [x["sim"] for x in by_q[qid] if x["label"] == pos_lbl]
            ns = [x["sim"] for x in by_q[qid] if x["label"] == neg_lbl]
            if not ps or not ns:
                continue
            n_q_valid += 1
            wins = 0.0
            for a in ps:
                for b in ns:
                    if a > b:
                        wins += 1.0
                    elif a == b:
                        wins += 0.5
            conc = wins / (len(ps) * len(ns))
            cl = query_meta[qid]["question_cluster"]
            all_cl_conc[cl].append(conc)
            margin = max(ps) - max(ns)
            all_margins.append(margin)
            if query_meta[qid]["pool_complete"]:
                n_comp += 1
                comp_margins.append(margin)
            else:
                n_incomp += 1
                incomp_margins.append(margin)

        c_mean, c_lo, c_hi = bootstrap_mean_ci(all_cl_conc)
        def mstats(ms):
            if not ms:
                return {"n_q": 0}
            inv = sum(1 for x in ms if x < 0)
            tie = sum(1 for x in ms if x == 0)
            s = sorted(ms)
            return {
                "n_q": len(ms),
                "mean_margin": round(sum(ms) / len(ms), 4),
                "median_margin": round(s[len(s) // 2], 4),
                "inversion_cnt": inv,
                "inversion_pct": round(100.0 * inv / len(ms), 1),
                "tie_cnt": tie,
            }
        return {
            "n_q": n_q_valid,
            "concordance_mean": c_mean,
            "concordance_ci95": [c_lo, c_hi],
            "margin_all": mstats(all_margins),
            "margin_complete_pool": mstats(comp_margins),
            "margin_incomplete_pool": mstats(incomp_margins),
        }

    # Section 6: Ideal rejection upper bound (strictly on complete-pool queries!)
    comp_qids = [qid for qid in qids_sub if query_meta[qid]["pool_complete"]]
    n_c = len(comp_qids)
    policies = {
        "active_top1_gated": {"corr": 0, "rej": 0, "wrong0": 0, "non2": 0},
        "oracle_top3": {"corr": 0, "rej": 0, "wrong0": 0, "non2": 0},
        "oracle_full_pool": {"corr": 0, "rej": 0, "wrong0": 0, "non2": 0},
    }
    for qid in comp_qids:
        scored = all_sims.get(qid, [])
        th = query_meta[qid]["threshold"]
        # 1. Active Top-1 gated
        if scored and scored[0]["sim"] >= th:
            lbl = labels12[f"{qid}||{scored[0]['exp_id']}"]["label"]
            if lbl == 2:
                policies["active_top1_gated"]["corr"] += 1
            else:
                policies["active_top1_gated"]["non2"] += 1
                if lbl == 0:
                    policies["active_top1_gated"]["wrong0"] += 1
        else:
            policies["active_top1_gated"]["rej"] += 1
        # 2. Oracle-filtered Top-3 (ungated Top-3, pick highest ranked label==2, else reject)
        top3_2 = [x for x in scored[:3] if labels12[f"{qid}||{x['exp_id']}"]["label"] == 2]
        if top3_2:
            policies["oracle_top3"]["corr"] += 1
        else:
            policies["oracle_top3"]["rej"] += 1
        # 3. Oracle-filtered Full Pool
        full_2 = [x for x in scored if labels12[f"{qid}||{x['exp_id']}"]["label"] == 2]
        if full_2:
            policies["oracle_full_pool"]["corr"] += 1
        else:
            policies["oracle_full_pool"]["rej"] += 1

    ideal_rej = {"n_complete_q": n_c, "n_total_q": len(qids_sub)}
    for pname, d in policies.items():
        pct = lambda v: round(100.0 * v / n_c, 1) if n_c else 0.0
        ideal_rej[pname] = {
            "correct_supply_pct": pct(d["corr"]),
            "reject_pct": pct(d["rej"]),
            "wrong0_inject_pct": pct(d["wrong0"]),
            "non2_inject_pct": pct(d["non2"]),
            "counts": d,
        }

    return {
        "n_queries": len(qids_sub),
        "n_complete_pool_queries": n_c,
        "label_counts": dict(cnt),
        "pos_rate_in_labeled_pct": pos_rate,
        "dist_2": quantiles(s2),
        "dist_1": quantiles(s1),
        "dist_0": quantiles(s0),
        "roc_auc_2_vs_0": auc_2v0,
        "roc_auc_2_vs_rest": auc_2vrest,
        "pr_auc_2_vs_rest": ap_2vrest,
        "cur_thresh": {
            "precision_pct": prec,
            "recall_pct": rec,
            "fpr_rest_pct": fpr_rest,
            "fpr_0_pct": fpr_0,
            "tp": tp, "fn": fn, "fp_rest": fp_rest, "fp_0": fp_0,
        },
        "pr_curve_pts": pr_curve_points(sy_2vrest),
        "within_query_2_vs_0": within_query_stats(2, 0),
        "within_query_2_vs_1": within_query_stats(2, 1),
        "ideal_rejection_complete_pool": ideal_rej,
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

results = {"slices": {}, "error_cases": {}}
for sname, pred in slice_defs:
    p_sub = [p for p in labeled_pairs if pred(p)]
    q_sub = [qid for qid, qm in query_meta.items() if pred(qm)]
    results["slices"][sname] = analyze_slice(sname, p_sub, q_sub)

# Extract high-sim label=0 and low-sim label=2 error cases per domain x pool
for sname, pred in slice_defs[:6]:
    p_sub = [p for p in labeled_pairs if pred(p)]
    hi_fp = sorted([p for p in p_sub if p["label"] == 0], key=lambda x: -x["sim"])[:3]
    lo_fn = sorted([p for p in p_sub if p["label"] == 2], key=lambda x: x["sim"])[:3]
    def fmt(p):
        qm = query_meta[p["query_id"]]
        return {
            "pair_key": p["pair_key"],
            "sim": p["sim"],
            "rank": p["rank"],
            "threshold": p["threshold"],
            "label": p["label"],
            "reason": p["reason"],
            "query_text": qm["query_text"][:450],
            "obs_full_len": len(qm["obs_full"]),
            "a_text": p["a_text"],
            "orig_trigger": p["orig_trigger"],
        }
    results["error_cases"][sname] = {
        "high_sim_inapplicable_0": [fmt(p) for p in hi_fp],
        "low_sim_applicable_2": [fmt(p) for p in lo_fn],
    }

(OUT13 / "exp013_metrics.json").write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")

# Print concise summary tables
print("=== TOTAL LABELED PAIRS ===", len(labeled_pairs), Counter(p["label"] for p in labeled_pairs))
print("\n=== SECTION 3: ABSOLUTE DISCRIMINABILITY ===")
print("Slice          | n2/n1/n0     | med2/med1/med0    | AUC(2v0) | AUC(2vR) | PR-AUC(base%) | Thr: Prec / Rec / FPR0")
for sname, _ in slice_defs:
    s = results["slices"][sname]
    lc = s["label_counts"]
    d2, d1, d0 = s["dist_2"], s["dist_1"], s["dist_0"]
    ct = s["cur_thresh"]
    m2 = f"{d2.get('median', 0):.3f}" if d2["n"] else "  -  "
    m1 = f"{d1.get('median', 0):.3f}" if d1["n"] else "  -  "
    m0 = f"{d0.get('median', 0):.3f}" if d0["n"] else "  -  "
    a0 = f"{s['roc_auc_2_vs_0']:.3f}" if s["roc_auc_2_vs_0"] is not None else "  -  "
    ar = f"{s['roc_auc_2_vs_rest']:.3f}" if s["roc_auc_2_vs_rest"] is not None else "  -  "
    pr = f"{s['pr_auc_2_vs_rest']:.3f}" if s["pr_auc_2_vs_rest"] is not None else "  -  "
    print(f"{sname:14s} | {lc.get(2,0):3d}/{lc.get(1,0):3d}/{lc.get(0,0):3d} | {m2}/{m1}/{m0} |   {a0}  |   {ar}  | {pr} ({s['pos_rate_in_labeled_pct']:4.1f}%) | {str(ct['precision_pct']):5s} / {str(ct['recall_pct']):5s} / {str(ct['fpr_0_pct']):5s}")

print("\n=== SECTION 4: WITHIN-QUERY RELATIVE (2 vs 0) ===")
print("Slice          | n_q | Conc [95% CI]         | All Margin(med)/Inv%  | Comp(n): Margin/Inv%  | Incomp(n): Margin/Inv%")
for sname, _ in slice_defs:
    w = results["slices"][sname]["within_query_2_vs_0"]
    if w["n_q"] == 0:
        print(f"{sname:14s} |   0 | -")
        continue
    ma = w["margin_all"]
    mc = w["margin_complete_pool"]
    mi = w["margin_incomplete_pool"]
    mc_s = f"{mc['n_q']:2d}: {mc['mean_margin']:+.3f}/{mc['inversion_pct']:4.1f}%" if mc["n_q"] else " 0: -"
    mi_s = f"{mi['n_q']:2d}: {mi['mean_margin']:+.3f}/{mi['inversion_pct']:4.1f}%" if mi["n_q"] else " 0: -"
    print(f"{sname:14s} | {w['n_q']:3d} | {w['concordance_mean']:.3f} [{w['concordance_ci95'][0]:.3f},{w['concordance_ci95'][1]:.3f}] | {ma['mean_margin']:+.3f}({ma['median_margin']:+.3f})/{ma['inversion_pct']:4.1f}% | {mc_s:21s} | {mi_s}")

print("\n=== SECTION 4b: WITHIN-QUERY RELATIVE (2 vs 1) ===")
for sname, _ in slice_defs:
    w = results["slices"][sname]["within_query_2_vs_1"]
    if w["n_q"] > 0:
        ma = w["margin_all"]
        print(f"  {sname:14s} | n_q={w['n_q']:2d} | Conc={w['concordance_mean']:.3f} [{w['concordance_ci95'][0]:.3f},{w['concordance_ci95'][1]:.3f}] | Margin={ma['mean_margin']:+.3f} | Inv={ma['inversion_pct']:4.1f}%")

print("\n=== SECTION 6: IDEAL REJECTION UPPER BOUND (COMPLETE-POOL QUERIES ONLY) ===")
print("Slice          | n_comp/tot | ActiveT1(Sup/Rej/W0/Non2) | OracleTop3(Sup/Rej) | OracleFull(Sup/Rej)")
for sname, _ in slice_defs:
    ir = results["slices"][sname]["ideal_rejection_complete_pool"]
    a1 = ir["active_top1_gated"]
    o3 = ir["oracle_top3"]
    of = ir["oracle_full_pool"]
    print(f"{sname:14s} | {ir['n_complete_q']:3d}/{ir['n_total_q']:3d}    | {a1['correct_supply_pct']:4.1f}%/{a1['reject_pct']:4.1f}%/{a1['wrong0_inject_pct']:4.1f}%/{a1['non2_inject_pct']:4.1f}% | {o3['correct_supply_pct']:4.1f}% / {o3['reject_pct']:4.1f}%       | {of['correct_supply_pct']:4.1f}% / {of['reject_pct']:4.1f}%")
