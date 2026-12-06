import json
import random
from collections import Counter, defaultdict
from pathlib import Path

BASE11 = Path(r"C:\Users\12538\Documents\Codex\2026-11-30\ai-1-2-3-4-5\work\tree-edge-hub\external_reviews\exp011_repr_comparison")
OUT14 = Path(r"C:\Users\12538\Documents\Codex\2026-11-30\ai-1-2-3-4-5\work\tree-edge-hub\external_reviews\exp014_discriminator")
OUT15 = Path(r"C:\Users\12538\Documents\Codex\2026-11-30\ai-1-2-3-4-5\work\tree-edge-hub\external_reviews\exp015_embed_rerank_audit")

rows14 = json.loads((OUT14 / "exp014_full_1356_scored_table.json").read_text(encoding="utf-8-sig"))
p1p2 = json.loads((OUT15 / "exp015_p1_p2_scores.json").read_text(encoding="utf-8-sig"))
p1 = p1p2["p1_scores"]
p2_short = p1p2["p2_short_rerank"]
r11 = json.loads((BASE11 / "exp011_rankings.json").read_text(encoding="utf-8-sig"))

# Merge all scores onto each pair
rows = []
for r in rows14:
    pk = r["pair_key"]
    e = p1[pk]
    rows.append({
        **r,
        "Q0_http_A": r["a_sim"],
        "Q0_eos_A": e["Q0_eos_A"],
        "Q0_eos_D": e["Q0_eos_D"],
        "Q1_A": e["Q1_A"],
        "Q1_D": e["Q1_D"],
        "Q2_A": e["Q2_A"],
        "Q2_D": e["Q2_D"],
        "Q2_C": e["Q2_C"],
        "RR_long": r["c_prob_yes"],
        "RR_short": p2_short[pk],
    })

rows_by_q = defaultdict(list)
for r in rows:
    rows_by_q[r["query_id"]].append(r)

# Exact same 50/50 question-clustered Calibration / Test split as EXP-014 (seed=2026014)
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

rng = random.Random(2026014)
calib_qids, test_qids = set(), set()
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


def within_query_2v0(sub_rows, score_fn):
    by_q = defaultdict(list)
    for r in sub_rows:
        by_q[r["query_id"]].append(r)
    concs, invs, n_q = [], 0, 0
    for qid, qrs in by_q.items():
        ps = [score_fn(x) for x in qrs if x["ref_label"] == 2]
        ns = [score_fn(x) for x in qrs if x["ref_label"] == 0]
        if not ps or not ns:
            continue
        n_q += 1
        w = sum(1.0 if a > b else (0.5 if a == b else 0.0) for a in ps for b in ns)
        concs.append(w / (len(ps) * len(ns)))
        if max(ns) > max(ps):
            invs += 1
    return {"n_q": n_q, "conc": round(sum(concs) / n_q, 4) if n_q else None, "inv_pct": round(100.0 * invs / n_q, 1) if n_q else None}


def best_candidate_per_query(qids, cand_fn):
    """cand_fn(qrs) -> (score, row) for the top candidate (before threshold), or None if empty."""
    out = []
    for qid in qids:
        qrs = rows_by_q.get(qid, [])
        has_ora = any(r["ref_label"] == 2 for r in qrs)
        top = cand_fn(qrs) if qrs else None
        out.append((qid, has_ora, top))
    return out


def eval_query_threshold(q_cands, th):
    n = len(q_cands)
    sup = w0 = w1 = rej = n_ora = sup_ora = n_noora = rej_noora = 0
    for qid, has_ora, top in q_cands:
        if has_ora:
            n_ora += 1
        else:
            n_noora += 1
        if top is None or top[0] < th:
            rej += 1
            if not has_ora:
                rej_noora += 1
        else:
            lbl = top[1]["ref_label"]
            if lbl == 2:
                sup += 1
                if has_ora:
                    sup_ora += 1
            elif lbl == 1:
                w1 += 1
            elif lbl == 0:
                w0 += 1
    pct = lambda v, d: round(100.0 * v / d, 1) if d else 0.0
    ret = n - rej
    return {
        "n_q": n,
        "correct_supply_pct": pct(sup, n),
        "inapp0_inject_pct": pct(w0, n),
        "partial1_inject_pct": pct(w1, n),
        "reject_pct": pct(rej, n),
        "query_prec_pct": pct(sup, ret) if ret else None,
        "sup_given_ora_pct": pct(sup_ora, n_ora),
        "corr_rej_noora_pct": pct(rej_noora, n_noora),
    }


def query_curve_points(q_cands):
    """Sweep all unique top scores descending to get exact Query-level Supply / Wrong0 / Precision curve."""
    scored = [c[2][0] for c in q_cands if c[2] is not None]
    ths = sorted(set(scored), reverse=True) + [-999.0]
    pts = []
    for th in ths:
        m = eval_query_threshold(q_cands, th)
        m["th"] = round(th, 4)
        pts.append(m)
    return pts


def iso_at_supply(pts, target_sup_pct):
    """Min Wrong0 injection rate among thresholds achieving Correct Supply >= target_sup_pct."""
    feas = [p for p in pts if p["correct_supply_pct"] >= target_sup_pct - 1e-9]
    if not feas:
        return None
    best = min(feas, key=lambda p: (p["inapp0_inject_pct"], p["partial1_inject_pct"], -p["correct_supply_pct"]))
    return {"sup": best["correct_supply_pct"], "w0": best["inapp0_inject_pct"], "w1": best["partial1_inject_pct"], "rej": best["reject_pct"], "th": best["th"]}


def iso_at_max_w0(pts, max_w0_pct):
    """Max Correct Supply rate among thresholds keeping Wrong0 injection <= max_w0_pct."""
    feas = [p for p in pts if p["inapp0_inject_pct"] <= max_w0_pct + 1e-9]
    if not feas:
        return None
    best = max(feas, key=lambda p: (p["correct_supply_pct"], -p["inapp0_inject_pct"], -p["partial1_inject_pct"]))
    return {"sup": best["correct_supply_pct"], "w0": best["inapp0_inject_pct"], "w1": best["partial1_inject_pct"], "rej": best["reject_pct"], "th": best["th"]}


def calib_best_f1_th(q_cands_cal):
    pts = query_curve_points(q_cands_cal)
    best_th, best_score = 0.5, -1.0
    for p in pts:
        # Query-level F1-like balance: maximize (2 * sup) / (2 * sup + w0 + (ora_max - sup)) = 2*sup / (sup + ret)
        sup = p["correct_supply_pct"]
        ret = 100.0 - p["reject_pct"]
        prec = (sup / ret) if ret > 0 else 0.0
        rec = p["sup_given_ora_pct"] / 100.0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        if f1 > best_score:
            best_score = f1
            best_th = p["th"]
    return best_th


# P1 Embedding variants
P1_KEYS = ["Q0_http_A", "Q0_eos_A", "Q0_eos_D", "Q1_A", "Q1_D", "Q2_A", "Q2_D", "Q2_C"]

# P2 Reranker pipelines (using Q2_A or Q0_http_A for Top-K recall, NO old sim threshold before rerank!)
def make_rerank_cand_fn(embed_key, top_k, rr_key):
    def fn(qrs):
        ordered = sorted(qrs, key=lambda r: (-r[embed_key], r["exp_id"]))
        shortlist = ordered[:top_k] if top_k is not None else ordered
        if not shortlist:
            return None
        best = max(shortlist, key=lambda r: (r[rr_key], r[embed_key]))
        return (best[rr_key], best)
    return fn

def make_embed_cand_fn(embed_key):
    def fn(qrs):
        best = max(qrs, key=lambda r: (r[embed_key], -r["a_rank"]))
        return (best[embed_key], best)
    return fn

PIPELINES = {
    "P1_Q0_http_A": make_embed_cand_fn("Q0_http_A"),
    "P1_Q0_eos_A": make_embed_cand_fn("Q0_eos_A"),
    "P1_Q0_eos_D": make_embed_cand_fn("Q0_eos_D"),
    "P1_Q1_A": make_embed_cand_fn("Q1_A"),
    "P1_Q1_D": make_embed_cand_fn("Q1_D"),
    "P1_Q2_A": make_embed_cand_fn("Q2_A"),
    "P1_Q2_D": make_embed_cand_fn("Q2_D"),
    "P1_Q2_C": make_embed_cand_fn("Q2_C"),
    "P2_Top3_RRlong": make_rerank_cand_fn("Q0_http_A", 3, "RR_long"),
    "P2_Top5_RRlong": make_rerank_cand_fn("Q0_http_A", 5, "RR_long"),
    "P2_Top10_RRlong": make_rerank_cand_fn("Q0_http_A", 10, "RR_long"),
    "P2_Full_RRlong": make_rerank_cand_fn("Q0_http_A", None, "RR_long"),
    "P2_Full_RRshort": make_rerank_cand_fn("Q0_http_A", None, "RR_short"),
    "P2_Q2D_Top5_RRlong": make_rerank_cand_fn("Q2_D", 5, "RR_long"),
    "P2_Q2D_Top10_RRlong": make_rerank_cand_fn("Q2_D", 10, "RR_long"),
}

slice_defs = [
    ("webshop/task", lambda x: x["domain"] == "webshop" and x["pool"] == "task"),
    ("webshop/step", lambda x: x["domain"] == "webshop" and x["pool"] == "step"),
    ("alfworld/task", lambda x: x["domain"] == "alfworld" and x["pool"] == "task"),
    ("alfworld/step", lambda x: x["domain"] == "alfworld" and x["pool"] == "step"),
    ("search_qa/task", lambda x: x["domain"] == "search_qa" and x["pool"] == "task"),
    ("search_qa/step", lambda x: x["domain"] == "search_qa" and x["pool"] == "step"),
    ("AGG/all", lambda x: True),
]

out = {"p1_within_query": {}, "p2_rerank_within_query": {}, "pipelines_all179": {}, "pipelines_calib_test": {}, "per_slice_ungated_supply": {}}

# Within-query 2v0 for all P1 + P2 scorers
for k in P1_KEYS + ["RR_long", "RR_short"]:
    res_k = {}
    for sname, pred in slice_defs:
        res_k[sname] = within_query_2v0([r for r in rows if pred(r)], lambda r, kk=k: r[kk])
    if k.startswith("RR_"):
        out["p2_rerank_within_query"][k] = res_k
    else:
        out["p1_within_query"][k] = res_k

# Full-179 iso-supply & iso-error + ungated supply + Calib->Test transfer
all_qids_sorted = sorted(all_qmeta.keys())
cal_sorted = sorted(calib_qids)
tst_sorted = sorted(test_qids)

for pname, cfn in PIPELINES.items():
    qc_all = best_candidate_per_query(all_qids_sorted, cfn)
    pts_all = query_curve_points(qc_all)
    ung = eval_query_threshold(qc_all, -999.0)

    qc_cal = best_candidate_per_query(cal_sorted, cfn)
    qc_tst = best_candidate_per_query(tst_sorted, cfn)
    th_cal = calib_best_f1_th(qc_cal)
    tst_res = eval_query_threshold(qc_tst, th_cal)

    out["pipelines_all179"][pname] = {
        "ungated": ung,
        "iso_sup_30": iso_at_supply(pts_all, 30.0),
        "iso_sup_38": iso_at_supply(pts_all, 38.0),
        "iso_sup_42": iso_at_supply(pts_all, 42.0),
        "iso_max_w0_5": iso_at_max_w0(pts_all, 5.0),
        "iso_max_w0_10": iso_at_max_w0(pts_all, 10.0),
        "iso_max_w0_15": iso_at_max_w0(pts_all, 15.0),
        "iso_max_w0_20": iso_at_max_w0(pts_all, 20.0),
    }
    out["pipelines_calib_test"][pname] = {
        "th_cal": th_cal,
        "test_at_th_cal": tst_res,
        "test_ungated": eval_query_threshold(qc_tst, -999.0),
    }
    # Per-slice ungated supply
    out["per_slice_ungated_supply"][pname] = {
        sname: eval_query_threshold(best_candidate_per_query([q for q, m in all_qmeta.items() if pred(m)], cfn), -999.0)
        for sname, pred in slice_defs[:6]
    }

(OUT15 / "exp015_metrics.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")

print("=== P1 & P2 WITHIN-QUERY CONCORDANCE / INVERSION (2 vs 0) ===")
print("Scorer      | AGG/all (Conc/Inv%) | WS_S         | ALF_S        | SQA_T        | SQA_S")
for k in P1_KEYS + ["RR_long", "RR_short"]:
    d = out["p2_rerank_within_query"][k] if k.startswith("RR_") else out["p1_within_query"][k]
    def fmt(s): return f"{d[s]['conc']:.3f}/{d[s]['inv_pct']:4.1f}%" if d[s]["conc"] is not None else "-"
    print(f"{k:11s} | {fmt('AGG/all'):19s} | {fmt('webshop/step'):12s} | {fmt('alfworld/step'):12s} | {fmt('search_qa/task'):12s} | {fmt('search_qa/step'):12s}")

print("\n=== ALL-179 UNGATED & ISO-SUPPLY / ISO-ERROR COMPARISONS ===")
print("Pipeline            | Ung(Sup/W0/W1)     | @Sup>=38%(W0) | @Sup>=42%(W0) | @W0<=5%(Sup) | @W0<=10%(Sup) | @W0<=15%(Sup)")
for pname in PIPELINES:
    r = out["pipelines_all179"][pname]
    u = r["ungated"]
    def fi(x, key): return f"{x[key]:4.1f}%" if x else " N/A "
    print(f"{pname:19s} | {u['correct_supply_pct']:4.1f}/{u['inapp0_inject_pct']:4.1f}/{u['partial1_inject_pct']:4.1f}% | {fi(r['iso_sup_38'],'w0'):13s} | {fi(r['iso_sup_42'],'w0'):13s} | {fi(r['iso_max_w0_5'],'sup'):12s} | {fi(r['iso_max_w0_10'],'sup'):13s} | {fi(r['iso_max_w0_15'],'sup')}")

print("\n=== REUSED CALIB(90) -> TEST(89) HELD-OUT RESULTS ===")
print("Pipeline            | th_cal | Test: Sup / W0 / W1 / Rej | Sup|Ora | CorrRej|NoOra | Q-Prec")
for pname in PIPELINES:
    ct = out["pipelines_calib_test"][pname]
    t = ct["test_at_th_cal"]
    print(f"{pname:19s} | {ct['th_cal']:6.4f} | {t['correct_supply_pct']:4.1f}/{t['inapp0_inject_pct']:4.1f}/{t['partial1_inject_pct']:4.1f}/{t['reject_pct']:4.1f}% | {t['sup_given_ora_pct']:6.1f}% | {t['corr_rej_noora_pct']:12.1f}% | {str(t['query_prec_pct'])}%")
