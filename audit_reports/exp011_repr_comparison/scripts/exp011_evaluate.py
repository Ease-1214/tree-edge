import json
import math
import random
from collections import Counter, defaultdict
from pathlib import Path

BASE = Path(r"C:\Users\12538\Documents\Codex\2026-11-30\ai-1-2-3-4-5\work\tree-edge-hub\external_reviews\exp011_repr_comparison")

rankings = json.loads((BASE / "exp011_rankings.json").read_text(encoding="utf-8-sig"))
labels = json.loads((BASE / "exp011_blind_labels.json").read_text(encoding="utf-8-sig"))
drift = json.loads((BASE / "exp011_semantic_drift_audit.json").read_text(encoding="utf-8-sig"))
cd_map = {c["card_key"]: c for c in json.loads((BASE / "exp011_cards_cd_mapping.json").read_text(encoding="utf-8-sig"))}


def get_lbl(qid, eid):
    rec = labels.get(f"{qid}||{eid}")
    return rec["label"] if rec is not None else -1


def eval_slice(qs, method, gated=False):
    n_q = len(qs)
    n_elig = sum(1 for q in qs if q["n_eligible"] > 0)
    n_ret = 0
    t1_2 = 0
    t1_1 = 0
    t1_0 = 0
    t1_ins = 0
    t3_cov2 = 0
    t3_slots = 0
    t3_0_slots = 0
    lkey = "sem_gated_top3" if gated else "sem_top3"
    for q in qs:
        lst = q["methods"][method][lkey]
        if not lst:
            continue
        n_ret += 1
        ls = [get_lbl(q["query_id"], x["exp_id"]) for x in lst]
        if ls[0] == 2:
            t1_2 += 1
        elif ls[0] == 1:
            t1_1 += 1
        elif ls[0] == 0:
            t1_0 += 1
        else:
            t1_ins += 1
        if any(v == 2 for v in ls):
            t3_cov2 += 1
        t3_slots += len(ls)
        t3_0_slots += sum(1 for v in ls if v == 0)
    return {
        "n_q": n_q,
        "n_elig": n_elig,
        "n_ret": n_ret,
        "ret_pct": round(100.0 * n_ret / n_q, 1) if n_q else 0.0,
        "top1_2_all": round(100.0 * t1_2 / n_q, 1) if n_q else 0.0,
        "top1_2_ret": round(100.0 * t1_2 / n_ret, 1) if n_ret else 0.0,
        "top1_ge1_all": round(100.0 * (t1_2 + t1_1) / n_q, 1) if n_q else 0.0,
        "top1_0_ret": round(100.0 * t1_0 / n_ret, 1) if n_ret else 0.0,
        "top1_ins_ret": round(100.0 * t1_ins / n_ret, 1) if n_ret else 0.0,
        "top3_cov2_all": round(100.0 * t3_cov2 / n_q, 1) if n_q else 0.0,
        "top3_0_slot_pct": round(100.0 * t3_0_slots / t3_slots, 1) if t3_slots else 0.0,
        "counts": {"t1_2": t1_2, "t1_1": t1_1, "t1_0": t1_0, "t1_ins": t1_ins, "t3_cov2": t3_cov2},
    }


def eval_equal_coverage(qs, method, cov_pct):
    """Rank queries by top1_sim descending; take top k = round(cov_pct * len(qs)) returned queries."""
    n_q = len(qs)
    k = max(1, int(round(cov_pct * n_q)))
    # Only eligible queries can be returned
    elig_qs = [q for q in qs if q["methods"][method]["sem_top3"]]
    elig_qs.sort(key=lambda q: (-(q["methods"][method]["top1_sim"] or -9.0), q["query_id"]))
    chosen = elig_qs[:min(k, len(elig_qs))]
    n_ret = len(chosen)
    if n_ret == 0:
        return {"k_target": k, "n_ret": 0, "actual_cov_pct": 0.0, "cutoff_sim": None, "top1_2_ret": 0.0, "top1_0_ret": 0.0}
    t1_2 = sum(1 for q in chosen if get_lbl(q["query_id"], q["methods"][method]["sem_top3"][0]["exp_id"]) == 2)
    t1_0 = sum(1 for q in chosen if get_lbl(q["query_id"], q["methods"][method]["sem_top3"][0]["exp_id"]) == 0)
    return {
        "k_target": k,
        "n_ret": n_ret,
        "actual_cov_pct": round(100.0 * n_ret / n_q, 1),
        "cutoff_sim": round(chosen[-1]["methods"][method]["top1_sim"], 4),
        "top1_2_ret": round(100.0 * t1_2 / n_ret, 1),
        "top1_0_ret": round(100.0 * t1_0 / n_ret, 1),
        "t1_2": t1_2,
        "t1_0": t1_0,
    }


def paired_cd_bootstrap(qs, gated=False, n_boot=5000, seed=2026011):
    """Compare D - C on Top-1 clearly applicable (binary 1 if top1==2 else 0),
    clustered by question_cluster."""
    lkey = "sem_gated_top3" if gated else "sem_top3"
    by_cluster = defaultdict(list)
    d_wins = 0
    c_wins = 0
    ties = 0
    for q in qs:
        cl = q.get("question_cluster") or q["query_id"]
        lc = q["methods"]["C"][lkey]
        ld = q["methods"]["D"][lkey]
        vc = 1 if (lc and get_lbl(q["query_id"], lc[0]["exp_id"]) == 2) else 0
        vd = 1 if (ld and get_lbl(q["query_id"], ld[0]["exp_id"]) == 2) else 0
        if vd > vc:
            d_wins += 1
        elif vc > vd:
            c_wins += 1
        else:
            ties += 1
        by_cluster[cl].append(vd - vc)

    clusters = list(by_cluster.values())
    n_total = len(qs)
    obs_diff = 100.0 * sum(sum(c) for c in clusters) / max(1, n_total)
    rng = random.Random(seed)
    n_cl = len(clusters)
    boots = []
    for _ in range(n_boot):
        s_diff = 0
        s_n = 0
        for _j in range(n_cl):
            cl_vals = clusters[rng.randrange(n_cl)]
            s_diff += sum(cl_vals)
            s_n += len(cl_vals)
        boots.append(100.0 * s_diff / max(1, s_n))
    boots.sort()
    lo = boots[int(0.025 * n_boot)]
    hi = boots[int(0.975 * n_boot)]
    return {
        "n_q": n_total,
        "n_clusters": n_cl,
        "D_wins": d_wins,
        "C_wins": c_wins,
        "ties": ties,
        "diff_D_minus_C_pp": round(obs_diff, 2),
        "ci95_lo_pp": round(lo, 2),
        "ci95_hi_pp": round(hi, 2),
    }


def main():
    out = {
        "repr_length_stats": rankings["repr_length_stats"],
        "label_distribution": dict(Counter(v["label"] for v in labels.values())),
        "slices": {},
        "drift_summary": {},
        "cd_cases": {"C_gt_D": [], "D_gt_C": []},
    }

    # Semantic drift summary
    drift_by_slice = defaultdict(list)
    for rec in drift:
        dom, pool, _eid = rec["card_key"].split("||")
        drift_by_slice[f"{dom}/{pool}"].append(rec)
        drift_by_slice["_ALL"].append(rec)
    for k, recs in sorted(drift_by_slice.items()):
        c_cnt = dict(Counter(r["c_status"] for r in recs))
        d_cnt = dict(Counter(r["d_status"] for r in recs))
        n = len(recs)
        c_drift = sum(1 for r in recs if r["c_status"] != "faithful")
        d_drift = sum(1 for r in recs if r["d_status"] != "faithful")
        out["drift_summary"][k] = {
            "n_cards": n,
            "C_counts": c_cnt,
            "C_drift_pct": round(100.0 * c_drift / max(1, n), 1),
            "D_counts": d_cnt,
            "D_drift_pct": round(100.0 * d_drift / max(1, n), 1),
        }

    # Evaluate all 6 slices + 3 aggregates
    all_task = [q for d in ("webshop", "alfworld", "search_qa") for q in rankings["domains"][d]["task"]]
    all_step = [q for d in ("webshop", "alfworld", "search_qa") for q in rankings["domains"][d]["step"]]
    all_179 = all_task + all_step

    slice_defs = [
        ("webshop/task", rankings["domains"]["webshop"]["task"]),
        ("webshop/step", rankings["domains"]["webshop"]["step"]),
        ("alfworld/task", rankings["domains"]["alfworld"]["task"]),
        ("alfworld/step", rankings["domains"]["alfworld"]["step"]),
        ("search_qa/task", rankings["domains"]["search_qa"]["task"]),
        ("search_qa/step", rankings["domains"]["search_qa"]["step"]),
        ("AGG/task_90", all_task),
        ("AGG/step_89", all_step),
        ("AGG/all_179", all_179),
    ]

    for sname, qs in slice_defs:
        sres = {
            "ungated": {m: eval_slice(qs, m, gated=False) for m in ("A", "B", "C", "D")},
            "real_thresh": {m: eval_slice(qs, m, gated=True) for m in ("A", "B", "C", "D")},
            "equal_cov": {
                f"{int(cov*100)}pct": {m: eval_equal_coverage(qs, m, cov) for m in ("A", "B", "C", "D")}
                for cov in (0.30, 0.50, 0.70)
            },
            "paired_CD_ungated": paired_cd_bootstrap(qs, gated=False),
            "paired_CD_real_thresh": paired_cd_bootstrap(qs, gated=True),
        }
        out["slices"][sname] = sres

    # Collect concrete C > D and D > C cases (both ungated and gated)
    for dom in ("webshop", "alfworld", "search_qa"):
        for pool in ("task", "step"):
            for q in rankings["domains"][dom][pool]:
                for mode_tag, lkey in (("ungated", "sem_top3"), ("gated", "sem_gated_top3")):
                    lc = q["methods"]["C"][lkey]
                    ld = q["methods"]["D"][lkey]
                    ec = lc[0]["exp_id"] if lc else None
                    ed = ld[0]["exp_id"] if ld else None
                    vc = get_lbl(q["query_id"], ec) if ec else -2
                    vd = get_lbl(q["query_id"], ed) if ed else -2
                    # Interesting if one is clearly applicable (2) and the other is not (<=1 or unreturned)
                    if (vc == 2 and vd != 2) or (vd == 2 and vc != 2):
                        c_card = cd_map.get(f"{dom}||{pool}||{ec}") if ec else None
                        d_card = cd_map.get(f"{dom}||{pool}||{ed}") if ed else None
                        rec = {
                            "mode": mode_tag,
                            "domain": dom,
                            "pool": pool,
                            "query_id": q["query_id"],
                            "scope": q["scope"],
                            "query_text": q["query_text"][:320],
                            "C_exp": ec, "C_sim": lc[0]["sim"] if lc else None, "C_lbl": vc,
                            "C_text": c_card["C_optimized_trigger"] if c_card else None,
                            "C_orig_trigger": c_card["B_orig_trigger"] if c_card else None,
                            "D_exp": ed, "D_sim": ld[0]["sim"] if ld else None, "D_lbl": vd,
                            "D_text": d_card["D_specialized_retrieval_text"] if d_card else None,
                            "D_orig_trigger": d_card["B_orig_trigger"] if d_card else None,
                        }
                        if vc == 2 and vd != 2:
                            out["cd_cases"]["C_gt_D"].append(rec)
                        else:
                            out["cd_cases"]["D_gt_C"].append(rec)

    (BASE / "exp011_metrics.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")

    # Pretty print executive tables
    print("=== LABEL DISTRIBUTION (564 pairs) ===", out["label_distribution"])
    print("\n=== SEMANTIC DRIFT SUMMARY ===")
    for k, v in out["drift_summary"].items():
        print(f"  {k:16s} (n={v['n_cards']:3d}): C_drift={v['C_drift_pct']:4.1f}% {v['C_counts']} | D_drift={v['D_drift_pct']:4.1f}% {v['D_counts']}")

    print("\n=== MEAN TEXT LENGTHS (chars) ===")
    for dom, pools in out["repr_length_stats"].items():
        for p, v in pools.items():
            print(f"  {dom:10s}/{p:4s} (n={v['n_cards']:2d}): A={v['A_mean_chars']:5.1f} | B={v['B_mean_chars']:5.1f} | C={v['C_mean_chars']:5.1f} | D={v['D_mean_chars']:5.1f}")

    for mode_name in ("ungated", "real_thresh"):
        print(f"\n================ {mode_name.upper()} ================")
        for sname, _ in slice_defs:
            s = out["slices"][sname][mode_name]
            p_cd = out["slices"][sname]["paired_CD_ungated" if mode_name == "ungated" else "paired_CD_real_thresh"]
            print(f"\n[{sname}] (D-C={p_cd['diff_D_minus_C_pp']:+.2f} pp, 95% CI [{p_cd['ci95_lo_pp']:+.2f}, {p_cd['ci95_hi_pp']:+.2f}], D>C={p_cd['D_wins']}, C>D={p_cd['C_wins']}, tie={p_cd['ties']})")
            for m in ("A", "B", "C", "D"):
                r = s[m]
                print(f"  {m}: ret={r['n_ret']:3d}/{r['n_q']}({r['ret_pct']:5.1f}%) | T1==2(all)={r['top1_2_all']:5.1f}% (ret)={r['top1_2_ret']:5.1f}% | T1==0(ret)={r['top1_0_ret']:5.1f}% | T3_cov2={r['top3_cov2_all']:5.1f}%")

    print("\n================ EQUAL COVERAGE (30% / 50% / 70%) ================")
    for sname in ("webshop/task", "webshop/step", "alfworld/task", "alfworld/step", "search_qa/task", "search_qa/step", "AGG/all_179"):
        print(f"\n[{sname}]")
        for cov_k in ("30pct", "50pct", "70pct"):
            row = out["slices"][sname]["equal_cov"][cov_k]
            parts = [f"{m}:2={row[m]['top1_2_ret']:4.1f}%/0={row[m]['top1_0_ret']:4.1f}%(sim>={row[m]['cutoff_sim']})" for m in ("A", "B", "C", "D")]
            print(f"  {cov_k}: " + " | ".join(parts))

    print(f"\nConcrete cases: C>D={len(out['cd_cases']['C_gt_D'])}, D>C={len(out['cd_cases']['D_gt_C'])}")


if __name__ == "__main__":
    main()
