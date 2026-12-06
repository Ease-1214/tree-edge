import json
from pathlib import Path

BASE = Path(r"C:\Users\12538\Documents\Codex\2026-11-30\ai-1-2-3-4-5\work\tree-edge-hub\external_reviews\exp010_retrieval_repr")
rankings = json.loads((BASE / "exp010_rankings.json").read_text(encoding="utf-8"))
labels = json.loads((BASE / "exp010_blind_labels.json").read_text(encoding="utf-8"))

def get_lbl(qid, eid):
    return labels[f"{qid}||{eid}"]["label"]

def eval_list(qs, method, list_key):
    """Evaluate a list of queries under a given method and ranking list_key
    (e.g., 'sem_top3', 'sem_gated_top3', 'full_gated_top3')."""
    n_q = len(qs)
    n_nonempty = 0
    top1_eq2 = 0
    top1_ge1 = 0
    top1_eq0 = 0
    top3_cov2 = 0
    top3_any0 = 0
    top3_slots = 0
    top3_eq0_slots = 0
    for q in qs:
        lst = q["methods"][method][list_key]
        if not lst:
            continue
        n_nonempty += 1
        ls = [get_lbl(q["query_id"], x["exp_id"]) for x in lst]
        if ls[0] == 2:
            top1_eq2 += 1
        if ls[0] >= 1:
            top1_ge1 += 1
        if ls[0] == 0:
            top1_eq0 += 1
        if any(v == 2 for v in ls):
            top3_cov2 += 1
        if any(v == 0 for v in ls):
            top3_any0 += 1
        top3_slots += len(ls)
        top3_eq0_slots += sum(1 for v in ls if v == 0)
    return {
        "n_q": n_q,
        "n_returned": n_nonempty,
        "return_rate_pct": round(100.0 * n_nonempty / n_q, 1) if n_q else 0.0,
        # Over all queries (unreturned counts as 0 for precision/coverage, and also NOT an error)
        "top1_eq2_all_pct": round(100.0 * top1_eq2 / n_q, 1) if n_q else 0.0,
        "top1_ge1_all_pct": round(100.0 * top1_ge1 / n_q, 1) if n_q else 0.0,
        "top3_cov2_all_pct": round(100.0 * top3_cov2 / n_q, 1) if n_q else 0.0,
        # Conditional on returned queries
        "top1_eq2_ret_pct": round(100.0 * top1_eq2 / n_nonempty, 1) if n_nonempty else 0.0,
        "top1_eq0_ret_pct": round(100.0 * top1_eq0 / n_nonempty, 1) if n_nonempty else 0.0,
        "top3_eq0_slot_pct": round(100.0 * top3_eq0_slots / top3_slots, 1) if top3_slots else 0.0,
        "top1_eq2_cnt": top1_eq2,
        "top1_ge1_cnt": top1_ge1,
        "top1_eq0_cnt": top1_eq0,
        "top3_cov2_cnt": top3_cov2,
        "top3_eq0_slots": top3_eq0_slots,
        "top3_slots": top3_slots,
    }

results = {}
for dom in ["webshop", "alfworld", "search_qa"]:
    results[dom] = {}
    for pool in ["task", "step"]:
        qs = rankings["domains"][dom][pool]
        results[dom][pool] = {}
        for mode_name, lkey in [
            ("pure_sem_ungated", "sem_top3"),
            ("pure_sem_gated", "sem_gated_top3"),
            ("full_gated", "full_gated_top3"),
        ]:
            results[dom][pool][mode_name] = {m: eval_list(qs, m, lkey) for m in ("A", "B", "C", "D")}

# Also compute overall aggregates (all 120, Task 60, Step 60)
all_task = [q for d in ["webshop", "alfworld", "search_qa"] for q in rankings["domains"][d]["task"]]
all_step = [q for d in ["webshop", "alfworld", "search_qa"] for q in rankings["domains"][d]["step"]]
all_120 = all_task + all_step
results["_aggregate"] = {}
for aname, aqs in [("all_120", all_120), ("task_60", all_task), ("step_60", all_step)]:
    results["_aggregate"][aname] = {}
    for mode_name, lkey in [
        ("pure_sem_ungated", "sem_top3"),
        ("pure_sem_gated", "sem_gated_top3"),
        ("full_gated", "full_gated_top3"),
    ]:
        results["_aggregate"][aname][mode_name] = {m: eval_list(aqs, m, lkey) for m in ("A", "B", "C", "D")}

(BASE / "exp010_metrics.json").write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")

def show_table(title, sub):
    print(f"\n=== {title} ===")
    for m in ("A", "B", "C", "D"):
        r = sub[m]
        print(
            f"  {m}: ret={r['n_returned']}/{r['n_q']} ({r['return_rate_pct']:5.1f}%) | "
            f"Top1==2 (all)={r['top1_eq2_all_pct']:5.1f}% (ret)={r['top1_eq2_ret_pct']:5.1f}% | "
            f"Top1>=1={r['top1_ge1_all_pct']:5.1f}% | "
            f"Top3 cov2={r['top3_cov2_all_pct']:5.1f}% | "
            f"Top1==0 (ret)={r['top1_eq0_ret_pct']:5.1f}% ({r['top1_eq0_cnt']}) | "
            f"Top3==0 slots={r['top3_eq0_slot_pct']:5.1f}% ({r['top3_eq0_slots']}/{r['top3_slots']})"
        )

for mode_name in ("pure_sem_ungated", "pure_sem_gated", "full_gated"):
    print(f"\n#################### {mode_name.upper()} ####################")
    for aname in ("all_120", "task_60", "step_60"):
        show_table(f"AGG {aname}", results["_aggregate"][aname][mode_name])
    for dom in ["webshop", "alfworld", "search_qa"]:
        for pool in ["task", "step"]:
            show_table(f"{dom}/{pool}", results[dom][pool][mode_name])

# Print concrete divergence cases where A, B, C, D differ in Top-1 applicability label!
print("\n=== CONCRETE DIVERGENCE CASES (Top-1 label differs across A/B/C/D, Pure Sem Ungated) ===")
for dom in ["webshop", "alfworld", "search_qa"]:
    for pool in ["task", "step"]:
        for q in rankings["domains"][dom][pool]:
            top1s = {}
            lbls = {}
            sims = {}
            for m in ("A", "B", "C", "D"):
                lst = q["methods"][m]["sem_top3"]
                if lst:
                    top1s[m] = lst[0]["exp_id"]
                    lbls[m] = get_lbl(q["query_id"], lst[0]["exp_id"])
                    sims[m] = lst[0]["sim"]
            if len(set(lbls.values())) > 1:
                print(f"  {dom}/{pool} {q['query_id']}: labels={lbls} | exps={top1s} | sims={sims}")
                print(f"    Q: {q['query_text'].replace(chr(10), ' | ')[:160]}")
