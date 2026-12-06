import json
import random
import statistics
from collections import defaultdict
from pathlib import Path

HUB = Path(r"C:\Users\12538\Documents\Codex\2026-11-30\ai-1-2-3-4-5\work\tree-edge-hub\external_reviews")
rows14 = json.loads((HUB / "exp014_discriminator/exp014_full_1356_scored_table.json").read_text(encoding="utf-8-sig"))
p1p2 = json.loads((HUB / "exp015_embed_rerank_audit/exp015_p1_p2_scores.json").read_text(encoding="utf-8-sig"))["p1_scores"]
act15 = json.loads((HUB / "exp016_actor_self_judge/exp016_actor_1.5b.json").read_text(encoding="utf-8-sig"))
act7 = json.loads((HUB / "exp016_actor_self_judge/exp016_actor_7b.json").read_text(encoding="utf-8-sig"))
r11 = json.loads((HUB / "exp011_repr_comparison/exp011_rankings.json").read_text(encoding="utf-8-sig"))

pw_base = {**act15["pairwise_base"], **act7["pairwise_base"]}
pw_lora = {**act15["pairwise_lora_matched"], **act7["pairwise_lora_matched"]}

by_q = defaultdict(list)
for r in rows14:
    pk = r["pair_key"]
    by_q[r["query_id"]].append({
        **r,
        "Q0_http_A": r["a_sim"],
        "Q0_eos_D": p1p2[pk]["Q0_eos_D"],
        "RR_long": r["c_prob_yes"],
        "Act_PW_base": pw_base[pk]["prob_yes"],
        "Act_PW_lora": pw_lora[pk]["prob_yes"],
    })

all_qmeta = {}
for dom in ("webshop", "alfworld", "search_qa"):
    for pool in ("task", "step"):
        for q in r11["domains"][dom][pool]:
            all_qmeta[q["query_id"]] = {
                "query_id": q["query_id"], "domain": dom, "pool": pool,
                "era": q.get("era"), "question_cluster": q.get("question_cluster") or q["query_id"],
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

all_qids = sorted(all_qmeta.keys())

def eval_at_th(qids, col, th):
    n = len(qids)
    sup = w0 = w1 = rej = ora = no_ora = corr_rej = 0
    for q in qids:
        rows = by_q.get(q, [])
        has_ora = any(r["ref_label"] == 2 for r in rows)
        if has_ora: ora += 1
        else: no_ora += 1
        if not rows:
            rej += 1
            if not has_ora: corr_rej += 1
            continue
        best = max(rows, key=lambda x: x[col])
        if best[col] < th:
            rej += 1
            if not has_ora: corr_rej += 1
        else:
            if best["ref_label"] == 2: sup += 1
            elif best["ref_label"] == 1: w1 += 1
            else: w0 += 1
    return {
        "n": n, "sup": sup/n, "w0": w0/n, "w1": w1/n, "rej": rej/n,
        "sup_ora": sup/ora if ora else 0, "corr_rej": corr_rej/no_ora if no_ora else 0,
        "q_prec": sup/(sup+w0+w1) if (sup+w0+w1) else 0,
    }

def best_th_on_calib(qids, col, lam=1.0):
    scores = sorted(set(max(r[col] for r in by_q[q]) for q in qids if by_q.get(q)))
    cands = [-1e9] + scores + [1e9]
    best = None
    for th in cands:
        m = eval_at_th(qids, col, th)
        u = m["sup"] - lam * m["w0"]
        if best is None or u > best[0] or (u == best[0] and m["w0"] < best[2]["w0"]):
            best = (u, th, m)
    return best[1]

print("=== SEPARATE MODEL-CALIBRATED (Calib -> Test) FOR 1.5B vs 7B ===")
for grp, doms in [("1.5B (WS+ALF)", ("webshop", "alfworld")), ("7B (SQA)", ("search_qa",))]:
    cq = [q for q in calib_qids if all_qmeta[q]["domain"] in doms]
    tq = [q for q in test_qids  if all_qmeta[q]["domain"] in doms]
    print(f"\n[{grp}] Calib={len(cq)}, Test={len(tq)}")
    for col in ["Q0_http_A", "Q0_eos_D", "RR_long", "Act_PW_base", "Act_PW_lora"]:
        th = best_th_on_calib(cq, col, lam=1.0)
        m = eval_at_th(tq, col, th)
        print(f"  {col:12s} th={th:.4f} | Test Sup={m['sup']*100:5.1f}% W0={m['w0']*100:5.1f}% W1={m['w1']*100:4.1f}% Rej={m['rej']*100:5.1f}% | Q-Prec={m['q_prec']*100:5.1f}% Sup|Ora={m['sup_ora']*100:5.1f}% CorrRej={m['corr_rej']*100:5.1f}%")

print("\n[COMBINED Model-Specific Calib -> Test(89)]")
for col in ["Q0_http_A", "Q0_eos_D", "RR_long", "Act_PW_base", "Act_PW_lora"]:
    th15 = best_th_on_calib([q for q in calib_qids if all_qmeta[q]["domain"] in ("webshop", "alfworld")], col)
    th7  = best_th_on_calib([q for q in calib_qids if all_qmeta[q]["domain"] == "search_qa"], col)
    sup=w0=w1=rej=ora=no_ora=corr_rej=0
    for q in test_qids:
        rows = by_q.get(q, [])
        has_ora = any(r["ref_label"] == 2 for r in rows)
        if has_ora: ora += 1
        else: no_ora += 1
        th = th15 if all_qmeta[q]["domain"] in ("webshop", "alfworld") else th7
        if not rows:
            rej += 1
            if not has_ora: corr_rej += 1
            continue
        best = max(rows, key=lambda x: x[col])
        if best[col] < th:
            rej += 1
            if not has_ora: corr_rej += 1
        else:
            if best["ref_label"] == 2: sup += 1
            elif best["ref_label"] == 1: w1 += 1
            else: w0 += 1
    n = len(test_qids)
    qp = sup/(sup+w0+w1) if (sup+w0+w1) else 0
    print(f"  {col:12s} th15={th15:.4f} th7={th7:.4f} | Test Sup={sup/n*100:5.1f}% W0={w0/n*100:5.1f}% W1={w1/n*100:4.1f}% Rej={rej/n*100:5.1f}% | Q-Prec={qp*100:5.1f}% Sup|Ora={sup/ora*100:5.1f}% CorrRej={corr_rej/no_ora*100:5.1f}%")

print("\n=== PAIRWISE P(YES) DISTRIBUTION BY REF LABEL (2 vs 1 vs 0) ===")
for grp, doms in [("1.5B (WS+ALF)", ("webshop", "alfworld")), ("7B (SQA)", ("search_qa",))]:
    print(f"\n[{grp}]")
    for col in ["Act_PW_base", "Act_PW_lora"]:
        for lbl in [2, 1, 0]:
            vals = [r[col] for q in all_qids if all_qmeta[q]["domain"] in doms for r in by_q[q] if r["ref_label"] == lbl]
            mean_v = statistics.mean(vals)
            med_v = statistics.median(vals)
            p50 = sum(1 for v in vals if v >= 0.5) / len(vals) * 100
            p90 = sum(1 for v in vals if v >= 0.9) / len(vals) * 100
            print(f"  {col:12s} label={lbl} (n={len(vals):3d}): mean={mean_v:.3f} med={med_v:.3f} P>=0.5={p50:5.1f}% P>=0.9={p90:5.1f}%")

print("\n=== STAGE-1 RECALL (Q0_eos_D Top-3) vs ACTOR FULL-POOL SUPPLY ===")
for grp, doms in [("1.5B (WS+ALF)", ("webshop", "alfworld")), ("7B (SQA)", ("search_qa",)), ("ALL (179)", ("webshop", "alfworld", "search_qa"))]:
    qs = [q for q in all_qids if all_qmeta[q]["domain"] in doms]
    ora_qs = [q for q in qs if any(r["ref_label"] == 2 for r in by_q[q])]
    top1_d = sum(1 for q in ora_qs if max(by_q[q], key=lambda x: x["Q0_eos_D"])["ref_label"] == 2)
    top3_d = sum(1 for q in ora_qs if any(r["ref_label"] == 2 for r in sorted(by_q[q], key=lambda x: -x["Q0_eos_D"])[:3]))
    top1_pw_b = sum(1 for q in ora_qs if max(by_q[q], key=lambda x: x["Act_PW_base"])["ref_label"] == 2)
    top1_pw_l = sum(1 for q in ora_qs if max(by_q[q], key=lambda x: x["Act_PW_lora"])["ref_label"] == 2)
    print(f"  {grp:15s}: Oracle={len(ora_qs):3d} | Q0_eos_D Top1={top1_d:2d} ({top1_d/len(ora_qs)*100:5.1f}%) Top3={top3_d:2d} ({top3_d/len(ora_qs)*100:5.1f}%) | Act_PW_base Top1={top1_pw_b:2d} ({top1_pw_b/len(ora_qs)*100:5.1f}%) | Act_PW_lora Top1={top1_pw_l:2d} ({top1_pw_l/len(ora_qs)*100:5.1f}%)")

print("\n=== REAL PER-STEP GPU COST PROJECTION (Single-GPU equiv vs Training GPUs) ===")
envs = [
    ("WebShop 1.5B", 95.2, 146.0, 2.90, 4, 281.7, 22.0, 61.0),
    ("ALFWorld 1.5B", 48.5, 75.0, 1.45, 4, 606.3, 40.3, 31.0),
    ("Search-QA 7B", 815.9, 931.0, 18.67, 8, 2092.8, 6.9, 502.8),
]
for name, q_mean, q_p95, cands, ngpu, step_s, pw_tps, lw_ms in envs:
    pairs_mean = q_mean * cands
    pw_1gpu_s = pairs_mean / pw_tps
    pw_ngpu_s = pw_1gpu_s / ngpu
    pw_top3_1gpu_s = (q_mean * min(3.0, cands)) / pw_tps
    pw_top3_ngpu_s = pw_top3_1gpu_s / ngpu
    lw_1gpu_s = q_mean * lw_ms / 1000.0
    lw_ngpu_s = lw_1gpu_s / ngpu
    print(f"  {name:14s} (q={q_mean:5.1f}/step, cands={cands:5.2f}, {ngpu}GPU, step={step_s:6.1f}s):")
    print(f"    PW Full-Pool: {pairs_mean:7.1f} pairs/step | 1-GPU={pw_1gpu_s:7.1f}s | {ngpu}-GPU ideal={pw_ngpu_s:6.1f}s ({pw_ngpu_s/step_s*100:5.2f}% step)")
    print(f"    PW Top-3    : {q_mean*min(3.0,cands):7.1f} pairs/step | 1-GPU={pw_top3_1gpu_s:7.1f}s | {ngpu}-GPU ideal={pw_top3_ngpu_s:6.1f}s ({pw_top3_ngpu_s/step_s*100:5.2f}% step)")
    print(f"    Listwise 1x : {q_mean:7.1f} calls/step | 1-GPU={lw_1gpu_s:7.1f}s | {ngpu}-GPU ideal={lw_ngpu_s:6.1f}s ({lw_ngpu_s/step_s*100:5.2f}% step)")
