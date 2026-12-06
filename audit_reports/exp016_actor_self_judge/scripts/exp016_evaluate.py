import json
import random
from collections import Counter, defaultdict
from pathlib import Path

BASE11 = Path(r"C:\Users\12538\Documents\Codex\2026-11-30\ai-1-2-3-4-5\work\tree-edge-hub\external_reviews\exp011_repr_comparison")
OUT14 = Path(r"C:\Users\12538\Documents\Codex\2026-11-30\ai-1-2-3-4-5\work\tree-edge-hub\external_reviews\exp014_discriminator")
OUT15 = Path(r"C:\Users\12538\Documents\Codex\2026-11-30\ai-1-2-3-4-5\work\tree-edge-hub\external_reviews\exp015_embed_rerank_audit")
OUT16 = Path(r"C:\Users\12538\Documents\Codex\2026-11-30\ai-1-2-3-4-5\work\tree-edge-hub\external_reviews\exp016_actor_self_judge")

rows14 = json.loads((OUT14 / "exp014_full_1356_scored_table.json").read_text(encoding="utf-8-sig"))
p1p2 = json.loads((OUT15 / "exp015_p1_p2_scores.json").read_text(encoding="utf-8-sig"))["p1_scores"]
act15 = json.loads((OUT16 / "exp016_actor_1.5b.json").read_text(encoding="utf-8-sig"))
act7 = json.loads((OUT16 / "exp016_actor_7b.json").read_text(encoding="utf-8-sig"))
r11 = json.loads((BASE11 / "exp011_rankings.json").read_text(encoding="utf-8-sig"))

# Merge pairwise & listwise from 1.5b (WS/ALF) and 7b (SQA)
pw_base = {**act15["pairwise_base"], **act7["pairwise_base"]}
pw_lora = {**act15["pairwise_lora_matched"], **act7["pairwise_lora_matched"]}
lw_base = {**act15["listwise_base"], **act7["listwise_base"]}
lw_lora = {**act15["listwise_lora_matched"], **act7["listwise_lora_matched"]}

rows = []
for r in rows14:
    pk = r["pair_key"]
    rows.append({
        **r,
        "Q0_http_A": r["a_sim"],
        "Q0_eos_D": p1p2[pk]["Q0_eos_D"],
        "RR_long": r["c_prob_yes"],
        "Act_PW_base": pw_base[pk]["prob_yes"],
        "Act_PW_lora": pw_lora[pk]["prob_yes"],
    })

rows_by_q = defaultdict(list)
row_by_qid_eid = {}
for r in rows:
    rows_by_q[r["query_id"]].append(r)
    row_by_qid_eid[(r["query_id"], r["exp_id"])] = r

all_qmeta = {}
for dom in ("webshop", "alfworld", "search_qa"):
    for pool in ("task", "step"):
        for q in r11["domains"][dom][pool]:
            all_qmeta[q["query_id"]] = {
                "query_id": q["query_id"],
                "domain": dom,
                "pool": pool,
                "era": q.get("era"),
                "question_cluster": q.get("question_cluster") or q["query_id"],
                "threshold": q.get("threshold"),
            }

# Exact same 50/50 question-cluster Calib/Test split as EXP-014/015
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


def within_query_2v0(sub_rows, key):
    by_q = defaultdict(list)
    for r in sub_rows:
        by_q[r["query_id"]].append(r)
    concs, invs, n_q = [], 0, 0
    for qid, qrs in by_q.items():
        ps = [x[key] for x in qrs if x["ref_label"] == 2]
        ns = [x[key] for x in qrs if x["ref_label"] == 0]
        if not ps or not ns:
            continue
        n_q += 1
        w = sum(1.0 if a > b else (0.5 if a == b else 0.0) for a in ps for b in ns)
        concs.append(w / (len(ps) * len(ns)))
        if max(ns) > max(ps):
            invs += 1
    return {"n_q": n_q, "conc": round(sum(concs) / n_q, 4) if n_q else None, "inv_pct": round(100.0 * invs / n_q, 1) if n_q else None}


def eval_pairwise_query(qids, key, th):
    n = len(qids)
    sup = w0 = w1 = rej = n_ora = sup_ora = n_noora = rej_noora = 0
    for qid in qids:
        qrs = rows_by_q.get(qid, [])
        has_ora = any(r["ref_label"] == 2 for r in qrs)
        if has_ora:
            n_ora += 1
        else:
            n_noora += 1
        top = max(qrs, key=lambda r: (r[key], -r["a_rank"])) if qrs else None
        if top is None or top[key] < th:
            rej += 1
            if not has_ora:
                rej_noora += 1
        else:
            lbl = top["ref_label"]
            if lbl == 2:
                sup += 1
                if has_ora:
                    sup_ora += 1
            elif lbl == 1:
                w1 += 1
            elif lbl == 0:
                w0 += 1
    pct = lambda v, d: round(100.0 * v / d, 1) if d else 0.0
    return {
        "n_q": n, "sup": pct(sup, n), "w0": pct(w0, n), "w1": pct(w1, n), "rej": pct(rej, n),
        "sup_ora": pct(sup_ora, n_ora), "corr_rej": pct(rej_noora, n_noora),
    }


def iso_supply_w0(qids, key, target_sup):
    tops = [max(rows_by_q[q], key=lambda r: (r[key], -r["a_rank"]))[key] for q in qids if rows_by_q.get(q)]
    ths = sorted(set(tops), reverse=True) + [-999.0]
    best = None
    for th in ths:
        m = eval_pairwise_query(qids, key, th)
        if m["sup"] >= target_sup - 1e-9:
            if best is None or (m["w0"], m["w1"]) < (best["w0"], best["w1"]):
                best = {**m, "th": round(th, 4)}
    return best


def eval_listwise(qids, lw_dict):
    """Evaluate Listwise across all 3 permutations (averaging metrics over perms + computing consistency & position bias)."""
    n_q = len(qids)
    # Average over the 3 permutations
    perm_metrics = []
    all3_same = 0
    nonempty_q = 0
    fmt_fails = 0
    total_calls = 0
    pos_first = 0
    pos_last = 0
    pos_mid = 0
    pos_total_multi = 0  # selections when n_cands >= 3

    for perm_i in range(3):
        sup = w0 = w1 = rej = n_ora = sup_ora = n_noora = rej_noora = 0
        for qid in qids:
            qrs = rows_by_q.get(qid, [])
            has_ora = any(r["ref_label"] == 2 for r in qrs)
            if has_ora:
                n_ora += 1
            else:
                n_noora += 1
            if not qrs or qid not in lw_dict:
                rej += 1
                if not has_ora:
                    rej_noora += 1
                continue
            rec = lw_dict[qid][perm_i]
            total_calls += 1
            if rec["status"] == "format_fail":
                fmt_fails += 1
            eid = rec["chosen_exp_id"]
            if eid is None:
                rej += 1
                if not has_ora:
                    rej_noora += 1
            else:
                if rec["n_cands"] >= 3:
                    pos_total_multi += 1
                    if rec["chosen_pos"] == 1:
                        pos_first += 1
                    elif rec["chosen_pos"] == rec["n_cands"]:
                        pos_last += 1
                    else:
                        pos_mid += 1
                lbl = row_by_qid_eid[(qid, eid)]["ref_label"]
                if lbl == 2:
                    sup += 1
                    if has_ora:
                        sup_ora += 1
                elif lbl == 1:
                    w1 += 1
                elif lbl == 0:
                    w0 += 1
        pct = lambda v, d: round(100.0 * v / d, 1) if d else 0.0
        perm_metrics.append({
            "sup": pct(sup, n_q), "w0": pct(w0, n_q), "w1": pct(w1, n_q), "rej": pct(rej, n_q),
            "sup_ora": pct(sup_ora, n_ora), "corr_rej": pct(rej_noora, n_noora),
        })

    for qid in qids:
        if qid in lw_dict and len(lw_dict[qid]) == 3:
            nonempty_q += 1
            choices = [x["chosen_exp_id"] for x in lw_dict[qid]]
            if len(set(choices)) == 1:
                all3_same += 1

    avg = {k: round(sum(pm[k] for pm in perm_metrics) / 3.0, 1) for k in perm_metrics[0]}
    return {
        "n_q": n_q,
        **avg,
        "all3_perm_consistent_pct": round(100.0 * all3_same / max(1, nonempty_q), 1),
        "format_fail_pct": round(100.0 * fmt_fails / max(1, total_calls), 1),
        "pos_bias_ncands_ge3": {
            "n_sel": pos_total_multi,
            "first_pct": round(100.0 * pos_first / max(1, pos_total_multi), 1),
            "mid_pct": round(100.0 * pos_mid / max(1, pos_total_multi), 1),
            "last_pct": round(100.0 * pos_last / max(1, pos_total_multi), 1),
        },
    }


def calib_best_th(qids_cal, key):
    tops = [max(rows_by_q[q], key=lambda r: (r[key], -r["a_rank"]))[key] for q in qids_cal if rows_by_q.get(q)]
    ths = sorted(set(tops), reverse=True) + [-999.0]
    best_th, best_f1 = 0.5, -1.0
    for th in ths:
        m = eval_pairwise_query(qids_cal, key, th)
        ret = 100.0 - m["rej"]
        prec = (m["sup"] / ret) if ret > 0 else 0.0
        rec = m["sup_ora"] / 100.0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        if f1 > best_f1:
            best_f1 = f1
            best_th = th
    return round(best_th, 4)


slice_defs = [
    ("webshop/task", lambda x: x["domain"] == "webshop" and x["pool"] == "task"),
    ("webshop/step", lambda x: x["domain"] == "webshop" and x["pool"] == "step"),
    ("alfworld/task", lambda x: x["domain"] == "alfworld" and x["pool"] == "task"),
    ("alfworld/step", lambda x: x["domain"] == "alfworld" and x["pool"] == "step"),
    ("search_qa/task", lambda x: x["domain"] == "search_qa" and x["pool"] == "task"),
    ("search_qa/step", lambda x: x["domain"] == "search_qa" and x["pool"] == "step"),
    ("AGG_1.5B (WS+ALF)", lambda x: x["domain"] in ("webshop", "alfworld")),
    ("AGG_7B (SQA)", lambda x: x["domain"] == "search_qa"),
    ("AGG_ALL (179)", lambda x: True),
]

out = {
    "cost_1.5b": {"peak_vram_gb": act15["peak_vram_gb"], **act15["base_cost"]},
    "cost_7b": {"peak_vram_gb": act7["peak_vram_gb"], **act7["base_cost"]},
    "slices": {},
    "lora_stability": {},
    "calib_test_reused": {},
}

for sname, pred in slice_defs:
    s_rows = [r for r in rows if pred(r)]
    s_qids = [qid for qid, m in all_qmeta.items() if pred(m)]
    out["slices"][sname] = {
        "n_q": len(s_qids),
        "pw_within_q": {k: within_query_2v0(s_rows, k) for k in ("Q0_http_A", "Q0_eos_D", "RR_long", "Act_PW_base", "Act_PW_lora")},
        "pw_at_0.5": {
            "Act_PW_base": eval_pairwise_query(s_qids, "Act_PW_base", 0.5),
            "Act_PW_lora": eval_pairwise_query(s_qids, "Act_PW_lora", 0.5),
            "RR_long": eval_pairwise_query(s_qids, "RR_long", 0.5),
        },
        "pw_ungated": {k: eval_pairwise_query(s_qids, k, -999.0) for k in ("Q0_http_A", "Q0_eos_D", "RR_long", "Act_PW_base", "Act_PW_lora")},
        "listwise_base": eval_listwise(s_qids, lw_base),
        "listwise_lora": eval_listwise(s_qids, lw_lora),
    }

# Iso-supply comparison on AGG_1.5B, AGG_7B, AGG_ALL
for tag, pred, target_s in [
    ("AGG_1.5B (WS+ALF)", lambda x: x["domain"] in ("webshop", "alfworld"), 50.0),
    ("AGG_7B (SQA)", lambda x: x["domain"] == "search_qa", 20.0),
    ("AGG_ALL (179)", lambda x: True, 38.0),
]:
    qids_sub = [qid for qid, m in all_qmeta.items() if pred(m)]
    out["slices"][tag][f"iso_sup_{int(target_s)}"] = {
        k: iso_supply_w0(qids_sub, k, target_s)
        for k in ("Q0_http_A", "Q0_eos_D", "RR_long", "Act_PW_base", "Act_PW_lora")
    }

# LoRA stability across checkpoints on shared queries
# WS: S10/S50/S130 on all 60 WS queries; ALF: S10/S50/S120 on all 59 ALF queries; SQA: S10/S50/S100 on all 60 SQA (listwise) & 20 late (pairwise)
for dom, ckpts, act_obj in [
    ("webshop", ["ws_s10", "ws_s50", "ws_s130"], act15),
    ("alfworld", ["alf_s10", "alf_s50", "alf_s120"], act15),
    ("search_qa", ["sqa_s10", "sqa_s50", "sqa_s100"], act7),
]:
    dom_qids = [qid for qid, m in all_qmeta.items() if m["domain"] == dom]
    late_qids = [qid for qid, m in all_qmeta.items() if m["domain"] == dom and m["era"] == "late"]
    st = {}
    for ck in ckpts:
        # Pairwise on shared late_qids (so S10/S50/late are 100% comparable across all 3 domains!)
        sc_pw = act_obj["pairwise_by_ckpt"][ck]
        tmp_rows = [{**r, "_ck": sc_pw[r["pair_key"]]["prob_yes"]} for r in rows if r["query_id"] in late_qids and r["pair_key"] in sc_pw]
        # compute pw_at_0.5 on late_qids
        sup = w0 = rej = 0
        for qid in late_qids:
            qrs = [r for r in tmp_rows if r["query_id"] == qid]
            top = max(qrs, key=lambda r: r["_ck"]) if qrs else None
            if top is None or top["_ck"] < 0.5:
                rej += 1
            elif top["ref_label"] == 2:
                sup += 1
            elif top["ref_label"] == 0:
                w0 += 1
        lw_res = eval_listwise(dom_qids, act_obj["listwise_by_ckpt"][ck])
        st[ck] = {
            "late_pw_at_0.5": {"n_q": len(late_qids), "sup": round(100.0 * sup / len(late_qids), 1), "w0": round(100.0 * w0 / len(late_qids), 1), "rej": round(100.0 * rej / len(late_qids), 1)},
            "all_dom_listwise": lw_res,
        }
    out["lora_stability"][dom] = st

# Reused Calib(90) -> Test(89)
cal_s, tst_s = sorted(calib_qids), sorted(test_qids)
for k in ("Q0_http_A", "Q0_eos_D", "RR_long", "Act_PW_base", "Act_PW_lora"):
    th = calib_best_th(cal_s, k)
    out["calib_test_reused"][k] = {"th_cal": th, "test": eval_pairwise_query(tst_s, k, th)}
out["calib_test_reused"]["Listwise_base"] = {"test": eval_listwise(tst_s, lw_base)}
out["calib_test_reused"]["Listwise_lora"] = {"test": eval_listwise(tst_s, lw_lora)}

(OUT16 / "exp016_metrics.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")

print("=== COST ===")
print("  1.5B:", out["cost_1.5b"])
print("  7B  :", out["cost_7b"])

print("\n=== PAIRWISE (at 0.5 & Within-Q Conc/Inv) + LISTWISE (3-perm avg) BY SLICE ===")
for sname, _ in slice_defs:
    s = out["slices"][sname]
    print(f"\n[{sname}] (n_q={s['n_q']})")
    for k in ("Q0_http_A", "Q0_eos_D", "RR_long", "Act_PW_base", "Act_PW_lora"):
        wq = s["pw_within_q"][k]
        u = s["pw_ungated"][k]
        p5 = s["pw_at_0.5"].get(k)
        p5_s = f" | @0.5: Sup={p5['sup']:4.1f}% W0={p5['w0']:4.1f}% Rej={p5['rej']:4.1f}%" if p5 else ""
        print(f"  {k:12s}: WQ={str(wq['conc']):6s} Inv={str(wq['inv_pct']):5s}% | Ung Sup={u['sup']:4.1f}% W0={u['w0']:4.1f}%{p5_s}")
    for lk in ("listwise_base", "listwise_lora"):
        lw = s[lk]
        pb = lw["pos_bias_ncands_ge3"]
        print(f"  {lk:12s}: Sup={lw['sup']:4.1f}% W0={lw['w0']:4.1f}% W1={lw['w1']:4.1f}% Rej={lw['rej']:4.1f}% | Sup|Ora={lw['sup_ora']:4.1f}% CorrRej={lw['corr_rej']:4.1f}% | 3perm_cons={lw['all3_perm_consistent_pct']:4.1f}% fmt_fail={lw['format_fail_pct']:4.1f}% pos(1st/mid/last)={pb['first_pct']}/{pb['mid_pct']}/{pb['last_pct']}% (n={pb['n_sel']})")

print("\n=== ISO-SUPPLY COMPARISONS (W0 at target Supply) ===")
for tag, key_iso in [("AGG_1.5B (WS+ALF)", "iso_sup_50"), ("AGG_7B (SQA)", "iso_sup_20"), ("AGG_ALL (179)", "iso_sup_38")]:
    print(f"  [{tag} @ {key_iso}]:", {k: (f"W0={v['w0']}% (Sup={v['sup']}%)" if v else "N/A") for k, v in out["slices"][tag][key_iso].items()})

print("\n=== LORA STABILITY ACROSS CHECKPOINTS ===")
for dom, st in out["lora_stability"].items():
    print(f"  [{dom}]")
    for ck, v in st.items():
        pw = v["late_pw_at_0.5"]
        lw = v["all_dom_listwise"]
        print(f"    {ck:9s}: LatePW@0.5(Sup={pw['sup']:4.1f}% W0={pw['w0']:4.1f}% Rej={pw['rej']:4.1f}%) | AllLW(Sup={lw['sup']:4.1f}% W0={lw['w0']:4.1f}% Rej={lw['rej']:4.1f}% cons={lw['all3_perm_consistent_pct']:4.1f}% fmt_fail={lw['format_fail_pct']:4.1f}%)")

print("\n=== REUSED CALIB(90) -> TEST(89) ===")
for k, v in out["calib_test_reused"].items():
    t = v["test"]
    print(f"  {k:14s}: th={str(v.get('th_cal','-')):6s} | Test Sup={t['sup']:4.1f}% W0={t['w0']:4.1f}% W1={t['w1']:4.1f}% Rej={t['rej']:4.1f}% | Sup|Ora={t['sup_ora']:4.1f}% CorrRej={t['corr_rej']:4.1f}%")
