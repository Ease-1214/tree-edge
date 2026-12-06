import json
from pathlib import Path

BASE11 = Path(r"C:\Users\12538\Documents\Codex\2026-11-30\ai-1-2-3-4-5\work\tree-edge-hub\external_reviews\exp011_repr_comparison")
BASE10 = Path(r"C:\Users\12538\Documents\Codex\2026-11-30\ai-1-2-3-4-5\work\tree-edge-hub\external_reviews\exp010_retrieval_repr")
OUT12 = Path(r"C:\Users\12538\Documents\Codex\2026-11-30\ai-1-2-3-4-5\work\tree-edge-hub\external_reviews\exp012_oracle_coverage")
OUT13 = Path(r"C:\Users\12538\Documents\Codex\2026-11-30\ai-1-2-3-4-5\work\tree-edge-hub\external_reviews\exp013_discriminability")
OUT14 = Path(r"C:\Users\12538\Documents\Codex\2026-11-30\ai-1-2-3-4-5\work\tree-edge-hub\external_reviews\exp014_discriminator")
OUT14.mkdir(parents=True, exist_ok=True)

r11 = json.loads((BASE11 / "exp011_rankings.json").read_text(encoding="utf-8-sig"))
lbl12 = json.loads((OUT12 / "exp012_merged_blind_labels.json").read_text(encoding="utf-8-sig"))
all_s = json.loads((OUT13 / "exp013_all_pair_scores.json").read_text(encoding="utf-8-sig"))

banks_by_dom = {}
qfull_by_id = {}
for dom in ("webshop", "alfworld", "search_qa"):
    banks_by_dom[dom] = json.loads((BASE10 / f"data_{dom}.json").read_text(encoding="utf-8-sig"))["banks"]
    qd = json.loads((BASE11 / f"queries_{dom}.json").read_text(encoding="utf-8-sig"))
    for pk in ("task_queries", "step_queries"):
        for q in qd[pk]:
            qfull_by_id[q["query_id"]] = q

def build_full_context(dom, pool, q, qf):
    if dom == "webshop" and pool == "step":
        obs_full = qf.get("obs_full") or qf.get("obs_snip") or ""
        prior = qf.get("prior_hist") or []
        hist_str = ""
        if prior:
            hist_str = "\nPrior actions: " + " -> ".join(f"[{h.get('page')}] {h.get('action')}" for h in prior)
        return f"Page: {q.get('scope','')}\nShopping goal: {q.get('task_desc','')}{hist_str}\nCurrent page (full visible observation): {obs_full}"
    elif dom == "alfworld" and pool == "step":
        prior = qf.get("prior_hist") or []
        hist_str = ""
        if prior:
            hist_str = "\nPrior actions: " + " -> ".join(f"{h.get('action')}" for h in prior)
        return f"{q.get('query_text','')}{hist_str}"
    elif dom == "search_qa" and pool == "step":
        prior = qf.get("prior_hist") or []
        hist_str = ""
        if prior:
            hist_str = "\nPrior actions: " + " -> ".join(f"d{h.get('depth')}:{h.get('action')}" for h in prior)
        return f"{q.get('query_text','')}{hist_str}"
    return q.get("query_text", "")

all_1356_pairs = []
rem_190_pairs = []

for dom in ("webshop", "alfworld", "search_qa"):
    for pool in ("task", "step"):
        pk = "task_experiences" if pool == "task" else "step_experiences"
        for q in r11["domains"][dom][pool]:
            qid = q["query_id"]
            qf = qfull_by_id[qid]
            pool_map = {it["experience_id"]: it for it in banks_by_dom[dom][str(q["bank_step"])][pk]}
            full_ctx = build_full_context(dom, pool, q, qf)
            has_full_hist = True
            if dom == "search_qa" and pool == "step" and (qf.get("recon_quality") == "fork_obs_1000cap" or not qf.get("prior_hist")):
                has_full_hist = False

            for x in all_s[qid]:
                eid = x["exp_id"]
                it = pool_map[eid]
                pkey = f"{qid}||{eid}"
                rec = {
                    "pair_key": pkey,
                    "query_id": qid,
                    "domain": dom,
                    "pool": pool,
                    "era": q.get("era"),
                    "question_cluster": q.get("question_cluster") or qid,
                    "scope": q.get("scope", ""),
                    "threshold": q.get("threshold"),
                    "info_quality": "full_pre_decision" if has_full_hist else "partial_history_or_1000cap",
                    "task_desc": q.get("task_desc", ""),
                    "orig_query_text": q.get("query_text", ""),
                    "full_pre_decision_context": full_ctx[:4000],
                    "prior_actions": qf.get("prior_hist", []),
                    "exp_id": eid,
                    "a_sim": x["sim"],
                    "a_rank": x["rank"],
                    "a_retrieval_text": x["a_text"],
                    "card_orig_trigger": (it.get("trigger") or "").strip(),
                    "card_recommended_action": (it.get("recommended_action") or "").strip(),
                    "card_avoid_action": (it.get("avoid_action") or "").strip(),
                }
                all_1356_pairs.append(rec)
                if pkey not in lbl12:
                    rem_190_pairs.append({
                        "pair_key": pkey,
                        "domain": dom,
                        "pool": pool,
                        "scope": q.get("scope", ""),
                        "task_desc": q.get("task_desc", ""),
                        "decision_time_context": full_ctx[:4000],
                        "prior_actions": qf.get("prior_hist", []),
                        "card_orig_trigger": rec["card_orig_trigger"],
                        "card_recommended_action": rec["card_recommended_action"],
                        "card_avoid_action": rec["card_avoid_action"],
                    })

(OUT14 / "exp014_all_1356_pairs.json").write_text(json.dumps(all_1356_pairs, ensure_ascii=False, indent=2), encoding="utf-8")
(OUT14 / "exp014_remaining_190_pairs.json").write_text(json.dumps(rem_190_pairs, ensure_ascii=False, indent=2), encoding="utf-8")
print(f"Wrote all_1356={len(all_1356_pairs)}, remaining={len(rem_190_pairs)}")
