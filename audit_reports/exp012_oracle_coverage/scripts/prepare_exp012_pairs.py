import json
from pathlib import Path

BASE11 = Path(r"C:\Users\12538\Documents\Codex\2026-11-30\ai-1-2-3-4-5\work\tree-edge-hub\external_reviews\exp011_repr_comparison")
BASE10 = Path(r"C:\Users\12538\Documents\Codex\2026-11-30\ai-1-2-3-4-5\work\tree-edge-hub\external_reviews\exp010_retrieval_repr")
OUT12 = Path(r"C:\Users\12538\Documents\Codex\2026-11-30\ai-1-2-3-4-5\work\tree-edge-hub\external_reviews\exp012_oracle_coverage")
OUT12.mkdir(parents=True, exist_ok=True)

rankings = json.loads((BASE11 / "exp011_rankings.json").read_text(encoding="utf-8-sig"))
labels11 = json.loads((BASE11 / "exp011_blind_labels.json").read_text(encoding="utf-8-sig"))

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

banks_by_dom = {}
qfull_by_id = {}
for dom in ("webshop", "alfworld", "search_qa"):
    banks_by_dom[dom] = json.loads((BASE10 / f"data_{dom}.json").read_text(encoding="utf-8-sig"))["banks"]
    qd = json.loads((BASE11 / f"queries_{dom}.json").read_text(encoding="utf-8-sig"))
    for pk in ("task_queries", "step_queries"):
        for q in qd[pk]:
            qfull_by_id[q["query_id"]] = q

def build_full_pre_decision_context(dom, pool, q, qf):
    if dom == "webshop" and pool == "step":
        obs_full = qf.get("obs_full") or qf.get("obs_snip") or ""
        return f"Page: {q.get('scope','')}\nShopping goal: {q.get('task_desc','')}\nCurrent page (full visible observation): {obs_full}"
    return q.get("query_text", "")

pairs_to_label = []
seen = set()
n_new_589 = 0
n_reverify = 0

for dom in ("webshop", "alfworld", "search_qa"):
    for pool in ("task", "step"):
        pk = "task_experiences" if pool == "task" else "step_experiences"
        for q in rankings["domains"][dom][pool]:
            qid = q["query_id"]
            qf = qfull_by_id[qid]
            pool_items = banks_by_dom[dom][str(q["bank_step"])][pk]
            q_scope = "" if dom == "search_qa" else (q.get("scope") or "")
            elig = [it for it in pool_items if scope_match(q_scope, it)]
            if not elig:
                continue

            # Determine if this query had truncated context in EXP-011
            was_truncated = (
                (dom == "webshop" and pool == "step" and len(qf.get("obs_full", "")) > len(qf.get("obs_snip", "")))
                or (dom == "search_qa" and pool == "step" and len(q["query_text"]) > 1600)
            )
            # Determine if this query is one of the 39 needing remaining-pool labels
            old_lbls = [labels11[f"{qid}||{it['experience_id']}"]["label"] for it in elig if f"{qid}||{it['experience_id']}" in labels11]
            has_unlabeled = any(f"{qid}||{it['experience_id']}" not in labels11 for it in elig)
            is_remaining_39 = (2 not in old_lbls) and has_unlabeled

            full_ctx = build_full_pre_decision_context(dom, pool, q, qf)

            for it in elig:
                eid = it["experience_id"]
                pkey = f"{qid}||{eid}"
                if pkey in seen:
                    continue
                in_old = pkey in labels11
                need = False
                tag = None
                if not in_old and is_remaining_39:
                    need = True
                    tag = "new_remaining_39"
                    n_new_589 += 1
                elif in_old and was_truncated:
                    need = True
                    tag = "reverify_full_context"
                    n_reverify += 1
                if need:
                    seen.add(pkey)
                    pairs_to_label.append({
                        "pair_key": pkey,
                        "tag": tag,
                        "domain": dom,
                        "pool": pool,
                        "scope": q_scope,
                        "task_desc": q.get("task_desc", ""),
                        "decision_time_context": full_ctx[:4000],
                        "prior_actions": qf.get("prior_hist", []),
                        "card_orig_trigger": it.get("trigger", ""),
                        "card_recommended_action": it.get("recommended_action", ""),
                        "card_avoid_action": it.get("avoid_action", ""),
                    })

(OUT12 / "exp012_pairs_to_label.json").write_text(json.dumps(pairs_to_label, ensure_ascii=False, indent=2), encoding="utf-8")
print(f"Prepared {len(pairs_to_label)} pairs: new_remaining_39={n_new_589}, reverify_full_context={n_reverify}")
