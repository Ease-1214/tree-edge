import json
from collections import Counter, defaultdict
from pathlib import Path

BASE11 = Path(r"C:\Users\12538\Documents\Codex\2026-11-30\ai-1-2-3-4-5\work\tree-edge-hub\external_reviews\exp011_repr_comparison")
BASE10 = Path(r"C:\Users\12538\Documents\Codex\2026-11-30\ai-1-2-3-4-5\work\tree-edge-hub\external_reviews\exp010_retrieval_repr")

rankings = json.loads((BASE11 / "exp011_rankings.json").read_text(encoding="utf-8-sig"))
labels = json.loads((BASE11 / "exp011_blind_labels.json").read_text(encoding="utf-8-sig"))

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

cat_counts = Counter()
unlabeled_by_slice = Counter()
trunc_stats = defaultdict(int)
ins_pairs = []

for dom in ("webshop", "alfworld", "search_qa"):
    for pool in ("task", "step"):
        pk = "task_experiences" if pool == "task" else "step_experiences"
        for q in rankings["domains"][dom][pool]:
            qid = q["query_id"]
            qf = qfull_by_id[qid]
            # Context truncation checks
            qt_len = len(q["query_text"])
            if qt_len > 1600:
                trunc_stats[f"{dom}/{pool}:query_gt_1600"] += 1
            if dom == "webshop" and pool == "step":
                if len(qf.get("obs_full", "")) > len(qf.get("obs_snip", "")):
                    trunc_stats["webshop/step:obs_full_gt_360"] += 1
            if qf.get("recon_quality") == "fork_obs_1000cap":
                trunc_stats[f"{dom}/{pool}:fork_obs_1000cap"] += 1
            if pool == "step" and not qf.get("prior_hist"):
                trunc_stats[f"{dom}/{pool}:no_prior_hist"] += 1

            pool_items = banks_by_dom[dom][str(q["bank_step"])][pk]
            q_scope = "" if dom == "search_qa" else (q.get("scope") or "")
            elig = [it for it in pool_items if scope_match(q_scope, it)]
            if not elig:
                cat_counts["empty_pool"] += 1
                continue
            lbls = []
            unlab = []
            for it in elig:
                k = f"{qid}||{it['experience_id']}"
                if k in labels:
                    v = labels[k]["label"]
                    lbls.append(v)
                    if v == -1:
                        ins_pairs.append((dom, pool, qid, it["experience_id"], qt_len, len(qf.get("obs_full", "")), labels[k]["reason"]))
                else:
                    unlab.append(it["experience_id"])
            if 2 in lbls:
                cat_counts["has_oracle_2"] += 1
            elif not unlab:
                if -1 in lbls:
                    cat_counts["full_labeled_has_ins"] += 1
                else:
                    cat_counts["full_labeled_no_2_no_ins"] += 1
            else:
                cat_counts["needs_more_labels"] += 1
                unlabeled_by_slice[f"{dom}/{pool}"] += len(unlab)

print("Query partition (179):", dict(cat_counts))
print("Unlabeled pairs in 39 remaining queries:", dict(unlabeled_by_slice), "TOTAL=", sum(unlabeled_by_slice.values()))
print("\nContext truncation stats:")
for k, v in sorted(trunc_stats.items()):
    print(f"  {k}: {v}")
print(f"\nExisting -1 (insufficient) pairs in EXP-011 ({len(ins_pairs)}):")
for row in ins_pairs:
    print(" ", row)
