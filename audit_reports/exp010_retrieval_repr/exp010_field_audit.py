import json
from pathlib import Path
from collections import Counter

BASE = Path(r"C:\Users\12538\Documents\Codex\2026-11-30\ai-1-2-3-4-5\work\tree-edge-hub\external_reviews\exp010_retrieval_repr")
cards = json.loads((BASE / "all_unique_cards.json").read_text(encoding="utf-8"))

# Deterministic structural redundancy checks
def norm(s):
    return " ".join((s or "").strip().lower().split())

def norm_nopunct(s):
    return norm(s).rstrip(".")

struct = {
    "total_unique_cards": len(cards),
    "trigger_eq_when_to_apply": sum(1 for c in cards if norm(c["trigger"]) == norm(c["when_to_apply"])),
    "trigger_eq_title_nopunct": sum(1 for c in cards if norm_nopunct(c["trigger"]) == norm_nopunct(c["title"])),
    "principle_contains_rec_and_avoid": sum(
        1 for c in cards
        if norm(c["recommended_action"]) in norm(c["principle"])
        and norm(c["avoid_action"]).lstrip("avoid: ") in norm(c["principle"])
    ),
    "trigger_eq_retrieval_obs_exact": sum(1 for c in cards if norm(c["trigger"]) == norm(c["retrieval_obs"])),
}

# Manual semantic classification of retrieval_obs vs trigger for all 145 unique cards:
# 1 = exact duplicate
# 2 = synonym paraphrase (no meaningful new info)
# 3 = adds useful state/task/env keywords
# 4 = omits important applicability condition from trigger
# 5 = introduces inconsistent/hallucinated/wrong info
# Default = 2 unless explicitly overridden below after full 145-card inspection.

OVERRIDES = {
    # WebShop Task (000..007)
    3: (4, "omits concrete distinguishing example 'official licensing' from trigger"),
    6: (5, "leaks post-selection preservation advice ('remain correct through purchase') into initial task trigger"),
    # WebShop Step (008..025)
    8: (3, "adds page cue 'Search results' and state cue 'requested variant is not shown in its title'"),
    10: (3, "adds 'item page offers some requested options' (partial-match state cue)"),
    12: (4, "omits failed-click condition ('proposed click target is absent or leaves page unchanged'), over-generalizing to any search results page"),
    13: (3, "adds concrete UI button keyword 'Buy Now'"),
    14: (3, "adds 'requires a new query'"),
    15: (3, "adds 'overlapping keywords' and 'intended uses'"),
    18: (4, "omits 'compound labels or labels whose wording differs from a guessed target', over-generalizing to any item page"),
    19: (5, "describes post-hoc failure consequence ('leading to repeated selections...') as observation state"),
    20: (3, "adds failure state cue 'repeated clicks on Search do not navigate'"),
    24: (3, "adds concrete hint 'budget expressed in the query text'"),
    25: (4, "omits 'query can be shortened' condition from trigger"),
    # ALFWorld Task (026..038)
    27: (3, "adds edge-case cue 'potentially its original location'"),
    28: (3, "adds edge-case cue 'even when the target starts at that destination'"),
    32: (3, "adds 'simple placement goal' and 'matching both object type and destination'"),
    33: (4, "omits 'at a specified destination' from trigger"),
    35: (3, "adds 'fridge cooling' and 'observation-grounded target search'"),
    37: (4, "omits 'at a destination' from trigger"),
    38: (4, "omits 'to a destination' from trigger"),
    # ALFWorld Step (039..065)
    40: (4, "omits 'still on a nearby receptacle', making it nearly indistinguishable from step_000021 (target absent nearby)"),
    42: (3, "adds concrete env appliance keyword 'sinkbasin'"),
    45: (3, "adds state cue 'while hot'"),
    52: (3, "adds 'with no requested state change'"),
    56: (4, "omits 'absent from the observed nearby objects', conflating with step_000002"),
    60: (3, "adds 'in inventory' and 'locating'"),
    65: (3, "adds concrete env appliance keyword 'microwave processing'"),
    # Search-QA Task (066..096)
    66: (4, "omits 'or production' from trigger and narrows to 'work-to-creator-to-event'"),
    67: (5, "hallucinates narrowing condition 'identified through a work' not present in trigger"),
    72: (3, "adds contrast cue 'distinguished from subsequent returns to office'"),
    76: (3, "adds 'using a distinguishing role or description'"),
    81: (3, "adds 'resolving a work's medium before verifying its creator'"),
    85: (3, "adds contrast framing 'must be distinguished from affiliated clubs...'"),
    90: (3, "adds 'explicit record attribution'"),
    92: (4, "omits 'transport' and 'near' from trigger"),
    93: (3, "adds 'distinguishing earliest qualifying achievement from later developments'"),
    94: (3, "adds 'within a named production'"),
    # Search-QA Step (097..144)
    98: (4, "omits 'despite earlier evidence identifying the entity'"),
    101: (3, "adds diagnosis 'because current queries omit the requested position'"),
    102: (4, "omits 'repeated searches' and 'return general pages' from trigger"),
    103: (3, "adds answer-type cue 'answer requires a candidate name'"),
    106: (3, "adds target-role cue 'the requested entity is the defeated participant'"),
    109: (4, "omits condition that evidence already gives a complete date; phrased as instruction"),
    110: (3, "adds question-form cue 'yes-or-no question'"),
    118: (4, "omits 'despite a possible name discrepancy' from trigger"),
    120: (3, "adds 'geographic constraint' and 'person-to-organization relationship'"),
    121: (3, "adds hypothesis 'may describe a later generation'"),
    124: (4, "omits 'while the question introduces the performer through another work' (core condition for 'other')"),
    126: (3, "adds 'different temporal statuses'"),
    128: (3, "adds 'selection process' cue"),
    130: (5, "narrows 'dates the requested facility' to 'facility's opening' (not necessarily opening date)"),
    134: (4, "omits 'while earlier evidence concerns the intended entity'"),
    135: (4, "omits 'A question asks about a new installment' from trigger"),
    136: (3, "adds 'anchored to the named subject and supplied identity constraints'"),
    137: (3, "adds recovery cue 'associated organization's roster for the requested period'"),
}

records = []
for idx, c in enumerate(cards):
    cat, note = OVERRIDES.get(idx, (2, "synonym paraphrase without meaningful new retrieval info"))
    records.append({
        "idx": idx,
        "domain": c["domain"],
        "pool": c["pool"],
        "first_snap": c["first_snap"],
        "exp_id": c["exp_id"],
        "task_type": c["task_type"],
        "phase_scope": c["phase_scope"],
        "category": cat,
        "note": note,
        "trigger": c["trigger"],
        "retrieval_obs": c["retrieval_obs"],
    })

def summarize(subset):
    cnt = Counter(r["category"] for r in subset)
    n = len(subset)
    return {
        "n": n,
        "counts": {str(k): cnt.get(k, 0) for k in range(1, 6)},
        "pcts": {str(k): round(100.0 * cnt.get(k, 0) / n, 1) if n else 0.0 for k in range(1, 6)},
    }

summary = {
    "structural_redundancy": struct,
    "overall": summarize(records),
    "by_pool": {p: summarize([r for r in records if r["pool"] == p]) for p in ("task", "step")},
    "by_domain": {d: summarize([r for r in records if r["domain"] == d]) for d in ("webshop", "alfworld", "search_qa")},
    "by_domain_pool": {
        f"{d}_{p}": summarize([r for r in records if r["domain"] == d and r["pool"] == p])
        for d in ("webshop", "alfworld", "search_qa") for p in ("task", "step")
    },
    "records": records,
}

out = BASE / "exp010_field_audit.json"
out.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
print("Structural redundancy:", struct)
print("Overall:", summary["overall"])
print("By pool:", summary["by_pool"])
print("By domain_pool:")
for k, v in summary["by_domain_pool"].items():
    print(f"  {k}: n={v['n']} counts={v['counts']} pcts={v['pcts']}")
