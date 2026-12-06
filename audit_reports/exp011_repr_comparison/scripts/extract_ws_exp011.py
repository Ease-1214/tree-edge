import json, random, sys
from pathlib import Path

run_dir = Path(sys.argv[1])
rng = random.Random(2026011)

ERAS = [
    ("early", 10, [11, 12, 13, 14, 15]),
    ("mid", 50, [51, 52, 53, 54, 55]),
    ("late", 130, [131, 132, 133, 134, 135]),
]

task_queries = []
step_queries = []

for era_name, bank_step, steps in ERAS:
    t_cands = []
    s_cands = []
    seen_t_uid = set()
    seen_s_key = set()
    for st in steps:
        fp = run_dir / "tree-private" / f"webshop-trajs-step{st}.json"
        if not fp.exists():
            continue
        trajs = json.loads(fp.read_text(encoding="utf-8"))
        for tr in trajs:
            if tr.get("source") != "tree":
                continue
            uid = tr.get("uid") or ""
            task = str(tr.get("question") or tr.get("task") or "").strip()
            turns = tr.get("turns") or []
            if not turns or not task:
                continue
            # Task retrieval at turn 0 (depth 1, init)
            if uid not in seen_t_uid and int(turns[0].get("depth") or 0) == 1:
                seen_t_uid.add(uid)
                t_cands.append({
                    "query_id": f"ws_T_B{bank_step}_{uid}",
                    "domain": "webshop",
                    "pool": "task",
                    "era": era_name,
                    "bank_step": bank_step,
                    "exec_step": st,
                    "uid": uid,
                    "question_cluster": task.lower()[:120],
                    "scope": "init",
                    "query_text": f"Shopping goal: {task}",
                    "task_desc": task,
                    "obs_snip": str(turns[0].get("obs") or "")[:360],
                    "depth": 1,
                    "turn_idx": 0,
                    "hist_exp_ids": list(turns[0].get("exp_ids") or []),
                    "recon_quality": "exact_online_builder",
                })
            # True step-fork entrances: prev_depth < depth and depth >= 2
            for ti in range(1, len(turns)):
                t = turns[ti]
                pt = turns[ti - 1]
                d = int(t.get("depth") or 0)
                pd = int(pt.get("depth") or 0)
                if d > pd and d >= 2:
                    ps = str(t.get("page_scope") or "").strip().lower()
                    if ps not in ("search_results", "item_page", "init"):
                        continue
                    skey = (uid, d, ps)
                    if skey in seen_s_key:
                        continue
                    seen_s_key.add(skey)
                    obs = str(t.get("obs") or "")
                    obs_snip = obs[:360]
                    # Prior actions for blind annotator context (before decision!)
                    prior_hist = [
                        {"turn": j, "page": turns[j].get("page_scope"), "action": turns[j].get("action")}
                        for j in range(max(0, ti - 3), ti)
                    ]
                    s_cands.append({
                        "query_id": f"ws_S_B{bank_step}_{uid}_d{d}_t{ti}",
                        "domain": "webshop",
                        "pool": "step",
                        "era": era_name,
                        "bank_step": bank_step,
                        "exec_step": st,
                        "uid": uid,
                        "question_cluster": task.lower()[:120],
                        "scope": ps,
                        "query_text": f"Page: {ps}\nShopping goal: {task}\nCurrent page: {obs_snip}",
                        "task_desc": task,
                        "obs_snip": obs_snip,
                        "obs_full": obs[:1500],
                        "prior_hist": prior_hist,
                        "depth": d,
                        "prev_depth": pd,
                        "turn_idx": ti,
                        "hist_exp_ids": list(t.get("exp_ids") or []),
                        "recon_quality": "exact_online_builder",
                    })

    # Sample 10 distinct tasks per era
    rng.shuffle(t_cands)
    picked_t = []
    seen_q = set()
    for c in t_cands:
        if c["question_cluster"] in seen_q:
            continue
        seen_q.add(c["question_cluster"])
        picked_t.append(c)
        if len(picked_t) == 10:
            break
    task_queries.extend(picked_t)

    # Sample 10 distinct-uid step forks per era, stratified across page_scope (item_page, search_results, init)
    by_ps = {"search_results": [], "item_page": [], "init": []}
    for c in s_cands:
        by_ps[c["scope"]].append(c)
    for k in by_ps:
        rng.shuffle(by_ps[k])
    picked_s = []
    used_u = set()
    # Target mix: 4 item_page, 4 search_results, 2 init (backtrack D4)
    for ps, quota in [("init", 2), ("item_page", 4), ("search_results", 4)]:
        cnt = 0
        for c in by_ps[ps]:
            if c["uid"] in used_u:
                continue
            used_u.add(c["uid"])
            picked_s.append(c)
            cnt += 1
            if cnt >= quota:
                break
    # Top up to 10 if init had <2
    if len(picked_s) < 10:
        rest = [c for ps in ("item_page", "search_results", "init") for c in by_ps[ps] if c["uid"] not in used_u]
        rng.shuffle(rest)
        for c in rest:
            if c["uid"] in used_u:
                continue
            used_u.add(c["uid"])
            picked_s.append(c)
            if len(picked_s) == 10:
                break
    step_queries.extend(picked_s)

print(json.dumps({"domain": "webshop", "task_queries": task_queries, "step_queries": step_queries}, ensure_ascii=False))
