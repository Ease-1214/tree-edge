import json, random, sys
from pathlib import Path

run_dir = Path(sys.argv[1])
rng = random.Random(2026011)

ERAS = [
    ("early", 10, [11, 12, 13, 14, 15]),
    ("mid", 50, [51, 52, 53, 54, 55]),
    ("late", 120, [121, 122, 123, 124, 125]),
]

def infer_ms(obs):
    t = str(obs or "").strip()
    if t.startswith("You pick up "):
        return "pick"
    if any(t.startswith(p) for p in ("You heat ", "You clean ", "You cool ", "You turn on ")):
        return "process"
    if t.startswith("You move "):
        return "place"
    return ""

task_queries = []
step_queries = []

for era_name, bank_step, steps in ERAS:
    t_cands = []
    s_cands = []
    seen_t_uid = set()
    seen_s_key = set()
    for st in steps:
        fp = run_dir / "tree-private" / f"alfworld-trajs-step{st}.json"
        if not fp.exists():
            continue
        trajs = json.loads(fp.read_text(encoding="utf-8"))
        for tr in trajs:
            if tr.get("source") != "tree":
                continue
            uid = tr.get("uid") or ""
            task = str(tr.get("task") or "").strip()
            tt = str(tr.get("task_type") or tr.get("data_source") or "").strip().lower()
            turns = tr.get("turns") or []
            if not turns or not task:
                continue
            if uid not in seen_t_uid and int(turns[0].get("depth") or 0) == 1:
                seen_t_uid.add(uid)
                t_cands.append({
                    "query_id": f"alf_T_B{bank_step}_{uid}",
                    "domain": "alfworld",
                    "pool": "task",
                    "era": era_name,
                    "bank_step": bank_step,
                    "exec_step": st,
                    "uid": uid,
                    "question_cluster": f"{tt}||{task.lower()[:120]}",
                    "scope": tt,
                    "task_type": tt,
                    "query_text": f"Your task is to: {task}",
                    "task_desc": task,
                    "obs_snip": str(turns[0].get("obs") or "")[:400],
                    "depth": 1,
                    "turn_idx": 0,
                    "hist_exp_ids": list(turns[0].get("exp_ids") or []),
                    "recon_quality": "exact_online_builder",
                })
            for ti in range(1, len(turns)):
                t = turns[ti]
                pt = turns[ti - 1]
                d = int(t.get("depth") or 0)
                pd = int(pt.get("depth") or 0)
                if d > pd and 2 <= d <= 4:
                    obs = str(t.get("obs") or "").strip()
                    ms = infer_ms(obs)
                    if not ms:
                        continue
                    # Enforce exact alfworld_phase_runner.py Guard 3
                    if ms == "place" and tt != "pick_two_obj_and_place":
                        continue
                    if ms == "process" and tt in ("pick_two_obj_and_place", "pick_and_place_simple"):
                        continue
                    skey = (uid, d, ms)
                    if skey in seen_s_key:
                        continue
                    seen_s_key.add(skey)
                    prior_hist = [
                        {"turn": j, "action": turns[j].get("action"), "obs": str(turns[j].get("obs") or "")[:120]}
                        for j in range(max(0, ti - 3), ti)
                    ]
                    scope = f"{tt}@{ms}" if ms else tt
                    s_cands.append({
                        "query_id": f"alf_S_B{bank_step}_{uid}_d{d}_t{ti}",
                        "domain": "alfworld",
                        "pool": "step",
                        "era": era_name,
                        "bank_step": bank_step,
                        "exec_step": st,
                        "uid": uid,
                        "question_cluster": f"{tt}||{task.lower()[:120]}",
                        "scope": scope,
                        "task_type": tt,
                        "phase_scope": ms,
                        "query_text": f"Task: {task}. Event: {obs}. Observation: {obs}.",
                        "task_desc": task,
                        "obs_snip": obs[:400],
                        "prior_hist": prior_hist,
                        "depth": d,
                        "prev_depth": pd,
                        "turn_idx": ti,
                        "hist_exp_ids": list(t.get("exp_ids") or []),
                        "recon_quality": "exact_online_builder",
                    })

    # Sample 10 distinct tasks per era, stratified across task_type
    by_tt = {}
    for c in t_cands:
        by_tt.setdefault(c["task_type"], []).append(c)
    for k in by_tt:
        rng.shuffle(by_tt[k])
    picked_t = []
    seen_q = set()
    tts = sorted(by_tt.keys())
    while len(picked_t) < 10 and any(by_tt.values()):
        for tt in tts:
            if not by_tt[tt]:
                continue
            c = by_tt[tt].pop()
            if c["uid"] in seen_q:
                continue
            seen_q.add(c["uid"])
            picked_t.append(c)
            if len(picked_t) == 10:
                break
    task_queries.extend(picked_t)

    # Sample 10 distinct-uid true step forks per era proportionally across available (task_type, phase_scope)
    rng.shuffle(s_cands)
    picked_s = []
    used_u = set()
    # Prefer balanced coverage of scopes that actually occur in this era
    by_sc = {}
    for c in s_cands:
        by_sc.setdefault(c["scope"], []).append(c)
    scs = sorted(by_sc.keys())
    rng.shuffle(scs)
    while len(picked_s) < 10 and any(by_sc.values()):
        for sc in scs:
            if not by_sc[sc]:
                continue
            c = by_sc[sc].pop()
            if c["uid"] in used_u:
                continue
            used_u.add(c["uid"])
            picked_s.append(c)
            if len(picked_s) == 10:
                break
    step_queries.extend(picked_s)

print(json.dumps({"domain": "alfworld", "task_queries": task_queries, "step_queries": step_queries}, ensure_ascii=False))
