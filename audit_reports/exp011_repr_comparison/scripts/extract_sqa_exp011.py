import json, random, re, sys
from pathlib import Path

runner_src = Path("/home/zehao/tree-edge/agent_system/tree/runner.py").read_text(encoding="utf-8")
idx1 = runner_src.index("def parse_search_observation(")
idx2 = runner_src.index("_SFT_EXP_BOILERPLATE_RE", idx1)
ns = {"re": re, "json": json, "Any": object, "Dict": dict, "List": list, "Optional": object, "Tuple": tuple}
exec(runner_src[idx1:idx2], ns)
build_step_fn = ns["build_step_retrieval_query"]

class DummyState:
    def __init__(self, question, last_observation):
        self.question = question
        self.last_observation = last_observation

rng = random.Random(2026011)

ERAS = [
    ("early", 10, Path("/home/zehao/runs/tree-edge/tree-edge-search-7b-v1/checkpoints/audit_samples_step15.json")),
    ("mid", 50, Path("/home/zehao/runs/tree-edge/tree-edge-search-7b-v1/checkpoints/audit_samples_step55.json")),
    ("late", 100, Path("/home/zehao/runs/tree-edge/tree-edge-search-7b-v1-f020/checkpoints/audit_samples_step105.json")),
]

LIST_KEYS = ("positive_rescue", "interference", "noexp_fork_contrasts", "double_fail_ties", "random_exp_usage")

task_queries = []
step_queries = []

for era_name, bank_step, fp in ERAS:
    data = json.loads(fp.read_text(encoding="utf-8"))
    t_cands = []
    s_cands = []
    seen_t_q = set()
    seen_s_fid = set()

    for lk in LIST_KEYS:
        for it in (data.get(lk) or []):
            if not isinstance(it, dict):
                continue
            fid = str(it.get("fork_id") or "")
            fd = int(it.get("fork_depth") or 0)
            task = str(it.get("task") or "").strip()
            ds = str(it.get("data_source") or "")
            if not task or not fid:
                continue
            qnorm = re.sub(r"\s+", " ", task).strip().lower()
            if fd == 1:
                if qnorm in seen_t_q:
                    continue
                seen_t_q.add(qnorm)
                t_cands.append({
                    "query_id": f"sqa_T_B{bank_step}_{fid}",
                    "domain": "search_qa",
                    "pool": "task",
                    "era": era_name,
                    "bank_step": bank_step,
                    "source_file": fp.name,
                    "uid": fid,
                    "data_source": ds,
                    "question_cluster": qnorm[:120],
                    "scope": "",
                    "query_text": task,
                    "task_desc": task,
                    "depth": 1,
                    "hist_exp_ids": [e.get("experience_id") for e in (it.get("added_experiences") or []) if isinstance(e, dict)],
                    "recon_quality": "exact_online_builder",
                })
            elif fd >= 2:
                fobs = str(it.get("fork_observation") or "").strip()
                if not fobs or fid in seen_s_fid:
                    continue
                seen_s_fid.add(fid)
                # Try to upgrade 1000-char fork_observation to full turn observation if available in success/failed turns at depth == fd - 1
                best_obs = fobs
                recon_q = "fork_obs_1000cap" if len(fobs) >= 995 else "exact_full_fork_obs"
                prior_hist = []
                for tk in ("success_turns", "failed_turns"):
                    turns = it.get(tk) or []
                    if not isinstance(turns, list):
                        continue
                    for t in turns:
                        if isinstance(t, dict) and int(t.get("depth") or 0) == fd - 1:
                            t_obs = str(t.get("observation") or t.get("obs") or "").strip()
                            if t_obs and fobs[:80] in t_obs and len(t_obs) > len(best_obs):
                                best_obs = t_obs
                                recon_q = "exact_full_turn_obs"
                            if not prior_hist:
                                prior_hist = [
                                    {"depth": x.get("depth"), "action": x.get("action")}
                                    for x in turns if isinstance(x, dict) and int(x.get("depth") or 0) < fd
                                ]
                qtext = build_step_fn(DummyState(task, best_obs), max_steps=4, max_total_chars=4000)
                s_cands.append({
                    "query_id": f"sqa_S_B{bank_step}_{fid}",
                    "domain": "search_qa",
                    "pool": "step",
                    "era": era_name,
                    "bank_step": bank_step,
                    "source_file": fp.name,
                    "uid": fid,
                    "data_source": ds,
                    "question_cluster": qnorm[:120],
                    "scope": "",
                    "query_text": qtext,
                    "task_desc": task,
                    "obs_snip": best_obs[:600],
                    "raw_obs_len": len(best_obs),
                    "prior_hist": prior_hist,
                    "depth": fd,
                    "hist_exp_ids": [e.get("experience_id") for e in (it.get("added_experiences") or []) if isinstance(e, dict)],
                    "recon_quality": recon_q,
                })

    rng.shuffle(t_cands)
    task_queries.extend(t_cands[:10])

    # Deduplicate step queries by question_cluster so no question dominates
    rng.shuffle(s_cands)
    picked_s = []
    seen_sq = set()
    for c in s_cands:
        if c["question_cluster"] in seen_sq:
            continue
        seen_sq.add(c["question_cluster"])
        picked_s.append(c)
        if len(picked_s) == 10:
            break
    step_queries.extend(picked_s)

print(json.dumps({"domain": "search_qa", "task_queries": task_queries, "step_queries": step_queries}, ensure_ascii=False))
