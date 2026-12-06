import base64
import json
import math
import urllib.request
from pathlib import Path
import numpy as np

EMBED_URL = "http://127.0.0.1:29700/embed"
TASK_THRESH = 0.35
STEP_THRESH = 0.25
ALPHA = 0.5
UCB_C = 0.15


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


def repr_text(item, mode):
    ro = (item.get("retrieval_obs") or item.get("retrieval_text") or "").strip()
    tr = (item.get("trigger") or "").strip()
    rec = (item.get("recommended_action") or "").strip()
    av = (item.get("avoid_action") or "").strip()
    if mode == "A":
        return ro
    if mode == "B":
        return tr
    if mode == "C":
        return f"{tr} {rec}".strip()
    if mode == "D":
        return f"{tr} {rec} {av}".strip()
    raise ValueError(mode)


def encode_texts(texts):
    if not texts:
        return np.zeros((0, 0), dtype=np.float32)
    uniq = []
    idx_map = {}
    inv = []
    for t in texts:
        if t not in idx_map:
            idx_map[t] = len(uniq)
            uniq.append(t)
        inv.append(idx_map[t])
    # Batch in chunks of 128
    embs = []
    for i in range(0, len(uniq), 128):
        chunk = uniq[i:i + 128]
        payload = json.dumps({"texts": chunk, "normalize": True, "client": "exp010"}).encode("utf-8")
        req = urllib.request.Request(
            EMBED_URL,
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=120) as resp:
            body = json.loads(resp.read().decode("utf-8"))
        arr = np.frombuffer(base64.b64decode(body["data"]), dtype=np.float32).reshape(body["shape"]).copy()
        embs.append(arr)
    all_u = np.concatenate(embs, axis=0)
    return all_u[np.array(inv, dtype=np.int64)]


def full_score(sim, item, pool_items):
    u = float(item.get("utility", 0.0) or 0.0)
    sim_norm = (float(sim) + 1.0) / 2.0 if float(sim) >= -1.0 else 0.0
    n = int(item.get("retrieval_count", 0) or 0)
    N = sum(int(x.get("retrieval_count", 0) or 0) for x in pool_items)
    log_N = math.log(1 + N) if N > 0 else 0.0
    ucb = UCB_C * (math.sqrt(log_N / (1 + n)) if log_N > 0 else 0.0)
    score = ALPHA * sim_norm + (1.0 - ALPHA) * (u + ucb)
    return score, u, ucb


def main():
    base = Path("/tmp/exp010_data")
    out_all = {"domains": {}, "pooled_pairs": []}
    seen_pairs = set()

    for dom in ["webshop", "alfworld", "search_qa"]:
        d = json.loads((base / f"data_{dom}.json").read_text(encoding="utf-8-sig"))
        banks = d["banks"]
        # Collect all texts to encode in one clean pass per domain
        texts_to_encode = []
        for pool_key, q_key in [("task_experiences", "task_queries"), ("step_experiences", "step_queries")]:
            for q in d[q_key]:
                texts_to_encode.append(q["query_text"])
            for sname, sbank in banks.items():
                for it in sbank[pool_key]:
                    for m in ("A", "B", "C", "D"):
                        texts_to_encode.append(repr_text(it, m))

        uniq_texts = list(dict.fromkeys(texts_to_encode))
        embs = encode_texts(uniq_texts)
        emb_map = {t: embs[i] for i, t in enumerate(uniq_texts)}
        print(f"[{dom}] encoded {len(uniq_texts)} unique texts, dim={embs.shape[1]}", flush=True)

        dom_out = {"task": [], "step": []}
        for pool_short, pool_key, q_key, thresh in [
            ("task", "task_experiences", "task_queries", TASK_THRESH),
            ("step", "step_experiences", "step_queries", STEP_THRESH),
        ]:
            for q in d[q_key]:
                bstep = str(q["bank_step"])
                pool_items = banks[bstep][pool_key]
                q_scope = q.get("scope") or ""
                # Search-QA has open semantic retrieval (no hard scope filter in active code)
                if dom == "search_qa":
                    q_scope_eff = ""
                else:
                    q_scope_eff = q_scope
                eligible_idx = [i for i, it in enumerate(pool_items) if scope_match(q_scope_eff, it)]
                q_vec = emb_map[q["query_text"]]

                q_rec = {
                    "query_id": q["query_id"],
                    "domain": dom,
                    "pool": pool_short,
                    "bank_step": q["bank_step"],
                    "scope": q_scope_eff,
                    "raw_scope": q_scope,
                    "query_text": q["query_text"],
                    "task_desc": q.get("task_desc", ""),
                    "obs_snip": q.get("obs_snip", ""),
                    "source_note": q.get("source_note", ""),
                    "n_pool": len(pool_items),
                    "n_eligible": len(eligible_idx),
                    "threshold": thresh,
                    "methods": {},
                }

                for m in ("A", "B", "C", "D"):
                    scored = []
                    for i in eligible_idx:
                        it = pool_items[i]
                        c_vec = emb_map[repr_text(it, m)]
                        sim = float(np.dot(q_vec, c_vec))
                        fscore, u, ucb = full_score(sim, it, pool_items)
                        scored.append({
                            "exp_id": it.get("experience_id"),
                            "sim": round(sim, 6),
                            "pass_thresh": sim >= thresh,
                            "utility": round(u, 6),
                            "ucb": round(ucb, 6),
                            "full_score": round(fscore, 6),
                            "retrieval_count": int(it.get("retrieval_count", 0) or 0),
                            "task_type": it.get("task_type"),
                            "phase_scope": it.get("phase_scope"),
                        })

                    # Pure semantic ranking (all eligible, and gated by threshold)
                    sem_all = sorted(scored, key=lambda x: (-x["sim"], x["exp_id"]))
                    sem_gated = [x for x in sem_all if x["pass_thresh"]]
                    # Full ranking (sim+utility+ucb, gated by threshold, matching active code)
                    full_gated = sorted(sem_gated, key=lambda x: (-x["full_score"], -x["sim"], x["exp_id"]))
                    # Full ranking ungated (for diagnostic comparison when threshold drops candidates)
                    full_all = sorted(scored, key=lambda x: (-x["full_score"], -x["sim"], x["exp_id"]))

                    q_rec["methods"][m] = {
                        "n_pass_thresh": len(sem_gated),
                        "top1_sim": sem_all[0]["sim"] if sem_all else None,
                        "mean_sim": round(float(np.mean([x["sim"] for x in scored])), 6) if scored else None,
                        "sem_top3": sem_all[:3],
                        "sem_gated_top3": sem_gated[:3],
                        "full_gated_top3": full_gated[:3],
                        "full_all_top3": full_all[:3],
                    }

                    # Collect union of Top-3 across sem_all, sem_gated, full_gated for blind labeling
                    for lst in (sem_all[:3], full_gated[:3]):
                        for entry in lst:
                            key = (q["query_id"], entry["exp_id"])
                            if key not in seen_pairs:
                                seen_pairs.add(key)
                                # Find card text
                                card = next(it for it in pool_items if it.get("experience_id") == entry["exp_id"])
                                out_all["pooled_pairs"].append({
                                    "query_id": q["query_id"],
                                    "domain": dom,
                                    "pool": pool_short,
                                    "bank_step": q["bank_step"],
                                    "query_text": q["query_text"],
                                    "task_desc": q.get("task_desc", ""),
                                    "scope": q_scope_eff,
                                    "exp_id": entry["exp_id"],
                                    "exp_task_type": card.get("task_type"),
                                    "exp_phase_scope": card.get("phase_scope"),
                                    "trigger": card.get("trigger", ""),
                                    "recommended_action": card.get("recommended_action", ""),
                                    "avoid_action": card.get("avoid_action", ""),
                                })

                dom_out[pool_short].append(q_rec)
        out_all["domains"][dom] = dom_out

    print(f"Total pooled unique (query_id, exp_id) pairs for blind labeling: {len(out_all['pooled_pairs'])}", flush=True)
    out_path = base / "exp010_rankings.json"
    out_path.write_text(json.dumps(out_all, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Wrote {out_path}", flush=True)


if __name__ == "__main__":
    main()
