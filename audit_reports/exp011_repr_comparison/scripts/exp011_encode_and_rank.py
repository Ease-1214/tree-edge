import base64
import json
import struct
import urllib.request
from pathlib import Path

EMBED_URL = "http://127.0.0.1:29700/embed"
THRESHOLDS = {
    "webshop": {"task": 0.35, "step": 0.35},
    "alfworld": {"task": 0.35, "step": 0.35},
    "search_qa": {"task": 0.35, "step": 0.25},
}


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


def encode_texts(texts):
    if not texts:
        return []
    uniq = []
    idx_map = {}
    inv = []
    for t in texts:
        if t not in idx_map:
            idx_map[t] = len(uniq)
            uniq.append(t)
        inv.append(idx_map[t])
    all_u = []
    for i in range(0, len(uniq), 128):
        chunk = uniq[i:i + 128]
        payload = json.dumps({"texts": chunk, "normalize": True, "client": "exp011"}).encode("utf-8")
        req = urllib.request.Request(
            EMBED_URL,
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=120) as resp:
            body = json.loads(resp.read().decode("utf-8"))
        rows, dim = body["shape"]
        raw = base64.b64decode(body["data"])
        vals = struct.unpack(f"<{rows * dim}f", raw)
        for r in range(rows):
            all_u.append(vals[r * dim:(r + 1) * dim])
    return [all_u[idx] for idx in inv]


def dot(a, b):
    return sum(x * y for x, y in zip(a, b))


def main():
    base = Path("/tmp/exp011_gen")
    cd_list = json.loads((base / "exp011_cards_cd_mapping.json").read_text(encoding="utf-8-sig"))
    cd_by_key = {c["card_key"]: c for c in cd_list}

    out_all = {"domains": {}, "thresholds": THRESHOLDS, "repr_length_stats": {}, "pooled_pairs": []}
    seen_pairs = set()

    for dom in ["webshop", "alfworld", "search_qa"]:
        qdata = json.loads((base / f"queries_{dom}.json").read_text(encoding="utf-8-sig"))
        bdata = json.loads((base / f"data_{dom}.json").read_text(encoding="utf-8-sig"))
        banks = bdata["banks"]

        def card_repr(pool_short, it, mode):
            ck = f"{dom}||{pool_short}||{it.get('experience_id')}"
            rec = cd_by_key.get(ck)
            if mode == "A":
                return (it.get("retrieval_obs") or it.get("retrieval_text") or "").strip()
            if mode == "B":
                return (it.get("trigger") or "").strip()
            if mode == "C":
                return (rec["C_optimized_trigger"] if rec else (it.get("trigger") or "")).strip()
            if mode == "D":
                return (rec["D_specialized_retrieval_text"] if rec else (it.get("retrieval_obs") or "")).strip()
            raise ValueError(mode)

        # Length stats per domain x pool x method (over unique cards in domain x pool)
        out_all["repr_length_stats"][dom] = {}
        for pool_short in ("task", "step"):
            sub_cards = [c for c in cd_list if c["domain"] == dom and c["pool"] == pool_short]
            out_all["repr_length_stats"][dom][pool_short] = {
                "n_cards": len(sub_cards),
                "A_mean_chars": round(sum(len(c["A_orig_retrieval_text"]) for c in sub_cards) / max(1, len(sub_cards)), 1),
                "B_mean_chars": round(sum(len(c["B_orig_trigger"]) for c in sub_cards) / max(1, len(sub_cards)), 1),
                "C_mean_chars": round(sum(len(c["C_optimized_trigger"]) for c in sub_cards) / max(1, len(sub_cards)), 1),
                "D_mean_chars": round(sum(len(c["D_specialized_retrieval_text"]) for c in sub_cards) / max(1, len(sub_cards)), 1),
            }

        texts = []
        for pool_short, pool_key, q_key in [("task", "task_experiences", "task_queries"), ("step", "step_experiences", "step_queries")]:
            for q in qdata[q_key]:
                texts.append(q["query_text"])
            for sbank in banks.values():
                for it in sbank[pool_key]:
                    for m in ("A", "B", "C", "D"):
                        texts.append(card_repr(pool_short, it, m))

        uniq_texts = list(dict.fromkeys(texts))
        embs = encode_texts(uniq_texts)
        emb_map = {t: embs[i] for i, t in enumerate(uniq_texts)}
        print(f"[{dom}] encoded {len(uniq_texts)} unique texts, dim={len(embs[0]) if embs else 0}", flush=True)

        dom_out = {"task": [], "step": []}
        for pool_short, pool_key, q_key in [("task", "task_experiences", "task_queries"), ("step", "step_experiences", "step_queries")]:
            thresh = THRESHOLDS[dom][pool_short]
            for q in qdata[q_key]:
                bstep = str(q["bank_step"])
                pool_items = banks[bstep][pool_key]
                q_scope = "" if dom == "search_qa" else (q.get("scope") or "")
                eligible_idx = [i for i, it in enumerate(pool_items) if scope_match(q_scope, it)]
                q_vec = emb_map[q["query_text"]]

                q_rec = {
                    "query_id": q["query_id"],
                    "domain": dom,
                    "pool": pool_short,
                    "era": q.get("era"),
                    "bank_step": q["bank_step"],
                    "uid": q.get("uid"),
                    "question_cluster": q.get("question_cluster"),
                    "scope": q_scope,
                    "recon_quality": q.get("recon_quality"),
                    "query_text": q["query_text"],
                    "task_desc": q.get("task_desc", ""),
                    "obs_snip": q.get("obs_snip", ""),
                    "prior_hist": q.get("prior_hist", []),
                    "n_pool": len(pool_items),
                    "n_eligible": len(eligible_idx),
                    "threshold": thresh,
                    "methods": {},
                }
                for m in ("A", "B", "C", "D"):
                    scored = []
                    for i in eligible_idx:
                        it = pool_items[i]
                        sim = float(dot(q_vec, emb_map[card_repr(pool_short, it, m)]))
                        scored.append({
                            "exp_id": it.get("experience_id"),
                            "sim": round(sim, 6),
                            "pass_thresh": sim >= thresh,
                            "task_type": it.get("task_type"),
                            "phase_scope": it.get("phase_scope"),
                        })
                    sem_all = sorted(scored, key=lambda x: (-x["sim"], x["exp_id"]))
                    sem_gated = [x for x in sem_all if x["pass_thresh"]]
                    q_rec["methods"][m] = {
                        "n_pass_thresh": len(sem_gated),
                        "top1_sim": sem_all[0]["sim"] if sem_all else None,
                        "mean_sim": round(sum(x["sim"] for x in scored) / len(scored), 6) if scored else None,
                        "sem_top3": sem_all[:3],
                        "sem_gated_top3": sem_gated[:3],
                    }
                    # Pool Top-3 from sem_all (superset of sem_gated and equal-coverage)
                    for entry in sem_all[:3]:
                        pk = (q["query_id"], entry["exp_id"])
                        if pk not in seen_pairs:
                            seen_pairs.add(pk)
                            card = next(it for it in pool_items if it.get("experience_id") == entry["exp_id"])
                            out_all["pooled_pairs"].append({
                                "pair_key": f"{q['query_id']}||{entry['exp_id']}",
                                "query_id": q["query_id"],
                                "domain": dom,
                                "pool": pool_short,
                                "era": q.get("era"),
                                "bank_step": q["bank_step"],
                                "scope": q_scope,
                                "task_desc": q.get("task_desc", ""),
                                "query_text": q["query_text"],
                                "prior_hist": q.get("prior_hist", []),
                                "exp_id": entry["exp_id"],
                                "exp_task_type": card.get("task_type"),
                                "exp_phase_scope": card.get("phase_scope"),
                                "orig_trigger": card.get("trigger", ""),
                                "recommended_action": card.get("recommended_action", ""),
                                "avoid_action": card.get("avoid_action", ""),
                            })
                dom_out[pool_short].append(q_rec)
        out_all["domains"][dom] = dom_out

    print(f"Total pooled unique (query_id, exp_id) pairs for blind labeling: {len(out_all['pooled_pairs'])}", flush=True)
    (base / "exp011_rankings.json").write_text(json.dumps(out_all, ensure_ascii=False, indent=2), encoding="utf-8")
    print("Wrote exp011_rankings.json", flush=True)


if __name__ == "__main__":
    main()
