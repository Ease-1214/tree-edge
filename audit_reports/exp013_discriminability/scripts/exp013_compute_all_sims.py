import base64
import json
import struct
import urllib.request
from pathlib import Path

EMBED_URL = "http://127.0.0.1:29700/embed"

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
        payload = json.dumps({"texts": chunk, "normalize": True, "client": "exp013"}).encode("utf-8")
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
    base = Path("/tmp/exp013")
    r11 = json.loads((base / "exp011_rankings.json").read_text(encoding="utf-8-sig"))
    out = {}
    for dom in ("webshop", "alfworld", "search_qa"):
        banks = json.loads((base / f"data_{dom}.json").read_text(encoding="utf-8-sig"))["banks"]
        texts = []
        for pool, pk in (("task", "task_experiences"), ("step", "step_experiences")):
            for q in r11["domains"][dom][pool]:
                texts.append(q["query_text"])
            for sbank in banks.values():
                for it in sbank[pk]:
                    texts.append((it.get("retrieval_obs") or it.get("retrieval_text") or "").strip())
        uniq = list(dict.fromkeys(texts))
        embs = encode_texts(uniq)
        emb_map = {t: embs[i] for i, t in enumerate(uniq)}
        print(f"[{dom}] encoded {len(uniq)} texts, dim={len(embs[0]) if embs else 0}", flush=True)

        for pool, pk in (("task", "task_experiences"), ("step", "step_experiences")):
            for q in r11["domains"][dom][pool]:
                qid = q["query_id"]
                pool_items = banks[str(q["bank_step"])][pk]
                q_scope = "" if dom == "search_qa" else (q.get("scope") or "")
                q_vec = emb_map[q["query_text"]]
                scored = []
                for it in pool_items:
                    if not scope_match(q_scope, it):
                        continue
                    a_text = (it.get("retrieval_obs") or it.get("retrieval_text") or "").strip()
                    sim = round(float(dot(q_vec, emb_map[a_text])), 6)
                    scored.append({
                        "exp_id": it["experience_id"],
                        "sim": sim,
                        "a_text": a_text,
                        "orig_trigger": (it.get("trigger") or "").strip(),
                    })
                scored.sort(key=lambda x: (-x["sim"], x["exp_id"]))
                for rank_idx, x in enumerate(scored, start=1):
                    x["rank"] = rank_idx
                out[qid] = scored

    (base / "exp013_all_pair_scores.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Wrote exp013_all_pair_scores.json for {len(out)} queries", flush=True)

if __name__ == "__main__":
    main()
