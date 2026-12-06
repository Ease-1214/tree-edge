import json
import os
import re
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

BASE_URL = os.environ["EXPERIENCE_UPDATE_BASE_URL"].rstrip("/")
API_KEY = os.environ.get("EXPERIENCE_UPDATE_API_KEY", os.environ.get("OPENAI_API_KEY", ""))
MODEL = os.environ.get("EXPERIENCE_UPDATE_MODEL", "gpt-6.1-sol")

SYSTEM_PROMPT = """You are an experience representation engineer for an agentic RL memory system (Tree-EDGE).
For each given experience card, you will produce TWO text fields in the SAME response:

1. `optimized_trigger` (Group C — shared single field for BOTH Actor prompt & dense Retriever):
   - Concise, clear, natural English sentence(s) describing WHEN this experience applies.
   - Must be readable by the Actor AND cleanly matchable by a dense embedding retriever.
   - STRICT INVARIANT: Must preserve ALL key applicability conditions of the original card. Do NOT broaden (omit a condition) or narrow (invent a new condition) its applicability scope.

2. `specialized_retrieval_text` (Group D — dedicated retrieval-only text built strictly on C's semantic boundary):
   - Uses phrasing closer to real environment observations, task descriptions, and online retrieval queries for that domain/granularity (e.g., WebShop: shopping goal / page type / price or option mismatch cues; ALFWorld: task goal / physical event / receptacle or object state cues; Search-QA: question structure + search observation evidence state cues).
   - STRICT INVARIANT: Must share the EXACT same semantic applicability boundary as `optimized_trigger` (C). Do NOT drop any condition from C and do NOT add new conditions absent from C.

Do NOT modify the card's recommended_action, avoid_action, type, scope, or utility.
Return STRICT valid JSON only: a JSON array of objects, one per input card in the exact same order, each with keys:
- `card_key` (exact string from input)
- `optimized_trigger` (string)
- `specialized_retrieval_text` (string)
"""

DOMAIN_QUERY_FORMAT_HINTS = {
    ("webshop", "task"): "Online query format: 'Shopping goal: <user product request with attributes, options, price constraint>'",
    ("webshop", "step"): "Online query format: 'Page: <init|search_results|item_page>\\nShopping goal: <goal>\\nCurrent page: <visible page snippet>'",
    ("alfworld", "task"): "Online query format: 'Your task is to: <household task goal>'",
    ("alfworld", "step"): "Online query format: 'Task: <goal>. Event: <milestone event e.g. You pick up / heat / clean / cool / move ...>. Observation: <current observation>.'",
    ("search_qa", "task"): "Online query format: '<multi-hop or single-hop factual question>'",
    ("search_qa", "step"): "Online query format: '<question>\\n\\nCurrent observation: <retrieved Wikipedia document snippets>'",
}


def call_llm(batch_idx, batch_cards):
    items = []
    for c in batch_cards:
        dom = c["domain"]
        pool = c["pool"]
        ckey = f"{dom}||{pool}||{c['exp_id']}"
        items.append({
            "card_key": ckey,
            "domain": dom,
            "pool": pool,
            "task_type": c.get("task_type"),
            "phase_scope": c.get("phase_scope"),
            "query_format_hint": DOMAIN_QUERY_FORMAT_HINTS.get((dom, pool), ""),
            "original_trigger": c.get("trigger", ""),
            "recommended_action": c.get("recommended_action", ""),
            "avoid_action": c.get("avoid_action", ""),
        })

    user_msg = (
        "Generate `optimized_trigger` (C) and `specialized_retrieval_text` (D) for each card below. "
        "Remember: preserve ALL key applicability conditions without expanding or narrowing scope.\n\n"
        + json.dumps(items, ensure_ascii=False, indent=2)
    )

    payload = {
        "model": MODEL,
        "temperature": 0.2,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_msg},
        ],
    }

    last_err = None
    for attempt in range(1, 4):
        try:
            req = urllib.request.Request(
                f"{BASE_URL}/chat/completions",
                data=json.dumps(payload).encode("utf-8"),
                headers={
                    "Content-Type": "application/json",
                    "Authorization": f"Bearer {API_KEY}",
                },
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=120) as resp:
                body = json.loads(resp.read().decode("utf-8"))
            content = body["choices"][0]["message"]["content"]
            # Strip markdown code fences if present
            cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", content.strip(), flags=re.S)
            parsed = json.loads(cleaned)
            if not isinstance(parsed, list) or len(parsed) != len(batch_cards):
                raise ValueError(f"Expected list of {len(batch_cards)}, got {type(parsed)} len={len(parsed) if isinstance(parsed, list) else -1}")
            # Verify all keys present and non-empty
            by_key = {x["card_key"]: x for x in parsed}
            for it in items:
                ck = it["card_key"]
                if ck not in by_key or not str(by_key[ck].get("optimized_trigger", "")).strip() or not str(by_key[ck].get("specialized_retrieval_text", "")).strip():
                    raise ValueError(f"Missing or empty C/D for {ck}")
            return {
                "batch_idx": batch_idx,
                "status": "ok",
                "attempt": attempt,
                "usage": body.get("usage"),
                "raw_content": content,
                "parsed": parsed,
            }
        except Exception as e:
            last_err = str(e)
            time.sleep(2 * attempt)
    return {"batch_idx": batch_idx, "status": "error", "error": last_err}


def main():
    base = Path("/tmp/exp011_gen")
    cards = json.loads((base / "all_unique_cards.json").read_text(encoding="utf-8-sig"))
    print(f"Loaded {len(cards)} unique cards. Model={MODEL}", flush=True)

    batch_size = 5
    batches = [(i // batch_size, cards[i:i + batch_size]) for i in range(0, len(cards), batch_size)]
    print(f"Running {len(batches)} batches (size={batch_size}) with 4 workers...", flush=True)

    raw_outputs = []
    cd_map = {}
    with ThreadPoolExecutor(max_workers=4) as ex:
        futs = {ex.submit(call_llm, bi, bc): bi for bi, bc in batches}
        for fut in as_completed(futs):
            res = fut.result()
            raw_outputs.append(res)
            if res["status"] == "ok":
                for obj in res["parsed"]:
                    cd_map[obj["card_key"]] = {
                        "optimized_trigger": str(obj["optimized_trigger"]).strip(),
                        "specialized_retrieval_text": str(obj["specialized_retrieval_text"]).strip(),
                    }
                print(f"  batch {res['batch_idx']:2d} OK (attempt {res['attempt']})", flush=True)
            else:
                print(f"  batch {res['batch_idx']:2d} ERROR: {res['error']}", flush=True)

    raw_outputs.sort(key=lambda x: x["batch_idx"])
    mapping = []
    for c in cards:
        ckey = f"{c['domain']}||{c['pool']}||{c['exp_id']}"
        cd = cd_map.get(ckey, {})
        mapping.append({
            "card_key": ckey,
            "domain": c["domain"],
            "pool": c["pool"],
            "exp_id": c["exp_id"],
            "task_type": c.get("task_type"),
            "phase_scope": c.get("phase_scope"),
            "A_orig_retrieval_text": (c.get("retrieval_obs") or c.get("retrieval_text") or "").strip(),
            "B_orig_trigger": (c.get("trigger") or "").strip(),
            "C_optimized_trigger": cd.get("optimized_trigger", ""),
            "D_specialized_retrieval_text": cd.get("specialized_retrieval_text", ""),
            "recommended_action": c.get("recommended_action", ""),
            "avoid_action": c.get("avoid_action", ""),
        })

    (base / "exp011_raw_llm_outputs.json").write_text(json.dumps(raw_outputs, ensure_ascii=False, indent=2), encoding="utf-8")
    (base / "exp011_cards_cd_mapping.json").write_text(json.dumps(mapping, ensure_ascii=False, indent=2), encoding="utf-8")
    n_ok = sum(1 for m in mapping if m["C_optimized_trigger"] and m["D_specialized_retrieval_text"])
    print(f"DONE: {n_ok}/{len(mapping)} cards generated C & D.", flush=True)


if __name__ == "__main__":
    main()
