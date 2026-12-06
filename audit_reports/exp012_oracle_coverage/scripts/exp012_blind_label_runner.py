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

SYSTEM_PROMPT = """You are a strict, blinded applicability annotator for an agentic RL experience-retrieval evaluation (EXP-012 Oracle Coverage).
For each (Query/State, Experience Card) pair, you are given ONLY:
- The decision-time task, full available pre-decision observation/context, and recent prior actions (NO future actions, NO final reward, NO retrieval score, NO method label, NO rank).
- The experience card's ORIGINAL applicability condition (`card_orig_trigger`) and complete behavioral guidance (`card_recommended_action`, `card_avoid_action`).

Assign ONE applicability label:
- `2` (明确适用 / Clearly Applicable): The card's trigger condition clearly holds at this exact decision point, and its guidance directly helps the next decision without contradicting the task/state.
- `1` (部分适用 / Partially Applicable): Partially related or general heuristic, or only part of the trigger condition is currently confirmed, or helpful only indirectly.
- `0` (不适用 / Inapplicable): The trigger condition does NOT hold here (wrong sub-problem, wrong evidence state, wrong constraint, or potentially misleading/distracting).
- `-1` (信息不足 / Insufficient Information): The available pre-decision context is genuinely truncated or missing essential facts needed to determine whether the trigger holds.

Be strict and consistent across all pairs:
- In WebShop: inspect the FULL visible page observation (titles, prices, options, page type). Check whether the trigger condition actually holds on this page.
- In ALFWorld: check whether the task type and physical milestone event match the card's trigger and destination/appliance constraints.
- In Search-QA: check whether the question structure and retrieved passage evidence state actually match the card's trigger (do NOT give `2` just because both are multi-hop questions; the specific evidence pattern in `card_orig_trigger` must match).

Return STRICT JSON array of objects in the exact same order, each with keys:
- `pair_key` (exact string from input)
- `label` (integer: 2, 1, 0, or -1)
- `reason` (concise <=20 words)
"""


def label_batch(bi, batch):
    items = [{
        "pair_key": p["pair_key"],
        "domain": p["domain"],
        "pool": p["pool"],
        "scope": p.get("scope", ""),
        "task_desc": p.get("task_desc", ""),
        "decision_time_context": p.get("decision_time_context", ""),
        "prior_actions": p.get("prior_actions", []),
        "card_orig_trigger": p.get("card_orig_trigger", ""),
        "card_recommended_action": p.get("card_recommended_action", ""),
        "card_avoid_action": p.get("card_avoid_action", ""),
    } for p in batch]

    payload = {
        "model": MODEL,
        "temperature": 0.0,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": json.dumps(items, ensure_ascii=False, indent=2)},
        ],
    }
    for attempt in range(1, 4):
        try:
            req = urllib.request.Request(
                f"{BASE_URL}/chat/completions",
                data=json.dumps(payload).encode("utf-8"),
                headers={"Content-Type": "application/json", "Authorization": f"Bearer {API_KEY}"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=150) as resp:
                body = json.loads(resp.read().decode("utf-8"))
            content = body["choices"][0]["message"]["content"]
            cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", content.strip(), flags=re.S)
            parsed = json.loads(cleaned)
            if isinstance(parsed, list) and len(parsed) == len(batch):
                if all(x.get("label") in (2, 1, 0, -1) and x.get("pair_key") for x in parsed):
                    return bi, parsed
        except Exception as e:
            time.sleep(2 * attempt)
    return bi, []


def main():
    base = Path("/tmp/exp012")
    pairs = json.loads((base / "exp012_pairs_to_label.json").read_text(encoding="utf-8-sig"))
    print(f"Blind-labeling {len(pairs)} pairs...", flush=True)
    batch_size = 12
    batches = [(i // batch_size, pairs[i:i + batch_size]) for i in range(0, len(pairs), batch_size)]
    out = {}
    with ThreadPoolExecutor(max_workers=8) as ex:
        futs = {ex.submit(label_batch, bi, bc): bi for bi, bc in batches}
        for fut in as_completed(futs):
            bi, res = fut.result()
            for obj in res:
                out[obj["pair_key"]] = {
                    "label": int(obj["label"]),
                    "reason": str(obj.get("reason", "")).strip(),
                }
            if bi % 10 == 0 or not res:
                print(f"  batch {bi:2d}/{len(batches)} done ({len(res)})", flush=True)

    (base / "exp012_new_and_reverified_labels.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"DONE: {len(out)}/{len(pairs)} pairs labeled.", flush=True)


if __name__ == "__main__":
    main()
