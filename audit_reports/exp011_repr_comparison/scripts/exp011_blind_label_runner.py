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

SYSTEM_PROMPT = """You are a strict, blinded applicability annotator for an agentic RL experience-retrieval evaluation (EXP-011).
For each (Query/State, Experience Card) pair, you are given ONLY:
- The decision-time task, current state/observation, and recent prior actions (NO future actions, NO final reward, NO retrieval score, NO method label).
- The experience card's ORIGINAL applicability condition (`orig_trigger`) and complete behavioral guidance (`recommended_action`, `avoid_action`).

Assign ONE applicability label:
- `2` (明确适用 / Clearly Applicable): The card's trigger condition clearly holds at this exact decision point, and its guidance directly helps the next decision without contradicting the task/state.
- `1` (部分适用 / Partially Applicable): Partially related or general heuristic, or only part of the trigger condition is currently confirmed, or helpful only indirectly.
- `0` (不适用 / Inapplicable): The trigger condition does NOT hold here (wrong sub-problem, wrong evidence state, wrong constraint, or potentially misleading/distracting).
- `-1` (信息不足 / Insufficient Information): The available decision-time context is genuinely truncated or missing essential facts needed to determine whether the trigger holds.

Be strict and consistent across all pairs:
- In WebShop: check whether the page type (`init`, `search_results`, `item_page`) and current observable state actually match the card's trigger (e.g., a card about missing options or price mismatch on `item_page` is `2` only if the visible snippet shows a mismatch or is checking options, `1` if generic item verification, `0` if on wrong page or contradicting visible state).
- In ALFWorld: check whether the task type and physical milestone event (`You pick up`, `You heat/clean/cool`, `You move`) match the card's trigger and destination/appliance constraints (e.g., a card about "destination is an appliance" is `0` when destination is `toilet` or `bed`).
- In Search-QA: check whether the question structure and retrieved passage evidence state actually match the card's trigger (do NOT give `2` just because both are multi-hop questions; the specific evidence pattern in `orig_trigger` must match).

Return STRICT JSON array of objects in the exact same order, each with keys:
- `pair_key` (exact string from input)
- `label` (integer: 2, 1, 0, or -1)
- `reason` (concise <=20 words)
"""


def label_batch(bi, batch):
    items = []
    for p in batch:
        items.append({
            "pair_key": p["pair_key"],
            "domain": p["domain"],
            "pool": p["pool"],
            "scope": p.get("scope", ""),
            "task_desc": p.get("task_desc", ""),
            "decision_time_query_and_state": p.get("query_text", "")[:1600],
            "prior_actions": p.get("prior_hist", []),
            "card_orig_trigger": p.get("orig_trigger", ""),
            "card_recommended_action": p.get("recommended_action", ""),
            "card_avoid_action": p.get("avoid_action", ""),
        })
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
            with urllib.request.urlopen(req, timeout=120) as resp:
                body = json.loads(resp.read().decode("utf-8"))
            content = body["choices"][0]["message"]["content"]
            cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", content.strip(), flags=re.S)
            parsed = json.loads(cleaned)
            if isinstance(parsed, list) and len(parsed) == len(batch):
                valid = all(x.get("label") in (2, 1, 0, -1) and x.get("pair_key") for x in parsed)
                if valid:
                    return bi, parsed
        except Exception as e:
            time.sleep(2 * attempt)
    return bi, []


def main():
    base = Path("/tmp/exp011_gen")
    rankings = json.loads((base / "exp011_rankings.json").read_text(encoding="utf-8-sig"))
    pairs = rankings["pooled_pairs"]
    print(f"Blind-labeling {len(pairs)} unique (query_id, exp_id) pairs...", flush=True)

    batch_size = 12
    batches = [(i // batch_size, pairs[i:i + batch_size]) for i in range(0, len(pairs), batch_size)]
    labels_out = {}
    with ThreadPoolExecutor(max_workers=6) as ex:
        futs = {ex.submit(label_batch, bi, bc): bi for bi, bc in batches}
        for fut in as_completed(futs):
            bi, res = fut.result()
            for obj in res:
                labels_out[obj["pair_key"]] = {
                    "label": int(obj["label"]),
                    "reason": str(obj.get("reason", "")).strip(),
                }
            if bi % 10 == 0 or not res:
                print(f"  blind batch {bi:2d} done ({len(res)})", flush=True)

    (base / "exp011_blind_labels.json").write_text(json.dumps(labels_out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"DONE: {len(labels_out)}/{len(pairs)} pairs labeled.", flush=True)


if __name__ == "__main__":
    main()
