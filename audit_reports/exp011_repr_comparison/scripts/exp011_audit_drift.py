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

SYSTEM_PROMPT = """You are an independent strict semantic auditor.
For each experience card, you are given:
- `original_trigger` (ground-truth applicability boundary)
- `recommended_action` and `avoid_action` (context for what the rule actually does)
- `C_optimized_trigger`
- `D_specialized_retrieval_text`

Audit BOTH `C` and `D` independently against `original_trigger` for semantic fidelity.
For each of C and D, assign ONE primary status:
- `faithful`: preserves all key applicability conditions without adding or dropping substantive conditions (pure rephrasing/lexical adaptation is faithful).
- `omission`: drops a substantive applicability condition from original_trigger (broadens scope).
- `addition`: invents a new substantive applicability condition not present in original_trigger (narrows scope).
- `shift`: changes the meaning, target entity/state, or direction of applicability.

Return STRICT JSON array of objects in the exact same order, each with keys:
- `card_key`
- `c_status` (`faithful`|`omission`|`addition`|`shift`)
- `c_note` (brief <=18 words)
- `d_status` (`faithful`|`omission`|`addition`|`shift`)
- `d_note` (brief <=18 words)
"""


def audit_batch(bi, batch):
    items = [{
        "card_key": c["card_key"],
        "domain": c["domain"],
        "pool": c["pool"],
        "original_trigger": c["B_orig_trigger"],
        "recommended_action": c["recommended_action"],
        "avoid_action": c["avoid_action"],
        "C_optimized_trigger": c["C_optimized_trigger"],
        "D_specialized_retrieval_text": c["D_specialized_retrieval_text"],
    } for c in batch]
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
                return bi, parsed
        except Exception as e:
            time.sleep(2 * attempt)
    return bi, []


def main():
    base = Path("/tmp/exp011_gen")
    cards = json.loads((base / "exp011_cards_cd_mapping.json").read_text(encoding="utf-8-sig"))
    batches = [(i // 10, cards[i:i + 10]) for i in range(0, len(cards), 10)]
    out = []
    with ThreadPoolExecutor(max_workers=4) as ex:
        futs = {ex.submit(audit_batch, bi, bc): bi for bi, bc in batches}
        for fut in as_completed(futs):
            bi, res = fut.result()
            out.extend(res)
            print(f"  drift batch {bi:2d} done ({len(res)})", flush=True)
    by_k = {x["card_key"]: x for x in out}
    ordered = [by_k[c["card_key"]] for c in cards if c["card_key"] in by_k]
    (base / "exp011_semantic_drift_audit.json").write_text(json.dumps(ordered, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Audited {len(ordered)}/{len(cards)} cards.", flush=True)


if __name__ == "__main__":
    main()
