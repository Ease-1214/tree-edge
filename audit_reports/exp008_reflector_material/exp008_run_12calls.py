#!/usr/bin/env python3
"""Standalone offline A/B Reflector runner for EXP-008 Stage 2 (6 windows x 2 = 12 calls)."""
import concurrent.futures
import datetime
import hashlib
import json
import re
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

ENDPOINT = "http://127.0.0.1:29663/v1/chat/completions"
MODEL = "gpt-6.1-sol"
MAX_TOKENS = 2048
TIMEOUT_S = 240
CLIENT_KEYS_PATH = Path("/home/zehao/.edge_reflector_client_keys.json")

STAGE2_WINDOWS = [
    "alfworld_S10",
    "alfworld_S120",
    "webshop_S50",
    "webshop_S130",
    "search_qa_S10",
    "search_qa_S100",
]


def load_client_key() -> str:
    keys = json.loads(CLIENT_KEYS_PATH.read_text(encoding="utf-8"))
    if not keys:
        raise RuntimeError("No client keys found in ~/.edge_reflector_client_keys.json")
    return str(keys[0])


def parse_raw_json_experiences(raw_text: str):
    if not raw_text or not raw_text.strip():
        return False, [], "empty_response"
    s = raw_text.strip()
    m = re.search(r"```(?:json)?\s*(\{.*\})\s*```", s, flags=re.S)
    if m:
        s = m.group(1)
    else:
        first = s.find("{")
        last = s.rfind("}")
        if first != -1 and last != -1 and last > first:
            s = s[first : last + 1]
    try:
        obj = json.loads(s)
    except Exception as e:
        return False, [], f"json_decode_error: {e}"
    if not isinstance(obj, dict) or not isinstance(obj.get("experiences"), list):
        return False, [], "missing_experiences_list"
    return True, obj["experiences"], None


def call_one(job: dict, api_key: str) -> dict:
    wid = job["window_id"]
    ver = job["version"]
    prompt = job["prompt"]
    payload = {
        "model": MODEL,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": MAX_TOKENS,
    }
    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        ENDPOINT,
        data=body,
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
        },
        method="POST",
    )
    t0 = time.time()
    http_status = None
    raw_content = ""
    finish_reason = None
    usage = None
    err = None
    try:
        with urllib.request.urlopen(req, timeout=TIMEOUT_S) as resp:
            http_status = resp.status
            raw_obj = json.loads(resp.read().decode("utf-8"))
            choices = raw_obj.get("choices") or []
            if choices:
                msg = choices[0].get("message") or {}
                raw_content = msg.get("content") or ""
                finish_reason = choices[0].get("finish_reason")
            usage = raw_obj.get("usage")
    except urllib.error.HTTPError as e:
        http_status = e.code
        try:
            err = f"HTTPError {e.code}: {e.read().decode('utf-8', errors='replace')[:500]}"
        except Exception:
            err = f"HTTPError {e.code}"
    except Exception as e:
        err = f"{type(e).__name__}: {e}"
    elapsed = round(time.time() - t0, 2)

    parsed_ok, parsed_exps, parse_err = parse_raw_json_experiences(raw_content)
    cand_depth_map = {m["index"]: m["fork_depth"] for m in job["candidate_meta"]}
    enriched = []
    for idx, exp in enumerate(parsed_exps, 1):
        src_ids = exp.get("source_examples") or []
        src_depths = [cand_depth_map.get(int(x), None) for x in src_ids if isinstance(x, (int, str)) and str(x).isdigit()]
        enriched.append({
            "card_index_in_call": idx,
            "experience": exp,
            "source_examples": src_ids,
            "source_depths": src_depths,
        })

    pt = (usage or {}).get("prompt_tokens")
    ct = (usage or {}).get("completion_tokens")
    print(
        f"[{wid:14s} | {ver}] status={http_status} finish={finish_reason} "
        f"pt={pt} ct={ct} parsed_ok={parsed_ok} n_cards={len(parsed_exps)} "
        f"elapsed={elapsed}s err={err or parse_err}",
        flush=True,
    )
    return {
        "window_id": wid,
        "domain": job["domain"],
        "step": job["step"],
        "version": ver,
        "request_meta": {
            "endpoint": ENDPOINT,
            "model": MODEL,
            "max_tokens": MAX_TOKENS,
            "temperature": "default_omitted",
            "authorization": "Bearer REDACTED",
            "prompt_chars": len(prompt),
            "prompt_sha256": hashlib.sha256(prompt.encode("utf-8")).hexdigest(),
        },
        "http_status": http_status,
        "elapsed_s": elapsed,
        "finish_reason": finish_reason,
        "usage": usage,
        "error": err,
        "raw_content": raw_content,
        "parsed_ok": parsed_ok,
        "parse_error": parse_err,
        "parsed_count": len(parsed_exps),
        "parsed_cards": enriched,
    }


def main():
    in_path = Path(sys.argv[1])
    out_path = Path(sys.argv[2])
    windows = {w["window_id"]: w for w in json.loads(in_path.read_text(encoding="utf-8"))}
    api_key = load_client_key()

    jobs = []
    for wid in STAGE2_WINDOWS:
        w = windows[wid]
        for ver, key in [("A", "prompt_a"), ("B", "prompt_b")]:
            jobs.append({
                "window_id": wid,
                "domain": w["domain"],
                "step": w["step"],
                "version": ver,
                "prompt": w[key],
                "candidate_meta": w["candidate_meta"],
            })

    print(f"Launching {len(jobs)} offline Reflector calls (EXP-008 Stage 2, model={MODEL}, max_tokens={MAX_TOKENS})...", flush=True)
    results = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
        futs = []
        for j in jobs:
            futs.append(ex.submit(call_one, j, api_key))
            time.sleep(0.3)
        for f in futs:
            results.append(f.result())

    out_obj = {
        "experiment": "EXP-008",
        "run_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "endpoint": ENDPOINT,
        "model": MODEL,
        "max_tokens": MAX_TOKENS,
        "temperature": "default_omitted",
        "stage2_windows": STAGE2_WINDOWS,
        "total_calls": len(results),
        "results": results,
    }
    out_path.write_text(json.dumps(out_obj, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"DONE: wrote {len(results)} call results -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
