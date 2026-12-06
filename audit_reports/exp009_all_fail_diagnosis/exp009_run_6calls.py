#!/usr/bin/env python3
"""Standalone offline runner for EXP-009 Stage 2 (6 Reflector calls: 2 domains x A/B/D)."""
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


def load_client_key() -> str:
    keys = json.loads(CLIENT_KEYS_PATH.read_text(encoding="utf-8"))
    return str(keys[0])


def parse_exps(raw_text: str):
    if not raw_text or not raw_text.strip():
        return False, [], "empty_response"
    s = raw_text.strip()
    m = re.search(r"```(?:json)?\s*(\{.*\})\s*```", s, flags=re.S)
    if m:
        s = m.group(1)
    else:
        a, b = s.find("{"), s.rfind("}")
        if a != -1 and b > a:
            s = s[a : b + 1]
    try:
        obj = json.loads(s)
    except Exception as e:
        return False, [], f"json_decode_error: {e}"
    if not isinstance(obj, dict) or not isinstance(obj.get("experiences"), list):
        return False, [], "missing_experiences_list"
    return True, obj["experiences"], None


def call_one(job: dict, api_key: str) -> dict:
    prompt = job["prompt"]
    payload = {
        "model": MODEL,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": MAX_TOKENS,
    }
    req = urllib.request.Request(
        ENDPOINT,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"},
        method="POST",
    )
    t0 = time.time()
    http_status, raw_content, finish_reason, usage, err = None, "", None, None, None
    try:
        with urllib.request.urlopen(req, timeout=TIMEOUT_S) as resp:
            http_status = resp.status
            obj = json.loads(resp.read().decode("utf-8"))
            ch = (obj.get("choices") or [{}])[0]
            raw_content = (ch.get("message") or {}).get("content") or ""
            finish_reason = ch.get("finish_reason")
            usage = obj.get("usage")
    except urllib.error.HTTPError as e:
        http_status = e.code
        err = f"HTTPError {e.code}: {e.read().decode('utf-8', errors='replace')[:400]}"
    except Exception as e:
        err = f"{type(e).__name__}: {e}"
    elapsed = round(time.time() - t0, 2)
    ok, exps, perr = parse_exps(raw_content)
    pt = (usage or {}).get("prompt_tokens")
    ct = (usage or {}).get("completion_tokens")
    cites_zero = sum(1 for e in exps if 0 in (e.get("source_examples") or []))
    print(
        f"[{job['job_id']:18s}] status={http_status} finish={finish_reason} pt={pt} ct={ct} "
        f"ok={ok} n_cards={len(exps)} cites_allfail(0)={cites_zero} elapsed={elapsed}s err={err or perr}",
        flush=True,
    )
    return {
        "job_id": job["job_id"],
        "window_id": job["window_id"],
        "domain": job["domain"],
        "uid": job["uid"],
        "method": job["method"],
        "allfail_leaf_ids": job["allfail_leaf_ids"],
        "allfail_reason": job["allfail_reason"],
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
        "parsed_ok": ok,
        "parse_error": perr,
        "parsed_count": len(exps),
        "cites_allfail_count": cites_zero,
        "parsed_experiences": exps,
    }


def main():
    in_path = Path(sys.argv[1])
    out_path = Path(sys.argv[2])
    jobs = json.loads(in_path.read_text(encoding="utf-8"))
    api_key = load_client_key()
    print(f"Launching {len(jobs)} EXP-009 Stage 2 offline Reflector calls...", flush=True)
    results = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
        futs = [ex.submit(call_one, j, api_key) for j in jobs]
        for f in futs:
            results.append(f.result())
    out_obj = {
        "experiment": "EXP-009",
        "run_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "endpoint": ENDPOINT,
        "model": MODEL,
        "max_tokens": MAX_TOKENS,
        "temperature": "default_omitted",
        "total_calls": len(results),
        "results": results,
    }
    out_path.write_text(json.dumps(out_obj, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"DONE -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
