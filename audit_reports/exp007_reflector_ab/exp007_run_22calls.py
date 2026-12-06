#!/usr/bin/env python3
"""Standalone offline A/B Reflector runner for EXP-007 (22 calls = 11 windows x A/B)."""
import concurrent.futures
import datetime
import hashlib
import json
import os
import re
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

# Add repo to path ONLY for read-only V0 postprocessor diff comparison
REPO_ROOT = Path("/home/zehao/work/tree-edge-unified")
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

ENDPOINT = "http://127.0.0.1:29663/v1/chat/completions"
MODEL = "gpt-6.1-sol"
MAX_TOKENS = 2048
TIMEOUT_S = 180
CLIENT_KEYS_PATH = Path("/home/zehao/.edge_reflector_client_keys.json")


def load_client_key() -> str:
    keys = json.loads(CLIENT_KEYS_PATH.read_text(encoding="utf-8"))
    if not keys:
        raise RuntimeError("No client keys found in ~/.edge_reflector_client_keys.json")
    return str(keys[0])


def parse_raw_json_experiences(raw_text: str):
    """Parse JSON experiences from raw response without applying V0 depth filters."""
    if not raw_text or not raw_text.strip():
        return False, [], "empty_response"
    s = raw_text.strip()
    # Strip markdown code fences if present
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


def check_v0_postprocess(domain: str, parsed_exps: list, edge_examples: list):
    """Dry-run V0 postprocessor to record which cards V0 would reject (read-only)."""
    if not parsed_exps:
        return {"kept_count": 0, "rejected": []}
    try:
        from agent_system.memory.experience_updater import ExperienceUpdater
        updater = ExperienceUpdater(
            api_base="http://127.0.0.1:1/v1",
            api_key="DUMMY",
            model=MODEL,
            max_new_experiences_per_update=6,
        )
        rej = []
        if domain == "webshop":
            from agent_system.memory.webshop_v3_reflector import postprocess_webshop_v3_experiences
            kept = postprocess_webshop_v3_experiences(updater, parsed_exps, edge_examples, rejected_out=rej)
        elif domain == "alfworld":
            from agent_system.memory.alfworld_v3_reflector import postprocess_alfworld_v3_experiences
            kept = postprocess_alfworld_v3_experiences(updater, parsed_exps, edge_examples, rejected_out=rej)
        elif domain == "search_qa":
            from agent_system.memory.search_v3_reflector import postprocess_search_v3_experiences
            kept = postprocess_search_v3_experiences(updater, parsed_exps, edge_examples, rejected_out=rej)
        else:
            return {"kept_count": len(parsed_exps), "rejected": [], "error": f"unknown domain {domain}"}
        return {
            "kept_count": len(kept),
            "kept_triggers": [k.get("trigger", "") for k in kept],
            "rejected_count": len(rej),
            "rejected": rej,
        }
    except Exception as e:
        return {"error": f"v0_postprocess_exception: {e}"}


def call_one(job: dict, api_key: str) -> dict:
    window_id = job["window_id"]
    version = job["version"]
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
    raw_resp_obj = None
    raw_content = ""
    finish_reason = None
    usage = None
    err = None
    try:
        with urllib.request.urlopen(req, timeout=TIMEOUT_S) as resp:
            http_status = resp.status
            raw_bytes = resp.read()
            raw_resp_obj = json.loads(raw_bytes.decode("utf-8"))
            choices = raw_resp_obj.get("choices") or []
            if choices:
                msg = choices[0].get("message") or {}
                raw_content = msg.get("content") or ""
                finish_reason = choices[0].get("finish_reason")
            usage = raw_resp_obj.get("usage")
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
    v0_diff = check_v0_postprocess(job["domain"], parsed_exps, job["edge_examples"]) if parsed_ok else None

    # Attach source_depths for each parsed card
    cand_depth_map = {m["index"]: m["fork_depth"] for m in job["candidate_meta"]}
    enriched_exps = []
    for idx, exp in enumerate(parsed_exps, 1):
        src_ids = exp.get("source_examples") or []
        src_depths = [cand_depth_map.get(int(x), None) for x in src_ids if isinstance(x, (int, str)) and str(x).isdigit()]
        enriched_exps.append({
            "card_index_in_call": idx,
            "experience": exp,
            "source_examples": src_ids,
            "source_depths": src_depths,
        })

    print(
        f"[{window_id} | {version}] status={http_status} finish={finish_reason} "
        f"parsed_ok={parsed_ok} n_cards={len(parsed_exps)} "
        f"v0_kept={v0_diff.get('kept_count') if isinstance(v0_diff, dict) else '-'} "
        f"elapsed={elapsed}s err={err or parse_err}",
        flush=True,
    )
    return {
        "window_id": window_id,
        "domain": job["domain"],
        "step": job["step"],
        "historical_empty": job["historical_empty"],
        "version": version,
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
        "parsed_cards": enriched_exps,
        "v0_postprocess_diff": v0_diff,
    }


def main():
    in_path = Path(sys.argv[1])
    out_path = Path(sys.argv[2])
    windows = json.loads(in_path.read_text(encoding="utf-8"))
    api_key = load_client_key()

    jobs = []
    for w in windows:
        for ver, key in [("A", "prompt_a"), ("B", "prompt_b")]:
            jobs.append({
                "window_id": w["window_id"],
                "domain": w["domain"],
                "step": w["step"],
                "historical_empty": w["historical_empty"],
                "version": ver,
                "prompt": w[key],
                "candidate_meta": w["candidate_meta"],
                "edge_examples": w["edge_examples"],
            })

    print(f"Launching {len(jobs)} offline Reflector calls to {ENDPOINT} (model={MODEL}, max_tokens={MAX_TOKENS})...", flush=True)
    results = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
        futs = []
        for j in jobs:
            futs.append(ex.submit(call_one, j, api_key))
            time.sleep(0.3)
        for f in futs:
            results.append(f.result())

    out_obj = {
        "experiment": "EXP-007",
        "run_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "endpoint": ENDPOINT,
        "model": MODEL,
        "max_tokens": MAX_TOKENS,
        "temperature": "default_omitted",
        "total_calls": len(results),
        "results": results,
    }
    out_path.write_text(json.dumps(out_obj, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"DONE: wrote {len(results)} call results -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
