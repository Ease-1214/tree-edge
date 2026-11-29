#!/usr/bin/env python3
"""Build blind review packets and join signed-off ratings to the replay results."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
import re
from pathlib import Path
import statistics

from run_experiment import HERE, read_jsonl, write_jsonl

CRITERIA = (
    "evidence_fidelity", "actionability", "generalization", "classification",
    "information_gain",
)
FLAGS = ("error", "duplicate", "unsupported", "hindsight_leakage")


def blind_id(run_id, index):
    return hashlib.sha256(f"reflector-audit-v1/{run_id}/{index}".encode()).hexdigest()[:14]


def json_payloads(content):
    blocks = re.findall(r"\x60\x60\x60(?:json)?\s*([\s\S]*?)\x60\x60\x60", content, re.I)
    for block in [*blocks, content]:
        try:
            yield json.loads(block)
        except ValueError:
            continue


def recover_raw_only(row):
    """Expose complete model objects that the candidate schema parser skipped."""
    content = row.get("raw_model_content") or ""
    parsed = row["parsed_before_postprocessing"]
    for decoded in json_payloads(content):
        if isinstance(decoded, dict):
            listed = decoded.get("experiences")
            shared = decoded.get("source_examples")
            items = listed if isinstance(listed, list) else [decoded]
        elif isinstance(decoded, list):
            items, shared = decoded, None
        else:
            continue
        existing = Counter((x.get("trigger"), x.get("recommended_action")) for x in parsed)
        for raw_index, item in enumerate(items):
            if not isinstance(item, dict) or not (
                isinstance(item.get("trigger"), str) or isinstance(item.get("recommended_action"), str)
            ):
                continue
            identity = (item.get("trigger"), item.get("recommended_action"))
            if existing[identity]:
                existing[identity] -= 1
                continue
            if ("source_examples" not in item and isinstance(shared, list)
                    and len(shared) == len(items) and isinstance(shared[raw_index], list)):
                item = {**item, "source_examples": shared[raw_index]}
            yield raw_index, item
        return


def review_units(inputs, generated):
    for row in generated:
        window = inputs[row["window"]]
        samples = [window["archived_reflector_input"][i] for i in row["indices"]]
        finals = dict(zip(row.get("final_parsed_indices", []), row["final_experiences"]))
        rejected = {x["parsed_index"]: x["reason"] for x in row["rejected"]}
        parsed = [(i, None, item) for i, item in enumerate(row["parsed_before_postprocessing"])]
        recovered = [(None, i, item) for i, item in recover_raw_only(row)]
        for index, raw_index, original in parsed + recovered:
            rule = finals.get(index, original)
            fields = (
                "experience_type", "task_type", "phase_scope", "trigger",
                "recommended_action", "avoid_action", "expected_effect", "state_cues",
                "retrieval_text", "action", "replaces_id", "source_examples",
            )
            packet = {
                "blind_id": blind_id(row["run_id"], index if raw_index is None else f"raw-{raw_index}"), "domain": row["domain"],
                "rule": {k: rule[k] for k in fields if k in rule},
                "source_samples": samples, "experience_bank": window["bank"],
            }
            key = {
                "blind_id": packet["blind_id"], "run_id": row["run_id"],
                "window": row["window"], "domain": row["domain"], "parsed_index": index, "raw_index": raw_index,
                "final_experience_id": finals.get(index, {}).get("experience_id"),
                "rejection_reason": "candidate_schema" if raw_index is not None else rejected.get(index),
                "comparisons": row["comparisons"],
            }
            yield packet, key


def join(units, review):
    by_id = {row["blind_id"]: row for row in review}
    if len(by_id) != len(review):
        raise ValueError("Duplicate blind review IDs")
    keys = {packet["blind_id"] for packet, _ in units}
    if keys != by_id.keys():
        raise ValueError(f"Missing ratings: {len(keys - by_id.keys())}, extra ratings: {len(by_id.keys() - keys)}")
    for packet, key in units:
        row = by_id[packet["blind_id"]]
        assert set(row["ratings"]) == set(CRITERIA)
        for rating in row["ratings"].values():
            assert type(rating["score"]) is int and 1 <= rating["score"] <= 5
            assert rating["reason"].strip()
        assert set(row["flags"]) == set(FLAGS)
        for flag in row["flags"].values():
            assert type(flag["present"]) is bool and flag["reason"].strip()
        yield {**row, **key}


def stats(raw, generated, evaluation):
    raw_by_id = {row["run_id"]: row for row in raw}
    scores = defaultdict(list)
    for ev in evaluation:
        scores[ev["run_id"]].append(ev)
    buckets = defaultdict(list)
    for row in generated:
        for comparison in row["comparisons"]:
            buckets[(row["domain"], comparison)].append(row)
    for (domain, comparison), rows in sorted(buckets.items()):
        ev = [item for r in rows for item in scores[r["run_id"]]]
        final = [item for item in ev if item["final_experience_id"]]
        def quality(items):
            return {
                "n": len(items),
                "means": {c: round(statistics.mean(x["ratings"][c]["score"] for x in items), 3)
                          for c in CRITERIA} if items else {},
                **{f: sum(x["flags"][f]["present"] for x in items) for f in FLAGS},
            }
        responses = [r for r in rows if r["schema_ok"] is not None]
        parsed = sum(len(r["parsed_before_postprocessing"]) for r in rows)
        parsed_eligible = sum(len(r["parsed_before_postprocessing"]) for r in rows if r["response_usable"])
        errors = sum("api_error" in raw_by_id[r["run_id"]] for r in rows)
        context = [(raw_by_id[r["run_id"]].get("response", {}).get("usage") or {}).get("prompt_tokens")
                   for r in rows]
        context = [x for x in context if x is not None]
        yield {
            "domain": domain, "comparison": comparison, "calls": len(rows), "api_errors": errors,
            "responses": len(responses), "schema_failures": sum(not r["schema_ok"] for r in responses),
            "json_repairs": sum(bool(r.get("json_repaired")) for r in rows),
            "literal_json_failures": sum(not any(True for _ in json_payloads(r.get("raw_model_content") or ""))
                                         for r in responses),
            "length_unusable": sum(r.get("finish_reason") == "length" and not r["response_usable"] for r in rows),
            "parsed_count": parsed, "postprocessing_denominator": parsed_eligible,
            "rejections": dict(Counter(item["reason"] for r in rows for item in r["rejected"])),
            "final_counts": dict(Counter(x["experience_type"] for r in rows for x in r["final_experiences"])),
            "prompt_tokens_range": [min(context), max(context)] if context else None,
            "parsed_quality": quality([item for item in ev if item["parsed_index"] is not None]),
            "all_recoverable_quality": quality(ev), "final_quality": quality(final),
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dir", type=Path, default=HERE)
    parser.add_argument("--ratings", type=Path)
    args = parser.parse_args()
    directory = args.dir
    inputs = {row["window"]: row for row in read_jsonl(directory / "inputs.jsonl")}
    generated = read_jsonl(directory / "generated_experiences.jsonl")
    raw = read_jsonl(directory / "raw_responses.jsonl")
    units = sorted(review_units(inputs, generated), key=lambda pair: pair[0]["blind_id"])
    if not args.ratings:
        write_jsonl(directory / "blind_review_packets.jsonl", (p for p, _ in units))
        return
    evaluation = list(join(units, read_jsonl(args.ratings)))
    write_jsonl(directory / "evaluation.jsonl", evaluation)
    for row in stats(raw, generated, evaluation):
        print(json.dumps(row, ensure_ascii=False))


if __name__ == "__main__":
    main()
