"""Package verified runs into deterministic, lossless Git-friendly artifacts."""

import argparse
import gzip
import hashlib
import json
from pathlib import Path
import shutil

from archive import digest, dump_line
from native import ORIGINAL, REVISED
from replay import records
from report import markdown, report_domain


def compress(source, target):
    with source.open("rb") as original, target.open("xb") as dest:
        with gzip.GzipFile(fileobj=dest, filename="", mode="wb", mtime=0) as stream:
            shutil.copyfileobj(original, stream)
    with gzip.open(target, "rb") as unpacked, source.open("rb") as original:
        if hashlib.file_digest(unpacked, "sha256").digest() != hashlib.file_digest(original, "sha256").digest():
            raise ValueError(f"Compression check failed for {source}")


def verify_episode(row, case, baseline, config, generation_seed=None):
    trajectory = row["trajectory"]
    if row["steps"] != len(trajectory) or not trajectory:
        raise ValueError("Invalid trajectory length")
    if len(case["prefix"]) + len(trajectory) > config["max_steps"]:
        raise ValueError("Episode exceeded the environment budget")
    if digest(trajectory[0]["prompt"]) != baseline["prompt_hashes"][row["arm"]]:
        raise ValueError("Initial prompt differs from the verified prompt")
    prev = baseline["states"][-1]
    phase_passed = False
    for index, turn in enumerate(trajectory):
        if turn["before"] != prev:
            raise ValueError("Trajectory contains a state discontinuity")
        has_added = row["arm"] != "plain" and (case["depth"] == 1 or not phase_passed)
        has_memory = bool(case["common"] or has_added)
        expected = REVISED if row["arm"] == "revised" else ORIGINAL
        guide_count = int(ORIGINAL in turn["prompt"]) + int(REVISED in turn["prompt"])
        if guide_count != has_memory or (has_memory and expected not in turn["prompt"]):
            raise ValueError("Unexpected guidance in saved prompt")
        if "### Step-level tips" in turn["prompt"] and (case["depth"] == 1 or not has_added):
            raise ValueError("Step experience persisted outside the treated phase")
        if not turn["model_input_ids"] or len(turn["model_input_ids"]) > config["max_prompt_tokens"]:
            raise ValueError("Prompt token budget mismatch")
        if not turn["generated_ids"] or len(turn["generated_ids"]) > config["max_new_tokens"]:
            raise ValueError("Response token budget mismatch")
        if generation_seed is not None:
            identity = [generation_seed, case["domain"], case["id"], row["repeat"], index]
            if turn["seed"] != int(digest(identity)[:15], 16):
                raise ValueError("Pairing seed mismatch")
        phase_passed = phase_passed or bool(turn["milestone"])
        prev = turn["after"]
    if row["final_success"] != bool(prev["won"]):
        raise ValueError("Terminal success differs from the raw environment result")
    if not prev.get("done") and len(case["prefix"]) + len(trajectory) != config["max_steps"]:
        raise ValueError("Episode ended before environment termination or its budget")


def package(source, output):
    settings = json.loads(Path(__file__).with_name("config.json").read_text())
    combined = {}
    for domain in ("alfworld", "webshop"):
        folder = source / f"audit-{domain}"
        source_inputs = folder / "preflight" / "inputs.jsonl"
        source_results = folder / "results" / "results.jsonl"
        combined[domain] = report_domain(domain, source_inputs, source_results, settings,
                                         folder / "preflight" / "restoration.jsonl")
    output.mkdir(exist_ok=False)
    for domain in combined:
        folder = source / f"audit-{domain}"
        target = output / domain
        target.mkdir()
        inputs = {row["id"]: row for row in records(folder / "preflight" / "inputs.jsonl")}
        restored = {row["id"]: row for row in records(folder / "preflight" / "restoration.jsonl") if row["passed"]}
        for name in ("inputs.jsonl", "restoration.jsonl"):
            compress(folder / "preflight" / name, target / f"{name}.gz")
        compress(folder / "results" / "results.jsonl", target / "results.jsonl.gz")
        for sub, name in (("preflight", "preflight.json"), ("results", "run.json")):
            shutil.copyfile(folder / sub / name, target / name)
        assignment = folder / "results" / "worker_assignment.json"
        if assignment.is_file():
            shutil.copyfile(assignment, target / assignment.name)
        with (folder / "results" / "results.jsonl").open(encoding="utf-8") as full, \
             (target / "per-sample.jsonl").open("x", encoding="utf-8") as compact:
            for line in full:
                result = json.loads(line)
                verify_episode(result, inputs[result["id"]], restored[result["id"]], settings[domain],
                               settings["generation_seed"])
                trajectory = result.pop("trajectory")
                result.update(
                    invalid_actions=sum(not turn["action_admissible"] for turn in trajectory),
                    compliant_outputs=sum(turn["format_compliant"] for turn in trajectory),
                    projection_valid_outputs=sum(turn["projection_valid"] for turn in trajectory),
                )
                dump_line(compact, result)
    (output / "statistics.json").write_text(json.dumps(combined, indent=2), encoding="utf-8")
    (output / "REPORT.md").write_text(markdown(combined), encoding="utf-8")
    with (output / "SHA256SUMS").open("x", encoding="utf-8") as checksums:
        for path in sorted(output.rglob("*")):
            if path.is_file() and path.name != "SHA256SUMS":
                with path.open("rb") as file:
                    checksums.write(f"{hashlib.file_digest(file, 'sha256').hexdigest()}  {path.relative_to(output)}\n")


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("source", type=Path)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    package(args.source, args.output)
