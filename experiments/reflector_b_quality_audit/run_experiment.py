#!/usr/bin/env python3
"""Replay a frozen Reflector experiment using the nominated source snapshots."""
import argparse
from collections import Counter, defaultdict, deque
from copy import deepcopy
import fcntl
import hashlib
import importlib
import json
import os
from pathlib import Path
import re
import multiprocessing
import sys
import time

HERE = Path(__file__).resolve().parent
POOLS = ("task_experiences", "step_experiences")


def write_jsonl(path, records):
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", encoding="utf-8") as stream:
        for record in records:
            stream.write(json.dumps(record, ensure_ascii=False, sort_keys=False) + "\n")
        stream.flush()
        os.fsync(stream.fileno())
    tmp.replace(path)


def read_jsonl(path):
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def select_indices(examples, limit, *, physical_only=False, total=None):
    depths = defaultdict(list)
    for idx, example in enumerate(examples):
        depth = example["fork_depth"]
        if not physical_only or depth in (1, 2, 3, 4):
            depths[depth].append(idx)
    order = [indices[rank] for rank in range(limit)
             for indices in depths.values() if rank < len(indices)]
    return sorted(order[:total])


def prepare(root, config, out):
    records = []
    for domain, spec in config["domains"].items():
        for phase, step, quantity in spec["windows"]:
            archive = Path(spec["archive"])
            bank_archive = Path(spec["bank_archive"])
            archive = (root if spec["archive_relative_to"] == "project" else out) / archive
            bank_archive = (root if spec["bank_relative_to"] == "project" else out) / bank_archive
            source = archive / f"reflector_submitted_step{step}.json"
            bank_path = bank_archive / f"experience_bank_step{step - 5}.json"
            archived = json.loads(source.read_text())
            examples = archived["edge_examples"]
            assert archived["step"] == step and len(examples) == archived["submitted_count"]
            assert sum(1 for e in examples if not e.get("fork_id")) == 0
            bank = json.loads(bank_path.read_text())
            assert all(isinstance(bank[pool], list) for pool in POOLS)
            ab = select_indices(examples, 4, total=spec["ab_prompt_limit"])
            quantities = {
                str(cap): select_indices(examples, cap, physical_only=True)
                for cap in (2, 3, 4)
            } if quantity else {}
            if quantities:
                assert set(quantities["2"]) < set(quantities["3"]) < set(quantities["4"])
            records.append({
                "window": f"{domain}-s{step}", "domain": domain, "stage": phase, "step": step,
                "archive_run": spec["archive_run"], "archive_file": source.name,
                "archive_sha256": digest(source), "bank_file": bank_path.name,
                "bank_step": step - 5, "bank_sha256": digest(bank_path),
                "archived_reflector_input": examples,
                "archived_source_leaf_ids": archived["reflector_source_leaf_ids"],
                "bank": bank,
                "ab_source_indices": ab, "quantity_source_indices": quantities,
                "indexing": "zero-based archive indices; model citations are one-based within each request",
            })
    write_jsonl(out / "inputs.jsonl", records)


def module_info(root, domain):
    package = root / "agent_system"
    paths = [
        package / "memory" / "experience_updater.py",
        package / "memory" / f"{domain}_reflector_v3.py",
        package / "memory" / "experience_type_validator.py",
        package / "memory" / "phase_reflector_evidence.py",
    ]
    return {str(path.relative_to(root)): digest(path) for path in paths if path.is_file()}


def candidates(record):
    ab = record["ab_source_indices"]
    quantities = record["quantity_source_indices"]
    yield "A", ab, ["AB:A"]
    yield "B", ab, ["AB:B"] + [f"quantity:{cap}" for cap, indices in quantities.items()
                                if indices == ab]
    for cap, indices in quantities.items():
        if indices != ab:
            yield "B", indices, [f"quantity:{cap}"]


def plan(config, inputs):
    units = []
    for record in inputs:
        for arm, indices, comparisons in candidates(record):
            for trial in range(1, config["repeats"] + 1):
                units.append({
                    "run_id": f'{record["window"]}-{arm}-{comparisons[0].split(":")[-1]}-{trial}',
                    "domain": record["domain"], "window": record["window"],
                    "trial": trial, "arm": arm, "comparisons": comparisons, "indices": indices,
                })
    return units


def generate(root, config, record, run, out, *, dry=False):
    variant = root / config["domains"][record["domain"]]["candidates"][run["arm"]]
    sys.path.insert(0, str(variant))
    os.environ["EDGE_REFLECTOR_PROMPT"] = record["domain"] + "_v3"
    os.environ["EXPERIENCE_UPDATE_TRANSIENT_RETRIES"] = "0"
    if os.environ["EXPERIENCE_UPDATE_MODEL"] != config["model"]:
        raise RuntimeError("Configured Reflector model differs from experiment")
    module = importlib.import_module("agent_system.memory.experience_updater")
    post_module = importlib.import_module(f'agent_system.memory.{record["domain"]}_reflector_v3')
    name = record["domain"] + "_v3"
    build = getattr(post_module, f"build_{name}_analysis_prompt")
    postprocess = getattr(post_module, f"postprocess_{name}_experiences")
    assert Path(module.__file__).is_relative_to(variant)
    assert Path(post_module.__file__).is_relative_to(variant)
    updater = module.ExperienceUpdater(
        max_new_experiences_per_update=3,
        max_new_task_experiences=1, max_new_step_experiences=2,
        max_completion_tokens=config["max_completion_tokens"],
        token_limit_param=config["token_limit_param"],
    )
    examples = [record["archived_reflector_input"][i] for i in run["indices"]]
    bank = deepcopy(record["bank"])
    next_index = updater._next_exp_index(bank)
    prompt = build(updater, examples, bank, next_index, current_step=record["step"],
                   protect_recent_steps=config["protect_recent_steps"],
                   min_exposures=config["min_exposures"])
    labels = re.findall(r"(?mi)^(?:#{1,6} )?Example (\d+)(?=[: \t])", prompt)
    if labels != [str(i) for i in range(1, len(examples) + 1)]:
        raise RuntimeError(f"Visible example labels do not match planned inputs: {labels!r}")
    if dry:
        return {"prompt_chars": len(prompt), "samples": len(examples),
                "source_sha256": module_info(variant, record["domain"])}

    observed = []
    path = out / "runs" / f'{run["run_id"]}.json'
    kwargs = {
        "model": updater.model, "messages": [{"role": "user", "content": prompt}],
        updater.token_limit_param: updater.max_completion_tokens,
    }
    raw = {**run, "source_sha256": module_info(variant, record["domain"]),
           "request": kwargs}
    generated = {**run, "schema_ok": None, "response_usable": None,
                 "parsed_before_postprocessing": [], "after_postprocessing": [],
                 "final_experiences": [], "rejected": []}

    def checkpoint():
        write_jsonl(path, [{"raw": raw, "generated": generated}])

    def capture(response):
        response.read()
        try:
            body = {"body": response.content.decode("utf-8")}
        except UnicodeDecodeError:
            from base64 import b64encode
            body = {"body_base64": b64encode(response.content).decode("ascii")}
        observed.append({"status": response.status_code, **body})
        raw["http_responses"] = observed
        checkpoint()

    updater.client._client.event_hooks.setdefault("response", []).append(capture)
    started = time.monotonic()
    try:
        response = updater._completion_with_deadline(kwargs)
    except Exception as error:
        raw["api_error"] = {"type": type(error).__name__,
                            "status": getattr(error, "status_code", None)}
    else:
        raw["response"] = response.model_dump(mode="json")
        if response.choices:
            choice = response.choices[0]
            content = choice.message.content
            generated["raw_model_content"] = content
            parsed = updater._parse_experiences_response(content)
            generated["schema_ok"] = updater.last_parse_succeeded
            generated["json_repaired"] = updater.last_json_repaired
            generated["finish_reason"] = choice.finish_reason
            generated["parsed_before_postprocessing"] = deepcopy(parsed)
            generated["response_usable"] = updater.last_parse_succeeded and not (
                choice.finish_reason == "length" and updater.last_parse_used_fallback_dict)
            if generated["response_usable"]:
                valid = postprocess(deepcopy(parsed), examples)
                generated["after_postprocessing"] = deepcopy(valid)
                # Domain postprocessors evaluate each item independently. Check the
                # mapping against the actual bulk result before using it to audit.
                singles = [postprocess([deepcopy(item)], examples) for item in parsed]
                assert valid == [item for group in singles for item in group]
                accepted_indices = [i for i, group in enumerate(singles) if group]
                generated["rejected"] = [
                    {"parsed_index": i, "reason": "domain_postprocessing"}
                    for i, group in enumerate(singles) if not group]
                counts = Counter()
                ids = []
                for i, item in zip(accepted_indices, updater._reassign_exp_ids(valid, next_index)):
                    kind = item["experience_type"]
                    assert kind in ("task", "step")
                    counts[kind] += 1
                    if counts[kind] <= config["output_cap"][kind]:
                        generated["final_experiences"].append(item)
                        ids.append(i)
                    else:
                        generated["rejected"].append({"parsed_index": i, "reason": "output_cap"})
                generated["final_parsed_indices"] = ids
        else:
            generated["schema_ok"] = False
            generated["response_usable"] = False
    raw["elapsed_seconds"] = round(time.monotonic() - started, 3)
    raw["http_responses"] = observed
    raw["completed"] = True
    checkpoint()
    return {"status": raw.get("api_error") or generated["response_usable"],
            "counts": dict(Counter(x["experience_type"] for x in generated["final_experiences"])),
            "tokens": (raw.get("response", {}).get("usage") or {}).get("prompt_tokens"),
            "elapsed_seconds": raw["elapsed_seconds"]}


def export(out, runs):
    collected = [entry for run in runs for entry in read_jsonl(
        out / "runs" / f'{run["run_id"]}.json') if entry["raw"].get("completed")]
    write_jsonl(out / "raw_responses.jsonl", [entry["raw"] for entry in collected])
    write_jsonl(out / "generated_experiences.jsonl", [entry["generated"] for entry in collected])


def child_run(root, config, record, run, out, dry):
    result = generate(root, config, record, run, out, dry=dry)
    print(json.dumps({"run_id": run["run_id"], **result}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=HERE.parents[1])
    parser.add_argument("--out", type=Path, default=HERE)
    parser.add_argument("--config", type=Path, default=HERE / "experiment_config.json")
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--check", action="store_true", help="Render every planned prompt, without API calls")
    parser.add_argument("--export", action="store_true")
    parser.add_argument("--limit", type=int, help="Maximum new runs to execute in this invocation")
    parser.add_argument("--workers", type=int, default=1, help="Maximum concurrent Reflector requests")
    parser.add_argument("--one", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    root, out = args.root.resolve(), args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    config = json.loads(args.config.read_text())
    if args.prepare:
        if (out / "runs").exists():
            parser.error("Prepare input in a new output directory when a run already exists")
        prepare(root, config, out)
        return
    inputs = read_jsonl(out / "inputs.jsonl")
    if not inputs:
        parser.error("Missing frozen inputs.jsonl")
    records = {x["window"]: x for x in inputs}
    runs = plan(config, inputs)
    if args.one:
        run = next(x for x in runs if x["run_id"] == args.one)
        result = generate(root, config, records[run["window"]], run, out, dry=args.check)
        print(json.dumps({"run_id": args.one, **result}), flush=True)
        return
    if args.export:
        export(out, runs)
        return
    # Preload the SDK once. Each CPU-only child imports exactly one candidate.
    # The parent owns no clients, candidate modules, or worker threads.
    import openai
    context = multiprocessing.get_context("fork")

    def spawn(run, dry):
        worker = context.Process(target=child_run, args=(
            root, config, records[run["window"]], run, out, dry))
        worker.start()
        return worker

    if args.check:
        seen = set()
        for run in runs:
            key = (run["window"], run["arm"], tuple(run["indices"]))
            if key not in seen:
                worker = spawn(run, True)
                worker.join()
                if worker.exitcode:
                    raise SystemExit(f'Prompt check failed for {run["run_id"]}')
                seen.add(key)
        return
    with (out / ".run.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        (out / "runs").mkdir(exist_ok=True)
        pending = []
        for run in runs:
            previous = read_jsonl(out / "runs" / f'{run["run_id"]}.json')
            if previous and not previous[0]["raw"].get("completed"):
                raise RuntimeError(f'Incomplete saved API response for {run["run_id"]}')
            if not previous:
                pending.append(run)
        queue = deque(pending[:args.limit])
        active = {}
        failure = None
        while queue or active:
            while queue and len(active) < args.workers and failure is None:
                run = queue.popleft()
                active[run["run_id"]] = spawn(run, False)
                time.sleep(config["inter_request_seconds"])
            finished = [run_id for run_id, worker in active.items() if not worker.is_alive()]
            for run_id in finished:
                worker = active.pop(run_id)
                worker.join()
                if worker.exitcode:
                    failure = f"Worker failed for {run_id} with exit code {worker.exitcode}"
                    queue.clear()
            if finished:
                export(out, runs)
            elif active:
                time.sleep(0.4)
        export(out, runs)
        if failure:
            raise RuntimeError(failure)


if __name__ == "__main__":
    main()
