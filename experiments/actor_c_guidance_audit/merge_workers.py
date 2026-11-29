"""Consolidate complete case groups without counting duplicate trajectories."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import random
import shutil

from replay import records


def complete_groups(path, ids, expected):
    groups = defaultdict(dict)
    if not path.exists():
        return {}
    with path.open(encoding="utf-8") as file:
        for line in file:
            if not line.endswith("\n"):
                break
            row = json.loads(line)
            key = row["arm"], row["repeat"]
            if row["id"] not in ids or key not in expected or key in groups[row["id"]]:
                raise ValueError(f"Invalid or duplicate worker result in {path}")
            groups[row["id"]][key] = line
    return {case_id: group for case_id, group in groups.items() if group.keys() == expected}


def merge(source, output):
    settings = json.loads(Path(__file__).with_name("config.json").read_text())
    expected = {(arm, repeat) for arm in ("plain", "original", "revised") for repeat in range(settings["repeats"])}
    groups_by_domain = {}
    for domain in ("alfworld", "webshop"):
        primary = source / f"audit-{domain}"
        tail = source / f"audit-{domain}-tail" / "results"
        cases = [case["id"] for case in records(primary / "preflight" / "inputs.jsonl")]
        random.Random(settings["generation_seed"]).shuffle(cases)
        main_groups = complete_groups(primary / "results" / "results.jsonl", set(cases), expected)
        tail_groups = complete_groups(tail / "results.jsonl", set(cases[-24:]), expected)
        merged = {**main_groups, **tail_groups}
        print(f"{domain}: {len(merged)}/{len(cases)} complete paired forks ({len(tail_groups)} completed by tail worker)",
              flush=True)
        if tail_groups and json.loads((primary / "results" / "run.json").read_text()) != json.loads(
                (tail / "run.json").read_text()):
            raise ValueError(f"Checkpoint or settings differ across {domain} workers")
        groups_by_domain[domain] = (primary, merged, tail_groups, cases)
    if output is None or any(len(groups) != len(cases) for _, groups, _, cases in groups_by_domain.values()):
        return False
    output.mkdir(exist_ok=False)
    for domain, (primary, groups, tail_groups, cases) in groups_by_domain.items():
        out = output / primary.name
        shutil.copytree(primary / "preflight", out / "preflight")
        (out / "results").mkdir()
        shutil.copyfile(primary / "results" / "run.json", out / "results" / "run.json")
        with (out / "results" / "results.jsonl").open("x", encoding="utf-8") as file:
            for case_id in cases:
                file.writelines(groups[case_id].values())
        (out / "results" / "worker_assignment.json").write_text(json.dumps(
            {case_id: "tail" if case_id in tail_groups else "primary" for case_id in cases}, indent=2
        ), encoding="utf-8")
    return True


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("source", type=Path)
    cli.add_argument("--output", type=Path)
    args = cli.parse_args()
    done = merge(args.source, args.output)
    if args.output is not None and not done:
        raise SystemExit(3)
