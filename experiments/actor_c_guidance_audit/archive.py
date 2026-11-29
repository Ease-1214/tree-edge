"""Build deterministic samples from the original tree and experience-bank dumps."""

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import random
import re
from statistics import mean


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def step_number(path):
    return int(re.search(r"step(\d+)\.json$", path.name)[1])


def action(turn):
    match = re.fullmatch(r"<action>(.*?)</action>", turn["action"], re.S)
    return match[1] if turn["valid"] and match else None


def archive_cases(domain, run, last_step, seed):
    snapshots = {
        step_number(path): {
            item["experience_id"]: item
            for pool in ("task_experiences", "step_experiences")
            for item in read(path)[pool]
        }
        for path in (run / "checkpoints").glob("experience_bank_step*.json")
    }
    windows = sorted(snapshots)
    anchors = defaultdict(list)
    for path in sorted((run / "checkpoints").glob("reflector_submitted_step*.json")):
        for row in read(path)["edge_examples"]:
            if row["fork_depth"] == 1:
                anchors[row["fork_id"].rsplit(":f", 1)[0]].append(row["anchor_obs"])

    cases = []
    for path in sorted((run / "tree-private").glob(f"{domain}-trajs-step*.json"), key=step_number):
        step = step_number(path)
        before = max((window for window in windows if window < step), default=None)
        after = min((window for window in windows if window >= step), default=None)
        if step > last_step or before is None or after is None:
            continue
        rows = read(path)
        candidates = defaultdict(lambda: defaultdict(list))
        for leaf in rows:
            if leaf["source"] != "tree":
                continue
            prefix = []
            for turn in leaf["turns"]:
                key = (leaf["uid"], tuple(item["node_id"] for item in prefix), turn["depth"])
                if turn["branch"] in ("L", "R"):
                    candidates[key][turn["node_id"]].append((leaf, turn, prefix.copy()))
                prefix.append(turn)
                if action(turn) is None:
                    break
        for (uid, _, depth), siblings in candidates.items():
            if len(siblings) != 2:
                continue
            left, right = sorted(siblings.values(), key=lambda group: group[0][1]["branch"])
            leaf, turn, prefix = right[0]
            ids = turn["exp_ids"]
            if left[0][1]["branch"] != "L" or turn["branch"] != "R" or not ids:
                continue
            common = [item for prior in prefix for item in prior["exp_ids"] if item.startswith("task_")]
            if any(not item.startswith("task_" if depth == 1 else "step_") for item in ids):
                continue
            if len(common) > 1 or (depth == 1 and prefix) or (depth > 1 and not prefix):
                continue
            all_ids = common + ids
            banks = snapshots[before], snapshots[after]
            if any(not all(item in bank for bank in banks) for item in all_ids):
                continue
            fields = ("trigger", "recommended_action", "avoid_action", "when_to_apply", "title", "principle")
            if any(banks[0][item].get(field) != banks[1][item].get(field) for item in all_ids for field in fields):
                continue
            def wins(row):
                return row["reward"] >= 1.0 - 1e-6 if domain == "webshop" else row["reward"] > 0

            left_win, right_win = (mean(wins(row) for row, _, _ in side) for side in (left, right))
            delta = right_win - left_win
            root_obs = sorted(set(anchors[uid]))
            question = leaf["task"] if domain == "alfworld" else leaf["question"]
            label = "helpful" if delta > 0 else "harmful" if delta < 0 else "neutral"
            cases.append({
                "id": f"{run.name}/{turn['node_id']}", "uid": uid, "domain": domain, "step": step,
                "era": min(2, (step - 1) * 3 // last_step), "depth": depth, "question": question,
                "task_type": leaf.get("task_type", turn.get("page_scope")),
                "prefix": prefix, "initial_observations": root_obs,
                "historical": {"label": label, "left_win": left_win, "right_win": right_win,
                               "left": [row["leaf_id"] for row, _, _ in left],
                               "right": [row["leaf_id"] for row, _, _ in right]},
                "historical_probe": turn,
                "archive": {"run": run.name, "trajectory": path.name, "bank_before": before, "bank_after": after},
                "common": [banks[0][item] for item in common],
                "added": [banks[0][item] for item in ids],
            })
    rng = random.Random(seed)
    rng.shuffle(cases)
    groups = defaultdict(list)
    for case in cases:
        groups[(case["historical"]["label"], case["era"], case["depth"])].append(case)
    order = list(groups)
    rng.shuffle(order)
    # Retain alternate candidates so failed restores are auditable.
    return [group[index] for index in range(max(map(len, groups.values()), default=0))
            for key in order if index < len(group := groups[key])]


def dump_line(file, row):
    file.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("domain", choices=("alfworld", "webshop"))
    parser.add_argument("run", type=Path)
    parser.add_argument("last_step", type=int)
    parser.add_argument("output", type=Path)
    parser.add_argument("--seed", type=int, default=6130)
    args = parser.parse_args()
    cases = archive_cases(args.domain, args.run, args.last_step, args.seed)
    with args.output.open("x", encoding="utf-8") as file:
        for case in cases:
            dump_line(file, case)
    print(f"{args.domain}: {len(cases)} historical fork candidates")
