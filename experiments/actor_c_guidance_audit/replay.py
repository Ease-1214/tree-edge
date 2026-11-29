"""Restore archived forks against isolated native environment services."""

import argparse
from collections import Counter
from contextlib import contextmanager
import json
from pathlib import Path
import re
import urllib.request
import uuid

from archive import action, digest, dump_line
from native import Native


class Environment:
    def __init__(self, url, domain):
        if not re.fullmatch(r"http://127\.0\.0\.1:\d+", url) or int(url.split(":")[-1]) < 31000:
            raise ValueError("Use a dedicated loopback port >= 31000")
        self.url = url
        self.domain = domain
        self.client = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    def call(self, path, body=None):
        data = None if body is None else json.dumps(body).encode()
        request = urllib.request.Request(self.url + path, data=data,
                                         headers={"Content-Type": "application/json"})
        with self.client.open(request, timeout=60) as response:
            return json.load(response)

    @contextmanager
    def session(self, spec):
        sid = uuid.uuid4().hex
        first = self.call("/reset", dict(spec, session_id=sid))
        try:
            yield sid, first
        finally:
            self.call("/close", {"session_id": sid})

    def step(self, sid, command):
        return self.call("/step", {"session_id": sid, "action": command})

    def close(self, sid):
        self.call("/close", {"session_id": sid})

    def clone(self, parent, baseline):
        sid = uuid.uuid4().hex
        child = self.call("/clone_session", {"parent_session_id": parent, "child_session_id": sid})
        if child["child_session_id"] != sid:
            self.close(child["child_session_id"])
            raise ValueError("Unexpected child session ID")
        comparable = ("obs", "admissible_commands", "available_actions", "page_name")
        if any(child[key] != baseline[key] for key in comparable if key in child):
            self.close(sid)
            raise ValueError("Native clone differs from verified fork state")
        response = dict(baseline, session_id=sid)
        if "current_url" in child:
            response["current_url"] = child["current_url"]
        if state(response) != state(baseline):
            self.close(sid)
            raise ValueError("Native clone page URL differs from verified fork state")
        return sid, response


def records(path):
    with path.open(encoding="utf-8") as file:
        return [json.loads(line) for line in file]


def state(response):
    value = {key: val for key, val in response.items() if key != "session_id"}
    if "current_url" in value:
        value["current_url"] = value["current_url"].replace(response["session_id"], "<session>")
    return value


def replay(env, native, case, sid, first):
    response = first
    history, seen, observations = [], (), [state(first)]
    for past in case["prefix"]:
        command = action(past)
        history.append((native.observation(response, case["question"]), command))
        previous = response
        response = env.step(sid, command)
        if native.observation(response, case["question"])[:240] != past["obs"]:
            raise ValueError(f"Historical observation mismatch at {past['node_id']}")
        if response.get("done") or response.get("won"):
            raise ValueError("Historical prefix ended before fork")
        _, seen = milestone(native, case, previous, response, command, seen)
        observations.append(state(response))
    return response, history, seen, observations


def milestone(native, case, before, after, command, seen):
    if native.domain == "alfworld":
        return native.milestone(after, case, seen)
    detect = native.original["detect_webshop_phase_transition"]
    result = detect(before["page_name"], after["page_name"], after["current_url"], command,
                    after.get("done", False), seen)
    if result:
        return result[0], (*seen, result[1])
    return None, seen


def get_spec(case, env, config, health):
    index = int(case["uid"].rsplit(":q", 1)[1])
    if case["domain"] == "alfworld":
        # The training parquet has no env_kwargs. The native runner uses step*n+qidx.
        return {"split": "train", "game_idx": case["step"] * config["train_batch"] + index,
                "max_steps": config["max_steps"]}
    import numpy as np
    lo = min(500, max(0, health["num_goals"] - config["train_batch"]))
    hi = max(lo + config["train_batch"], health["num_goals"])
    rng = np.random.RandomState((config["env_seed"] + 10007 * case["step"]) & 0x7fffffff)
    goals = rng.choice(np.arange(lo, hi), size=config["train_batch"], replace=False)
    return {"goal_idx": int(goals[index])}


def validate(env, native, case, spec):
    all_replays = []
    for _ in range(2):
        with env.session(spec) as (sid, first):
            if env.domain == "alfworld":
                question = re.split(r"Your task is to:\s*", first["obs"])[-1].strip()
                if question != case["question"]:
                    raise ValueError("ALFWorld task mismatch at reset")
                anchors = case["initial_observations"]
                if anchors and first["obs"] not in anchors and first["obs"].strip() not in {a.strip() for a in anchors}:
                    raise ValueError("ALFWorld archived root observation mismatch")
                evidence = "archived full root observation" if anchors else "archived task and deterministic game index"
            else:
                question = native.original["extract_webshop_task"](first["obs"])
                if question != case["question"]:
                    raise ValueError("WebShop historical goal mismatch at reset")
                evidence = "archived instruction and deterministic goal index"
            response, history, _, observations = replay(env, native, case, sid, first)
            probe = case["historical_probe"]
            command = action(probe)
            if command is None:
                raise ValueError("Archive omitted the extracted historical probe action")
            probed = env.step(sid, command)
            if native.observation(probed, case["question"])[:240] != probe["obs"]:
                raise ValueError("Historical probe observation mismatch")
            plain = native.prompt(case, response, history, "plain", True, 2)
            original = native.prompt(case, response, history, "original", True, 2)
            revised = native.prompt(case, response, history, "revised", True, 2)
            from native import ORIGINAL, REVISED
            if original.count(ORIGINAL) != 1 or original.replace(ORIGINAL, REVISED, 1) != revised:
                raise ValueError("Prompt treatment mismatch")
            if (ORIGINAL in plain) != bool(case["common"]):
                raise ValueError("Plain treatment mismatch")
            all_replays.append({"states": observations, "probe_action": command,
                                "probe_after": state(probed), "archived_evidence": evidence,
                                "prompt_hashes": {arm: digest(value) for arm, value in
                                                  zip(("plain", "original", "revised"), (plain, original, revised))}})
    if all_replays[0] != all_replays[1]:
        raise ValueError("Independent replays disagree on full state, actions or probe outcome")
    return all_replays[0]


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("domain", choices=("alfworld", "webshop"))
    cli.add_argument("candidates", type=Path)
    cli.add_argument("repo", type=Path)
    cli.add_argument("url")
    cli.add_argument("output", type=Path)
    cli.add_argument("--target", type=int, default=48)
    args = cli.parse_args()
    config = json.loads(Path(__file__).with_name("config.json").read_text())[args.domain]
    if args.target < 48 or args.target % 3:
        cli.error("Use at least 48 forks and a target divisible by three")
    native = Native(args.repo, args.domain)
    env = Environment(args.url, args.domain)
    health = env.call("/health")
    used, labels, strata, roots = set(), Counter(), Counter(), Counter()
    args.output.mkdir(exist_ok=False)
    cases = records(args.candidates)
    # Reserve root coverage for both templates, then follow the archived stratum order.
    cases = [case for case in cases if case["depth"] == 1] + cases
    with (args.output / "inputs.jsonl").open("x", encoding="utf-8") as output, \
         (args.output / "restoration.jsonl").open("x", encoding="utf-8") as audit:
        for case in cases:
            label = case["historical"]["label"]
            if labels[label] >= args.target // 3 or (case["depth"] == 1 and roots[label] >= 4):
                continue
            spec = get_spec(case, env, config, health)
            instance = digest(spec)
            if instance in used:
                continue
            try:
                restored = validate(env, native, case, spec)
            except ValueError as exc:
                dump_line(audit, {"id": case["id"], "spec": spec, "passed": False, "reason": str(exc)})
                continue
            case["spec"] = spec
            case["restore_hash"] = digest(restored["states"])
            dump_line(output, case)
            dump_line(audit, {"id": case["id"], "spec": spec, "passed": True, **restored})
            used.add(instance)
            labels[label] += 1
            if case["depth"] == 1:
                roots[label] += 1
            strata[(case["depth"], case["era"])] += 1
            if len(used) >= args.target:
                break
    manifest = {"samples": len(used), "labels": dict(labels), "roots_by_label": dict(roots),
                "strata": {str(k): n for k, n in strata.items()},
                "env_health": health, "native_source_sha256": native.sources}
    (args.output / "preflight.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest, indent=2), flush=True)
    if len(used) < args.target or len({e for _, e in strata}) != 3 or not roots or len({d for d, _ in strata}) < 2:
        raise SystemExit("Insufficient validated coverage")


if __name__ == "__main__":
    main()
