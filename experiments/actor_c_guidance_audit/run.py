"""Run the randomized three-arm Actor audit using a frozen local checkpoint."""

import argparse
from contextlib import ExitStack
from dataclasses import dataclass, field
import hashlib
import json
from pathlib import Path
import random
import re
import time

from archive import digest, dump_line
from native import Native
from replay import Environment, milestone, records, replay, state


ARMS = ("plain", "original", "revised")
FORMAT = re.compile(r"\s*<think>((?:(?!</?think>|</?action>).)+)</think>\s*"
                    r"<action>((?:(?!</?think>|</?action>).)+)</action>\s*", re.S)


class Actor:
    def __init__(self, base, adapter, config):
        import torch

        # PyTorch's device_count can call NVML even with the CUDA check flag disabled.
        # Force its documented CUDA-runtime fallback before PEFT/Accelerate can import it.
        torch.cuda._device_count_nvml = lambda: -1

        from peft import PeftModel
        from transformers import AutoModelForCausalLM, AutoTokenizer

        torch.set_num_threads(1)
        self.tokenizer = AutoTokenizer.from_pretrained(base, local_files_only=True, padding_side="left",
                                                       truncation_side="left")
        self.tokenizer.pad_token = self.tokenizer.pad_token or self.tokenizer.eos_token
        model = AutoModelForCausalLM.from_pretrained(
            base, local_files_only=True, torch_dtype=torch.float16, attn_implementation="sdpa",
        )
        self.model = PeftModel.from_pretrained(model, adapter, local_files_only=True).merge_and_unload()
        self.model.to("cuda:0").eval()
        self.config = config

    def generate(self, prompts, seeds):
        import torch
        from transformers import LogitsProcessorList

        chats = [self.tokenizer.apply_chat_template([{"role": "user", "content": prompt}],
                                                    tokenize=False, add_generation_prompt=True)
                 for prompt in prompts]
        inputs = self.tokenizer(chats, add_special_tokens=False, padding=True, truncation=True,
                                max_length=self.config["max_prompt_tokens"], return_tensors="pt").to("cuda:0")
        generators = [torch.Generator(device="cuda:0").manual_seed(seed) for seed in seeds]
        # A separate random stream per row preserves paired seeds under dynamic batching.
        uniforms = torch.stack([torch.rand(self.config["max_new_tokens"], generator=g, device="cuda:0")
                                for g in generators])
        offset = inputs.input_ids.shape[1]
        cfg = self.config

        def draw(input_ids, scores):
            logits = scores.float() / cfg["temperature"]
            if cfg["top_k"] > 0:
                cutoff = logits.topk(cfg["top_k"])[0][:, -1:]
                logits = logits.masked_fill(logits < cutoff, -torch.inf)
            if cfg["top_p"] < 1:
                values, order = logits.sort(descending=True)
                probabilities = values.softmax(dim=-1)
                excluded = probabilities.cumsum(-1) - probabilities >= cfg["top_p"]
                logits = logits.scatter(1, order, values.masked_fill(excluded, -torch.inf))
            cdf = logits.softmax(dim=-1).cumsum(dim=-1)
            threshold = uniforms[:, input_ids.shape[1] - offset, None]
            indices = (cdf < threshold).sum(dim=-1, keepdim=True).clamp(max=cdf.shape[-1] - 1)
            return torch.full_like(scores, -torch.inf).scatter(1, indices, 0)

        with torch.inference_mode():
            generated = self.model.generate(
                **inputs, max_new_tokens=cfg["max_new_tokens"], do_sample=False,
                logits_processor=LogitsProcessorList([draw]), pad_token_id=self.tokenizer.pad_token_id,
                use_cache=True,
            )[:, offset:]
        outputs = self.tokenizer.batch_decode(generated, skip_special_tokens=True)
        input_ids = [ids[mask.bool()].tolist() for ids, mask in zip(inputs.input_ids, inputs.attention_mask)]
        return list(zip(chats, input_ids, generated.tolist(), outputs))


@dataclass
class Episode:
    case: dict
    arm: str
    repeat: int
    sid: str
    response: dict
    history: list
    seen: tuple
    restore_method: str
    trajectory: list = field(default_factory=list)
    phase_end: int | None = None
    phase_result: str | None = None

    @property
    def key(self):
        return self.case["id"], self.arm, self.repeat

    def seed(self, master):
        identity = [master, self.case["domain"], self.case["id"], self.repeat, len(self.trajectory)]
        return int(digest(identity)[:15], 16)


def file_digest(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def start_episode(env, native, sessions, current, baseline, case, arm, repeat):
    if current.get("id") != case["id"]:
        if current:
            current["session"].close()
            current.clear()
        parent = ExitStack()
        sessions.callback(parent.close)
        sid, first = parent.enter_context(env.session(case["spec"]))
        response, history, seen, observations = replay(env, native, case, sid, first)
        if digest(observations) != case["restore_hash"]:
            raise ValueError(f"Execution restore diverged for {case['id']}")
        probe = baseline[case["id"]]
        probe_sid, _ = env.clone(sid, response)
        try:
            after = env.step(probe_sid, probe["probe_action"])
            same = state(after) == probe["probe_after"]
        finally:
            env.close(probe_sid)
        current.update(id=case["id"], sid=sid, response=response, history=history, seen=seen,
                       session=parent, clone_ok=same)
        if not same:
            print(f"Clone probe failed for {case['id']}; using independent verified replay", flush=True)
    managed = ExitStack()
    sessions.callback(managed.close)
    if not current["clone_ok"]:
        sid, first = managed.enter_context(env.session(case["spec"]))
        response, history, seen, observations = replay(env, native, case, sid, first)
        if digest(observations) != case["restore_hash"]:
            raise ValueError(f"Execution restore diverged for {case['id']}")
        return Episode(case, arm, repeat, sid, response, history, seen, "replay"), managed
    sid, response = env.clone(current["sid"], current["response"])
    managed.callback(env.close, sid)
    return Episode(case, arm, repeat, sid, response, list(current["history"]), current["seen"], "clone"), managed


def run(args):
    settings = json.loads(Path(__file__).with_name("config.json").read_text())
    config = settings[args.domain]
    native = Native(args.repo, args.domain)
    env = Environment(args.url, args.domain)
    cases = records(args.inputs)
    baseline = {row["id"]: row for row in records(args.inputs.with_name("restoration.jsonl")) if row["passed"]}
    if len(cases) < settings["min_forks_per_domain"] or settings["repeats"] < 3:
        raise ValueError("Insufficient validated cases or repeats")
    args.output.mkdir(parents=True, exist_ok=True)
    manifest_path = args.output / "run.json"
    manifest = {"config": settings, "domain": args.domain, "inputs_sha256": file_digest(args.inputs),
                "native_source_sha256": native.sources,
                "base": str(args.base), "adapter": str(args.adapter),
                "checkpoint_sha256": {file.name: file_digest(file)
                                       for root in (args.base, args.adapter)
                                       for file in sorted(root.iterdir()) if file.is_file()}}
    if manifest_path.exists() and json.loads(manifest_path.read_text()) != manifest:
        raise ValueError("Refusing to resume with a different run manifest")
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    results = args.output / "results.jsonl"
    done_keys = {(row["id"], row["arm"], row["repeat"]) for row in records(results)} if results.exists() else set()
    rng = random.Random(settings["generation_seed"])
    rng.shuffle(cases)
    if args.tail:
        if not 0 < args.tail < len(cases):
            raise ValueError("Tail must select a nonempty proper subset of the cohort")
        cases = cases[-args.tail:]
    jobs = []
    for case in cases:
        paired = [(case, arm, repeat) for repeat in range(settings["repeats"])
                  for arm in ARMS if (case["id"], arm, repeat) not in done_keys]
        rng.shuffle(paired)
        jobs.extend(paired)
    if not jobs:
        return
    actor = Actor(args.base, args.adapter, config)
    start = time.monotonic()
    width = min(args.batch, settings["max_concurrent_episodes_per_actor"])
    with results.open("a", encoding="utf-8") as output, ExitStack() as sessions:
        pending, current, next_job, completed, batches = [], {}, 0, 0, 0
        while pending or next_job < len(jobs):
            while len(pending) < width and next_job < len(jobs):
                pending.append(start_episode(env, native, sessions, current, baseline, *jobs[next_job]))
                next_job += 1
            prompts = [native.prompt(ep.case, ep.response, ep.history, ep.arm,
                                     ep.phase_end is None or ep.case["depth"] == 1,
                                     config["history_length"]) for ep, _ in pending]
            seeds = [ep.seed(settings["generation_seed"]) for ep, _ in pending]
            continuing = []
            for (ep, managed), prompt, seed, (chat, input_ids, generated_ids, raw) in zip(
                pending, prompts, seeds, actor.generate(prompts, seeds), strict=True
            ):
                before = ep.response
                command, projection_valid, allowed = native.action(raw, before)
                ep.response = env.step(ep.sid, command)
                mark, ep.seen = milestone(native, ep.case, before, ep.response, command, ep.seen)
                if ep.phase_end is None and mark:
                    ep.phase_end, ep.phase_result = len(ep.trajectory) + 1, mark
                ep.history.append((native.observation(before, ep.case["question"]), command))
                compliant = FORMAT.fullmatch(raw)
                ep.trajectory.append({
                    "seed": seed, "prompt": prompt, "model_input": chat,
                    "model_input_ids": input_ids, "generated_ids": generated_ids,
                    "raw": raw, "action": command,
                    "projection_valid": projection_valid, "action_admissible": allowed,
                    "format_compliant": bool(compliant and all(part.strip() for part in compliant.groups())),
                    "before": state(before), "after": state(ep.response), "milestone": mark,
                })
                if not ep.response.get("done") and len(ep.history) < config["max_steps"]:
                    continuing.append((ep, managed))
                    continue
                dump_line(output, {
                    "id": ep.case["id"], "arm": ep.arm, "repeat": ep.repeat, "depth": ep.case["depth"],
                    "historical_label": ep.case["historical"]["label"],
                    "final_success": bool(ep.response["won"]), "steps": len(ep.trajectory),
                    "phase_completed": ep.phase_end is not None, "phase_steps": ep.phase_end,
                    "phase_result": ep.phase_result, "raw_score": ep.response.get("task_score"),
                    "restore_method": ep.restore_method,
                    "trajectory": ep.trajectory,
                })
                managed.close()
                completed += 1
            output.flush()
            pending = continuing
            batches += 1
            if batches % 5 == 0 or not pending and next_job == len(jobs):
                print(f"{args.domain}: {completed}/{len(jobs)} episodes, {batches} generation batches, "
                      f"{time.monotonic()-start:.0f}s", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("domain", choices=("alfworld", "webshop"))
    parser.add_argument("inputs", type=Path)
    parser.add_argument("repo", type=Path)
    parser.add_argument("url")
    parser.add_argument("base", type=Path)
    parser.add_argument("adapter", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--batch", type=int, default=36)
    parser.add_argument("--tail", type=int, default=0, help="Evaluate the last N cases in deterministic run order")
    args = parser.parse_args()
    if args.batch < 1:
        parser.error("--batch must be positive")
    run(args)
