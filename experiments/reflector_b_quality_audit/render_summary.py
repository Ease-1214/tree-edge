#!/usr/bin/env python3
"""Validate checkpointed API records and render their execution manifest."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

from review_experiences import stats
from run_experiment import HERE, plan, read_jsonl


def pct(n, d):
    return f"{n}/{d} ({100*n/d:.1f}%)" if d else "—"


def table(header, rows):
    body = [header, ["---"] * len(header), *rows]
    return "\n".join("| " + " | ".join(map(str, r)) + " |" for r in body)


def render(out, required_domains):
    config = json.loads((out / "experiment_config.json").read_text())
    inputs = read_jsonl(out / "inputs.jsonl")
    raw = read_jsonl(out / "raw_responses.jsonl")
    generated = read_jsonl(out / "generated_experiences.jsonl")
    intended = {r["run_id"]: r for r in plan(config, inputs)}
    raw_by_id = {r["run_id"]: r for r in raw}
    by_id = {r["run_id"]: r for r in generated}
    assert raw_by_id.keys() == by_id.keys()
    assert len(raw) == len(generated) == len(raw_by_id)
    assert by_id.keys() <= intended.keys()
    required = {k for k, r in intended.items() if r["domain"] in required_domains}
    assert required <= by_id.keys(), f"Missing {len(required - by_id.keys())} required runs"
    source_versions = defaultdict(set)
    prompts = defaultdict(set)
    for run_id, row in by_id.items():
        response = raw_by_id[run_id]
        assert response["completed"]
        assert all(row[k] == value and response[k] == value for k, value in intended[run_id].items())
        request = response["request"]
        assert request["model"] == config["model"]
        assert request[config["token_limit_param"]] == config["max_completion_tokens"]
        assert len(request["messages"]) == 1 and request["messages"][0]["role"] == "user"
        group = (row["domain"], row["arm"])
        source_versions[group].add(json.dumps(response["source_sha256"], sort_keys=True))
        prompts[(row["window"], row["arm"], tuple(row["indices"]))].add(request["messages"][0]["content"])
        counts = Counter(x["experience_type"] for x in row["final_experiences"])
        assert all(n <= config["output_cap"][k] for k, n in counts.items())
        assert len(row.get("final_parsed_indices") or []) == len(row["final_experiences"])
        if "response" in response:
            envelopes = response["http_responses"]
            assert len(envelopes) == 1 and 200 <= envelopes[0]["status"] < 300
            actual = json.loads(envelopes[0]["body"])
            choices = actual.get("choices") or []
            if choices:
                assert choices[0]["message"].get("content") == row["raw_model_content"]
    assert all(len(values) == 1 for values in source_versions.values())
    assert all(len(values) == 1 for values in prompts.values())

    counts = Counter(r["domain"] for r in raw)
    print("# Reflector B 批次离线实验 · 执行记录")
    print()
    print(f"已保存 {len(raw)}/{len(intended)} 次独立 API 调用。"
          f"ALFWorld {counts['alfworld']}/57 次，WebShop {counts['webshop']}/48 次。"
          "下面只列执行与产物计数。")
    print()
    print("## 调用、解析与产出")
    print()
    groups = list(stats(raw, generated, []))
    print(table(("任务", "组别", "调用", "API 失败", "严格 JSON 失败", "候选解析失败", "域后处理拒绝",
                 "预算拒绝", "最终 Task/Step", "输入 tokens 范围"),
                [[x["domain"], x["comparison"], x["calls"], x["api_errors"],
                  pct(x["literal_json_failures"], x["responses"]),
                  pct(x["schema_failures"], x["responses"]),
                  pct(x["rejections"].get("domain_postprocessing", 0), x["postprocessing_denominator"]),
                  x["rejections"].get("output_cap", 0),
                  f'{x["final_counts"].get("task", 0)}/{x["final_counts"].get("step", 0)}',
                  "–".join(map(str, x["prompt_tokens_range"])) if x["prompt_tokens_range"] else "—"]
                 for x in groups]))
    print()
    print("WebShop 的 4 条组复用 3 个窗口的 B 组各 3 次响应。上表每种分组分别计数，独立调用总数对这些响应去重。")
    print()
    print("## 文件之间的关联")
    print()
    print("在 raw_responses.jsonl 与 generated_experiences.jsonl 用 run_id 对接同一次请求。"
          "在 inputs.jsonl 用 window 找到完整历史输入和银行快照。"
          "响应的 source_examples 从 1 开始，对应运行记录 indices 选出的轨迹顺序。")
    print()
    print("首个 ALFWorld 窗口的先期评分见 evaluation.jsonl，覆盖 6 次调用。后续按任务要求只保存原始及处理数据，经验质量审查留给 ChatGPT。")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dir", type=Path, default=HERE)
    parser.add_argument("--require-domain", action="append", default=[])
    args = parser.parse_args()
    render(args.dir, args.require_domain)


if __name__ == "__main__":
    main()
