#!/usr/bin/env python3
"""Render audit tables for a verified set of data and ratings."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
import json
from pathlib import Path
from statistics import mean

from review_experiences import CRITERIA, FLAGS, stats
from run_experiment import HERE, plan, read_jsonl


def pct(n, d):
    return f"{n}/{d} ({100*n/d:.1f}%)" if d else "—"


def counts(row):
    return f'{row["final_counts"].get("task", 0)}/{row["final_counts"].get("step", 0)}'


def table(header, rows):
    body = [header, ["---"] * len(header), *rows]
    return "\n".join("| " + " | ".join(map(str, r)) + " |" for r in body) + "\n"


def render(out):
    config = json.loads((out / "experiment_config.json").read_text())
    inputs = read_jsonl(out / "inputs.jsonl")
    raw = read_jsonl(out / "raw_responses.jsonl")
    gen = read_jsonl(out / "generated_experiences.jsonl")
    evaluation = read_jsonl(out / "evaluation.jsonl")
    runs = plan(config, inputs)
    intended = {r["run_id"] for r in runs}
    assert {r["run_id"] for r in raw} == {r["run_id"] for r in gen}
    assert len(raw) == len(gen) == len({r["run_id"] for r in raw})
    assert all(r["completed"] for r in raw)
    finished = {r["run_id"] for r in raw}
    if not finished <= intended:
        raise ValueError("Unexpected API runs")
    for r in gen:
        n = Counter(x["experience_type"] for x in r["final_experiences"])
        assert all(n[k] <= config["output_cap"][k] for k in n)

    groups = list(stats(raw, gen, evaluation))
    print(f"执行完成 {len(finished)} / {len(intended)} 个独立 API 重复。")
    print()
    print("## 输出、解析与域后处理")
    print()
    print(table(("任务", "组别", "调用", "API 失败", "严格 JSON 失败", "候选解析失败", "域拒绝",
                 "预算拒绝", "最终 Task/Step", "输入 tokens 范围"),
                [[x["domain"], x["comparison"], x["calls"], x["api_errors"],
                  pct(x["literal_json_failures"], x["responses"]), pct(x["schema_failures"], x["responses"]),
                  pct(x["rejections"].get("domain_postprocessing", 0), x["postprocessing_denominator"]),
                  x["rejections"].get("output_cap", 0), counts(x),
                  "–".join(map(str, x["prompt_tokens_range"])) if x["prompt_tokens_range"] else "—"]
                 for x in groups]))

    for key, label in (("all_recoverable_quality", "原始可辨识条目"),
                       ("final_quality", "通过后处理与预算限制的条目")):
        print(f"## {label}评分与问题比例")
        print()
        print(table(("任务", "组别", "条目", "证据忠实", "可执行", "泛化", "分类", "信息增益",
                     "错误", "重复", "无依据", "事后泄露"),
                    [[x["domain"], x["comparison"], q["n"],
                      *(f'{q["means"][c]:.2f}' if q["n"] else "—" for c in CRITERIA),
                      *(pct(q[f], q["n"]) for f in FLAGS)]
                     for x in groups for q in [x[key]]]))

    windows = defaultdict(list)
    for row in gen:
        finals = [x for x in evaluation
                  if x["run_id"] == row["run_id"] and x["final_experience_id"]]
        for group in row["comparisons"]:
            windows[(row["window"], group)].extend(finals)
    print("## A/B 分窗口的最终经验")
    print()
    print("五项评分等权取均分。各组独立统计最终条目，空输出以 — 表示。")
    print()
    print(table(("窗口", "A 条数", "B 条数", "A 均分", "B 均分", "B−A"),
                [[x["window"], len(a), len(b),
                  f"{mean(a):.2f}" if a else "—", f"{mean(b):.2f}" if b else "—",
                  f"{mean(b)-mean(a):+.2f}" if a and b else "—"]
                 for x in inputs
                 for a, b in [[
                     [mean(it["ratings"][c]["score"] for c in CRITERIA)
                      for it in windows[x["window"], k]] for k in ("AB:A", "AB:B")]]]))
    print("## 按输入预算分窗口的最终经验")
    print()
    print(table(("窗口", "2 条上限", "3 条上限", "4 条上限"),
                [[x["window"], *[
                    f"{len(group)} / {mean(mean(it['ratings'][c]['score'] for c in CRITERIA) for it in group):.2f}" if group else "0 / —"
                    for group in [windows[x["window"], f"quantity:{cap}"] for cap in (2, 3, 4)]]]
                 for x in inputs if x["quantity_source_indices"]]))


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--dir", type=Path, default=HERE)
    args = parser.parse_args()
    render(args.dir)


if __name__ == "__main__":
    main()
