"""Compute paired effects, resampling historical forks and keeping repeats together."""

import argparse
from collections import Counter
import json
from pathlib import Path
import random
from statistics import mean

from applicability import conflicts
from replay import records


ARMS = ("plain", "original", "revised")
CONTRASTS = (("original", "plain"), ("revised", "plain"), ("revised", "original"))


def subject_metrics(row):
    turns = row["trajectory"]
    return {
        "final_success": float(row["final_success"]),
        "raw_score": row["raw_score"],
        "steps": row["steps"],
        "phase_completed": float(row["phase_completed"]),
        "phase_steps_if_completed": row["phase_steps"],
        "invalid_action_rate": mean(not turn["action_admissible"] for turn in turns),
        "format_compliance": mean(turn["format_compliant"] for turn in turns),
        "projection_valid_rate": mean(turn["projection_valid"] for turn in turns),
    }


def estimate(subset, key, settings):
    def avg(frames):
        values = [metrics[key] for metrics in frames if metrics[key] is not None]
        return mean(values) if values else None

    summaries = [{arm: avg([repeat[arm] for repeat in repeats]) for arm in ARMS} for repeats in subset]
    arms = {arm: ([row[arm] for row in summaries if row[arm] is not None]) for arm in ARMS}
    effects = {}
    for a, b in CONTRASTS:
        differences = [row[a] - row[b] for row in summaries if row[a] is not None and row[b] is not None]
        if not differences:
            continue
        rng = random.Random(settings["selection_seed"])
        samples = sorted(mean(rng.choices(differences, k=len(differences)))
                         for _ in range(settings["bootstrap_repeats"]))
        effects[f"{a}-{b}"] = {
            "difference": mean(differences), "paired_forks": len(differences),
            "ci95": [samples[int((len(samples) - 1) * q)] for q in (0.025, 0.975)],
        }
    return {"means": {arm: mean(values) if values else None for arm, values in arms.items()},
            "n": {arm: len(values) for arm, values in arms.items()}, "paired": effects}


def report_domain(domain, input_path, results_path, settings, restore_path=None):
    inputs = records(input_path)
    runs = {}
    with results_path.open(encoding="utf-8") as file:
        for line in file:
            row = json.loads(line)
            key = row["id"], row["arm"], row["repeat"]
            if key in runs:
                raise ValueError(f"{domain}: duplicate run {key}")
            runs[key] = subject_metrics(row)
    expected = {(row["id"], arm, repeat) for row in inputs for arm in ARMS
                for repeat in range(settings["repeats"])}
    if not runs.keys() <= expected:
        raise ValueError(f"{domain}: unexpected runs")
    missing = expected - runs.keys()
    if missing:
        raise ValueError(f"{domain}: {len(missing)} episodes missing")
    labels = {"all": inputs}
    for case in inputs:
        labels.setdefault(case["historical"]["label"], []).append(case)
    flagged = {}
    if restore_path is not None:
        states = {row["id"]: row for row in records(restore_path) if row["passed"]}
        flagged = {case["id"]: hits for case in inputs if (hits := conflicts(case, states[case["id"]]))}
        if flagged:
            labels["explicit_applicability_conflict"] = [case for case in inputs if case["id"] in flagged]
    fields = ["final_success", "steps", "invalid_action_rate", "format_compliance", "projection_valid_rate"]
    fields.extend(["phase_completed", "phase_steps_if_completed"] if domain == "alfworld" else ["raw_score"])

    def success_patterns(cases):
        counts = Counter()
        for case in cases:
            for repeat in range(settings["repeats"]):
                pattern = tuple(bool(runs[(case["id"], arm, repeat)]["final_success"]) for arm in ARMS)
                counts["".join("1" if won else "0" for won in pattern)] += 1
        return dict(sorted(counts.items()))

    return {
        "forks": len(inputs), "episodes": len(runs),
        "cohort_depth": dict(Counter(str(case["depth"]) for case in inputs)),
        "cohort_era": dict(Counter(str(case["era"]) for case in inputs)),
        "applicability_evidence": flagged,
        "groups": {
            label: {
                "n_forks": len(cases),
                "success_patterns_plain_original_revised": success_patterns(cases),
                "metrics": {
                    key: estimate([
                        [{arm: runs[(case["id"], arm, repeat)] for arm in ARMS}
                         for repeat in range(settings["repeats"])] for case in cases
                    ], key, settings)
                    for key in fields
                },
            } for label, cases in labels.items()
        },
    }


def markdown(report):
    lines = [
        "# Tree-EDGE C 批次 Actor 指导语实验",
        "",
        "每个历史分叉使用三个 Actor 条件与配对种子。历史分组取归档左右子树的终局成功率差，"
        "表示历史证据。新版效果使用本轮原生环境结果估计。",
        "",
        "各率先在每条轨迹内计算，然后按分叉和重复平均。95% 区间按分叉做配对 bootstrap。"
        "阶段步数只统计完成该阶段的轨迹，样本量随条件变化。",
        "",
        "明确适用性冲突组依据经验的显式前提、恢复观测、动作前缀和当前可用动作筛出。"
        "该筛查仅覆盖规则能确定的冲突，分析为探索性。",
        "",
    ]
    names = {
        "final_success": "终局成功率", "raw_score": "原始得分", "steps": "剩余执行步数",
        "phase_completed": "当前阶段完成率", "phase_steps_if_completed": "当前阶段步数（已完成）",
        "invalid_action_rate": "无效动作比例", "format_compliance": "输出格式合规率",
        "projection_valid_rate": "原生动作解析通过率",
    }
    for domain, result in report.items():
        lines.extend([f"## {domain} · {result['forks']} 个分叉 · {result['episodes']} 条轨迹", ""])
        for label, group in result["groups"].items():
            lines.extend([f"### {label} · {group['n_forks']} 个分叉", "",
                          "| 指标 | Plain | Original | Revised | Revised − Original（95% 区间） |",
                          "|---|---:|---:|---:|---:|"])
            for key, metric in group["metrics"].items():
                def fmt(value):
                    return "—" if value is None else f"{value:.3f}"

                contrast = metric["paired"].get("revised-original")
                delta = (f"{fmt(contrast['difference'])} [{fmt(contrast['ci95'][0])}, "
                         f"{fmt(contrast['ci95'][1])}]") if contrast else "—"
                cols = [fmt(metric["means"][arm]) for arm in ARMS]
                lines.append("| " + " | ".join([names[key], *cols, delta]) + " |")
            patterns = group["success_patterns_plain_original_revised"]
            lines.extend(["",
                          f"配对终局中，Plain 成功且 Original 失败时，Revised 恢复成功 "
                          f"{patterns.get('101', 0)}/{patterns.get('101', 0) + patterns.get('100', 0)}。"
                          f"Plain 失败且 Original 成功时，Revised 保留成功 "
                          f"{patterns.get('011', 0)}/{patterns.get('011', 0) + patterns.get('010', 0)}。",
                          ""])
    lines.extend([
        "## 判断口径", "",
        "有害组的 Revised − Original 衡量是否减轻历史有害经验的干扰。"
        "有益组同时查看 Revised − Plain 与 Revised − Original，衡量是否保留相对无新增经验的指导效果。",
        "完整配对区间与各有效样本数见统计 JSON。当前分层是针对性抽样，"
        "整体均值对应这批分叉的构成。应用决策需结合两域分层效果和区间。",
    ])
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("output", type=Path)
    cli.add_argument("--domain", nargs=3, action="append", metavar=("DOMAIN", "INPUTS", "RESULTS"),
                     required=True)
    args = cli.parse_args()
    settings = json.loads(Path(__file__).with_name("config.json").read_text())
    combined = {name: report_domain(name, Path(source), Path(results), settings)
                for name, source, results in args.domain}
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "statistics.json").write_text(json.dumps(combined, indent=2), encoding="utf-8")
    (args.output / "REPORT.md").write_text(markdown(combined), encoding="utf-8")
