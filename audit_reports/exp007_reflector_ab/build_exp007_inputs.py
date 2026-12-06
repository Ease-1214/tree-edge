import difflib
import json
import re
from pathlib import Path

SCRATCH = Path(r"C:\Users\12538\.gemini\antigravity\brain\0209ab47-eac5-4828-9ab7-476e694cb493\scratch")
OUT_DIR = Path(r"C:\Users\12538\Documents\Codex\2026-11-30\ai-1-2-3-4-5\work\tree-edge-hub\external_reviews\exp007_reflector_ab")
OUT_DIR.mkdir(parents=True, exist_ok=True)

B_RULE_3 = (
    "3. Extract reusable decision knowledge from any of the provided examples, regardless of where the fork occurs. "
    "Classify each proposed experience by the information needed to determine when it applies, not by the source depth "
    "or the number of actions it covers. task: applicability can be determined from the initial task specification alone. "
    "It may provide a complete plan or a single important task-solving strategy. step: applicability requires a state, "
    "observation, or interaction history encountered during execution. It may guide a single decision or a sequence of "
    "actions within the relevant situation. Choose the appropriate type for each experience and label it with "
    "experience_type. Cite the example(s) that support the rule. Do not invent conditions not supported by the evidence "
    "or require future information to recognize the trigger. Do not produce two versions of the same knowledge merely to "
    "fill both categories. Return fewer or no experiences when there is no useful transferable insight."
)

A_RULE_3 = {
    "webshop": (
        "3. `task` cards MUST cite only `Task Candidates` and give an episode plan from the initial goal "
        "(even if the decisive difference occurs later); `step` cards MUST cite only `Step Candidates` and guide "
        "only the current visible page (ignore purely later-stage differences)."
    ),
    "alfworld": (
        "3. `task` cards MUST cite only `Task Candidates` and give an episode plan from the initial goal "
        "(even if the decisive difference occurs later); `step` cards MUST cite only `Step Candidates` and guide "
        "only the current milestone phase (ignore purely later-stage differences)."
    ),
    "search_qa": (
        "3. `task` cards MUST cite only `Task Candidates` and give an episode plan from the initial goal "
        "(even if the decisive difference occurs later); `step` cards MUST cite only `Step Candidates` and guide "
        "only the current search step (ignore purely later-stage differences)."
    ),
}

HEADER_REPLACEMENTS = {
    "webshop": [
        ("## Task Candidates (Episode-Start Search Forks, Stage D1 / init)", "## Fork Candidates (Episode-Start Search Forks, Stage D1 / init)"),
        ("## Step Candidates (Page-Level Decision Forks, Stages D2-D4)", "## Fork Candidates (Page-Level Decision Forks, Stages D2-D4)"),
        ("[TASK | Stage D", "[Stage D"),
        ("[STEP | Stage D", "[Stage D"),
    ],
    "alfworld": [
        ("## Task Candidates (Episode-Start Forks, root=1)", "## Fork Candidates (Episode-Start Forks, root=1)"),
        ("## Step Candidates (Milestone Entrance Forks, internal>=2)", "## Fork Candidates (Milestone Entrance Forks, internal>=2)"),
        ("[Task Candidate, root=1]", "[root=1]"),
        ("[Step Candidate, ", "["),
    ],
    "search_qa": [
        ("## Task Candidates (Initial Question Forks, root=1)", "## Fork Candidates (Initial Question Forks, root=1)"),
        ("## Step Candidates (Mid-Search Forks, internal>=2)", "## Fork Candidates (Mid-Search Forks, internal>=2)"),
    ],
}


def load_p1_json(fname: str):
    raw = (SCRATCH / fname).read_bytes()
    txt = raw.decode("utf-16") if raw.startswith((b"\xff\xfe", b"\xfe\xff")) else raw.decode("utf-8")
    line = [l for l in txt.splitlines() if l.strip()][-1]
    return json.loads(line)


def build_version_b(domain: str, prompt_a: str) -> str:
    assert A_RULE_3[domain] in prompt_a, f"Missing Rule 3 in {domain}"
    prompt_b = prompt_a.replace(A_RULE_3[domain], B_RULE_3, 1)
    for old, new in HEADER_REPLACEMENTS[domain]:
        prompt_b = prompt_b.replace(old, new)
    # Verify no leftover pool-assignment labels in headers/rules
    assert "Task Candidates" not in prompt_b, f"Leftover Task Candidates in {domain}"
    assert "Step Candidates" not in prompt_b, f"Leftover Step Candidates in {domain}"
    assert "[TASK |" not in prompt_b and "[STEP |" not in prompt_b
    assert "[Task Candidate" not in prompt_b and "[Step Candidate" not in prompt_b
    return prompt_b


def extract_prompt_candidate_indices(domain: str, prompt_a: str):
    if domain == "webshop":
        return [int(m) for m in re.findall(r"^### Candidate #(\d+)\b", prompt_a, flags=re.M)]
    elif domain == "alfworld":
        return [int(m) for m in re.findall(r"^### Example (\d+)\b", prompt_a, flags=re.M)]
    elif domain == "search_qa":
        return [int(m) for m in re.findall(r"^Example (\d+):$", prompt_a, flags=re.M)]
    raise ValueError(domain)


def main():
    sources = [
        ("webshop", "p1_refl_ws.json"),
        ("alfworld", "p1_refl_alf.json"),
        ("search_qa", "p1_refl_sqa.json"),
    ]
    windows = []
    for domain, fname in sources:
        cases = load_p1_json(fname)
        for c in cases:
            step = int(c["step"])
            prompt_a = c["reconstructed_messages"][0]["content"]
            prompt_b = build_version_b(domain, prompt_a)
            shown_ids = extract_prompt_candidate_indices(domain, prompt_a)
            edge_examples = c["edge_examples"]
            assert len(shown_ids) == len(edge_examples), (
                f"{domain} S{step}: shown_ids={shown_ids} vs len(edge_examples)={len(edge_examples)}"
            )
            assert shown_ids == list(range(1, len(edge_examples) + 1)), (
                f"{domain} S{step}: non-contiguous shown_ids={shown_ids}"
            )
            cand_meta = []
            for idx, ex in enumerate(edge_examples, 1):
                cand_meta.append({
                    "index": idx,
                    "fork_depth": int(ex.get("fork_depth", 0)),
                    "task_type": ex.get("task_type", ""),
                    "fork_id": ex.get("fork_id", ""),
                    "task": ex.get("task", ""),
                    "delta": ex.get("delta"),
                    "winner_side": ex.get("winner_side"),
                    "left_action": ex.get("left_action", ""),
                    "right_action": ex.get("right_action", ""),
                })
            win_id = f"{domain}_S{step}"
            is_empty_hist = (domain == "webshop" and step == 40) or (domain == "alfworld" and step == 65)
            windows.append({
                "window_id": win_id,
                "domain": domain,
                "step": step,
                "historical_empty": is_empty_hist,
                "num_candidates": len(edge_examples),
                "candidate_depths": [m["fork_depth"] for m in cand_meta],
                "candidate_meta": cand_meta,
                "existing_bank_count": len(c.get("bank_snapshot_before", [])),
                "prompt_a": prompt_a,
                "prompt_b": prompt_b,
                "edge_examples": edge_examples,
                "bank_snapshot_before": c.get("bank_snapshot_before", []),
            })
            print(
                f"[OK] {win_id:15s} hist_empty={str(is_empty_hist):5s} "
                f"cands={len(edge_examples):2d} depths={windows[-1]['candidate_depths']} "
                f"lenA={len(prompt_a):6d} lenB={len(prompt_b):6d}"
            )

    out_path = OUT_DIR / "exp007_inputs.json"
    out_path.write_text(json.dumps(windows, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nSaved {len(windows)} fixed windows -> {out_path}")

    # Show exact diff on first window of each domain
    for dom in ["webshop", "alfworld", "search_qa"]:
        w = next(x for x in windows if x["domain"] == dom)
        diff = list(difflib.unified_diff(
            w["prompt_a"].splitlines(),
            w["prompt_b"].splitlines(),
            fromfile=f"{dom}_A",
            tofile=f"{dom}_B",
            n=0,
            lineterm="",
        ))
        print(f"\n=== EXACT A->B DIFF ({dom}, {w['window_id']}) ===")
        for ln in diff:
            print(ln)


if __name__ == "__main__":
    main()
