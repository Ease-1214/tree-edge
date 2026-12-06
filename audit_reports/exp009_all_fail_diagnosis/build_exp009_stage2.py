import json
from pathlib import Path

EXP008_DIR = Path(r"C:\Users\12538\Documents\Codex\2026-11-30\ai-1-2-3-4-5\work\tree-edge-hub\external_reviews\exp008_reflector_material")
EXP009_DIR = Path(r"C:\Users\12538\Documents\Codex\2026-11-30\ai-1-2-3-4-5\work\tree-edge-hub\external_reviews\exp009_all_fail_diagnosis")

exp008_wins = {w["window_id"]: w for w in json.loads((EXP008_DIR / "exp008_inputs.json").read_text(encoding="utf-8"))}
stage1 = json.loads((EXP009_DIR / "exp009_stage1_results.json").read_text(encoding="utf-8"))

# Stage 2 representative windows: webshop_S50 (uid=s46:q10) and alfworld_S10 (uid=s6:q3)
TARGETS = [
    ("webshop_S50", "s46:q10"),
    ("alfworld_S10", "s6:q3"),
]

ALLFAIL_NOTE = (
    "\n\n## Additional All-Fail Diagnostic Case (All Natural & Tree Rollouts Failed)\n"
    "Below is one task instance where every rollout failed (no winning trajectory exists). "
    "You may diagnose why the agent failed and, if a clear, actionable, transferable strategy is supported by the evidence "
    "(respecting what the policy can observe before acting), propose an experience citing `source_examples: [0]`. "
    "Do NOT force a rule if the evidence is insufficient or already covered by Existing Bank.\n\n"
)

jobs = []
for wid, uid in TARGETS:
    w8 = exp008_wins[wid]
    s1 = next(x for x in stage1 if x["uid"] == uid)
    base_prompt = w8["prompt_b"]  # EXP-008 Version B (lossless skeleton + exact-text obs dedup + decoupled Task/Step rules)
    assert "\n## Existing Bank" in base_prompt
    head, bank = base_prompt.split("\n## Existing Bank", 1)
    for method in ("A", "B", "D"):
        af_blk = s1["methods"][method]["formatted_block"]
        full_prompt = head + ALLFAIL_NOTE + af_blk + "\n\n## Existing Bank" + bank
        jobs.append({
            "job_id": f"{wid}_{method}",
            "window_id": wid,
            "domain": w8["domain"],
            "uid": uid,
            "method": method,
            "allfail_leaf_ids": s1["methods"][method]["leaf_ids"],
            "allfail_reason": s1["methods"][method]["reason"],
            "prompt": full_prompt,
        })
        print(f"[PREP] {wid} | {method}: prompt_chars={len(full_prompt)} | allfail_leaves={s1['methods'][method]['leaf_ids']}")

(EXP009_DIR / "exp009_stage2_inputs.json").write_text(json.dumps(jobs, ensure_ascii=False, indent=2), encoding="utf-8")
print(f"Wrote {len(jobs)} Stage 2 jobs -> {EXP009_DIR / 'exp009_stage2_inputs.json'}")
