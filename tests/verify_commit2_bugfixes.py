"""Reproducible Commit 2 deterministic bugfix verification suite (local CPU)."""
import ast
import importlib.util
import json
import pathlib
import sys
import types
from copy import deepcopy
from types import SimpleNamespace

ROOT = pathlib.Path(__file__).resolve().parents[1]
EMP_DATA = ROOT.parent / "v32_audit_empirical" / "data"
AUDIT_OUT = ROOT.parent.parent / "outputs" / "v32_full_audit_notes" / "evidence"

sys.path.insert(0, str(ROOT))
env_pkg = types.ModuleType("agent_system.environments")
env_pkg.__path__ = [str(ROOT / "agent_system" / "environments")]
sys.modules.setdefault("agent_system.environments", env_pkg)
_verl_stub = types.ModuleType("verl")
_verl_stub.DataProto = object
sys.modules.setdefault("verl", _verl_stub)

from agent_system.tree import core
from agent_system.tree.reflector_selection_v3 import (
    _stratified_random_bucket_select,
    select_window_reflector_contrasts,
)
from agent_system.memory.experience_memory import ExperienceMemory
from agent_system.memory.experience_updater import ExperienceUpdater
from agent_system.memory.alfworld_reflector_v3 import postprocess_alfworld_v3_experiences
from agent_system.memory.webshop_reflector_v3 import postprocess_webshop_v3_experiences


def verify_1_alfworld_eviction_uses_configured_threshold():
    # Confirm training.py no longer contains max(float(neg_thresh), -0.005)
    t_src = (ROOT / "agent_system/tree/training.py").read_text("utf-8")
    assert "-0.005" not in t_src.split("def write_new_experiences")[0], "Unexpected -0.005 override in training.py merge_window!"

    cp = EMP_DATA / "A" / "checkpoints"
    card = next(
        x for x in json.loads((cp / "experience_bank_step20.json").read_text("utf-8"))["step_experiences"]
        if x["experience_id"] == "step_000005"
    )
    neg_thresh = -0.05  # configured threshold in run_alfworld_phase_tree_1.5b.sh
    evidence = core.QuestionEvidence()
    bank = ExperienceMemory(load_initial_experiences=False, retrieval_mode="template")
    bank.experiences["step_experiences"] = [deepcopy(card)]
    trace = []
    for step in (25, 30, 35):
        evidence.merge_window(
            bank.experiences,
            step,
            beta=0.15,
            management_interval_steps=5,
            negative_utility_threshold=float(neg_thresh),
            ema_min_full_samples=10,
        )
        item = bank.experiences["step_experiences"][0]
        removed = bank.evict_excess_experiences(
            step,
            protect_recent_steps=10,
            min_exposures=10,
            utility_threshold=-0.05,
            negative_windows=4,
            eviction_logic="or",
        )["removed"]
        trace.append({
            "step": step,
            "utility": item["utility"],
            "streak": item["evidence"]["consecutive_negative_windows"],
            "removed": [r["experience_id"] for r in removed],
        })
    assert all(not r["removed"] for r in trace) and trace[-1]["streak"] == 1
    return {"card_id": "step_000005", "initial_utility": card["utility"], "trace_under_configured_-0.05": trace}


def verify_2_webshop_preserves_step_type():
    raw_records = json.loads((AUDIT_OUT / "M2_postprocess.json").read_text("utf-8"))["records"]
    w_example = next(r for r in raw_records if r["domain"] == "W" and r["step"] == 10 and r["input"].get("task_type") == "search_results")
    w10 = json.loads((EMP_DATA / "W/checkpoints/reflector_submitted_step10.json").read_text("utf-8"))["edge_examples"]
    up = ExperienceUpdater.__new__(ExperienceUpdater)
    trials = []
    for trig in ("The search returns zero results.", "The initial search returns zero results."):
        test_card = {
            **w_example["input"],
            "trigger": trig,
            "recommended_action": "Use search[revised keywords] after the empty results page.",
        }
        parsed = up._parse_experiences_response(json.dumps([test_card]))
        res = postprocess_webshop_v3_experiences(parsed, w10)[0]
        trials.append({
            "trigger": trig,
            "input_type": test_card["experience_type"],
            "output_type": res["experience_type"],
            "output_scope": res["task_type"],
        })
    assert [t["output_type"] for t in trials] == ["step", "step"], f"Expected both ['step', 'step'], got {trials}"
    assert [t["output_scope"] for t in trials] == ["search_results", "search_results"]
    return {"trials": trials}


def verify_3_d4_bucket_selection_and_post_slice_counts():
    # Verify exact 3-stage progression requested by Codex:
    # (a) old hardcoded cursors & taken_per_bucket -> KeyError: 4
    # (b) fixing ONLY cursors -> STILL KeyError: 4 on taken_per_bucket
    # (c) current Commit 2 code (both initialized from depth_keys) -> selects [4]
    src = (ROOT / "agent_system/tree/reflector_selection_v3.py").read_text("utf-8")
    d4_cand = [{"fork_depth": 4, "fork_id": "f4", "question_key": ("w", "q4"), "uid": "u4"}]
    opts = dict(k=9, per_bucket=3, seed=0, dedup_across_depths=True, preserve_depth_buckets=True)

    def _run_variant(c_line: str, t_line: str):
        mod_src = src.replace(
            "    cursors = {b: 0 for b in depth_keys}\n    taken_per_bucket = {b: 0 for b in depth_keys}",
            f"    {c_line}\n    {t_line}",
            1,
        )
        ns = {}
        exec(compile(mod_src, "reflector_selection_variant", "exec"), ns)
        try:
            picked, _ = ns["_stratified_random_bucket_select"](deepcopy(d4_cand), **opts)
            return {"picked_depths": [x["fork_depth"] for x in picked]}
        except KeyError as ex:
            return {"KeyError": str(ex)}

    old_both = _run_variant("cursors = {1: 0, 2: 0, 3: 0}", "taken_per_bucket = {1: 0, 2: 0, 3: 0}")
    only_cursors = _run_variant("cursors = {b: 0 for b in depth_keys}", "taken_per_bucket = {1: 0, 2: 0, 3: 0}")
    picked_fixed, _ = _stratified_random_bucket_select(deepcopy(d4_cand), **opts)
    fixed_both = {"picked_depths": [x["fork_depth"] for x in picked_fixed]}
    assert old_both == {"KeyError": "4"}
    assert only_cursors == {"KeyError": "4"}
    assert fixed_both == {"picked_depths": [4]}

    # Also check natural_phase_buckets round-robin within k=9:
    # (i) 3 per depth across D1..D4 (12 total, k=9) -> D4 gets 2 slots (3/2/2/2), not 0!
    synth_12 = [
        {
            "fork_id": f"f_{d}_{i}",
            "fork_depth": d,
            "data_source": f"ds_{i}",
            "task": f"goal_{d}_{i}",
            "left_action": f"<action>click[a_{d}_{i}]</action>",
            "right_action": f"<action>click[b_{d}_{i}]</action>",
            "left_subtree_rate": 0.0,
            "right_subtree_rate": 1.0,
            "contrast_source": "positive_rescue",
        }
        for d in (1, 2, 3, 4)
        for i in range(3)
    ]
    diag_12 = {}
    out_12 = select_window_reflector_contrasts(
        synth_12, k=9, per_bucket=3, seed=0, include_positive_rescues=True, natural_phase_buckets=True, diagnostics=diag_12
    )
    by_d_12 = {d: sum(1 for x in out_12 if x["fork_depth"] == d) for d in (1, 2, 3, 4)}
    assert len(out_12) == 9 and by_d_12[4] == 2 and sum(diag_12["selected_by_source"].values()) == 9

    # (ii) Low-frequency D4 (only 1 D4 item: 3/3/3/1 = 10 total, k=9) -> D4 gets ONLY 1 slot (never padded!)
    synth_low_d4 = [x for x in synth_12 if not (x["fork_depth"] == 4 and not x["fork_id"].endswith("_0"))]
    out_low_d4 = select_window_reflector_contrasts(
        synth_low_d4, k=9, per_bucket=3, seed=0, include_positive_rescues=True, natural_phase_buckets=True
    )
    by_d_low = {d: sum(1 for x in out_low_d4 if x["fork_depth"] == d) for d in (1, 2, 3, 4)}
    assert len(out_low_d4) == 9 and by_d_low[4] == 1

    # (iii) Real S30 window (7 items) with k=3 stress test -> selected_by_source sums to 3 (not 7!)
    s30_real = json.loads((AUDIT_OUT / "M4_quota_real_window.json").read_text("utf-8"))
    w30_cands = json.loads((EMP_DATA / "W/checkpoints/reflector_submitted_step30.json").read_text("utf-8"))["edge_examples"]
    diag_k3 = {}
    out_k3 = select_window_reflector_contrasts(
        w30_cands, k=3, per_bucket=3, seed=30, include_positive_rescues=True, natural_phase_buckets=True, diagnostics=diag_k3
    )
    assert len(out_k3) == 3 and sum(diag_k3["selected_by_source"].values()) == 3

    return {
        "helper_3way_d4_check": {
            "unpatched_both": old_both,
            "only_cursors_patched": only_cursors,
            "both_patched_commit2": fixed_both,
        },
        "round_robin_4x3_under_k9": by_d_12,
        "round_robin_low_freq_d4_3_3_3_1_under_k9": by_d_low,
        "s30_k3_delivered_vs_counted": {
            "delivered_len": len(out_k3),
            "selected_by_source": diag_k3["selected_by_source"],
        },
    }


def verify_4_provenance_and_12_vs_10_display_boundary():
    # (a) All 32 historical cards across A (9), W (18), Q (5) still pass 32/32
    raw_records = json.loads((AUDIT_OUT / "M2_postprocess.json").read_text("utf-8"))["records"]
    up = ExperienceUpdater.__new__(ExperienceUpdater)
    hist_kept = {"A": 0, "W": 0, "Q": 0}
    out_of_bounds_rejected = {}

    for dom in ("A", "W", "Q"):
        dom_recs = [r for r in raw_records if r["domain"] == dom]
        for r in dom_recs:
            win = json.loads((EMP_DATA / dom / "checkpoints" / f"reflector_submitted_step{r['step']}.json").read_text("utf-8"))["edge_examples"]
            parsed = up._parse_experiences_response(json.dumps([r["input"]]))
            if dom == "A":
                res = postprocess_alfworld_v3_experiences(parsed, win)
            elif dom == "W":
                res = postprocess_webshop_v3_experiences(parsed, win)
            else:
                res = up._postprocess_search_experiences(parsed, win)
            assert len(res) == 1 and res[0]["evidence"]["source_traj_uids"], f"Historical card failed: {dom} step {r['step']}"
            hist_kept[dom] += 1

        # Out-of-bounds citation test on S5 card #1
        s5_rec = next(r for r in dom_recs if r["step"] == 5)
        s5_win = json.loads((EMP_DATA / dom / "checkpoints" / "reflector_submitted_step5.json").read_text("utf-8"))["edge_examples"]
        bad_card = {**deepcopy(s5_rec["input"]), "source_examples": [len(s5_win) + 5]}
        parsed_bad = up._parse_experiences_response(json.dumps([bad_card]))
        rej_log = []
        if dom == "A":
            res_bad = postprocess_alfworld_v3_experiences(parsed_bad, s5_win, rejected_out=rej_log)
        elif dom == "W":
            res_bad = postprocess_webshop_v3_experiences(parsed_bad, s5_win, rejected_out=rej_log)
        else:
            up.last_rejected_proposals = rej_log
            res_bad = up._postprocess_search_experiences(parsed_bad, s5_win)
        assert len(res_bad) == 0 and len(rej_log) == 1
        out_of_bounds_rejected[dom] = {"kept": len(res_bad), "reason": rej_log[0]["reason"]}

    assert hist_kept == {"A": 9, "W": 18, "Q": 5}

    # (b) 12-input / 10-displayed WebShop stress test via ExperienceUpdater.analyze_failures + normal 9-input #9 test
    w5 = json.loads((EMP_DATA / "W/checkpoints/reflector_submitted_step5.json").read_text("utf-8"))["edge_examples"]
    w10 = json.loads((EMP_DATA / "W/checkpoints/reflector_submitted_step10.json").read_text("utf-8"))["edge_examples"]
    stress_12 = (w5 + w10)[:12]
    assert len(stress_12) == 12

    def _stub_analyze(trajs, cited_idx: int):
        u = ExperienceUpdater.__new__(ExperienceUpdater)
        u.model = "stub"
        u.token_limit_param = "max_tokens"
        u.max_completion_tokens = 1024
        u.max_new_experiences_per_update = 4
        u.max_new_task_experiences = 2
        u.max_new_step_experiences = 2
        u._audit_request_count = 0
        u.update_history = []
        payload = json.dumps({
            "experiences": [{
                "action": "add",
                "replaces_id": None,
                "experience_type": "step",
                "task_type": "item_page",
                "trigger": "Required size button is unselected on the item page",
                "recommended_action": "Click the matching size option before clicking buy now.",
                "avoid_action": "",
                "retrieval_text": "item page with unselected size option",
                "source_examples": [cited_idx],
            }]
        })
        u._completion_with_deadline = lambda kwargs: SimpleNamespace(
            choices=[SimpleNamespace(finish_reason="stop", message=SimpleNamespace(content=payload))]
        )
        out = u.analyze_failures(
            failed_trajectories=trajs,
            current_experiences={"metadata": {"env": "webshop"}, "task_experiences": [], "step_experiences": []},
            current_step=15,
        )
        return {
            "input_len": len(trajs),
            "displayed_len": len(u.last_displayed_trajectories),
            "num_failures_analyzed": u.update_history[-1]["num_failures_analyzed"],
            "cited": cited_idx,
            "accepted_count": len(out),
            "rejected_reasons": [r["reason"] for r in u.last_rejected_proposals],
            "source_traj_uids": out[0]["evidence"]["source_traj_uids"] if out else [],
        }

    cite_11 = _stub_analyze(stress_12, 11)
    cite_12 = _stub_analyze(stress_12, 12)
    cite_9_in_9 = _stub_analyze(stress_12[:9], 9)
    assert cite_11["accepted_count"] == 0 and cite_11["num_failures_analyzed"] == 10
    assert cite_12["accepted_count"] == 0 and cite_12["num_failures_analyzed"] == 10
    assert cite_9_in_9["accepted_count"] == 1 and cite_9_in_9["num_failures_analyzed"] == 9 and cite_9_in_9["source_traj_uids"]

    return {
        "historical_32_cards_kept": hist_kept,
        "s5_out_of_bounds_rejected": out_of_bounds_rejected,
        "stress_12_cite_11": cite_11,
        "stress_12_cite_12": cite_12,
        "normal_9_cite_9": cite_9_in_9,
    }


if __name__ == "__main__":
    report = {
        "1_alfworld_eviction_threshold": verify_1_alfworld_eviction_uses_configured_threshold(),
        "2_webshop_step_type_preserved": verify_2_webshop_preserves_step_type(),
        "3_d4_selection_and_counts": verify_3_d4_bucket_selection_and_post_slice_counts(),
        "4_provenance_and_display_list": verify_4_provenance_and_12_vs_10_display_boundary(),
    }
    print(json.dumps(report, indent=2, ensure_ascii=False))
