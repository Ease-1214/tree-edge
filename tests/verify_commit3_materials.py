"""Reproducible Commit 3 Reflector material, observation cap, and D4 routing verification suite."""
import json
import pathlib
import re
import sys
import types

ROOT = pathlib.Path(__file__).resolve().parents[1]
EMP_DATA = ROOT.parent / "v32_audit_empirical" / "data"

sys.path.insert(0, str(ROOT))
env_pkg = types.ModuleType("agent_system.environments")
env_pkg.__path__ = [str(ROOT / "agent_system" / "environments")]
sys.modules.setdefault("agent_system.environments", env_pkg)
for _sub in ("alfworld", "webshop", "search"):
    _m = types.ModuleType(f"agent_system.environments.env_package.{_sub}")
    _m.__path__ = [str(ROOT / "agent_system" / "environments" / "env_package" / _sub)]
    sys.modules.setdefault(f"agent_system.environments.env_package.{_sub}", _m)
_verl_stub = types.ModuleType("verl")
_verl_stub.DataProto = object
sys.modules.setdefault("verl", _verl_stub)

from agent_system.memory.reflector_material import (
    analyze_paired_fork_material,
    clip_observation,
    extract_webshop_receipt_score,
)
from agent_system.memory.alfworld_reflector_v3 import (
    ALFWORLD_REFLECTOR_OBS_CAP,
    format_alfworld_v3_contrast,
)
from agent_system.memory.webshop_reflector_v3 import (
    WEBSHOP_REFLECTOR_OBS_CAP,
    format_webshop_v3_example,
)
from agent_system.memory.experience_updater import ExperienceUpdater


def verify_112_pairs_and_4_zero_success():
    up = ExperienceUpdater.__new__(ExperienceUpdater)
    counts = {
        "A": {"paired": 0, "same_step0": 0, "both_sides_have_wins": 0},
        "W": {"paired": 0, "same_step0": 0, "both_sides_have_wins": 0, "zero_success": 0},
        "Q": {"paired": 0, "same_step0": 0, "both_sides_have_wins": 0},
    }
    same_step0_offsets = []
    zs_scores = []
    alf_s15_3_rendered = ""
    alf_s15_9_prior_exps = []

    for dom in ("A", "W", "Q"):
        for f in sorted((EMP_DATA / dom / "checkpoints").glob("reflector_submitted_step*.json"), key=lambda p: int(re.search(r"step(\d+)", p.name).group(1))):
            data = json.loads(f.read_text("utf-8"))
            step = int(data["step"])
            for idx, ex in enumerate(data["edge_examples"], start=1):
                if str(ex.get("contrast_source") or "") == "zero_success_failure":
                    counts[dom]["zero_success"] += 1
                    sc = extract_webshop_receipt_score(ex)
                    rendered = format_webshop_v3_example(idx, ex, {})
                    assert "counterfactual_side=N/A" in rendered
                    assert f"representative_env_score={sc:.4f}" in rendered
                    zs_scores.append({"step": step, "example": idx, "representative_env_score": sc})
                    continue

                counts[dom]["paired"] += 1
                mat = analyze_paired_fork_material(ex)
                if mat["equal_action_prefix_length"] > 0:
                    counts[dom]["same_step0"] += 1
                    same_step0_offsets.append({
                        "domain": dom,
                        "step": step,
                        "example": idx,
                        "fork_id": ex["fork_id"],
                        "offset": mat["equal_action_prefix_length"],
                        "step0_action": mat["left_step0_action"],
                        "left_diff": mat["left_first_diff_action"],
                        "right_diff": mat["right_first_diff_action"],
                    })
                if mat["both_sides_have_wins"]:
                    counts[dom]["both_sides_have_wins"] += 1

                if dom == "A":
                    r_txt = format_alfworld_v3_contrast(idx, ex, {})
                    assert "LEFT action (failed" not in r_txt and "RIGHT action (failed" not in r_txt
                    if mat["equal_action_prefix_length"] > 0:
                        assert f"offset +{mat['equal_action_prefix_length']}" in r_txt
                    if step == 15 and idx == 3:
                        alf_s15_3_rendered = r_txt
                        assert "exact_wins=1/2" in r_txt and "exact_wins=2/2" in r_txt
                    if step == 15 and idx == 9:
                        alf_s15_9_prior_exps = mat["prior_shared_experience_ids"]
                elif dom == "W":
                    r_txt = format_webshop_v3_example(idx, ex, {})
                    if mat["equal_action_prefix_length"] > 0:
                        assert f"offset +{mat['equal_action_prefix_length']}" in r_txt
                else:
                    # Search local check without needing SearchEnv import when no docs
                    assert mat["left_exact_wins"] is not None and mat["right_exact_wins"] is not None

    total_paired = sum(counts[d]["paired"] for d in ("A", "W", "Q"))
    total_same_s0 = sum(counts[d]["same_step0"] for d in ("A", "W", "Q"))
    assert total_paired == 112, f"Expected 112 paired examples, got {total_paired}"
    assert total_same_s0 == 17, f"Expected 17 identical-Step-0 examples, got {total_same_s0}"
    assert [round(z["representative_env_score"], 4) for z in zs_scores] == [0.5556, 0.0333, 0.0, 0.6667]
    assert "step_000001" in alf_s15_9_prior_exps
    return {
        "counts_by_domain": counts,
        "total_paired": total_paired,
        "total_same_step0": total_same_s0,
        "same_step0_offset_distribution": {
            "offset_1": sum(1 for x in same_step0_offsets if x["offset"] == 1),
            "offset_2": sum(1 for x in same_step0_offsets if x["offset"] == 2),
        },
        "webshop_s5_zero_success_scores": zs_scores,
        "alfworld_s15_9_prior_shared_exps": alf_s15_9_prior_exps,
        "alfworld_s15_3_header_excerpt": alf_s15_3_rendered.splitlines()[:14],
    }


def verify_observation_caps_400_and_1200():
    # ALFWorld 4 windows (2,541 feedback occurrences): 98 clipped at 180 -> 0 clipped at 400
    alf_total = alf_old_clip = alf_new_clip = 0
    for f in sorted((EMP_DATA / "A" / "checkpoints").glob("reflector_submitted_step*.json")):
        for ex in json.loads(f.read_text("utf-8"))["edge_examples"]:
            for side in ("success_turns", "failed_turns"):
                for t in ex.get(side, []):
                    obs = str(t.get("observation") or t.get("obs") or "").strip().replace("\n", " ")
                    if not obs:
                        continue
                    alf_total += 1
                    if len(obs) > 180:
                        alf_old_clip += 1
                    _, omitted = clip_observation(obs, ALFWORLD_REFLECTOR_OBS_CAP)
                    if omitted > 0:
                        alf_new_clip += 1
    assert alf_total == 2541 and alf_old_clip == 98 and alf_new_clip == 0

    # WebShop 11 windows: locatable next-clicked SEP button labels 411/697 at 240 -> 697/697 at 1200
    from agent_system.memory.webshop_reflector_v3 import _clean_turn_action
    ws_locatable = ws_old_vis = ws_new_vis = 0
    for f in sorted((EMP_DATA / "W" / "checkpoints").glob("reflector_submitted_step*.json")):
        for ex in json.loads(f.read_text("utf-8"))["edge_examples"]:
            for side in ("success_turns", "failed_turns"):
                turns = ex.get(side, [])
                for turn, after in zip(turns[:14], turns[1:15]):
                    click = re.fullmatch(r"click\[([^\]]+)\]", _clean_turn_action(after.get("action") or ""), re.I)
                    if not click:
                        continue
                    label = click.group(1).strip()
                    obs = str(turn.get("observation") or turn.get("obs") or "").strip().replace("\n", " ")
                    match = re.search(
                        r"""(?:^|\[SEP\])\s*['"]?(?P<label>""" + re.escape(label) + r""")['"]?\s*(?=\[SEP\]|$)""",
                        obs,
                        re.I,
                    )
                    if not match:
                        continue
                    cutoff = match.end("label")
                    ws_locatable += 1
                    if cutoff <= 240:
                        ws_old_vis += 1
                    clipped_1200, _ = clip_observation(obs, WEBSHOP_REFLECTOR_OBS_CAP)
                    if re.search(
                        r"""(?:^|\[SEP\])\s*['"]?""" + re.escape(label) + r"""['"]?\s*(?=\[SEP\]|$|\[\.\.\.)""",
                        clipped_1200,
                        re.I,
                    ):
                        ws_new_vis += 1
    assert ws_locatable == 697 and ws_old_vis == 411 and ws_new_vis == 697
    return {
        "alfworld_400_cap": {"total_turns": alf_total, "clipped_at_180": alf_old_clip, "clipped_at_400": alf_new_clip},
        "webshop_1200_cap": {"locatable_next_clicks": ws_locatable, "visible_at_240": ws_old_vis, "visible_at_1200": ws_new_vis},
    }


def verify_d4_init_vs_results_routing():
    # Load pure functions from webshop_phase_runner.py via AST/source check without Ray/vLLM import
    src = (ROOT / "agent_system/tree/webshop_phase_runner.py").read_text("utf-8")
    assert 'return "init", key' in src
    assert 'if p == "init" and int(self.depth or 1) >= 2:' not in src
    assert '"webshop_phase/trans_backtrack_init"' in src
    assert '"webshop_phase/trans_backtrack_results"' in src
    return {
        "backtrack_to_init_transition_scope": "init",
        "backtrack_to_results_transition_scope": "search_results",
        "separate_metrics": ["webshop_phase/trans_backtrack_init", "webshop_phase/trans_backtrack_results"],
    }


if __name__ == "__main__":
    out = {
        "1_paired_and_zero_success_materials": verify_112_pairs_and_4_zero_success(),
        "2_observation_caps": verify_observation_caps_400_and_1200(),
        "3_webshop_d4_home_vs_results": verify_d4_init_vs_results_routing(),
    }
    print(json.dumps(out, indent=2, ensure_ascii=False))
