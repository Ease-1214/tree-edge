"""Reproducible Commit 1 unification verification script (local CPU + optional PyTorch/pytest)."""
import importlib.util
import json
import pathlib
import sys
import types
from types import SimpleNamespace

ROOT = pathlib.Path(__file__).resolve().parents[1]
EMP_DATA = ROOT.parent / "v32_audit_empirical" / "data"


def load_file_module(path: pathlib.Path, mod_name: str):
    spec = importlib.util.spec_from_file_location(mod_name, str(path))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    return mod


sys.path.insert(0, str(ROOT))
env_pkg = types.ModuleType("agent_system.environments")
env_pkg.__path__ = [str(ROOT / "agent_system" / "environments")]
sys.modules.setdefault("agent_system.environments", env_pkg)

from agent_system.tree import core
from agent_system.memory.experience_memory import ExperienceMemory

alfworld_projection = load_file_module(
    ROOT / "agent_system/environments/env_package/alfworld/projection.py",
    "alf_proj_leaf",
).alfworld_projection
webshop_projection = load_file_module(
    ROOT / "agent_system/environments/env_package/webshop/projection.py",
    "ws_proj_leaf",
).webshop_projection
search_projection = load_file_module(
    ROOT / "agent_system/environments/env_package/search/projection.py",
    "search_proj_leaf",
).search_projection


def verify_sft_59_steps():
    folder = EMP_DATA / "M5_W" / "tree-private"
    max_err = 0.0
    for step in range(1, 60):
        records = json.loads((folder / f"webshop-trajs-step{step}.json").read_text("utf-8"))
        structure = json.loads((folder / f"structure-step{step}.json").read_text("utf-8"))
        model = core.TreeRollout(
            sft_difficulty_weighting=True,
            sft_length_normalize=True,
            sft_reward_threshold=0.999,
        )
        tree_lids = set()
        for rec in records:
            turns = rec["turns"]
            path = tuple(t["node_id"] for t in turns)
            model.leaves.append(core.Leaf(rec["uid"], rec["leaf_id"], path, rec["reward"], "", rec["source"]))
            if rec["source"] == "tree":
                tree_lids.add(rec["leaf_id"])
            for t in turns:
                model.nodes[t["node_id"]] = SimpleNamespace(valid=bool(t["valid"]), fork_id="", source=rec["source"])
        rows = model.expanded_rows()
        tot = sum(r["sft_weight"] for r in rows)
        tree_w = sum(r["sft_weight"] for r in rows if r["leaf_id"] in tree_lids)
        share = (tree_w / tot) if tot > 0 else 0.0
        logged = float(structure["metrics"]["sft/tree_weight_share"])
        err = abs(share - logged)
        assert err < 1e-10, f"Step {step} mismatch: {share} vs {logged}"
        max_err = max(max_err, err)
    return {"steps_checked": 59, "max_abs_error": max_err, "tolerance": 1e-10}


def verify_projections_and_snapshots():
    _, vals_a = alfworld_projection(
        ["<think>ok</think><action>look</action>", "</think><think><action>look</action>", "<think>ok</think></action><action>"],
        [["look"], ["look"], ["look"]],
    )
    assert list(vals_a) == [1, 0, 0]
    _, vals_w = webshop_projection(
        ["<think>ok</think><action>click[buy now]</action>", "</think><think><action>click[buy now]</action>", "<think>ok</think></action><action>"],
    )
    assert list(vals_w) == [1, 0, 0]
    _, vals_s = search_projection(
        ["<think>t</think><search>q</search>", "<think>t</think><answer>a</answer>", "no tags"]
    )
    assert list(vals_s) == [1, 1, 0]

    loaded_counts = {}
    cand_jsons = list((ROOT / "memory_data").rglob("*.json")) if (ROOT / "memory_data").exists() else []
    if (EMP_DATA / "banks").exists():
        cand_jsons.extend((EMP_DATA / "banks").rglob("*.json"))
    for p in sorted(cand_jsons):
        try:
            raw = json.loads(p.read_text("utf-8"))
        except Exception:
            continue
        if not isinstance(raw, dict) or not ("task_experiences" in raw or "step_experiences" in raw):
            continue
        mem = ExperienceMemory(
            retrieval_mode="template",
            experiences_json_path=str(p),
            load_initial_experiences=True,
        )
        loaded_counts[p.name] = {
            "task": len(mem.experiences.get("task_experiences", [])),
            "step": len(mem.experiences.get("step_experiences", [])),
        }
    return {
        "alfworld_projection_valids": [int(x) for x in vals_a],
        "webshop_projection_valids": [int(x) for x in vals_w],
        "search_projection_valids": [int(x) for x in vals_s],
        "loaded_bank_snapshots": loaded_counts,
    }


def verify_kd_if_torch_available():
    try:
        import torch
        from agent_system.tree.loss import tree_topk_loss
    except ImportError:
        return {"torch_available_in_this_env": False}
    torch.manual_seed(7)
    B, T, V, K = 3, 5, 8, 3
    s_logits = torch.randn(B, T, V, dtype=torch.float32, requires_grad=True)
    t_logits = torch.randn(B, T, V, dtype=torch.float32)
    topk_idx = t_logits.topk(K, dim=-1).indices
    t_sel = t_logits.gather(-1, topk_idx)
    s_lse = torch.logsumexp(s_logits, dim=-1)
    t_lse = torch.logsumexp(t_logits, dim=-1)
    mask = torch.tensor([[1, 1, 1, 0, 0], [1, 1, 0, 0, 0], [1, 1, 1, 1, 0]], dtype=torch.float32)
    w_unit = torch.tensor([1.0, 0.0, 1.0], dtype=torch.float32)
    loss_u, kl_u, _ = tree_topk_loss(s_logits.gather(-1, topk_idx), t_sel, mask, w_unit, mask, student_lse=s_lse, teacher_lse=t_lse, kl_clip=2.0)
    active = mask * (w_unit > 0).unsqueeze(-1)
    kl_scale = (2.0 / kl_u.detach().clamp_min(1e-8)).clamp(max=1.0)
    q_loss = (kl_u * kl_scale * active * w_unit.unsqueeze(-1)).sum() / active.sum().clamp_min(1)
    unit_diff = float((loss_u - q_loss).abs().item())
    assert unit_diff < 1e-6

    s1 = s_logits.detach().clone().requires_grad_(True)
    w_phase = torch.tensor([0.5, 0.5, 0.25], dtype=torch.float32)
    loss_p1, _, _ = tree_topk_loss(s1.gather(-1, topk_idx), t_sel, mask, w_phase, mask, student_lse=torch.logsumexp(s1, dim=-1), teacher_lse=t_lse, kl_clip=2.0)
    loss_p1.backward()
    g1 = s1.grad.detach().clone()

    s2 = s_logits.detach().clone().requires_grad_(True)
    loss_p2, _, _ = tree_topk_loss(s2.gather(-1, topk_idx), t_sel, mask, w_phase * 0.2, mask, student_lse=torch.logsumexp(s2, dim=-1), teacher_lse=t_lse, kl_clip=2.0)
    loss_p2.backward()
    g2 = s2.grad.detach().clone()
    assert float((loss_p1 - loss_p2).abs().item()) < 1e-6
    assert float((g1 - g2).abs().max().item()) < 1e-6
    return {
        "torch_available_in_this_env": True,
        "search_unit_weight_loss_diff": unit_diff,
        "phase_nonunit_weighted_loss": float(loss_p1.item()),
        "phase_global_scale_loss_diff": float((loss_p1 - loss_p2).abs().item()),
        "phase_global_scale_max_grad_diff": float((g1 - g2).abs().max().item()),
    }


if __name__ == "__main__":
    summary = {
        "sft_59_steps": verify_sft_59_steps(),
        "projections_and_snapshots": verify_projections_and_snapshots(),
        "kd_loss_check": verify_kd_if_torch_available(),
    }
    print(json.dumps(summary, indent=2, ensure_ascii=False))
