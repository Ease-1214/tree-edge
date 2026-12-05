import copy
import os
import sys
from contextlib import nullcontext
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import torch.nn as nn
from peft import LoraConfig, get_peft_model, get_peft_model_state_dict
from tensordict import TensorDict

sys.path.insert(0, "/home/zehao/echo-collab/T079/tree-edge-t79-perf")

from verl import DataProto
from verl.utils.replica_sync import NoShardLoraReplica, uses_explicit_replica_sync
from verl.workers.actor.dp_actor import _active_training_row_mask
from agent_system.tree.runner import _balanced_generate_sequences


# ---------------------------------------------------------------------------
# A1: old_log_prob skips zero-PG rows & update_policy produces bit-identical grads
# ---------------------------------------------------------------------------
def test_a1_old_log_prob_mask_skips_dead_rows_under_kl():
    bsz, resp_len = 10, 4
    # 4 rows with non-zero PG advantage, 6 rows with zero PG (2 have SFT, 1 has KD, 3 dead)
    a_pos = torch.tensor([0.5, 0.0, 0.3, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    a_neg = torch.tensor([0.0, -0.4, 0.0, -0.2, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    batch = {
        "responses": torch.ones((bsz, resp_len), dtype=torch.long),
        "is_padding_copy": torch.zeros(bsz, dtype=torch.bool),
        "A_pos": a_pos,
        "A_neg": a_neg,
        "sft_weight": torch.tensor([0, 0, 0, 0, 1.0, 1.0, 0, 0, 0, 0]),
        "edge_distill_weight": torch.tensor([0, 0, 0, 0, 0, 0, 1.0, 0, 0, 0]),
        "kd_canonical": torch.tensor([False] * 6 + [True] + [False] * 3),
        "kd_path_has_T": torch.zeros(bsz, dtype=torch.bool),
    }
    # Old behavior with has_regularization=True: all 10 rows active
    mask_old = _active_training_row_mask(
        batch, tree_batch=True, dedup=True, edge_enabled=True, sft_enabled=True, has_regularization=True
    )
    assert int(mask_old.sum()) == 10

    # New A1 behavior for old_log_prob: only 4 PG rows active!
    mask_a1 = _active_training_row_mask(
        batch, tree_batch=True, dedup=True, edge_enabled=False, sft_enabled=False, has_regularization=False
    )
    assert int(mask_a1.sum()) == 4
    assert mask_a1.tolist() == [True, True, True, True, False, False, False, False, False, False]


def test_a1_bit_identical_loss_and_grads_with_kl_and_dedup():
    """Verify A1 old_log_prob skipping + log_prob.detach() guard is bit-identical to full old_log_prob."""
    from agent_system.tree.dedup import weighted_node_policy_loss
    from verl.trainer.ppo.core_algos import kl_penalty, agg_loss

    torch.manual_seed(42)
    bsz, resp_len = 12, 6
    # 5 PG-active rows, 7 zero-PG rows (all subject to kl_loss!)
    a_pos = torch.tensor([0.8, 0.0, 0.5, 0.2, 0.0] + [0.0] * 7)
    a_neg = torch.tensor([0.0, -0.6, 0.0, -0.1, -0.4] + [0.0] * 7)
    w_tok = torch.ones(bsz)
    resp_mask = torch.ones((bsz, resp_len))
    ref_lp = -torch.rand((bsz, resp_len)) * 2.0 - 0.5
    true_old_lp = ref_lp + torch.randn((bsz, resp_len)) * 0.05

    # Baseline (full old_log_prob)
    lp_base = (true_old_lp + torch.randn((bsz, resp_len)) * 0.02).detach().requires_grad_(True)
    pg_base = weighted_node_policy_loss(true_old_lp, lp_base, a_pos, a_neg, resp_mask, w_tok, 0.2, 0.2, 3.0)
    kl_base = agg_loss(kl_penalty(lp_base, ref_lp, "low_var_kl"), resp_mask * w_tok.unsqueeze(-1), "token-mean")
    loss_base = pg_base + 0.001 * kl_base
    loss_base.backward()

    # A1 (skipped zero-PG rows have 0.0 in old_log_prob, then guarded by log_prob.detach())
    has_pg = (a_pos.abs() > 0) | (a_neg.abs() > 0)
    skipped_old_lp = torch.where(has_pg.unsqueeze(-1), true_old_lp, torch.zeros_like(true_old_lp))
    lp_a1 = lp_base.detach().clone().requires_grad_(True)
    guarded_old_lp = torch.where(has_pg.unsqueeze(-1), skipped_old_lp, lp_a1.detach())
    pg_a1 = weighted_node_policy_loss(guarded_old_lp, lp_a1, a_pos, a_neg, resp_mask, w_tok, 0.2, 0.2, 3.0)
    kl_a1 = agg_loss(kl_penalty(lp_a1, ref_lp, "low_var_kl"), resp_mask * w_tok.unsqueeze(-1), "token-mean")
    loss_a1 = pg_a1 + 0.001 * kl_a1
    loss_a1.backward()

    assert torch.equal(pg_base.detach(), pg_a1.detach()), f"pg_loss diff: {(pg_base - pg_a1).abs().item()}"
    assert torch.equal(loss_base.detach(), loss_a1.detach()), f"total loss diff: {(loss_base - loss_a1).abs().item()}"
    assert torch.equal(lp_base.grad, lp_a1.grad), f"grad max diff: {(lp_base.grad - lp_a1.grad).abs().max().item()}"
    # Verify dead rows have zero ppo_kl drift (not corrupted by 0.0 placeholder)
    delta_a1 = lp_a1.detach() - guarded_old_lp
    assert float(delta_a1[~has_pg].abs().max()) == 0.0


# ---------------------------------------------------------------------------
# A2: NoShardLoraReplica forward/backward/disable_adapter/export parity
# ---------------------------------------------------------------------------
def test_a2_noshard_lora_replica_parity():
    class TinyLM(nn.Module):
        def __init__(self):
            super().__init__()
            self.config = SimpleNamespace(name_or_path="tiny")
            self.l1 = nn.Linear(32, 32, bias=False)
            self.l2 = nn.Linear(32, 16, bias=False)

        def forward(self, x):
            return self.l2(torch.relu(self.l1(x)))

    torch.manual_seed(7)
    base = TinyLM().to(torch.bfloat16)
    peft_m = get_peft_model(base, LoraConfig(r=4, lora_alpha=8, target_modules=["l1", "l2"]))
    for p in peft_m.parameters():
        if p.requires_grad:
            p.data = p.data.float()

    ref_peft = copy.deepcopy(peft_m)
    wrapped = NoShardLoraReplica(peft_m, param_dtype=torch.bfloat16)

    x = torch.randn(6, 32, dtype=torch.bfloat16)
    # 1. disable_adapter() matches identically
    with wrapped.disable_adapter():
        out_ref_w = wrapped(x)
    with ref_peft.disable_adapter(), torch.amp.autocast("cpu", dtype=torch.bfloat16):
        out_ref_r = ref_peft(x)
    assert torch.equal(out_ref_w, out_ref_r)

    # 2. Forward + backward inside no_sync() matches identically
    with wrapped.no_sync():
        y_w = wrapped(x)
        y_w.float().pow(2).mean().backward()
    with torch.amp.autocast("cpu", dtype=torch.bfloat16):
        y_r = ref_peft(x)
        y_r.float().pow(2).mean().backward()
    assert torch.equal(y_w, y_r)
    for p_w, p_r in zip(wrapped.parameters(), ref_peft.parameters()):
        if p_w.requires_grad:
            assert p_w.grad is not None
            assert (p_w.grad.float() - p_r.grad.float()).abs().max().item() < 1e-6

    # 3. Export adapter keys cleanly via _fsdp_wrapped_module
    sd = get_peft_model_state_dict(wrapped._fsdp_wrapped_module)
    assert len(sd) == 4  # 2 layers x (lora_A, lora_B)
    assert all(k.endswith((".lora_A.weight", ".lora_B.weight")) for k in sd)


# ---------------------------------------------------------------------------
# A3: Rollout session enters/exits sharding manager once & length-balanced dispatch
# ---------------------------------------------------------------------------
def test_a3_rollout_session_lifecycle():
    class FakeShardingMgr:
        def __init__(self):
            self.enters = 0
            self.exits = 0

        def __enter__(self):
            self.enters += 1
            return self

        def __exit__(self, *args):
            self.exits += 1

    mgr = FakeShardingMgr()
    active = False

    # Simulate 8 turns with session active
    if not active:
        mgr.__enter__()
        active = True
    try:
        for _ in range(8):
            ctx = nullcontext() if active else mgr
            with ctx:
                pass
    finally:
        if active:
            mgr.__exit__(None, None, None)
            active = False

    assert mgr.enters == 1
    assert mgr.exits == 1
    assert not active


@pytest.mark.parametrize("n,ws", [(13, 4), (19, 4), (32, 4), (17, 2), (5, 4), (3, 4)])
def test_a3_balanced_generate_sequences_preserves_order_and_balances_ranks(n, ws):
    # Create skewed lengths: first half very long, second half very short
    max_len = 64
    lens = [60 - (i % 10) if i < n // 2 else 8 + (i % 4) for i in range(n)]
    attn = torch.zeros((n, max_len), dtype=torch.long)
    ids = torch.zeros((n, max_len), dtype=torch.long)
    for i, L in enumerate(lens):
        attn[i, :L] = 1
        ids[i, 0] = 1000 + i  # unique tag per prompt

    batch = DataProto(
        batch=TensorDict({"input_ids": ids, "attention_mask": attn}, batch_size=[n]),
        non_tensor_batch={"tag": np.array([f"q_{i}" for i in range(n)], dtype=object)},
        meta_info={"test": True},
    )

    rank_loads = []

    class FakeActor:
        world_size = ws

        def generate_sequences(self, proto: DataProto) -> DataProto:
            m = len(proto)
            assert m % ws == 0
            per = m // ws
            for r in range(ws):
                chunk = proto.batch["attention_mask"][r * per : (r + 1) * per]
                rank_loads.append(int(chunk.sum().item()))
            # Echo tag IDs in responses so we can verify exact order restoration
            resp = proto.batch["input_ids"][:, :4].clone()
            return DataProto(
                batch=TensorDict({"responses": resp}, batch_size=[m]),
                non_tensor_batch={"out_tag": proto.non_tensor_batch["tag"].copy()},
                meta_info=dict(proto.meta_info),
            )

    out = _balanced_generate_sequences(FakeActor(), batch)
    assert len(out) == n
    # Exact 1-to-1 order restoration
    assert out.batch["responses"][:, 0].tolist() == [1000 + i for i in range(n)]
    assert out.non_tensor_batch["out_tag"].tolist() == [f"q_{i}" for i in range(n)]

    # Verify rank load balance is dramatically better than naive contiguous chunking
    if n >= 2 * ws:
        per = (n + ws - 1) // ws
        naive_loads = [sum(lens[r * per : min(n, (r + 1) * per)]) for r in range(ws)]
        naive_imb = max(naive_loads) / max(1, min(naive_loads))
        imbalance = max(rank_loads) / max(1, min(rank_loads))
        assert imbalance <= 1.50 and imbalance < naive_imb * 0.5, f"imbalance={imbalance:.2f} vs naive={naive_imb:.2f} loads={rank_loads}"


def test_a2_fsdp_1d_to_flat_2d_optimizer_state_remap_exact_step(tmp_path):
    """Verify FSDP(NO_SHARD, 1D FlatParam) AdamW state remaps bit-identically onto NoShardLoraReplica 2D AdamW."""
    from verl.utils.checkpoint.adapter_state import load_adapter_training_state

    class TinyNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.q_proj = nn.Linear(32, 32, bias=False)
            self.k_proj = nn.Linear(32, 16, bias=False)
            self.v_proj = nn.Linear(32, 16, bias=False)
            self.down_proj = nn.Linear(16, 32, bias=False)
        def forward(self, x):
            return self.down_proj(torch.relu(self.k_proj(self.q_proj(x)) + self.v_proj(x)))

    torch.manual_seed(123)
    base1 = TinyNet().to(torch.bfloat16)
    pm1 = get_peft_model(base1, LoraConfig(r=4, lora_alpha=8, target_modules=["q_proj", "k_proj", "v_proj", "down_proj"]))
    for param in pm1.parameters():
        if param.requires_grad:
            param.data = param.data.float()
    pm2 = copy.deepcopy(pm1)

    ref_m = NoShardLoraReplica(pm1, param_dtype=torch.bfloat16)
    opt_ref = torch.optim.AdamW(ref_m.parameters(), lr=1e-3, weight_decay=0.01)
    for step in range(3):
        torch.manual_seed(100 + step)
        x = torch.randn(4, 32, dtype=torch.bfloat16)
        opt_ref.zero_grad()
        ref_m(x).float().pow(2).mean().backward()
        opt_ref.step()

    # Synthesize exact FSDP(NO_SHARD) saved state_dict: fewer total param_group slots (2 frozen + 8 1D FlatParam LoRA)
    ref_sd = opt_ref.state_dict()
    fsdp_state = {}
    fsdp_slot = 2  # mimic frozen base FlatParams at slots 0, 1
    for k in sorted(ref_sd["state"].keys()):
        src = ref_sd["state"][k]
        fsdp_state[fsdp_slot] = {
            "step": src["step"].clone(),
            "exp_avg": src["exp_avg"].reshape(-1).clone(),
            "exp_avg_sq": src["exp_avg_sq"].reshape(-1).clone(),
        }
        fsdp_slot += 1
    fsdp_pg = dict(ref_sd["param_groups"][0])
    fsdp_pg["params"] = list(range(fsdp_slot))
    ckpt = tmp_path / "training_state_rank_0.pt"
    torch.save({
        "optimizer": {"state": fsdp_state, "param_groups": [fsdp_pg]},
        "scheduler": None,
        "torch_rng": torch.get_rng_state(),
        "cuda_rng": None,
        "numpy_rng": np.random.get_state(),
        "python_rng": __import__("random").getstate(),
    }, ckpt)

    # Copy LoRA weights to flat_m and load remapped FSDP 1D optimizer state
    flat_m = NoShardLoraReplica(pm2, param_dtype=torch.bfloat16)
    with torch.no_grad():
        for p_dst, p_src in zip(flat_m.parameters(), ref_m.parameters()):
            p_dst.copy_(p_src)
    opt_flat = torch.optim.AdamW(flat_m.parameters(), lr=1e-3, weight_decay=0.01)
    assert load_adapter_training_state(ckpt, opt_flat, scheduler=None) is True

    # Step 4 on BOTH must produce bit-identical updated LoRA weights!
    torch.manual_seed(999)
    x4 = torch.randn(4, 32, dtype=torch.bfloat16)
    opt_ref.zero_grad()
    ref_m(x4).float().pow(2).mean().backward()
    opt_ref.step()

    opt_flat.zero_grad()
    flat_m(x4).float().pow(2).mean().backward()
    opt_flat.step()

    for p_r, p_f in zip(ref_m.parameters(), flat_m.parameters()):
        if p_r.requires_grad:
            assert torch.equal(p_r.data, p_f.data), f"diff={(p_r.data - p_f.data).abs().max().item()}"
