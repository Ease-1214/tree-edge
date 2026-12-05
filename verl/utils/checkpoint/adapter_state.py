"""Per-rank LoRA optimizer, scheduler and complete RNG continuation state."""
from pathlib import Path
import random
import numpy as np
import torch


def save_adapter_training_state(path, optimizer, scheduler):
    data = dict(
        optimizer=optimizer.state_dict(),
        scheduler=scheduler.state_dict() if scheduler else None,
        torch_rng=torch.get_rng_state(),
        cuda_rng=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
        numpy_rng=np.random.get_state(),
        python_rng=random.getstate(),
    )
    temporary = Path(str(path) + ".tmp")
    torch.save(data, temporary)
    temporary.replace(path)


def _remap_flat_fsdp_optimizer_state_dict(saved_opt_sd, optimizer):
    """Remap FSDP 1D FlatParameter AdamW state dict onto unsharded 2D LoRA params.

    FSDP (NO_SHARD, use_orig_params=False) registers each LoRA linear as a 1D
    FlatParameter in exact module traversal order, so optimizer['state'] holds
    one 1D entry per trainable LoRA weight. This maps each entry 1-to-1 onto
    the target optimizer's trainable parameters, failing closed if count or any
    single parameter numel mismatches.
    """
    saved_pgs = saved_opt_sd.get("param_groups") or []
    target_pgs = optimizer.param_groups
    if len(saved_pgs) != 1 or len(target_pgs) != 1:
        raise ValueError(f"Expected 1 param_group for FSDP->FlatLoRA remap, got {len(saved_pgs)} vs {len(target_pgs)}")

    target_params = list(target_pgs[0]["params"])
    trainable_slots = [(idx, p) for idx, p in enumerate(target_params) if p.requires_grad]
    saved_state = saved_opt_sd.get("state") or {}
    saved_keys = sorted(saved_state.keys())
    if len(saved_keys) != len(trainable_slots):
        raise ValueError(
            f"FSDP->FlatLoRA optimizer state count mismatch: saved={len(saved_keys)} vs trainable={len(trainable_slots)}"
        )

    new_state = {}
    for s_key, (t_idx, t_param) in zip(saved_keys, trainable_slots):
        src = saved_state[s_key]
        dst = {}
        for field, val in src.items():
            if torch.is_tensor(val) and val.ndim == 1 and val.numel() == t_param.numel():
                dst[field] = val.reshape(t_param.shape).clone()
            elif torch.is_tensor(val) and val.ndim > 0 and val.shape != t_param.shape:
                raise ValueError(
                    f"FSDP->FlatLoRA shape mismatch at slot {t_idx} (saved key {s_key}, field {field}): "
                    f"saved={tuple(val.shape)} vs target={tuple(t_param.shape)}"
                )
            else:
                dst[field] = val.clone() if torch.is_tensor(val) else val
        new_state[t_idx] = dst

    new_pg = {k: v for k, v in saved_pgs[0].items() if k != "params"}
    new_pg["params"] = list(range(len(target_params)))
    return {"state": new_state, "param_groups": [new_pg]}


def load_adapter_training_state(path, optimizer, scheduler):
    if not Path(path).exists():
        return False
    data = torch.load(path, map_location="cpu", weights_only=False)
    opt_sd = data["optimizer"]
    try:
        optimizer.load_state_dict(opt_sd)
    except ValueError as err:
        # Handle FSDP(NO_SHARD, 1D FlatParameter) -> NoShardLoraReplica(2D raw LoRA) resume seamlessly.
        remapped = _remap_flat_fsdp_optimizer_state_dict(opt_sd, optimizer)
        optimizer.load_state_dict(remapped)
        print(
            f"[adapter_state] Remapped FSDP 1D FlatParameter optimizer state "
            f"({len(remapped['state'])} trainable LoRA tensors) onto flat 2D LoRA params cleanly (orig: {err})",
            flush=True,
        )
    if scheduler and data["scheduler"] is not None:
        scheduler.load_state_dict(data["scheduler"])
    torch.set_rng_state(data["torch_rng"])
    if data["cuda_rng"] is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(data["cuda_rng"])
    np.random.set_state(data["numpy_rng"])
    random.setstate(data["python_rng"])
    return True


def raise_checkpoint_errors(local_error):
    """Make every rank reject an incomplete checkpoint before advertising success."""
    errors = [local_error]
    if torch.distributed.is_initialized():
        errors = [None] * torch.distributed.get_world_size()
        torch.distributed.all_gather_object(errors, local_error)
    failures = [error for error in errors if error is not None]
    if failures:
        raise RuntimeError("Checkpoint save incomplete: " + " | ".join(failures))
