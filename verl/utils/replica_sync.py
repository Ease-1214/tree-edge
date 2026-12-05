"""Explicit gradient synchronization for full FSDP replicas with a singleton shard group."""
from contextlib import nullcontext
import hashlib
import torch
import torch.nn as nn
import torch.distributed as dist
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP, ShardingStrategy


class NoShardLoraReplica(nn.Module):
    """Lightweight fsdp_size=1 LoRA wrapper avoiding 392-504 redundant NO_SHARD FSDP units.

    Keeps frozen base weights in bf16 and trainable LoRA master weights in fp32,
    running forward under autocast(param_dtype) while exposing the exact minimal
    surface expected by FSDP-aware callers (_fsdp_wrapped_module, no_sync, disable_adapter).
    """

    def __init__(self, module: nn.Module, *, param_dtype: torch.dtype = torch.bfloat16):
        super().__init__()
        self._fsdp_wrapped_module = module
        self._param_dtype = param_dtype
        # PEFT 0.21.2 _cast_input_dtype casts bf16 activations to fp32 when LoRA weights are fp32,
        # bypassing autocast and allocating huge fp32 activation tensors. Disable it so autocast
        # casts only the small (r, d) LoRA weights inside F.linear.
        for _m in module.modules():
            if hasattr(_m, "cast_input_dtype_enabled"):
                _m.cast_input_dtype_enabled = False
        self._explicit_replica_sync = True
        self.sharding_strategy = ShardingStrategy.NO_SHARD
        self.process_group = None

    @property
    def config(self):
        return self._fsdp_wrapped_module.config

    def no_sync(self):
        return nullcontext()

    def disable_adapter(self):
        return self._fsdp_wrapped_module.disable_adapter()

    def forward(self, *args, **kwargs):
        dev_type = "cuda" if next(self._fsdp_wrapped_module.parameters()).is_cuda else "cpu"
        with torch.amp.autocast(device_type=dev_type, dtype=self._param_dtype):
            return self._fsdp_wrapped_module(*args, **kwargs)


def uses_explicit_replica_sync(module):
    if not dist.is_initialized() or dist.get_world_size() == 1:
        return False
    if getattr(module, "_explicit_replica_sync", False):
        return True
    if not isinstance(module, FSDP):
        return False
    return module.sharding_strategy == ShardingStrategy.NO_SHARD and dist.get_world_size(module.process_group) == 1

def summed_denominators(response_mask, weights, kd_weights, sft_weights=None, sft_response_mask=None, reduce_device=None):
    """One collective per minibatch, including global success-token denominator."""
    totals = [
        (response_mask * weights.unsqueeze(-1)).sum(),
        (response_mask * kd_weights.clamp_min(0).unsqueeze(-1)).sum(),
    ]
    if sft_weights is not None:
        sft_mask = (
            response_mask * sft_response_mask.to(device=response_mask.device, dtype=response_mask.dtype)
            if sft_response_mask is not None
            else response_mask
        )
        totals.append((sft_mask * sft_weights.unsqueeze(-1)).sum())
    values = torch.stack(totals).to(device=reduce_device, dtype=torch.float64)
    dist.all_reduce(values, op=dist.ReduceOp.SUM)
    return values.clamp_min(1e-6)

def average_replica_gradients(module):
    """Missing local gradients contribute zero; a globally unused parameter keeps grad=None."""
    parameters = [p for p in module.parameters() if p.requires_grad]
    if not parameters:
        raise RuntimeError("Explicit replica synchronization found no trainable parameters")
    device = parameters[0].device
    present = torch.tensor([p.grad is not None for p in parameters], device=device, dtype=torch.int32)
    dist.all_reduce(present, op=dist.ReduceOp.SUM)
    active = [p for p, count in zip(parameters, present.tolist()) if count]
    if not active:
        return
    gradients = torch.cat([
        p.grad.detach().reshape(-1).float() if p.grad is not None
        else torch.zeros(p.numel(), device=device, dtype=torch.float32)
        for p in active
    ])
    dist.all_reduce(gradients, op=dist.ReduceOp.SUM)
    gradients.div_(dist.get_world_size())
    offset = 0
    for parameter in active:
        gradient = gradients[offset:offset + parameter.numel()].view_as(parameter)
        # FSDP no_sync retains gradients in its compute dtype (bf16), while
        # master LoRA parameters and Adam moments remain fp32. copy_ alone
        # preserves the wrong grad dtype and makes foreach AdamW fail.
        if parameter.grad is None or parameter.grad.dtype != parameter.dtype:
            parameter.grad = gradient.to(parameter.dtype).clone()
        else:
            parameter.grad.copy_(gradient)
        offset += parameter.numel()

def verify_replica_parameters(module):
    digest = hashlib.sha256()
    for name, parameter in module.named_parameters():
        if parameter.requires_grad:
            digest.update(name.encode())
            digest.update(parameter.detach().contiguous().view(torch.uint8).cpu().numpy().tobytes())
    local = digest.hexdigest()
    hashes = [None] * dist.get_world_size()
    dist.all_gather_object(hashes, local)
    if len(set(hashes)) != 1:
        raise RuntimeError(f"T069 replica parameter hashes differ: {hashes}")
    return local
