"""Run with torchrun --standalone --nproc-per-node=2, CPU and Gloo."""
from types import SimpleNamespace
from pathlib import Path
import sys

import torch
import torch.distributed as dist
from omegaconf import OmegaConf

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from verl import DataProto
import verl.workers.actor.dp_actor as module
import verl.utils.debug.performance as perf
from agent_system.tree.dedup import weighted_node_policy_loss
from agent_system.tree.loss import tree_topk_loss
from verl.trainer.ppo.core_algos import kl_penalty


def run(component, micro):
    actor = object.__new__(module.DataParallelPPOActor)
    actor._fsdp_sync_optional_forwards = True
    actor.use_fused_kernels = actor.use_ulysses_sp = False
    actor.config = OmegaConf.create(dict(
        ppo_epochs=1, ppo_mini_batch_size=4, ppo_micro_batch_size_per_gpu=micro,
        use_dynamic_bsz=False, policy_loss=dict(loss_mode="vanilla"),
        edge_distillation=dict(enable=True, coef=.2, path_tier=2, top_k=2, token_selection="teacher_topk"),
        success_sft=dict(enable=True, coef=.05), use_kl_loss=True, kl_loss_coef=.001,
        kl_loss_type="low_var_kl", entropy_coeff=0., clip_ratio=.2,
        clip_ratio_low=None, clip_ratio_high=None, loss_agg_mode="token-mean"))
    model = actor.actor_module = torch.nn.Linear(1, 4, bias=False)
    model.weight.data.copy_(torch.tensor([[.1], [.3], [-.4], [.2]]))
    actor.actor_optimizer = torch.optim.SGD(model.parameters(), lr=.1)

    def scores(x):
        return model(x[:, :1].float())[:, None, :].expand(-1, 3, -1)

    def forward(micro_batch, temperature, token_selection_top_k=None, token_selection_ids=None, **kw):
        z = scores(micro_batch["input_ids"])
        ids = token_selection_ids
        if token_selection_top_k and ids is None:
            ids = z.topk(token_selection_top_k).indices
        actor._last_selected_lse = z.logsumexp(-1)
        selected = None if ids is None else z.gather(-1, ids)
        actor._last_selected_mass = None if ids is None else z.softmax(-1).gather(-1, ids).sum(-1)
        return None, z.log_softmax(-1)[:, :, 1], selected, ids

    actor._forward_micro_batch = forward
    grad = []
    def step():
        g = model.weight.grad.detach().clone()
        dist.all_reduce(g)
        grad.append(g / dist.get_world_size())
        actor._optimizer_steps_this_update += 1
        return g.norm()
    actor._optimizer_step = step
    x = torch.arange(1, 9)[:, None].expand(-1, 5).clone()
    mask = torch.ones_like(x)
    mask[::2, -2:] = 0
    pad = torch.arange(8) == 7
    response = torch.ones(8, 3, dtype=torch.long)
    t = dict(input_ids=x, attention_mask=mask, position_ids=mask,
             responses=response, old_log_probs=torch.full((8, 3), -1.2),
             advantages=torch.ones(8, 3), ref_log_prob=torch.full((8, 3), -1.7),
             is_padding_copy=pad, kd_canonical=~pad, kd_path_has_T=torch.arange(8)%2==0,
             edge_distill_weight=torch.tensor([1., .4, 0., 0., 0., 0., 0., 1.]),
             sft_weight=torch.tensor([.5, 1., 0., 0., 0., 0., 0., 1.]),
             sft_response_mask=response.clone(), dedup_mini=torch.zeros(8,dtype=torch.long),
             dedup_mini_weight=torch.full((8,), 16.), w_tok=torch.arange(1, 9).float(),
             positive_adv_count=torch.ones(8), negative_adv_count=torch.ones(8),
             A_pos=torch.ones(8), A_neg=torch.full((8,), -.2))
    t["sft_response_mask"][1,-1] = 0
    for prefix, inp in [("edge_teacher", x+3), ("kd_student", x+2), ("sft_student", x.clone())]:
        for key, value in [("input_ids",inp), ("attention_mask", mask), ("position_ids",mask)]:
            t[prefix+"_"+key] = value
    t["sft_student_input_ids"][0] += 1
    if component != "joint":
        if component != "PG":
            t["A_pos"].zero_()
            t["A_neg"].zero_()
        if component != "KL":
            actor.config.kl_loss_coef = 0.
        if component != "KD":
            t["edge_distill_weight"].zero_()
        if component != "SFT":
            t["sft_weight"].zero_()
    m = mask[:,-3:] * (~pad[:,None])
    z = scores(x)
    lp = z.log_softmax(-1)[:,:,1]
    pg = weighted_node_policy_loss(t["old_log_probs"], lp, t["A_pos"], t["A_neg"], m, t["w_tok"])
    wm = m*t["w_tok"][:,None]
    kl = (wm*kl_penalty(lp, t["ref_log_prob"], "low_var_kl")).sum()/wm.sum()
    teacher = scores(x+3).detach()
    ids = teacher.topk(2).indices
    student = scores(torch.where(t["kd_path_has_T"][:,None], x+2, x))
    kd = tree_topk_loss(student.gather(-1,ids), teacher.gather(-1,ids), m, t["edge_distill_weight"], wm,
                        student_lse=student.logsumexp(-1), teacher_lse=teacher.logsumexp(-1))[0]
    sm = m*t["sft_weight"][:,None]*t["sft_response_mask"]
    sft = -(scores(t["sft_student_input_ids"]).log_softmax(-1)[:,:,1]*sm).sum()/sm.sum().clamp_min(1e-6)
    expected, = torch.autograd.grad(pg+actor.config.kl_loss_coef*kl+.2*kd+.05*sft, model.weight)
    local = slice(4*dist.get_rank(),4*(dist.get_rank()+1))
    actor.update_policy(DataProto.from_dict(tensors={k:v[local].clone() for k,v in t.items()},meta_info={"temperature":1.}))
    torch.testing.assert_close(grad[0], expected, atol=2e-7, rtol=2e-5)
    if dist.get_rank()==0:
        print(component, micro, "max_abs", (grad[0]-expected).abs().max().item(), flush=True)


if __name__=="__main__":
    dist.init_process_group("gloo")
    perf._get_current_mem_info=lambda: (0,0,0,0)
    module.get_torch_device=lambda: SimpleNamespace(current_device=lambda:"cpu")
    for component in ["PG","KL","KD","SFT","joint"]:
        for micro in [1,2,4]:
            run(component,micro)
    dist.destroy_process_group()
