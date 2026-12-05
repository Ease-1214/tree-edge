"""Node KD uses an active-token denominator; Actor ensures minibatch-wide scaling."""

import torch


def tree_topk_loss(
    student,
    teacher,
    response_mask,
    weights,
    grpo_mask,
    student_lse=None,
    teacher_lse=None,
    kl_clip=None,
):
    s_f = student.float()
    t_f = teacher.detach().float()
    if student_lse is not None and teacher_lse is not None:
        # Exact (K + 1)-bucket coarse-grained Reverse KL over {v_1..v_K, Rest}:
        # captures both out-of-top-K probability mass mismatch and within-top-K ordering.
        eps = 1e-7
        s_top_lse = torch.logsumexp(s_f, dim=-1, keepdim=True)
        t_top_lse = torch.logsumexp(t_f, dim=-1, keepdim=True)
        s_Z = torch.maximum(student_lse.float().unsqueeze(-1), s_top_lse)
        t_Z = torch.maximum(teacher_lse.detach().float().unsqueeze(-1), t_top_lse)
        log_s = s_f - s_Z
        log_t = t_f - t_Z
        probability = log_s.exp()
        mass_s = probability.sum(dim=-1).clamp(min=0.0, max=1.0 - eps)
        mass_t = log_t.exp().sum(dim=-1).clamp(min=0.0, max=1.0 - eps)
        log_s_rest = torch.log1p(-mass_s)
        log_t_rest = torch.log1p(-mass_t)
        p_s_rest = 1.0 - mass_s
        kl = (probability * (log_s - log_t)).sum(-1) + p_s_rest * (log_s_rest - log_t_rest)
    else:
        log_s = torch.log_softmax(s_f, dim=-1)
        log_t = torch.log_softmax(t_f, dim=-1)
        probability = log_s.exp()
        kl = (probability * (log_s - log_t)).sum(-1)
    active = response_mask * (weights > 0).unsqueeze(-1)
    # Normalize over weighted KD-active tokens (equals unweighted active-token mean when weights == 1.0 on Search;
    # preserves relative per-step weights across multi-step Phase-Tree forks while cancelling uniform global scaling).
    # grpo_mask remains in the signature for existing call sites.
    kl_for_loss = kl
    if kl_clip is not None and float(kl_clip) > 0.0:
        # Smooth per-token gradient-norm rescaling (stop-grad): leaves normal tokens
        # (kl <= kl_clip) 100% exact while capping extreme single-token KL explosions.
        kl_scale = (float(kl_clip) / kl.detach().clamp_min(1e-8)).clamp(max=1.0)
        kl_for_loss = kl * kl_scale
    weighted_active = active * weights.clamp_min(0.0).unsqueeze(-1)
    loss = (kl_for_loss * weighted_active).sum() / weighted_active.sum().clamp_min(1e-6)
    return loss, kl, probability * ((log_s - log_t) - kl.unsqueeze(-1))


def tree_kd_metrics(
    kl,
    mass,
    weights,
    response_mask,
    path_has_T,
    gap,
    topk_gradient,
    topk_ids,
    responses,
    advantages,
):
    metrics = {}
    active = response_mask * (weights > 0).unsqueeze(-1)
    sampled_direction = -(
        topk_gradient.detach() * (topk_ids == responses.unsqueeze(-1))
    ).sum(-1)
    for label, group in [("no_T", ~path_has_T), ("with_T", path_has_T)]:
        mask = active * group.unsqueeze(-1)
        if not bool(mask.sum()):
            continue
        count = mask.sum()
        prefix = "kd/" + label + "/"
        metrics[prefix + "tokens"] = float(mask.sum())
        metrics[prefix + "rows"] = float(((weights > 0) & group).sum())
        for name, value in [
            ("topk_kl", kl.detach()),
            ("student_mass", mass.detach()),
            ("logprob_gap", gap.detach()),
            ("logprob_gap_abs", gap.detach().abs()),
        ]:
            metrics[prefix + name] = float((value * mask).sum() / count)
        metrics[prefix + "mean_weight"] = float(
            (weights.unsqueeze(-1) * mask).sum() / count
        )
        for sign, region in [
            ("positive_adv", advantages > 0),
            ("negative_adv", advantages < 0),
        ]:
            selected = mask * region * (sampled_direction != 0)
            metrics[prefix + sign + "_conflict_proxy"] = float(
                (((sampled_direction * advantages) < 0) * selected).sum()
                / selected.sum().clamp_min(1)
            )
    return metrics
