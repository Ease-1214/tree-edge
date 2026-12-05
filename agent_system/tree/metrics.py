"""Collect tree diagnostics from every Actor rank before DataProto keeps rank zero."""

from collections import defaultdict
import math

try:
    import torch.distributed as distributed
except ImportError:  # pragma: no cover - CPU-only / test environments without PyTorch
    distributed = None


def merge_tree_metrics(per_rank):
    combined = defaultdict(list)
    for metrics in per_rank:
        for name, value in metrics.items():
            combined[name].extend(value if isinstance(value, list) else [value])
    global_actor_statistics = all(float(m.get("actor/statistics_global", 0)) == 1 for m in per_rank)
    teacher_rows = sum(combined.get("perf/edge_teacher_rows", []))
    student_rows = sum(combined.get("perf/edge_student_rows", []))
    if global_actor_statistics:
        teacher_rows = per_rank[0].get("perf/edge_teacher_rows", 0)
        student_rows = per_rank[0].get("perf/edge_student_rows", 0)
    combined["perf/edge_teacher_rows"] = teacher_rows
    combined["perf/edge_student_rows"] = student_rows
    combined["perf/edge_teacher_row_fraction"] = teacher_rows / max(1, student_rows)
    for key in ("perf/max_memory_allocated_gb", "perf/max_memory_reserved_gb"):
        if key in combined:
            combined[key] = max(combined[key])
    return dict(combined)


def gather_tree_metrics(metrics):
    if distributed is None:
        raise ImportError("torch.distributed is required for gather_tree_metrics")
    per_rank = [None] * distributed.get_world_size()
    distributed.all_gather_object(per_rank, metrics)
    return merge_tree_metrics(per_rank)


def _scalar(value):
    if isinstance(value, (list, tuple)):
        vals = []
        for item in value:
            try:
                num = float(item)
            except (TypeError, ValueError):
                continue
            if math.isfinite(num):
                vals.append(num)
        return sum(vals) / len(vals) if vals else None
    if isinstance(value, bool):
        return float(int(value))
    try:
        num = float(value)
    except (TypeError, ValueError):
        return None
    return num if math.isfinite(num) else None


# Clean 6-panel W&B specification: (wandb_key, fallback_raw_keys).
# Full raw metrics are still written to step_metrics.jsonl on disk; W&B logs
# only these curated, non-redundant metrics unless WANDB_LOG_RAW_METRICS=1.
CLEAN_WANDB_PANELS = (
    # 1_eval: validation & core training pass/rescue rates
    ("1_eval/val_strict_em", ("val/strict_em", "val/success_rate")),
    ("1_eval/val_webshop_task_score", ("val/webshop_task_score",)),
    ("1_eval/val_macro_em", ("val/macro_em",)),
    ("1_eval/train_natural_pass_rate", ("natural/pass_rate", "success/pure_noexp")),
    ("1_eval/train_tree_rescue_rate", ("tree/rescue_rate",)),
    ("1_eval/train_zero_rescue_rate", ("tree/zero_rescue_rate",)),
    ("1_eval/train_leaf_mean_reward", ("success/leaf_mean",)),
    # 2_tree_exp: tree search & A/B experience advantage
    ("2_tree_exp/tree_trigger_rate", ("tree/trigger_rate",)),
    ("2_tree_exp/fork_count", ("gate/fork_count",)),
    ("2_tree_exp/task_delta_mean", ("exp_ab/task_T/delta_mean",)),
    ("2_tree_exp/step_delta_mean", ("exp_ab/step_S/delta_mean",)),
    ("2_tree_exp/helped_rate", ("exp_ab/all/helped_rate",)),
    ("2_tree_exp/harmed_rate", ("exp_ab/all/harmed_rate",)),
    ("2_tree_exp/same_action_rate", ("gate/exp_same_action_rate", "gate/same_action_rate")),
    ("2_tree_exp/noexp_fork_count", ("tree/noexp_fork_count",)),
    ("2_tree_exp/noexp_same_action_rate", ("gate/noexp_same_action_rate",)),
    ("2_tree_exp/leaves_per_question", ("tree/leaves_per_question",)),
    ("2_tree_exp/task_retrieval_pass_rate", ("retrieval/task_pass_rate",)),
    ("2_tree_exp/step_retrieval_pass_rate", ("retrieval/step_pass_rate",)),
    ("2_tree_exp/task_all_diff_delta_mean", ("exp_ab/task_T/all_diff_delta_mean",)),
    ("2_tree_exp/step_all_diff_delta_mean", ("exp_ab/step_S/all_diff_delta_mean",)),
    ("2_tree_exp/gate_invalid_blocked", ("gate/invalid_blocked_count",)),
    ("2_tree_exp/alfworld_d1_forks", ("alfworld_phase/d1_forks",)),
    ("2_tree_exp/alfworld_d2_forks", ("alfworld_phase/d2_forks",)),
    ("2_tree_exp/alfworld_d3_forks", ("alfworld_phase/d3_forks",)),
    ("2_tree_exp/alfworld_d4_forks", ("alfworld_phase/d4_forks",)),
    ("2_tree_exp/alfworld_milestones_pick", ("alfworld_phase/milestones_pick",)),
    ("2_tree_exp/alfworld_milestones_process", ("alfworld_phase/milestones_process",)),
    ("2_tree_exp/alfworld_milestones_place", ("alfworld_phase/milestones_place",)),
    ("2_tree_exp/alfworld_mean_phases_per_leaf", ("alfworld_phase/mean_phases_per_tree_leaf",)),
    ("2_tree_exp/webshop_d1_forks", ("webshop_phase/d1_forks",)),
    ("2_tree_exp/webshop_d2_forks", ("webshop_phase/d2_forks",)),
    ("2_tree_exp/webshop_d3_forks", ("webshop_phase/d3_forks",)),
    ("2_tree_exp/webshop_d4_forks", ("webshop_phase/d4_forks",)),
    ("2_tree_exp/webshop_trans_search", ("webshop_phase/trans_search_results",)),
    ("2_tree_exp/webshop_trans_item", ("webshop_phase/trans_item_page",)),
    ("2_tree_exp/webshop_trans_backtrack_init", ("webshop_phase/trans_backtrack_init",)),
    ("2_tree_exp/webshop_trans_backtrack_results", ("webshop_phase/trans_backtrack_results",)),
    ("2_tree_exp/webshop_mean_phases_per_leaf", ("webshop_phase/mean_phases_per_tree_leaf",)),
    ("1_eval/webshop_natural_exact_succ", ("webshop_phase/natural_exact_succ",)),
    ("1_eval/webshop_tree_exact_succ", ("webshop_phase/tree_exact_succ",)),
    # 3_memory: experience bank size, utility & churn
    ("3_memory/bank_size", ("bank/size",)),
    ("3_memory/utility_mean", ("bank/utility_mean",)),
    ("3_memory/utility_positive_rate", ("bank/utility_positive_rate",)),
    ("3_memory/exposed_experiences", ("retrieval/exposed_experiences",)),
    ("3_memory/reflector_submitted_forks", ("reflector/submitted",)),
    ("3_memory/reflector_selected_positive_rescue", ("reflector/selected_positive_rescue",)),
    ("3_memory/reflector_selected_interference", ("reflector/selected_interference",)),
    ("3_memory/added_task", ("reflector/added_task",)),
    ("3_memory/added_step", ("reflector/added_step",)),
    ("3_memory/replaced_task", ("reflector/replaced_task",)),
    ("3_memory/replaced_step", ("reflector/replaced_step",)),
    ("3_memory/replaced_total", ("bank/replaced",)),
    ("3_memory/evicted_negative", ("bank/deleted_negative",)),
    ("3_memory/evicted_capacity", ("bank/deleted_capacity",)),
    ("3_memory/evicted_by_threshold", ("bank/deleted_neg_by_threshold",)),
    ("3_memory/evicted_by_streak", ("bank/deleted_neg_by_streak",)),
    ("3_memory/bank_task_size", ("bank/task_size",)),
    ("3_memory/bank_step_size", ("bank/step_size",)),
    ("3_memory/mature_positive_rate", ("bank/mature_positive_rate",)),
    ("3_memory/mature_utility_mean", ("bank/mature_utility_mean",)),
    ("3_memory/evergreen_count", ("bank/evergreen_count",)),
    ("3_memory/replace_improvement_rate", ("bank/replace_improvement_rate",)),
    ("3_memory/exposure_weighted_utility", ("retrieval/exposure_weighted_utility",)),
    ("3_memory/bank_coverage_rate", ("retrieval/bank_coverage_rate",)),
    ("3_memory/exposure_gini", ("retrieval/exposure_gini",)),
    ("3_memory/new_rule_exposure_share", ("retrieval/new_rule_exposure_share",)),
    ("3_memory/neg_utility_exposure_share", ("retrieval/neg_utility_exposure_share",)),
    ("3_memory/reflector_selected_noexp_fork", ("reflector/selected_noexp_fork",)),
    ("3_memory/reflector_selected_zero_success_failure", ("reflector/selected_zero_success_failure",)),
    ("3_memory/task_mean_pairwise_sim", ("bank/task_mean_pairwise_sim",)),
    ("3_memory/step_mean_pairwise_sim", ("bank/step_mean_pairwise_sim",)),
    # 4_loss: PG / OPSD / SFT optimization health
    ("4_loss/pg_loss", ("actor/pg_loss_expanded", "actor/pg_loss")),
    ("4_loss/opsd_loss", ("kd/weighted_loss_active_tokens", "edge/distill_loss")),
    ("4_loss/opsd_active_rows", ("kd/canonical_rows", "kd/active_rows")),
    ("4_loss/opsd_active_tokens", ("kd/active_tokens",)),
    ("4_loss/opsd_topk_mass", ("kd/student_mass", "kd/no_T/student_mass")),
    ("4_loss/sft_loss", ("sft/loss_token_mean",)),
    ("4_loss/sft_active_rows", ("sft/active_rows",)),
    ("4_loss/sft_masked_exp_tokens", ("sft/masked_exp_phrase_tokens",)),
    ("4_loss/actor_entropy", ("actor/entropy_expanded", "actor/entropy")),
    ("4_loss/grad_norm", ("actor/grad_norm",)),
    ("4_loss/grad_pg_norm", ("grad/pg_norm",)),
    ("4_loss/grad_kd_norm", ("grad/kd_norm",)),
    ("4_loss/grad_kd_to_pg", ("grad/kd_to_pg",)),
    ("4_loss/grad_sft_norm", ("grad/sft_norm",)),
    ("4_loss/grad_sft_to_pg", ("grad/sft_to_pg",)),
    ("4_loss/ppo_kl", ("actor/ppo_kl",)),
    ("4_loss/clipfrac", ("actor/pg_clipfrac",)),
    ("4_loss/lr", ("actor/lr",)),
    ("4_loss/kl_loss", ("actor/kl_loss",)),
    ("4_loss/kd_clipped_token_rate", ("kd/clipped_token_rate",)),
    ("4_loss/kd_max_token_kl", ("kd/max_token_kl",)),
    ("4_loss/mb0_kd_row_share", ("dedup/mb0_kd_row_share",)),
    ("4_loss/sft_tree_weight_share", ("sft/tree_weight_share",)),
    ("4_loss/grad_pg_kd_cosine", ("grad/pg_kd_cosine",)),
    ("4_loss/grad_pg_sft_cosine", ("grad/pg_sft_cosine",)),
    # 5_behavior: model formatting & search calls
    ("5_behavior/valid_action_ratio", ("episode/valid_action_ratio",)),
    ("5_behavior/natural_exp_boilerplate_rate", ("natural/exp_boilerplate_rate",)),
    ("5_behavior/search_calls_per_question", ("tree/search_calls_per_question",)),
    ("5_behavior/response_length_mean", ("actor/response_length_expanded", "response_length/mean")),
    # 6_perf: step timing & GPU throughput
    ("6_perf/step_time_s", ("timing_s/step",)),
    ("6_perf/rollout_time_s", ("timing_s/gen",)),
    ("6_perf/actor_update_time_s", ("timing_s/update_actor",)),
    ("6_perf/reflector_time_s", ("timing_s/experience_management",)),
    ("6_perf/max_gpu_mem_gb", ("perf/max_memory_allocated_gb",)),
    ("6_perf/tokens_per_sec_per_gpu", ("perf/throughput",)),
    ("6_perf/alfworld_clone_ms_mean", ("alfworld_phase/clone_ms_mean",)),
    ("6_perf/webshop_clone_ms_mean", ("webshop_phase/clone_ms_mean",)),
)


def build_clean_wandb_metrics(metrics: dict) -> dict:
    """Select the first finite scalar for each curated 6-panel W&B metric."""
    out = {}
    for dest, candidates in CLEAN_WANDB_PANELS:
        for src in candidates:
            if src in metrics:
                value = _scalar(metrics[src])
                if value is not None:
                    out[dest] = value
                    break
    for key, raw_value in metrics.items():
        if key.startswith("val/") and key.endswith("_success_rate") and key != "val/success_rate":
            src = key[len("val/") : -len("_success_rate")]
            if src:
                value = _scalar(raw_value)
                if value is not None:
                    out.setdefault(f"1_eval/val_{src}_em", value)
    return out
