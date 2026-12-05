"""Trainer hooks for tree evidence, lifecycle transactions, and exact checkpoint state."""

from collections import defaultdict
from copy import copy, deepcopy
from pathlib import Path
import json
import os
import statistics
from agent_system.tree.core import (
    QuestionEvidence,
    trajectory_reflector_examples,
)


def atomic_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(data, indent=2))
    os.replace(temporary, path)


def restore_tree_state(trainer):
    if not trainer.config.env.get("tree_experience", {}).get("enable", False):
        return
    if trainer.global_steps == 0:
        trainer.tree_evidence = QuestionEvidence()
        return
    loaded_folder = getattr(trainer, "_loaded_checkpoint_folder", None)
    if not loaded_folder and getattr(trainer.config.trainer, "resume_mode", None) == "resume_path":
        loaded_folder = getattr(trainer.config.trainer, "resume_from_path", None)
    if loaded_folder:
        path = Path(str(loaded_folder).rstrip("/\\")) / "tree_state.json"
    else:
        path = (
            Path(trainer.config.trainer.default_local_dir)
            / f"global_step_{trainer.global_steps}"
            / "tree_state.json"
        )
    if not path.exists():
        raise FileNotFoundError("Missing exact tree checkpoint state: " + str(path))
    state = json.loads(path.read_text())
    if state["checkpoint_step"] != trainer.global_steps:
        raise ValueError("Tree checkpoint step identity mismatch")
    trainer.tree_evidence = QuestionEvidence(state["evidence"])
    trainer.envs.retrieval_memory.replace_experiences_keep_cache_incremental(
        state["bank"]
    )
    # Legacy checkpoints may not persist ID high-water marks. Reserve every
    # historical experience ID before accepting any newly generated entries.
    evidence_state = trainer.tree_evidence.state
    historical_ids = set(evidence_state.get("observations", {}))
    historical_ids.update(evidence_state.get("pending", {}))
    trainer.envs.retrieval_memory.reserve_experience_ids(historical_ids)


def save_tree_checkpoint(trainer, directory):
    if hasattr(trainer, "tree_evidence"):
        atomic_json(
            Path(directory) / "tree_state.json",
            dict(
                checkpoint_step=trainer.global_steps,
                evidence=trainer.tree_evidence.state,
                bank=trainer.envs.retrieval_memory.experiences,
            ),
        )


def tree_exposure_counts(tree):
    """Exposure = one injection of an experience into a RIGHT node (one fork)."""
    counts = defaultdict(int)
    for fork in tree.forks.values():
        for eid in fork.new_experience_ids:
            counts[str(eid)] += 1
    return dict(counts)


def apply_exposure_counts(experiences, counts, step):
    """Add exposures to retrieval_count / last_retrieval_step in place.

    The EDGE path increments retrieval_count inside its utility updates; the tree path
    replaced those updates and never counted, so UCB saw n=0 for every experience
    (identical exploration bonus) -- T066 step-18 finding.
    """
    touched = 0
    for pool in ("task_experiences", "step_experiences"):
        for item in experiences.get(pool, []):
            n = counts.get(str(item.get("experience_id")))
            if n:
                item["retrieval_count"] = int(item.get("retrieval_count", 0) or 0) + int(n)
                item["last_retrieval_step"] = int(step)
                touched += 1
    return touched


def _compute_gini(values):
    vals = sorted(float(v) for v in values if float(v) > 0.0)
    n = len(vals)
    if n == 0:
        return 0.0
    total = sum(vals)
    if total <= 0.0:
        return 0.0
    weighted = sum((2 * i - n - 1) * v for i, v in enumerate(vals, start=1))
    return max(0.0, min(1.0, weighted / (n * total)))


def _snapshot_cached_pool_embeddings(memory):
    """Snapshot already-warm pool embeddings without triggering any new encoding."""
    out = {}
    for pool, attr in (
        ("task", "_task_experience_embeddings_cache"),
        ("step", "_step_experience_embeddings_cache"),
    ):
        cache = getattr(memory, attr, None)
        if not isinstance(cache, dict):
            continue
        embs = cache.get("embeddings")
        if embs is None or not hasattr(embs, "shape"):
            continue
        if len(embs.shape) == 2 and embs.shape[0] >= 2 and embs.shape[1] > 0:
            out[pool] = embs
    return out


def _compute_embedding_diversity_metrics(pool_embeddings):
    import numpy as np

    res = {}
    for pool, raw in (pool_embeddings or {}).items():
        if hasattr(raw, "detach"):
            raw = raw.detach().cpu().float().numpy()
        arr = np.asarray(raw, dtype=np.float64)
        if arr.ndim != 2 or arr.shape[0] < 2 or arr.shape[1] == 0:
            continue
        norms = np.linalg.norm(arr, axis=1, keepdims=True)
        norms = np.where(norms > 1e-12, norms, 1.0)
        unit = arr / norms
        sim = unit @ unit.T
        n = sim.shape[0]
        mean_pairwise = float((sim.sum() - np.trace(sim)) / (n * (n - 1)))
        sim_no_diag = sim.copy()
        np.fill_diagonal(sim_no_diag, -np.inf)
        mean_nn = float(np.mean(np.max(sim_no_diag, axis=1)))
        res[f"bank/{pool}_mean_pairwise_sim"] = mean_pairwise
        res[f"bank/{pool}_mean_nn_sim"] = mean_nn
    return res


def compute_bank_evolution_metrics(
    memory,
    *,
    step,
    min_exposures=30,
    negative_removed=None,
    cached_pool_embeddings=None,
    evergreen_min_age=30,
):
    """Compute structured multi-dimensional experience evolution telemetry."""
    out = {}
    all_exps = []
    for short, pool_key in (("task", "task_experiences"), ("step", "step_experiences")):
        pool_items = list(memory.experiences.get(pool_key, []) or [])
        out[f"bank/{short}_size"] = float(len(pool_items))
        if pool_items:
            p_utils = [float(x.get("utility", 0.0) or 0.0) for x in pool_items]
            out[f"bank/{short}_utility_mean"] = float(statistics.mean(p_utils))
            out[f"bank/{short}_positive_rate"] = float(
                sum(1 for u in p_utils if u > 0.0) / float(len(p_utils))
            )
        all_exps.extend(pool_items)

    min_exp = max(1, int(min_exposures or 1))
    mature = [x for x in all_exps if int(x.get("retrieval_count", 0) or 0) >= min_exp]
    out["bank/mature_count"] = float(len(mature))
    if mature:
        m_utils = [float(x.get("utility", 0.0) or 0.0) for x in mature]
        out["bank/mature_utility_mean"] = float(statistics.mean(m_utils))
        out["bank/mature_positive_rate"] = float(
            sum(1 for u in m_utils if u > 0.0) / float(len(m_utils))
        )

    ages = [max(0, int(step) - int(x.get("created_at_step", 0) or 0)) for x in all_exps]
    if ages:
        out["bank/median_rule_age"] = float(statistics.median(ages))

    evergreen = [
        x
        for x in all_exps
        if (int(step) - int(x.get("created_at_step", 0) or 0)) >= int(evergreen_min_age)
        and int(x.get("retrieval_count", 0) or 0) >= min_exp
        and float(x.get("utility", 0.0) or 0.0) > 0.0
    ]
    out["bank/evergreen_count"] = float(len(evergreen))

    replaced_mature = [
        x
        for x in mature
        if x.get("replaced_from") and x.get("replaced_old_utility") is not None
    ]
    out["bank/replace_mature_count"] = float(len(replaced_mature))
    if replaced_mature:
        deltas = [
            float(x.get("utility", 0.0) or 0.0) - float(x.get("replaced_old_utility", 0.0) or 0.0)
            for x in replaced_mature
        ]
        out["bank/replace_improvement_rate"] = float(
            sum(1 for d in deltas if d > 0.0) / float(len(deltas))
        )
        out["bank/replace_mean_delta_u"] = float(statistics.mean(deltas))

    if negative_removed:
        ev_ages = [
            max(0, int(step) - int(x.get("created_at_step", 0) or 0))
            for x in negative_removed
        ]
        ev_exps = [int(x.get("exposure", x.get("retrieval_count", 0)) or 0) for x in negative_removed]
        out["bank/evicted_mean_age"] = float(statistics.mean(ev_ages))
        out["bank/evicted_mean_exposure"] = float(statistics.mean(ev_exps))

    out.update(_compute_embedding_diversity_metrics(cached_pool_embeddings))
    return out


def manage_tree_experiences(trainer, tree):
    cfg = trainer.config.env.tree_experience
    step = int(trainer.global_steps)
    memory = trainer.envs.retrieval_memory
    evidence = trainer.tree_evidence
    # Count exposures every step (before any window copy of the bank) so the UCB
    # bonus used by the next step's retrieval reflects real usage.
    exposure_counts = tree_exposure_counts(tree)
    _pre_exp_meta = {
        e.get("experience_id"): (
            int(e.get("created_at_step", 0) or 0),
            float(e.get("utility", 0.0) or 0.0),
        )
        for pool in ("task_experiences", "step_experiences")
        for e in (memory.experiences.get(pool, []) or [])
        if e.get("experience_id")
    }
    _tot_exp_cnt = sum(exposure_counts.values())
    _new_exp_share = (
        sum(cnt for eid, cnt in exposure_counts.items() if eid in _pre_exp_meta and (step - _pre_exp_meta[eid][0]) <= 5) / float(_tot_exp_cnt)
        if _tot_exp_cnt > 0 else 0.0
    )
    _neg_u_exp_share = (
        sum(cnt for eid, cnt in exposure_counts.items() if eid in _pre_exp_meta and _pre_exp_meta[eid][1] < 0.0) / float(_tot_exp_cnt)
        if _tot_exp_cnt > 0 else 0.0
    )
    _exp_weighted_u = (
        sum(cnt * _pre_exp_meta[eid][1] for eid, cnt in exposure_counts.items() if eid in _pre_exp_meta) / float(_tot_exp_cnt)
        if _tot_exp_cnt > 0 else 0.0
    )
    _sorted_cnts = sorted((int(c) for c in exposure_counts.values() if int(c) > 0), reverse=True)
    _top5_exp_share = (sum(_sorted_cnts[:5]) / float(_tot_exp_cnt)) if _tot_exp_cnt > 0 else 0.0
    _exp_gini = _compute_gini(_sorted_cnts)
    _pre_bank_size = len(_pre_exp_meta)
    _cached_pool_embeddings = _snapshot_cached_pool_embeddings(memory)
    exposed = apply_exposure_counts(memory.experiences, exposure_counts, step)
    _bank_coverage_rate = (float(exposed) / float(_pre_bank_size)) if _pre_bank_size > 0 else 0.0
    evidence.record(tree.fork_credits())
    include_positive_rescues = bool(
        cfg.get("reflector_include_positive_rescues", False)
        if hasattr(cfg, "get")
        else getattr(cfg, "reflector_include_positive_rescues", False)
    )
    step_diag = {}
    zero_success_quota = int(
        (cfg.get("reflector_zero_success_quota", 0)
         if hasattr(cfg, "get")
         else getattr(cfg, "reflector_zero_success_quota", 0)) or 0
    )
    _preserve_depths = str(cfg.get("mode", "") if hasattr(cfg, "get") else getattr(cfg, "mode", "")) in ("alfworld_phase", "webshop_phase")
    step_contrasts = trajectory_reflector_examples(
        tree, k=100000, seed=step, zero_success_quota=zero_success_quota, sampling="random",
        include_positive_rescues=include_positive_rescues,
        diagnostics=step_diag,
        dedup_across_depths=False,
        preserve_depth_buckets=_preserve_depths,
    )
    raw_fam_accum = dict(evidence.state.get("raw_eligible_by_family") or {})
    for fam_key, cnt in (step_diag.get("eligible_by_family") or {}).items():
        raw_fam_accum[fam_key] = int(raw_fam_accum.get(fam_key, 0)) + int(cnt)
    evidence.state["raw_eligible_by_family"] = raw_fam_accum
    window_contrasts = list(evidence.state.get("contrasts") or [])
    for item in step_contrasts:
        item_copy = dict(item)
        item_copy["step"] = step
        window_contrasts.append(item_copy)
    evidence.state["contrasts"] = window_contrasts
    metrics = dict(
        tree.metrics,
        **{
            "tree/mode": 1.0,
            "retrieval/exposures": float(sum(exposure_counts.values())),
            "retrieval/exposed_experiences": float(exposed),
            "retrieval/new_rule_exposure_share": float(_new_exp_share),
            "retrieval/neg_utility_exposure_share": float(_neg_u_exp_share),
            "retrieval/exposure_weighted_utility": float(_exp_weighted_u),
            "retrieval/top5_exposure_share": float(_top5_exp_share),
            "retrieval/exposure_gini": float(_exp_gini),
            "retrieval/bank_coverage_rate": float(_bank_coverage_rate),
            "bank/added": 0.0,
            "bank/deleted_negative": 0.0,
            "bank/deleted_neg_by_threshold": 0.0,
            "bank/deleted_neg_by_streak": 0.0,
            "bank/deleted_capacity": 0.0,
            "reflector/failed": 0,
            "reflector/submitted": 0,
            "reflector/added_task": 0,
            "reflector/added_step": 0,
            "reflector/skip_reason": 3,
            "reflector/window_accumulated": len(window_contrasts),
            **{f"reflector/classification_{stat}": 0.0 for stat in (
                "submitted", "accepted", "rejected", "ambiguous",
                "failed", "invalid_type_dropped",
            )},
        },
    )
    interval = int(cfg.utility_update_interval)
    if step % interval:
        metrics["bank/window_pending"] = 1.0
        return metrics
    exp_mem_cfg = trainer.config.env.experience_memory
    evolution_enabled = bool(
        exp_mem_cfg.get("enable_experience_evolution", True)
        if hasattr(exp_mem_cfg, "get")
        else getattr(exp_mem_cfg, "enable_experience_evolution", True)
    )
    if not evolution_enabled:
        metrics["bank/evolution_disabled"] = 1.0
    management = exp_mem_cfg.get("management", {})
    neg_thresh = management.get("eviction_utility_threshold", None)
    bank = deepcopy(memory.experiences)
    ema_min_full = int((cfg.get("utility_ema_min_full_samples", 0) if hasattr(cfg, "get") else getattr(cfg, "utility_ema_min_full_samples", 0)) or 0)
    _mode_str = str(cfg.get("mode", "search") if hasattr(cfg, "get") else getattr(cfg, "mode", "search") or "search").lower()
    updates = evidence.merge_window(
        bank,
        step,
        beta=float(cfg.utility_ema_beta),
        management_interval_steps=interval,
        negative_utility_threshold=float(neg_thresh) if neg_thresh is not None else None,
        ema_min_full_samples=ema_min_full,
    )
    memory.replace_experiences_keep_cache_incremental(bank)
    metrics["bank/utility_updates"] = len(updates)
    metrics["bank/utility_fork_observations"] = sum(
        int(update.get("fork_count", update["group_count"])) for update in updates
    )
    metrics["bank/utility_question_groups"] = sum(
        int(update["group_count"]) for update in updates
    )
    from agent_system.tree.reflector_selection_v3 import select_window_reflector_contrasts

    metrics["reflector/tree_fork_candidates"] = len(window_contrasts)
    sel_diag = {}
    balance_families = bool(cfg.get("reflector_balance_action_families", True) if hasattr(cfg, "get") else getattr(cfg, "reflector_balance_action_families", True))
    _default_pb = 4 if _mode_str == "search" else 3
    _default_k = 12 if _mode_str == "search" else (9 if _mode_str == "webshop_phase" else 10)
    _ref_per_bucket = int((cfg.get("reflector_per_bucket", _default_pb) if hasattr(cfg, "get") else getattr(cfg, "reflector_per_bucket", _default_pb)) or _default_pb)
    _ref_k = int((cfg.get("reflector_max_examples", _default_k) if hasattr(cfg, "get") else getattr(cfg, "reflector_max_examples", _default_k)) or _default_k)
    contrasts = select_window_reflector_contrasts(
        window_contrasts,
        k=_ref_k,
        per_bucket=_ref_per_bucket,
        seed=step,
        balance_action_families=balance_families,
        include_positive_rescues=include_positive_rescues,
        zero_success_quota=zero_success_quota,
        natural_phase_buckets=(str(cfg.get("mode", "") if hasattr(cfg, "get") else getattr(cfg, "mode", "")) in ("alfworld_phase", "webshop_phase")),
        diagnostics=sel_diag,
    )
    src_counts = sel_diag.get("selected_by_source") or {}
    metrics["reflector/selected_positive_rescue"] = float(src_counts.get("positive_rescue", 0))
    metrics["reflector/selected_interference"] = float(src_counts.get("interference", 0))
    metrics["reflector/selected_noexp_fork"] = float(src_counts.get("noexp_fork", 0))
    metrics["reflector/selected_zero_success_failure"] = float(src_counts.get("zero_success_failure", 0))
    for fam_key, fam_name in (
        ("search/search", "search_search"),
        ("answer/search", "answer_search"),
        ("answer/answer", "answer_answer"),
    ):
        metrics[f"reflector/raw_eligible_{fam_name}"] = float(raw_fam_accum.get(fam_key, 0))
    for stage in ("eligible", "deduped", "selected"):
        fam_counts = sel_diag.get(f"{stage}_by_family") or {}
        for fam_key, fam_name in (
            ("search/search", "search_search"),
            ("answer/search", "answer_search"),
            ("answer/answer", "answer_answer"),
        ):
            metrics[f"reflector/{stage}_{fam_name}"] = float(fam_counts.get(fam_key, 0))
    # Phase 1 (P0-4): Run hard negative-utility eviction BEFORE writing new
    # Reflector rules so newly generated replacements cannot collide with dying
    # slots and get evicted on the very same step.
    management = trainer.config.env.experience_memory.get("management", {})
    eviction_enabled = bool(management.get("eviction_enabled", True))
    neg_eviction = {"removed": [], "warnings": []}
    if eviction_enabled:
        _evict_thresh = management.get("eviction_utility_threshold", None)
        neg_eviction = memory.evict_excess_experiences(
            step,
            max_task_experiences=None,
            max_step_experiences=None,
            protect_recent_steps=int(management.get("eviction_protect_recent_steps", cfg.protect_recent_steps)),
            score_c=float(management.get("eviction_score_c", 1.0)),
            min_exposures=int(management.get("eviction_min_exposures", 10)),
            utility_threshold=(float(_evict_thresh) if _evict_thresh is not None else None),
            negative_windows=int(management.get("eviction_negative_windows", 4)),
            eviction_logic=str(management.get("eviction_logic", "or")),
            hard_negative_enabled=True,
        )

    # Phase 2 (P1-4): Call Reflector BEFORE clearing contrasts; on API failure,
    # retain up to 600 latest contrasts so the next window retries cleanly.
    evolution_events = []
    submitted_edge_examples = None
    metrics["reflector/skip_reason"] = (2 if not evolution_enabled else (0 if contrasts else 1))
    metrics["reflector/invalid_v3_dropped"] = 0.0
    if evolution_enabled and contrasts:
        metrics["reflector/submitted"] = len(contrasts)
        if not hasattr(trainer, "experience_updater"):
            from agent_system.memory.experience_updater import ExperienceUpdater

            params = trainer.config.env.experience_memory
            _max_task_new = (
                params.get("max_new_task_experiences", None)
                if hasattr(params, "get")
                else getattr(params, "max_new_task_experiences", None)
            )
            _max_step_new = (
                params.get("max_new_step_experiences", None)
                if hasattr(params, "get")
                else getattr(params, "max_new_step_experiences", None)
            )
            trainer.experience_updater = ExperienceUpdater(
                base_url=params.experience_update_base_url,
                api_key=(params.get("experience_update_api_key") if hasattr(params, "get") else getattr(params, "experience_update_api_key", None)),
                model=params.experience_update_model,
                max_new_experiences_per_update=int(params.get("max_new_experiences", 5)),
                max_completion_tokens=int(params.max_completion_tokens),
                token_limit_param=params.token_limit_param,
                max_new_task_experiences=(int(_max_task_new) if _max_task_new is not None else None),
                max_new_step_experiences=(int(_max_step_new) if _max_step_new is not None else None),
            )
        from agent_system.tree.edge_fork_adapter import edge_search_examples_from_forks
        # Fork eligibility and selection above produce stratified depth-bucketed
        # contrasts. Extraction uses a single-call prompt.
        edge_examples = edge_search_examples_from_forks(contrasts)
        submitted_edge_examples = edge_examples
        metrics["reflector/selector_llm_used"] = 0.0
        _protect_steps = int(
            management.get("eviction_protect_recent_steps", cfg.protect_recent_steps)
        )
        _replace_protect_steps = int(
            management.get("replace_protect_recent_steps", _protect_steps)
        )
        _default_rep_exp = 15
        _min_exp_display = int(management.get("replace_min_exposures", _default_rep_exp))
        additions = trainer.experience_updater.analyze_failures(
            failed_trajectories=edge_examples,
            current_experiences=memory.experiences,
            current_step=step,
            protect_recent_steps=_replace_protect_steps,
            min_exposures=_min_exp_display,
        )
        _displayed = getattr(trainer.experience_updater, "last_displayed_trajectories", None)
        if isinstance(_displayed, list) and _displayed:
            submitted_edge_examples = list(_displayed)
        succeeded = bool(trainer.experience_updater.last_update_succeeded)
        metrics["reflector/extracted"] = len(additions)
        metrics["reflector/failed"] = int(not succeeded)
        metrics["reflector/invalid_v3_dropped"] = float(
            getattr(trainer.experience_updater, "last_invalid_v3_dropped", 0)
        )
        audit = getattr(trainer.experience_updater, "last_classification_stats", {})
        for stat in ("submitted", "accepted", "rejected", "ambiguous",
                     "failed", "invalid_type_dropped"):
            metrics[f"reflector/classification_{stat}"] = float(audit.get(stat, 0))
        if succeeded:
            evidence.state["contrasts"] = []
            evidence.state["raw_eligible_by_family"] = {}
            _phase1_evicted_ids = {
                x.get("experience_id") for x in (neg_eviction.get("removed", []) or [])
                if x.get("experience_id")
            }
            metrics.update(
                write_new_experiences(
                    memory, additions, step,
                    events_out=evolution_events,
                    recently_evicted_ids=_phase1_evicted_ids,
                    replace_min_exposures=_min_exp_display,
                    replace_protect_recent_steps=_replace_protect_steps,
                    hard_scope_lock=(_mode_str in ("alfworld_phase", "webshop_phase")),
                )
            )
        else:
            # Retain recent contrasts for retry on next management window
            evidence.state["contrasts"] = list(window_contrasts[-600:])
    else:
        evidence.state["contrasts"] = []
        evidence.state["raw_eligible_by_family"] = {}

    # Phase 3: Run capacity eviction after adding new experiences.
    cap_eviction = {"removed": [], "warnings": []}
    if eviction_enabled:
        cap_eviction = memory.evict_excess_experiences(
            step,
            max_task_experiences=int(management.get("eviction_max_task_experiences", 200)),
            max_step_experiences=int(management.get("eviction_max_step_experiences", 200)),
            protect_recent_steps=int(management.get("eviction_protect_recent_steps", cfg.protect_recent_steps)),
            score_c=float(management.get("eviction_score_c", 1.0)),
            min_exposures=int(management.get("eviction_min_exposures", 10)),
            utility_threshold=None,
            negative_windows=0,
            hard_negative_enabled=False,
        )
    eviction = {
        "removed": list(neg_eviction.get("removed", [])) + list(cap_eviction.get("removed", [])),
        "warnings": list(neg_eviction.get("warnings", [])) + list(cap_eviction.get("warnings", [])),
    }
    negative = [x for x in eviction["removed"] if x["reason"] == "hard_negative_utility"]
    capacity_removed = [x for x in eviction["removed"] if x["reason"] == "capacity_retain_score"]
    metrics["bank/deleted_negative"] = len(negative)
    metrics["bank/deleted_neg_by_stat"] = sum(1 for x in negative if x.get("hard_neg_trigger") in ("stat", "both"))
    metrics["bank/deleted_neg_by_threshold"] = sum(1 for x in negative if x.get("hard_neg_trigger") in ("stat", "threshold", "both"))
    metrics["bank/deleted_neg_by_streak"] = sum(1 for x in negative if x.get("hard_neg_trigger") in ("streak", "both"))
    metrics["bank/deleted_capacity"] = len(capacity_removed)
    metrics["bank/size"] = len(memory)

    # Phase 4 (P1-10): Compact evidence observations to prevent unbounded JSON bloat.
    active_eids = [
        x.get("experience_id")
        for pool in ("task_experiences", "step_experiences")
        for x in memory.experiences.get(pool, [])
        if x.get("experience_id")
    ]
    if hasattr(evidence, "compact_observations"):
        evidence.compact_observations(active_ids=active_eids, max_questions_per_exp=50)

    utilities = [
        float(x.get("utility", 0.0))
        for pool in ("task_experiences", "step_experiences")
        for x in memory.experiences.get(pool, [])
    ]
    if utilities:
        metrics["bank/utility_mean"] = statistics.mean(utilities)
        metrics["bank/utility_std"] = statistics.pstdev(utilities)
        metrics["bank/utility_max"] = max(utilities)
        metrics["bank/utility_min"] = min(utilities)
        metrics["bank/utility_positive_rate"] = statistics.mean(
            u > 0 for u in utilities
        )
    metrics.update(
        compute_bank_evolution_metrics(
            memory,
            step=step,
            min_exposures=int(management.get("eviction_min_exposures", 10)),
            negative_removed=negative,
            cached_pool_embeddings=_cached_pool_embeddings,
        )
    )
    metrics["bank/reflector_allowed"] = float(bool(contrasts))
    root = Path(trainer.config.trainer.default_local_dir)
    evidence_summary = {
        "observations_exp_count": len(evidence.state.get("observations") or {}),
        "observations_total_pairs": sum(
            len(v) for v in (evidence.state.get("observations") or {}).values() if isinstance(v, dict)
        ),
        "pending_exp_count": len(evidence.state.get("pending") or {}),
        "retained_contrasts": len(evidence.state.get("contrasts") or []),
    }
    _archived_source_leaf_ids = (
        [x.get("source_leaf_ids") or [] for x in submitted_edge_examples]
        if submitted_edge_examples is not None
        else [x["source_leaf_ids"] for x in contrasts]
    )
    record = dict(
        step=step,
        metrics=metrics,
        utility_updates=updates,
        deleted_negative=negative,
        deleted_capacity=dict(eviction, removed=capacity_removed),
        evolution_events=evolution_events,
        evidence_summary=evidence_summary,
        reflector_source_leaf_ids=_archived_source_leaf_ids,
        reflector_failure_reason=getattr(getattr(trainer, "experience_updater", None), "last_failure_reason", None),
    )
    atomic_json(root / f"tree_management_step{step}.json", record)
    if submitted_edge_examples is not None:
        try:
            _upd = getattr(trainer, "experience_updater", None)
            atomic_json(
                root / f"reflector_submitted_step{step}.json",
                {
                    "step": step,
                    "submitted_count": len(submitted_edge_examples),
                    "reflector_source_leaf_ids": _archived_source_leaf_ids,
                    "edge_examples": submitted_edge_examples,
                    "raw_response": getattr(_upd, "last_raw_response", None),
                    "finish_reason": getattr(_upd, "last_finish_reason", None),
                    "succeeded": bool(getattr(_upd, "last_update_succeeded", False)),
                    "failure_reason": getattr(_upd, "last_failure_reason", None),
                    "evolution_events": evolution_events,
                },
            )
        except Exception as _ref_dump_exc:
            print(f"[T079] reflector_submitted_step{step}.json dump failed (non-fatal): {_ref_dump_exc}", flush=True)
    try:
        bank_lookup = {}
        for _pool in ("task_experiences", "step_experiences"):
            for _e in (memory.experiences.get(_pool, []) or []):
                if _e.get("experience_id"):
                    bank_lookup[_e["experience_id"]] = _e

        def _node_resp_tokens(nd):
            if nd is None:
                return 0
            rm = getattr(nd, "response_mask", None)
            if rm:
                return int(sum(int(bool(x)) for x in rm))
            rids = getattr(nd, "response_ids", None)
            return int(len(rids)) if rids else 0

        def _compact_contrast(c):
            _fk = (getattr(tree, "forks", None) or {}).get(c.get("fork_id"))
            _ln = tree.nodes.get(_fk.left_node_id) if _fk is not None else None
            _rn = tree.nodes.get(_fk.right_node_id) if _fk is not None else None
            return {
                "fork_id": c.get("fork_id"),
                "fork_depth": c.get("fork_depth"),
                "contrast_source": c.get("contrast_source"),
                "data_source": c.get("data_source"),
                "task": str(c.get("task") or "")[:400],
                "winner_side": c.get("winner_side"),
                "left_subtree_rate": c.get("left_subtree_rate"),
                "right_subtree_rate": c.get("right_subtree_rate"),
                "left_action": str(c.get("left_action") or "")[:1000],
                "right_action": str(c.get("right_action") or "")[:1000],
                "left_raw_response": str(getattr(_ln, "raw_response", "") or c.get("left_raw_response") or "")[:2000],
                "right_raw_response": str(getattr(_rn, "raw_response", "") or c.get("right_raw_response") or "")[:2000],
                "left_resp_tokens": _node_resp_tokens(_ln) if _ln is not None else int(c.get("left_resp_tokens") or 0),
                "right_resp_tokens": _node_resp_tokens(_rn) if _rn is not None else int(c.get("right_resp_tokens") or 0),
                "added_experiences": c.get("added_experiences"),
                "fork_observation": str(c.get("fork_observation") or c.get("anchor_obs") or "")[:1000],
                "success_turns": c.get("success_turns"),
                "failed_turns": c.get("failed_turns"),
                "source_leaf_ids": c.get("source_leaf_ids"),
            }

        # Pull up to 12 positive_rescue & 12 interference, prioritizing current-step tree.forks
        # so raw_response and token counts are populated from live tree nodes.
        _all_window_c = list(window_contrasts or contrasts or [])
        _cur_forks = getattr(tree, "forks", None) or {}
        _ordered_c = sorted(
            reversed(_all_window_c),
            key=lambda c: 0 if c.get("fork_id") in _cur_forks else 1,
        )
        pos_samples = [
            _compact_contrast(c) for c in _ordered_c
            if c.get("contrast_source") != "noexp_fork" and c.get("winner_side") == "right"
        ][:12]
        neg_samples = [
            _compact_contrast(c) for c in _ordered_c
            if c.get("contrast_source") != "noexp_fork" and c.get("winner_side") == "left"
        ][:12]
        noexp_samples = [
            _compact_contrast(c) for c in _ordered_c
            if c.get("contrast_source") == "noexp_fork"
        ][:12]

        # Bucket 3: up to 8 L=0 / R=0 double-fail ties from current step's tree forks
        double_fail_samples = []
        leaf_rewards_by_node = {}
        for _lf in (getattr(tree, "leaves", None) or []):
            for _nid in (_lf.node_ids or ()):
                leaf_rewards_by_node.setdefault(_nid, []).append(float(_lf.reward))
        for _fk in (getattr(tree, "forks", None) or {}).values():
            if len(double_fail_samples) >= 8:
                break
            _ln = tree.nodes.get(_fk.left_node_id)
            _rn = tree.nodes.get(_fk.right_node_id)
            if not _ln or not _rn or _ln.action == _rn.action:
                continue
            _lr = leaf_rewards_by_node.get(_fk.left_node_id, [])
            _rr = leaf_rewards_by_node.get(_fk.right_node_id, [])
            _aud_win_th = float(getattr(tree, "sft_reward_threshold", 0.0) or 0.0)
            _l_has_win = (max(_lr) >= _aud_win_th) if _aud_win_th > 0.0 else (max(_lr) > 0)
            _r_has_win = (max(_rr) >= _aud_win_th) if _aud_win_th > 0.0 else (max(_rr) > 0)
            if not _lr or not _rr or _l_has_win or _r_has_win:
                continue
            _eids = list(_fk.new_experience_ids or ())
            _einfo = [
                {
                    "experience_id": eid,
                    "trigger": str(bank_lookup.get(eid, {}).get("trigger") or "")[:240],
                    "recommended_action": str(bank_lookup.get(eid, {}).get("recommended_action") or "")[:240],
                }
                for eid in _eids
            ]
            double_fail_samples.append({
                "fork_id": _fk.fork_id,
                "fork_depth": _fk.depth,
                "data_source": getattr(_ln.state_before, "data_source", ""),
                "task": str(getattr(_ln.state_before, "question", "") or "")[:400],
                "added_experiences": _einfo,
                "fork_observation": str(getattr(_ln.state_before, "last_observation", "") or "")[:1000],
                "left_action": str(_ln.action or "")[:1000],
                "right_action": str(_rn.action or "")[:1000],
                "left_raw_response": str(getattr(_ln, "raw_response", "") or "")[:2000],
                "right_raw_response": str(getattr(_rn, "raw_response", "") or "")[:2000],
                "left_resp_tokens": _node_resp_tokens(_ln),
                "right_resp_tokens": _node_resp_tokens(_rn),
                "left_obs_after": str(_ln.observation or "")[:400],
                "right_obs_after": str(_rn.observation or "")[:400],
            })

        # Bucket 3b: 12 unbiased random experience-used forks (any outcome)
        import random as _rand_mod
        _all_forks = [fk for fk in (getattr(tree, "forks", None) or {}).values() if getattr(fk, "new_experience_ids", ())]
        _rng_aud = _rand_mod.Random(int(step))
        _rng_aud.shuffle(_all_forks)
        random_exp_usage = []
        for _fk in _all_forks:
            if len(random_exp_usage) >= 12:
                break
            _ln = tree.nodes.get(_fk.left_node_id)
            _rn = tree.nodes.get(_fk.right_node_id)
            if not _ln or not _rn:
                continue
            _lr = leaf_rewards_by_node.get(_fk.left_node_id, [])
            _rr = leaf_rewards_by_node.get(_fk.right_node_id, [])
            _einfo = [
                {
                    "experience_id": eid,
                    "utility": round(float(bank_lookup.get(eid, {}).get("utility", 0.0)), 4),
                    "retrieval_count": int(bank_lookup.get(eid, {}).get("retrieval_count", 0)),
                    "trigger": str(bank_lookup.get(eid, {}).get("trigger") or "")[:240],
                    "recommended_action": str(bank_lookup.get(eid, {}).get("recommended_action") or "")[:240],
                }
                for eid in (_fk.new_experience_ids or ())
            ]
            random_exp_usage.append({
                "fork_id": _fk.fork_id,
                "fork_depth": _fk.depth,
                "data_source": getattr(_ln.state_before, "data_source", ""),
                "task": str(getattr(_ln.state_before, "question", "") or "")[:400],
                "added_experiences": _einfo,
                "left_max_reward": max(_lr) if _lr else None,
                "right_max_reward": max(_rr) if _rr else None,
                "same_action": bool(_ln.action == _rn.action),
                "fork_observation": str(getattr(_ln.state_before, "last_observation", "") or "")[:1000],
                "left_action": str(_ln.action or "")[:1000],
                "right_action": str(_rn.action or "")[:1000],
                "left_raw_response": str(getattr(_ln, "raw_response", "") or "")[:2000],
                "right_raw_response": str(getattr(_rn, "raw_response", "") or "")[:2000],
                "left_resp_tokens": _node_resp_tokens(_ln),
                "right_resp_tokens": _node_resp_tokens(_rn),
            })

        # Bucket 5: 12 pure no-experience natural rollouts (6 winning + 6 losing, full multi-turn trace)
        _nat_leaves = [lf for lf in (getattr(tree, "leaves", None) or []) if getattr(lf, "source", "") == "natural"]
        _nat_win_th = float(getattr(tree, "sft_reward_threshold", 0.0) or 0.0)
        _nat_wins = [lf for lf in _nat_leaves if (float(lf.reward) >= _nat_win_th if _nat_win_th > 0.0 else float(lf.reward) > 0)]
        _nat_losses = [lf for lf in _nat_leaves if not (float(lf.reward) >= _nat_win_th if _nat_win_th > 0.0 else float(lf.reward) > 0)]
        _rng_aud.shuffle(_nat_wins)
        _rng_aud.shuffle(_nat_losses)
        natural_rollouts = []
        for _lf in (_nat_wins[:6] + _nat_losses[:6]):
            _turns = []
            _first_q = ""
            for _nid in (_lf.node_ids or ()):
                _nd = tree.nodes.get(_nid)
                if _nd is None:
                    continue
                if not _first_q:
                    _first_q = str(getattr(_nd.state_before, "question", "") or "")[:400]
                _turns.append({
                    "depth": int(_nd.depth),
                    "valid": bool(_nd.valid),
                    "resp_tokens": _node_resp_tokens(_nd),
                    "action": str(_nd.action or "")[:1000],
                    "raw_response": str(getattr(_nd, "raw_response", "") or "")[:2000],
                    "obs_after": str(_nd.observation or "")[:400],
                })
            natural_rollouts.append({
                "uid": _lf.uid,
                "leaf_id": _lf.leaf_id,
                "data_source": _lf.data_source,
                "reward": float(_lf.reward),
                "task": _first_q,
                "turns": _turns,
            })

        # Bucket 6: Top-10 longest single-turn responses + step-wide response_diagnostics
        _all_nodes = list((getattr(tree, "nodes", None) or {}).values())
        _node_stats = []
        _by_branch = {}
        for _nd in _all_nodes:
            _toks = _node_resp_tokens(_nd)
            _act = str(getattr(_nd, "action", "") or "")
            _ml = (("<search>" in _act.lower()) or ("search[" in _act.lower())) and ("\n" in _act.strip())
            _empty = not _act.strip()
            _br = str(getattr(_nd, "branch", "") or getattr(_nd, "source", "unknown"))
            _b = _by_branch.setdefault(_br, {"count": 0, "tokens": [], "multiline_search": 0, "empty_action": 0, "invalid": 0})
            _b["count"] += 1
            _b["tokens"].append(_toks)
            _b["multiline_search"] += int(_ml)
            _b["empty_action"] += int(_empty)
            _b["invalid"] += int(not bool(getattr(_nd, "valid", True)))
            _node_stats.append((_toks, _ml, _nd))
        _node_stats.sort(key=lambda x: (-x[0], -int(x[1]), x[2].node_id))
        longest_responses = []
        for _toks, _ml, _nd in _node_stats[:10]:
            longest_responses.append({
                "node_id": _nd.node_id,
                "uid": _nd.uid,
                "source": getattr(_nd, "source", ""),
                "branch": getattr(_nd, "branch", ""),
                "depth": int(getattr(_nd, "depth", 0)),
                "valid": bool(getattr(_nd, "valid", True)),
                "resp_tokens": int(_toks),
                "multiline_search": bool(_ml),
                "added_experience_ids": list(getattr(_nd, "new_experience_ids", ()) or ()),
                "path_has_T": bool(getattr(_nd, "path_has_T", False)),
                "task": str(getattr(getattr(_nd, "state_before", None), "question", "") or "")[:300],
                "action": str(getattr(_nd, "action", "") or "")[:1000],
                "raw_response": str(getattr(_nd, "raw_response", "") or "")[:2500],
            })
        _all_toks = sorted(x[0] for x in _node_stats)
        def _pct(arr, p):
            if not arr:
                return 0
            return int(arr[min(len(arr) - 1, int(len(arr) * p))])
        response_diagnostics = {
            "total_nodes": len(_all_nodes),
            "p50_resp_tokens": _pct(_all_toks, 0.50),
            "p90_resp_tokens": _pct(_all_toks, 0.90),
            "p99_resp_tokens": _pct(_all_toks, 0.99),
            "max_resp_tokens": int(_all_toks[-1]) if _all_toks else 0,
            "by_branch": {
                br: {
                    "count": d["count"],
                    "mean_tokens": round(statistics.mean(d["tokens"]), 1) if d["tokens"] else 0.0,
                    "multiline_search_rate": round(d["multiline_search"] / max(1, d["count"]), 4),
                    "empty_action_rate": round(d["empty_action"] / max(1, d["count"]), 4),
                    "invalid_rate": round(d["invalid"] / max(1, d["count"]), 4),
                }
                for br, d in _by_branch.items()
            },
        }

        atomic_json(
            root / f"audit_samples_step{step}.json",
            {
                "step": step,
                "counts": {
                    "positive_rescue": len(pos_samples),
                    "interference": len(neg_samples),
                    "noexp_fork_contrasts": len(noexp_samples),
                    "double_fail_ties": len(double_fail_samples),
                    "random_exp_usage": len(random_exp_usage),
                    "natural_rollouts": len(natural_rollouts),
                    "longest_responses": len(longest_responses),
                },
                "response_diagnostics": response_diagnostics,
                "positive_rescue": pos_samples,
                "interference": neg_samples,
                "noexp_fork_contrasts": noexp_samples,
                "double_fail_ties": double_fail_samples,
                "random_exp_usage": random_exp_usage,
                "natural_rollouts": natural_rollouts,
                "longest_responses": longest_responses,
            },
        )
    except Exception as _audit_err:
        print(f"[audit_samples] failed to write audit_samples_step{step}.json: {_audit_err}", flush=True)
    memory.save_experiences(str(root / f"experience_bank_step{step}.json"))
    trainer._sync_experiences_to_retrieval_server(
        memory, path=str(root / f"experience_bank_step{step}.json")
    )
    return metrics


def write_new_experiences(
    memory,
    additions,
    step,
    *,
    replace_utility_threshold=-0.005,
    replace_min_exposures=15,
    events_out=None,
    recently_evicted_ids=None,
    replace_protect_recent_steps=0,
    hard_scope_lock=True,
):
    groups = {"task": [], "step": []}
    replaced_old_ids = set()
    replaced_task = 0
    replaced_step = 0
    skipped_invalid_replace = 0
    replace_fallback_to_add = 0
    evicted_id_set = set(recently_evicted_ids or ())

    for index, item in enumerate(additions):
        kind = item["experience_type"]
        action = str(item.get("action") or "add").strip().lower()
        replaces_id = str(item.get("replaces_id") or "").strip()

        clean = memory._legacy_experience_to_step_experience(item, index + 1)
        clean.pop("experience_id", None)
        clean.pop("action", None)
        clean.pop("replaces_id", None)
        clean.update(
            utility=0.0,
            retrieval_count=0,
            last_retrieval_step=None,
            created_at_step=step,
        )
        clean["evidence"] = dict(
            positive_gain_count=0,
            negative_gain_count=0,
            source_traj_uids=item.get("evidence", {}).get("source_traj_uids", []),
            last_updated_step=step,
        )

        if action == "replace":
            if not replaces_id or replaces_id in replaced_old_ids:
                skipped_invalid_replace += 1
                continue
            old_kind, old_exp = memory.find_experience_by_id(replaces_id)
            if old_exp is None and replaces_id in evicted_id_set:
                # Target rule was already purged in Phase-1 hard eviction this step;
                # downgrade cleanly to add rather than silently discarding the new rule.
                new_fp = memory._experience_content_fingerprint(clean)
                existing_fps = {
                    memory._experience_content_fingerprint(e)
                    for pool in ("task_experiences", "step_experiences")
                    for e in memory.experiences.get(pool, [])
                    if isinstance(e, dict)
                }
                if new_fp in existing_fps:
                    skipped_invalid_replace += 1
                    continue
                clean["replaced_evicted_from"] = replaces_id
                groups[kind].append(clean)
                replace_fallback_to_add += 1
                continue
            if old_exp is None or old_kind != kind:
                skipped_invalid_replace += 1
                continue
            old_n = int(old_exp.get("retrieval_count", 0) or 0)
            old_u = float(old_exp.get("utility", 0.0) or 0.0)
            old_created = int(old_exp.get("created_at_step", 0) or 0)
            new_fp = memory._experience_content_fingerprint(clean)
            existing_fps = {
                memory._experience_content_fingerprint(e)
                for pool in ("task_experiences", "step_experiences")
                for e in memory.experiences.get(pool, [])
                if isinstance(e, dict)
            }
            if new_fp in existing_fps:
                skipped_invalid_replace += 1
                continue
            from agent_system.memory.experience_memory import _norm_experience_scope
            old_tt = _norm_experience_scope(old_exp.get("task_type"))
            new_tt = _norm_experience_scope(clean.get("task_type"))
            old_ps = str(old_exp.get("phase_scope") or "").strip().lower()
            new_ps = str(clean.get("phase_scope") or "").strip().lower()
            scope_mismatch = (
                (bool(hard_scope_lock) and new_tt != old_tt)
                or (kind == "step" and new_ps != old_ps)
            )
            unqualified_target = (
                scope_mismatch
                or old_n < replace_min_exposures
                or old_u > replace_utility_threshold
                or (int(replace_protect_recent_steps or 0) > 0 and (int(step) - old_created) < int(replace_protect_recent_steps))
            )
            if unqualified_target:
                clean["replaced_protected_from"] = replaces_id
                if scope_mismatch:
                    clean["replaced_scope_mismatch_from"] = replaces_id
                groups[kind].append(clean)
                replace_fallback_to_add += 1
                continue
            staged = copy(memory)
            staged.experiences = deepcopy(memory.experiences)
            staged._query_cache = {}
            staged._task_experience_embeddings_cache = None
            staged._step_experience_embeddings_cache = None
            removed = staged.remove_experience_by_id(
                replaces_id,
                expected_pool=f"{kind}_experiences",
            )
            if removed is None:
                skipped_invalid_replace += 1
                continue
            clean["replaced_from"] = replaces_id
            clean["replaced_old_utility"] = round(old_u, 6)
            clean["replaced_old_title"] = str(old_exp.get("title") or "").strip()[:120]
            clean["replaced_old_principle"] = str(old_exp.get("principle") or "").strip()[:240]
            pool_name = f"{kind}_experiences"
            pre_ids = {
                e.get("experience_id")
                for e in (memory.experiences.get(pool_name, []) or [])
                if e.get("experience_id")
            }
            if kind == "task":
                inserted = staged.upsert_experience_groups(task_experiences=[clean])
                replaced_task += inserted
            else:
                inserted = staged.upsert_experience_groups(step_experiences=[clean])
                replaced_step += inserted
            if not inserted:
                skipped_invalid_replace += 1
                continue
            memory.experiences = staged.experiences
            memory._task_experience_embeddings_cache = None
            memory._step_experience_embeddings_cache = None
            memory._query_cache.clear()
            if inserted and isinstance(events_out, list):
                new_items = [
                    e for e in (memory.experiences.get(pool_name, []) or [])
                    if e.get("experience_id") and e.get("experience_id") not in pre_ids
                ]
                new_item = new_items[-1] if new_items else clean
                events_out.append(
                    {
                        "event": "replace",
                        "pool": pool_name,
                        "step": int(step),
                        "old_id": replaces_id,
                        "old_utility": round(old_u, 6),
                        "old_exposure": int(old_n),
                        "old_title": clean["replaced_old_title"],
                        "old_principle": clean["replaced_old_principle"],
                        "new_id": new_item.get("experience_id"),
                        "new_title": str(new_item.get("title") or "").strip()[:120],
                        "new_principle": str(new_item.get("principle") or "").strip()[:240],
                    }
                )
            replaced_old_ids.add(replaces_id)
            continue

        groups[kind].append(clean)

    pre_task_ids = {
        e.get("experience_id")
        for e in (memory.experiences.get("task_experiences", []) or [])
        if e.get("experience_id")
    }
    pre_step_ids = {
        e.get("experience_id")
        for e in (memory.experiences.get("step_experiences", []) or [])
        if e.get("experience_id")
    }
    added_task = (
        memory.upsert_experience_groups(task_experiences=groups["task"])
        if groups["task"]
        else 0
    )
    added_step = (
        memory.upsert_experience_groups(step_experiences=groups["step"])
        if groups["step"]
        else 0
    )
    if isinstance(events_out, list):
        for pool_name, pre_ids in (("task_experiences", pre_task_ids), ("step_experiences", pre_step_ids)):
            for item in (memory.experiences.get(pool_name, []) or []):
                eid = item.get("experience_id")
                if eid and eid not in pre_ids:
                    events_out.append(
                        {
                            "event": "add",
                            "pool": pool_name,
                            "step": int(step),
                            "new_id": eid,
                            "new_title": str(item.get("title") or "").strip()[:120],
                            "new_principle": str(item.get("principle") or "").strip()[:240],
                        }
                    )
    return {
        "bank/added": added_task + added_step,
        "bank/replaced": replaced_task + replaced_step,
        "reflector/added_task": added_task,
        "reflector/added_step": added_step,
        "reflector/replaced_task": replaced_task,
        "reflector/replaced_step": replaced_step,
        "reflector/skipped_invalid_replace": skipped_invalid_replace,
        "reflector/replace_fallback_to_add": replace_fallback_to_add,
    }
