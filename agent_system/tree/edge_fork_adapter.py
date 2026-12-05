"""Map selected T71 Fork contrasts into the EDGE one-pass search updater.

Selection remains entirely in trajectory_reflector_examples().
"""
from typing import Dict, List


def edge_search_examples_from_forks(selected_forks: List[Dict]) -> List[Dict]:
    """Preserve fork provenance and both branch outcomes in EDGE input schema.

    Deliberately omit mode=trajectory_pair, which activates a T71-only
    specialized prompt. No new candidate filtering happens here.
    """
    examples = []
    for fork in selected_forks:
        is_zs = str(fork.get("contrast_source") or "") == "zero_success_failure"
        left_leaves = int(fork.get("left_subtree_leaves") or 0)
        right_leaves = int(fork.get("right_subtree_leaves") or 0)
        left_rate = float(fork.get("left_subtree_rate") or 0)
        right_rate = float(fork.get("right_subtree_rate") or 0) if not is_zs else 0.0
        left_successes = fork.get("left_subtree_successes")
        right_successes = fork.get("right_subtree_successes")
        if left_successes is not None:
            left_successes = int(left_successes)
        if right_successes is not None:
            right_successes = int(right_successes)
        delta = right_rate - left_rate
        item_dict = {
            "task": fork.get("task", ""),
            "task_type": fork.get("data_source") or fork.get("task_type") or "unknown",
            "fork_id": fork["fork_id"],
            "fork_depth": int(fork.get("fork_depth") or 1),
            "anchor_obs": fork.get("fork_observation") or "",
            "search_history": fork.get("common_search_history") or [],
            "left_action": fork.get("left_action") or "",
            "right_action": fork.get("right_action") or "",
            "left_experience_ids": fork.get("left_experience_ids") or [],
            "right_experience_ids": fork.get("right_experience_ids") or [],
            "common_task_experience": fork.get("common_task_experience") or {},
            "added_experiences": fork.get("added_experiences") or fork.get("right_experience_ids") or [],
            "left_subtree_rate": left_rate,
            "right_subtree_rate": right_rate,
            "delta": delta,
            "winner_side": (
                fork.get("winner_side")
                if fork.get("winner_side") is not None
                else ("right" if delta > 0 else "left")
            ),
            "contrast_source": (
                "zero_success_failure"
                if fork.get("contrast_source") == "zero_success_failure"
                else (
                    "noexp_fork"
                    if (fork.get("contrast_source") == "noexp_fork" or not (fork.get("added_experiences") or fork.get("right_experience_ids")))
                    else (fork.get("contrast_source") or ("positive_rescue" if delta > 0 else "interference"))
                )
            ),
            "effect": (
                "none"
                if (fork.get("contrast_source") in ("noexp_fork", "zero_success_failure") or not (fork.get("added_experiences") or fork.get("right_experience_ids")))
                else ("helped" if delta > 0 else "harmed" if delta < 0 else "neutral")
            ),
            "source_leaf_ids": fork.get("source_leaf_ids") or [],
            "success_turns": fork.get("success_turns") or [],
            "failed_turns": fork.get("failed_turns") or [],
            "left_step0_action": fork.get("left_step0_action") or fork.get("left_action") or "",
            "right_step0_action": fork.get("right_step0_action") or fork.get("right_action") or "",
            "representative_env_score": fork.get("representative_env_score"),
            "counterfactual_side": None if is_zs else "present",
            "paired_rollout": {
                "without_experience": {
                    "action": fork.get("left_action") or "",
                    "score": left_rate,
                    "recursive_value": left_rate,
                    "successes": left_successes,
                    "success_leaves": left_successes,
                    "total": left_leaves,
                    "experience_ids": fork.get("left_experience_ids") or [],
                },
                "with_experience": None if is_zs else {
                    "action": fork.get("right_action") or "",
                    "score": right_rate,
                    "recursive_value": right_rate,
                    "successes": right_successes,
                    "success_leaves": right_successes,
                    "total": right_leaves,
                    "experience_ids": fork.get("right_experience_ids") or [],
                },
            },
        }
        if fork.get("reflector_version"):
            item_dict["reflector_version"] = fork["reflector_version"]
        examples.append(item_dict)
    return examples
