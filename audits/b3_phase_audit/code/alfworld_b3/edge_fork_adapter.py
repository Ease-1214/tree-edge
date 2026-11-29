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
        left_leaves = int(fork.get("left_subtree_leaves") or 0)
        right_leaves = int(fork.get("right_subtree_leaves") or 0)
        left_rate = float(fork.get("left_subtree_rate") or 0)
        right_rate = float(fork.get("right_subtree_rate") or 0)
        left_successes = fork.get("left_subtree_successes")
        right_successes = fork.get("right_subtree_successes")
        if left_successes is not None:
            left_successes = int(left_successes)
        if right_successes is not None:
            right_successes = int(right_successes)
        terminal_delta = right_rate - left_rate
        raw_pc = fork.get("phase_comparison")
        phase_comparison = dict(raw_pc) if isinstance(raw_pc, dict) and raw_pc else {}
        criterion = str(phase_comparison.get("criterion") or "").strip()

        raw_winner = fork.get("winner_side")
        if raw_winner is not None and str(raw_winner).strip():
            winner_side = str(raw_winner).strip().lower()
        else:
            winner_side = "right" if terminal_delta > 0 else ("left" if terminal_delta < 0 else "none")

        has_added_exp = bool(fork.get("added_experiences") or fork.get("right_experience_ids"))
        raw_source = str(fork.get("contrast_source") or "").strip()
        if raw_source == "zero_success_failure":
            contrast_source = "zero_success_failure"
        elif raw_source == "noexp_fork" or not has_added_exp:
            contrast_source = "noexp_fork"
        elif criterion == "local_phase":
            contrast_source = (
                "positive_rescue"
                if winner_side == "right"
                else ("interference" if winner_side == "left" else (raw_source or "neutral"))
            )
        else:
            contrast_source = raw_source or ("positive_rescue" if terminal_delta > 0 else "interference")

        if contrast_source in ("noexp_fork", "zero_success_failure") or not has_added_exp:
            effect = "none"
            terminal_effect = "none"
        else:
            terminal_effect = (
                "helped" if terminal_delta > 0 else ("harmed" if terminal_delta < 0 else "neutral")
            )
            if criterion == "local_phase":
                effect = (
                    "helped" if winner_side == "right" else ("harmed" if winner_side == "left" else "neutral")
                )
            else:
                effect = terminal_effect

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
            "common_task_experience": fork.get("common_task_experience") or [],
            "phase_comparison": phase_comparison,
            "comparison_criterion": criterion or None,
            "admissible_actions": fork.get("admissible_actions"),
            "phase_scope": fork.get("phase_scope") or "",
            "added_experiences": fork.get("added_experiences") or fork.get("right_experience_ids") or [],
            "left_subtree_rate": left_rate,
            "right_subtree_rate": right_rate,
            # Preserve `delta` as terminal subtree value difference for downstream compatibility;
            # expose explicit `terminal_delta`, `comparison_criterion`, `effect`, and `terminal_effect`.
            "delta": terminal_delta,
            "terminal_delta": terminal_delta,
            "winner_side": winner_side,
            "contrast_source": contrast_source,
            "effect": effect,
            "terminal_effect": terminal_effect,
            "source_leaf_ids": fork.get("source_leaf_ids") or [],
            "success_turns": fork.get("success_turns") or [],
            "failed_turns": fork.get("failed_turns") or [],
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
                "with_experience": {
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
