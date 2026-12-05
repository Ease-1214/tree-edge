"""Tree identities, leaf statistics, fork-level credit, and utility evidence."""

from dataclasses import dataclass, field
from collections import defaultdict
from copy import deepcopy
import math
import hashlib
import os
import re
import statistics


def tree_enabled(config, step):
    cfg = config.env.get("tree_experience", {})
    return bool(cfg.get("enable", False))


@dataclass
class SearchBranchState:
    uid: str
    question: str
    ground_truth: object
    data_source: str
    history: list = field(default_factory=list)
    env_history: list = field(default_factory=list)
    turns: int = 0
    done: bool = False
    task_memory: dict = field(default_factory=dict)
    last_observation: str = ""
    parent_id: str | None = None
    path: tuple = ()
    natural_sample_id: int | None = None

    def clone(self):
        return deepcopy(self)


@dataclass
class DecisionNode:
    uid: str
    node_id: str
    parent_id: str | None
    fork_id: str
    depth: int
    branch: str
    state_before: SearchBranchState
    new_experience_ids: tuple
    actual_prompt_text: str
    noexp_prompt_text: str
    actual_prompt_ids: list = field(default_factory=list)
    response_ids: list = field(default_factory=list)
    response_mask: list = field(default_factory=list)
    action: str = ""
    raw_response: str = ""
    observation: str = ""
    done: bool = False
    terminal_reward: float | None = None
    path_has_T: bool = False
    tensors: dict = field(default_factory=dict)
    valid: bool = True
    source: str = "tree"
    phase_root_node_id: str | None = None
    phase_step_index: int = 0
    teacher_prompt_text: str = ""
    parsed_action: str = ""
    executed_env_action: str = ""


@dataclass
class ForkRecord:
    fork_id: str
    uid: str
    depth: int
    left_node_id: str
    right_node_id: str
    new_experience_ids: tuple
    utility_snapshot: tuple


@dataclass
class Leaf:
    uid: str
    leaf_id: str
    node_ids: tuple
    reward: float
    data_source: str
    source: str = "tree"


@dataclass
class TreeRollout:
    nodes: dict = field(default_factory=dict)
    forks: dict = field(default_factory=dict)
    leaves: list = field(default_factory=list)
    audits: list = field(default_factory=list)
    metrics: dict = field(default_factory=dict)
    bank_snapshot: dict = field(default_factory=dict)
    invalid_action_penalty_coef: float = 0.0
    sft_difficulty_weighting: bool = False
    opsd_max_steps_per_phase: int = 1
    opsd_skip_phase1: bool = False
    sft_length_normalize: bool = False
    sft_reward_threshold: float = 0.0
    opsd_min_delta: float = 0.0
    opsd_min_right_value: float = 0.0

    def phase_nodes_for_root(self, root_node_id):
        """Return ordered DecisionNodes belonging to the macro-phase starting at root_node_id.

        Uses a lazy length-keyed index cache (Opt-4) for O(1) lookup while preserving
        exact bit-for-bit ordering for both Search-QA and ALFWorld Phase-Tree.
        """
        root = self.nodes[root_node_id]
        if root.phase_root_node_id is None:
            return [root]
        if getattr(self, "_phase_index_len", -1) != len(self.nodes):
            idx = defaultdict(list)
            for node in self.nodes.values():
                if node.phase_root_node_id is not None:
                    idx[node.phase_root_node_id].append(node)
            for lst in idx.values():
                lst.sort(key=lambda n: (int(n.phase_step_index), n.node_id))
            self._phase_index = idx
            self._phase_index_len = len(self.nodes)
        group = self._phase_index.get(root_node_id)
        if not group:
            return [root]
        return list(group)

    def evaluate_forks(self):
        self.audits = []
        leaves_by_node = defaultdict(list)
        for leaf in self.leaves:
            for nid in leaf.node_ids:
                leaves_by_node[nid].append(leaf)
        for fork in self.forks.values():
            left = leaves_by_node.get(fork.left_node_id, [])
            right = leaves_by_node.get(fork.right_node_id, [])
            if not left or not right:
                raise ValueError("Fork lacks terminal leaf evidence: " + fork.fork_id)
            left_phase_nodes = self.phase_nodes_for_root(fork.left_node_id)
            right_phase_nodes = self.phase_nodes_for_root(fork.right_node_id)
            left_seq = tuple(normalize_action(n.action) for n in left_phase_nodes)
            right_seq = tuple(normalize_action(n.action) for n in right_phase_nodes)
            same = (left_seq == right_seq)
            l_rewards = [leaf.reward for leaf in left]
            r_rewards = [leaf.reward for leaf in right]
            l_mean = subtree_value(fork.left_node_id, left)
            r_mean = subtree_value(fork.right_node_id, right)
            utility = (
                statistics.mean(fork.utility_snapshot)
                if fork.utility_snapshot
                else float("-inf")
            )
            delta = r_mean - l_mean
            informative = len(set(l_rewards + r_rewards)) > 1
            # T70: distill only real behavior changes with positive subtree
            # *mean* advantage; do not hard-filter by historical Utility or T.
            # T71 OPSD: use the observed positive mean gain directly, without
            # n_right/(n_right+1) shrinkage. Gate remains unchanged.
            left_valid = bool(self.nodes[fork.left_node_id].valid)
            right_valid = bool(self.nodes[fork.right_node_id].valid)
            min_delta = float(getattr(self, "opsd_min_delta", 0.0) or 0.0)
            min_rval = float(getattr(self, "opsd_min_right_value", 0.0) or 0.0)
            r_max = max((float(x.reward) for x in right), default=0.0)
            delta_ok = (delta >= min_delta) if min_delta > 0.0 else (delta > 0.0)
            rval_ok = (r_max >= min_rval) if min_rval > 0.0 else True
            base_gate = (
                bool(fork.new_experience_ids)
                and not same
                and delta_ok
                and rval_ok
            )
            gate = base_gate and left_valid and right_valid
            gate_blocked_invalid = base_gate and not (left_valid and right_valid)
            self.audits.append(
                dict(
                    fork_id=fork.fork_id,
                    uid=fork.uid,
                    depth=fork.depth,
                    left_phase_len=len(left_phase_nodes),
                    right_phase_len=len(right_phase_nodes),
                    left_node_id=fork.left_node_id,
                    right_node_id=fork.right_node_id,
                    new_experience_ids=list(fork.new_experience_ids),
                    utility_snapshot=list(fork.utility_snapshot),
                    utility_mean=utility,
                    left_leaf_ids=[x.leaf_id for x in left],
                    right_leaf_ids=[x.leaf_id for x in right],
                    left_rewards=l_rewards,
                    right_rewards=r_rewards,
                    left_mean=l_mean,
                    right_mean=r_mean,
                    delta=delta,
                    same_action=same,
                    informative=informative,
                    left_valid=left_valid,
                    right_valid=right_valid,
                    gate=gate,
                    gate_blocked_invalid=gate_blocked_invalid,
                    # T079-v2: uniform 1.0 on gated forks (frozen-S20 LoRA gradient
                    # probe showed uniform 1.0 improves SNR +11%, lowers fork conflict,
                    # and avoids D3-over-D1 anti-SNR bias; delta stays logged above).
                    weight=1.0 if gate else 0.0,
                    path_has_T=self.nodes[fork.left_node_id].path_has_T,
                )
            )
        return self.audits

    def training_advantages(self):
        coefficient = float(getattr(self, "invalid_action_penalty_coef", 0.0))
        base = leaf_advantages(self.leaves)
        if coefficient == 0.0:
            return base
        return {
            leaf.leaf_id: base[leaf.leaf_id] - coefficient * sum(
                not self.nodes[node_id].valid for node_id in leaf.node_ids
            )
            for leaf in self.leaves
        }

    def expanded_rows(self):
        base_advantages = leaf_advantages(self.leaves)
        coefficient = float(getattr(self, "invalid_action_penalty_coef", 0.0))
        rewards_by_uid = defaultdict(list)
        natural_rewards_by_uid = defaultdict(list)
        for leaf in self.leaves:
            rewards_by_uid[leaf.uid].append(leaf.reward)
            if getattr(leaf, "source", "") == "natural":
                natural_rewards_by_uid[leaf.uid].append(leaf.reward)
        # Skip SFT on all-correct zero-variance questions (already mastered, GRPO adv == 0),
        # while keeping all natural & tree successes on non-saturated questions (0/4..3/4).
        sft_thresh = float(getattr(self, "sft_reward_threshold", 0.0) or 0.0)
        def _is_sft_win(r_val: float) -> bool:
            return (float(r_val) >= sft_thresh) if sft_thresh > 0.0 else (float(r_val) > 0.0)

        all_correct_uids = {
            uid for uid, vals in rewards_by_uid.items()
            if len(vals) > 1 and all(_is_sft_win(r) for r in vals)
        }
        # Per-question SFT normalization:
        # - Legacy: 1 / k winning leaves per non-saturated question.
        # - T079 difficulty weighting: (1 - p_hat(uid)) / k(uid) where p_hat is the
        #   natural pass rate (0/4->1.0, 1/4->0.75, 2/4->0.50, 3/4->0.25, 4/4->0.0),
        #   applied uniformly across BOTH Guided and Plain winning leaves of uid.
        win_leaf_count_by_uid = {
            uid: sum(1 for r in vals if _is_sft_win(r))
            for uid, vals in rewards_by_uid.items()
        }
        use_diff_weight = bool(getattr(self, "sft_difficulty_weighting", False))
        sft_floor = float(
            getattr(self, "sft_difficulty_floor", None)
            or os.environ.get("TREE_EDGE_SFT_DIFFICULTY_FLOOR", "0.0")
            or 0.0
        )
        rows = []
        for leaf in sorted(self.leaves, key=lambda x: x.leaf_id):
            uid_saturated = leaf.uid in all_correct_uids
            uid_win_leaves = win_leaf_count_by_uid.get(leaf.uid, 0)
            if use_diff_weight and leaf.uid in natural_rewards_by_uid:
                nat_vals = natural_rewards_by_uid[leaf.uid]
                p_hat = sum(1.0 for r in nat_vals if _is_sft_win(r)) / float(len(nat_vals))
                q_weight = sft_floor + (1.0 - sft_floor) * max(0.0, 1.0 - p_hat)
            else:
                q_weight = sft_floor if uid_saturated else 1.0
            leaf_sft_unit = (
                q_weight / float(uid_win_leaves)
                if (_is_sft_win(leaf.reward) and q_weight > 0.0 and uid_win_leaves > 0)
                else 0.0
            )
            if leaf_sft_unit > 0.0 and bool(getattr(self, "sft_length_normalize", False)):
                valid_cnt = sum(1 for nid in leaf.node_ids if bool(self.nodes[nid].valid))
                leaf_sft_unit = leaf_sft_unit / float(max(1, valid_cnt))
            for node_id in leaf.node_ids:
                node_valid = bool(self.nodes[node_id].valid)
                node_adv = base_advantages[leaf.leaf_id] - (
                    coefficient if (coefficient != 0.0 and not node_valid) else 0.0
                )
                rows.append(
                    dict(
                        uid=leaf.uid,
                        traj_uid=leaf.leaf_id,
                        leaf_id=leaf.leaf_id,
                        node_id=node_id,
                        fork_id=self.nodes[node_id].fork_id,
                        row_id=leaf.leaf_id + ":" + node_id,
                        reward=leaf.reward,
                        advantage=node_adv,
                        kd_weight=0.0,
                        sft_weight=leaf_sft_unit if node_valid else 0.0,
                        kd_canonical=False,
                        is_padding_copy=False,
                    )
                )
        raw_max_kd = getattr(self, "opsd_max_steps_per_phase", 1)
        max_kd_steps = int(1 if raw_max_kd is None else raw_max_kd)
        skip_p1 = bool(getattr(self, "opsd_skip_phase1", False))
        first_row_by_node = {}
        for row in rows:
            first_row_by_node.setdefault(row["node_id"], row)
        for fork in self.audits:
            if not fork["gate"]:
                continue
            if skip_p1 and int(fork.get("depth", 1) or 1) == 1:
                continue
            phase_nodes = self.phase_nodes_for_root(fork["left_node_id"])
            if max_kd_steps == 1 or len(phase_nodes) <= 1:
                kd_nodes = [self.nodes[fork["left_node_id"]]]
            else:
                # Slice window FIRST (prevents grabbing steps beyond teacher_prompt_text
                # window), then filter valid nodes that have exact same-state teacher text.
                window = phase_nodes if max_kd_steps <= 0 else phase_nodes[:max_kd_steps]
                kd_nodes = [
                    n for n in window
                    if bool(n.valid) and (n.node_id == fork["left_node_id"] or bool(getattr(n, "teacher_prompt_text", "")))
                ]
                if not kd_nodes:
                    kd_nodes = [self.nodes[fork["left_node_id"]]]
            per_step_w = float(fork["weight"]) / float(len(kd_nodes))
            for kd_node in kd_nodes:
                row = first_row_by_node.get(kd_node.node_id)
                if row is not None:
                    row.update(kd_weight=per_step_w, kd_canonical=True)
        return rows

    def fork_credits(self):
        """Return every distinct-action Fork's credit, even on the same question.

        Keep the question identity for historical diagnostics, but attach the
        Fork identity to avoid collapsing multiple interventions per question.
        The KD/Reflector gates are independent of this utility accounting.
        """
        credits = {}
        for fork in self.audits:
            if fork["same_action"]:
                continue
            # Never reward experiences with positive utility credit when the
            # experience-guided Right action itself broke output formatting.
            if fork["delta"] > 0 and not bool(fork.get("right_valid", True)):
                continue
            state = self.nodes[fork["left_node_id"]].state_before
            question_id = hashlib.sha256(
                (state.data_source + "\0" + state.question).encode()
            ).hexdigest()
            for eid in fork["new_experience_ids"]:
                credits[(eid, question_id, fork["fork_id"])] = fork["delta"]
        return credits

    def question_credits(self):
        """Backward-compatible name; credits are now per Fork, not per question."""
        return self.fork_credits()


def subtree_value(node_id, leaves):
    """Recursive bottom-up node value so early-terminating branches (1 leaf)
    are weighted equally with deep subtrees (2..8 leaves) at every fork."""
    direct_rewards = []
    children_leaves = defaultdict(list)
    for leaf in leaves:
        try:
            idx = leaf.node_ids.index(node_id)
        except ValueError:
            continue
        if idx + 1 >= len(leaf.node_ids):
            direct_rewards.append(float(leaf.reward))
        else:
            children_leaves[leaf.node_ids[idx + 1]].append(leaf)
    values = direct_rewards + [
        subtree_value(child_id, child_group)
        for child_id, child_group in children_leaves.items()
    ]
    return statistics.mean(values) if values else 0.0


def normalize_action(action):
    for kind in ("search", "answer", "action"):
        match = re.search(
            r"<" + kind + r">(.*?)</" + kind + ">", action, flags=re.I | re.S
        )
        if match:
            return kind, match.group(1).strip().lower()
    return "invalid", ""


def leaf_advantages(leaves, epsilon=1e-6, scores=None):
    groups = defaultdict(dict)
    for leaf in leaves:
        reward = leaf.reward if scores is None else scores[leaf.leaf_id]
        previous = groups[leaf.uid].setdefault(leaf.leaf_id, reward)
        if previous != reward:
            raise ValueError("A leaf has inconsistent rewards")
    result = {}
    for rewards in groups.values():
        values = list(rewards.values())
        mean = statistics.mean(values)
        std = statistics.stdev(values) if len(values) > 1 else 0.0
        for lid, reward in rewards.items():
            result[lid] = (reward - mean) / (std + epsilon) if std > 0 else 0.0
    return result


class QuestionEvidence:
    """Persist per-Fork credits, question-level diagnostics and pending EMA window."""

    def __init__(self, state=None):
        self.state = state or {"observations": {}, "pending": {}, "contrasts": []}

    def record(self, credits):
        for identity, delta in credits.items():
            # Accept historic (experience, question) records after checkpoint
            # restore, alongside new (experience, question, fork) credit keys.
            if len(identity) not in (2, 3):
                raise ValueError("Expected (experience, question[, fork]) credit key")
            eid, uid = identity[:2]
            pend_by_uid = self.state["pending"].setdefault(eid, {})
            is_first_in_window = uid not in pend_by_uid
            pend_by_uid.setdefault(uid, []).append(float(delta))
            obs_by_uid = self.state["observations"].setdefault(eid, {})
            if is_first_in_window and uid in obs_by_uid:
                # Re-encountered question in a new window/epoch: refresh LRU position
                # and replace stale previous-policy gains with current-policy gains.
                obs_by_uid.pop(uid, None)
            obs_by_uid.setdefault(uid, []).append(float(delta))

    def compact_observations(self, active_ids=None, max_questions_per_exp=50):
        obs = self.state.get("observations")
        if not isinstance(obs, dict):
            return
        if active_ids is not None:
            active_set = {str(x) for x in active_ids}
            for eid in list(obs.keys()):
                if str(eid) not in active_set:
                    obs.pop(eid, None)
        if max_questions_per_exp and max_questions_per_exp > 0:
            for eid, by_uid in obs.items():
                if isinstance(by_uid, dict) and len(by_uid) > max_questions_per_exp:
                    excess = len(by_uid) - max_questions_per_exp
                    for old_uid in list(by_uid.keys())[:excess]:
                        by_uid.pop(old_uid, None)

    def statistics(self, eid, max_questions_per_exp=50):
        by_uid = self.state["observations"].get(eid, {})
        raw_lists = list(by_uid.values())
        if max_questions_per_exp and max_questions_per_exp > 0 and len(raw_lists) > max_questions_per_exp:
            raw_lists = raw_lists[-max_questions_per_exp:]
        values = [statistics.mean(x) for x in raw_lists if x]
        n = len(values)
        mean = statistics.mean(values) if n else 0.0
        sd = statistics.stdev(values) if n > 1 else 0.0
        se = sd / math.sqrt(n) if n > 1 else None
        return dict(
            n=n,
            mean=mean,
            sample_std=sd,
            standard_error=se,
            upper_2se=mean + 2 * se if se is not None else None,
        )

    def merge_window(
        self,
        bank,
        step,
        beta=0.15,
        management_interval_steps=5,
        negative_utility_threshold=None,
        ema_min_full_samples=5,
    ):
        """EMA over per-Fork gains; active-window consecutive-negative tracking.

        Only active windows with strictly negative delta advance the streak;
        strictly positive windows reset it; zero-delta or inactive windows
        leave utility and streak unchanged. Hard deletion is performed later
        by ExperienceMemory.evict_excess_experiences.
        """
        updates = []
        for pool in ("task_experiences", "step_experiences"):
            for item in bank.get(pool, []):
                eid = item["experience_id"]
                pending = self.state["pending"].get(eid, {})
                evidence = item.get("evidence")
                if not isinstance(evidence, dict):
                    evidence = {}
                    item["evidence"] = evidence
                evidence["tree_question_statistics"] = self.statistics(eid)
                legacy_inactive = int(evidence.pop("consecutive_inactive_windows", 0) or 0)
                evidence["consecutive_negative_windows"] = max(
                    int(evidence.get("consecutive_negative_windows", 0) or 0),
                    legacy_inactive,
                )
                evidence.setdefault("last_negative_management_step", None)
                if pending:
                    # Question-level macro-average (1 question = 1 vote), aligned with
                    # EDGE, CoSAC, and QuestionEvidence.statistics(upper_2se).
                    q_means = [statistics.mean(values) for values in pending.values() if values]
                    fork_count = sum(len(values) for values in pending.values())
                    delta = statistics.mean(q_means)
                    old = float(item.get("utility", 0.0))
                    min_full = int(ema_min_full_samples or 0)
                    effective_beta = (
                        beta * min(1.0, len(q_means) / float(min_full))
                        if min_full > 0
                        else beta
                    )
                    new = (1.0 - effective_beta) * old + effective_beta * delta
                    item["utility"] = new
                    evidence["last_updated_step"] = step

                    neg_reason = None
                    if delta < 0:
                        neg_reason = "observed_negative_delta"
                        evidence["consecutive_negative_windows"] = (
                            int(evidence.get("consecutive_negative_windows", 0) or 0) + 1
                        )
                        evidence["last_negative_management_step"] = int(step)
                        evidence["last_negative_window_reason"] = neg_reason
                    elif delta > 0:
                        evidence["consecutive_negative_windows"] = 0
                        evidence["last_negative_management_step"] = None
                        evidence["last_negative_window_reason"] = None
                    updates.append(dict(
                        experience_id=eid,
                        old_utility=old,
                        utility=new,
                        delta_window=delta,
                        group_count=len(q_means),
                        fork_count=fork_count,
                        effective_beta=effective_beta,
                        consecutive_negative_windows=evidence["consecutive_negative_windows"],
                        negative_window_reason=neg_reason,
                    ))
        self.state["pending"] = {}
        return updates


def fork_reflector_examples(tree):
    examples = []
    for audit in tree.audits:
        if audit["same_action"] or not (
            max(audit["left_rewards"]) <= 0.0
            and max(audit["right_rewards"]) > 0.0
            or max(audit["right_rewards"]) <= 0.0
            and max(audit["left_rewards"]) > 0.0
        ):
            continue
        left = tree.nodes[audit["left_node_id"]]
        right = tree.nodes[audit["right_node_id"]]
        state = left.state_before
        examples.append(
            dict(
                task=state.question,
                question_id=hashlib.sha256(
                    (state.data_source + "\0" + state.question).encode()
                ).hexdigest(),
                fork_depth=left.depth,
                common_task_experience=(
                    deepcopy(state.task_memory) if left.depth > 1 else {}
                ),
                task_type="unknown",
                anchor_obs=state.last_observation,
                search_history=deepcopy(state.history),
                fork_id=audit["fork_id"],
                delta=audit["delta"],
                effect=(
                    "helped"
                    if audit["delta"] > 0
                    else "harmed" if audit["delta"] < 0 else "neutral"
                ),
                traj_uid=audit["right_leaf_ids"][0],
                no_exp_traj_uid=audit["left_leaf_ids"][0],
                source_leaf_ids=audit["left_leaf_ids"] + audit["right_leaf_ids"],
                added_experiences=[
                    deepcopy(x)
                    for pool in ("task_experiences", "step_experiences")
                    for x in tree.bank_snapshot.get(pool, [])
                    if x["experience_id"] in audit["new_experience_ids"]
                ],
                paired_rollout={
                    "with_experience": {
                        "action": right.action,
                        "score": audit.get("right_mean", statistics.mean(audit["right_rewards"])),
                        "successes": sum(audit["right_rewards"]),
                        "total": len(audit["right_rewards"]),
                        "experience_ids": audit["new_experience_ids"],
                    },
                    "without_experience": {
                        "action": left.action,
                        "score": audit.get("left_mean", statistics.mean(audit["left_rewards"])),
                        "successes": sum(audit["left_rewards"]),
                        "total": len(audit["left_rewards"]),
                    },
                },
            )
        )
    return examples


def select_reflector_examples(examples):
    selected = {}
    for item in sorted(examples, key=lambda x: (-abs(x["delta"]), x["fork_id"])):
        selected.setdefault(item["question_id"], item)
    return list(selected.values())[:10]


# --------------------------------------------------------------------------- #
# T069: reflector material = hardest solvable questions of the current batch   #
# --------------------------------------------------------------------------- #

import random as _random


def _bank_lookup(bank):
    table = {}
    for pool in ("task_experiences", "step_experiences"):
        for item in bank.get(pool, []) or []:
            table[str(item.get("experience_id"))] = item
    return table


def _experience_line(item):
    head = item.get("title") or item.get("trigger") or item.get("when_to_apply") or ""
    body = item.get("principle") or item.get("recommended_action") or ""
    return (head + (": " if head and body else "") + body).strip()


def _turn_records(tree, leaf, lookup):
    turns = []
    for node_id in leaf.node_ids:
        node = tree.nodes[node_id]
        task_ids = list((node.state_before.task_memory or {}).get("experience_ids", []) or [])
        if node.depth == 1 and node.branch == "R" and node.new_experience_ids:
            task_ids = list(node.new_experience_ids)
        if node.depth > 1:
            step_ids = list(node.new_experience_ids) or list(getattr(node.state_before, "active_exp_ids", ()) or ())
        else:
            step_ids = []
        turns.append(dict(
            node_id=node_id,
            depth=node.depth,
            task_experiences=[_experience_line(lookup[e]) for e in task_ids if e in lookup],
            step_experiences=[_experience_line(lookup[e]) for e in step_ids if e in lookup],
            task_experience_ids=task_ids,
            step_experience_ids=step_ids,
            experience_ids=task_ids + step_ids,
            action=node.action,
            valid=bool(node.valid),
            raw_response=str(node.raw_response or ""),
            parsed_action=str(getattr(node, "parsed_action", "") or ""),
            executed_env_action=str(getattr(node, "executed_env_action", "") or ""),
            observation=node.observation,
        ))
    return turns


def trajectory_reflector_examples(
    tree, k=10, seed=0, zero_success_quota=0, sampling="random",
    balance_action_families=False, include_positive_rescues=False, diagnostics=None,
    dedup_across_depths=True,
    preserve_depth_buckets=False,
):
    """Select same-state fork contrasts and complete paths for Reflector v3."""
    from agent_system.tree.reflector_selection_v3 import select_reflector_forks
    return select_reflector_forks(
        tree, k=k, seed=seed, zero_success_quota=zero_success_quota,
        sampling=sampling, balance_action_families=balance_action_families,
        include_positive_rescues=include_positive_rescues,
        diagnostics=diagnostics,
        dedup_across_depths=dedup_across_depths,
        preserve_depth_buckets=preserve_depth_buckets,
    )

