"""Reflector v3: choose informative same-state forks, then full root-to-leaf paths.

T079-v2 simplification (subtraction):
- Binary action eligibility (both valid, distinct, not near-duplicate search).
- On Depth 1 (before any search), exclude Turn-1 pure blind guesses
  (`answer/answer` and `answer/search` where `<answer>` beat `<search>`).
- Symmetric `_paired_leaves`: any `rrate != lrate` fork with valid winning and
  losing leaves (no asymmetric D1 `>= 0.5` penalty).
- Depth-bucket FIRST (D1 / D2 / D>=3), then uniform random sampling per bucket
  with cross-bucket unique questions (no `|delta|` ranking, no action-difference
  scoring, no forced action-family round-robin).
"""
from __future__ import annotations

from collections import defaultdict
from difflib import SequenceMatcher
import random
import re
import statistics

from agent_system.tree.core import _bank_lookup, _turn_records, normalize_action


def _first_diverging_phase_actions(tree, audit):
    """Return (left_action, right_action) at the first diverging step in a phase.

    For single-step Search-QA forks, this returns (lnode.action, rnode.action)
    identically. For multi-step ALFWorld Phase forks (e.g. step 0 both go to
    microwave, step 1 open vs heat), this surfaces the exact diverging step.
    """
    lnode = tree.nodes[audit["left_node_id"]]
    rnode = tree.nodes[audit["right_node_id"]]
    if not hasattr(tree, "phase_nodes_for_root"):
        return lnode.action, rnode.action
    l_phase = tree.phase_nodes_for_root(audit["left_node_id"])
    r_phase = tree.phase_nodes_for_root(audit["right_node_id"])
    if len(l_phase) <= 1 and len(r_phase) <= 1:
        return lnode.action, rnode.action
    n_min = min(len(l_phase), len(r_phase))
    for i in range(n_min):
        if normalize_action(l_phase[i].action) != normalize_action(r_phase[i].action):
            return l_phase[i].action, r_phase[i].action
    if len(l_phase) != len(r_phase):
        la = l_phase[n_min].action if len(l_phase) > n_min else "<action>phase_end</action>"
        ra = r_phase[n_min].action if len(r_phase) > n_min else "<action>phase_end</action>"
        return la, ra
    return lnode.action, rnode.action


def _action_difference(left: str, right: str):
    """Binary action eligibility check (returns 1.0 if distinct & valid, else None)."""
    lk, lt = normalize_action(left)
    rk, rt = normalize_action(right)
    if lk == "invalid" or rk == "invalid":
        return None
    if (lk, lt) == (rk, rt):
        return None
    _q_pair = None
    if lk == rk == "search":
        _q_pair = (lt, rt)
    elif lk == rk == "action" and lt.startswith("search[") and rt.startswith("search["):
        _q_pair = (lt[7:].rstrip("]"), rt[7:].rstrip("]"))
    if _q_pair is not None:
        ql, qr = _q_pair
        tokens = lambda s: set(re.findall(r"[\w]+", s.casefold()))
        x, y = tokens(ql), tokens(qr)
        jaccard = len(x & y) / max(1, len(x | y))
        sequence = SequenceMatcher(None, ql.casefold(), qr.casefold()).ratio()
        if jaccard >= 0.90 or (jaccard >= 0.83 and sequence >= 0.83):
            return None
    return 1.0


def _is_turn1_blind_guess(left: str, right: str, fork_depth: int, winner_side: str) -> bool:
    """Before any search (depth == 1), filter out uninformative Turn-1 blind guesses.

    Excludes:
    - `answer/answer` (pure blind guess vs blind guess)
    - `answer/search` where the `<answer>` side won (lucky blind guess beating search)
    Keeps `search/search` and `answer/search` where `<search>` beat `<answer>`.
    """
    if int(fork_depth or 1) != 1:
        return False
    lk, _ = normalize_action(left)
    rk, _ = normalize_action(right)
    if lk == "answer" and rk == "answer":
        return True
    winner_kind = rk if winner_side == "right" else lk
    if {lk, rk} == {"answer", "search"} and winner_kind == "answer":
        return True
    return False


def _downstream_experience_count(tree, leaf, fork_depth):
    """Exclude task/step differences at the studied fork itself."""
    return sum(
        bool(tree.nodes[n].new_experience_ids)
        for n in leaf.node_ids
        if tree.nodes[n].depth > fork_depth
    )


def _paired_leaves(tree, audit, leaves, *, include_positive_rescues=False):
    """Find one EM=1 vs EM=0 pair at a fork (symmetric across depths, no D1 >=0.5 penalty)."""
    left_node, right_node = audit["left_node_id"], audit["right_node_id"]
    left = [leaves[k] for k in audit["left_leaf_ids"] if k in leaves]
    right = [leaves[k] for k in audit["right_leaf_ids"] if k in leaves]
    if not left or not right:
        return None
    lrate = float(audit.get("left_mean", statistics.mean(x.reward for x in left)))
    rrate = float(audit.get("right_mean", statistics.mean(x.reward for x in right)))
    left_valid = bool(getattr(tree.nodes.get(left_node), "valid", True))
    right_valid = bool(getattr(tree.nodes.get(right_node), "valid", True))
    if not (left_valid and right_valid):
        return None
    is_noexp_fork = not bool(audit.get("new_experience_ids"))
    _raw_md = getattr(tree, "opsd_min_delta", None)
    _raw_mr = getattr(tree, "opsd_min_right_value", None)
    _cfg_cont = (_raw_md is not None and float(_raw_md) > 0.0) or (_raw_mr is not None and float(_raw_mr) > 0.0)
    is_continuous = _cfg_cont or any(0.0 < float(x.reward) < 1.0 - 1e-6 for x in left + right)
    min_delta = float(_raw_md) if (_raw_md is not None and is_continuous) else (0.15 if is_continuous else 0.0)
    min_win_r = float(_raw_mr) if (_raw_mr is not None and is_continuous) else (0.50 if is_continuous else 0.0)

    def _select_pair_sets(win_side, lose_side, win_rate, lose_rate):
        if is_continuous:
            if (win_rate - lose_rate) < min_delta:
                return [], []
            w_cands = [x for x in win_side if float(x.reward) >= min_win_r]
            if not w_cands:
                return [], []
            best_w = max(w_cands, key=lambda x: float(x.reward))
            l_cands = [x for x in lose_side if float(best_w.reward) - float(x.reward) >= min_delta]
            if not l_cands:
                return [], []
            return w_cands, l_cands
        return (
            [x for x in win_side if float(x.reward) > 0.0],
            [x for x in lose_side if float(x.reward) <= 0.0],
        )

    depth_here = int(getattr(tree.nodes.get(left_node), "depth", 1) or 1)
    is_phase_step = hasattr(tree, "phase_nodes_for_root") and (not is_continuous) and depth_here >= 2
    if is_phase_step:
        def lf_done(lf):
            return (
                any(tree.nodes[nid].depth > depth_here for nid in lf.node_ids if nid in tree.nodes)
                or float(lf.reward) > 0.0
            )

        l_phase = tree.phase_nodes_for_root(left_node)
        r_phase = tree.phase_nodes_for_root(right_node)
        l_done_leaves = [lf for lf in left if lf_done(lf)]
        l_fail_leaves = [lf for lf in left if not lf_done(lf)]
        r_done_leaves = [lf for lf in right if lf_done(lf)]
        r_fail_leaves = [lf for lf in right if not lf_done(lf)]

        if r_done_leaves and not l_done_leaves:
            if include_positive_rescues or is_noexp_fork:
                wins, losses = r_done_leaves, list(left)
                winner_side = "right"
            else:
                return None
        elif l_done_leaves and not r_done_leaves:
            wins, losses = l_done_leaves, list(right)
            winner_side = "left"
        elif r_done_leaves and l_done_leaves:
            if (include_positive_rescues or is_noexp_fork) and len(r_phase) + 2 <= len(l_phase):
                wins, losses = r_done_leaves, (l_fail_leaves or list(left))
                winner_side = "right"
            elif len(l_phase) + 2 <= len(r_phase):
                wins, losses = l_done_leaves, (r_fail_leaves or list(right))
                winner_side = "left"
            else:
                return None
        else:
            return None
    elif (include_positive_rescues or is_noexp_fork) and rrate > lrate:
        wins, losses = _select_pair_sets(right, left, rrate, lrate)
        winner_side = "right"
    elif lrate > rrate:
        wins, losses = _select_pair_sets(left, right, lrate, rrate)
        winner_side = "left"
    else:
        return None
    if not wins or not losses:
        return None
    depth = tree.nodes[left_node].depth
    pairs = [
        (w, l) for w in wins for l in losses
        if (not is_continuous) or (float(w.reward) - float(l.reward) >= min_delta)
    ]
    if not pairs:
        return None
    # Prefer the leaf pair with minimal downstream experience injections so the
    # trajectory contrast stays focused on the fork decision itself.
    pairs.sort(key=lambda pair: (
        _downstream_experience_count(tree, pair[0], depth)
        + _downstream_experience_count(tree, pair[1], depth),
        abs(len(pair[0].node_ids) - len(pair[1].node_ids)),
        len(pair[0].node_ids) + len(pair[1].node_ids),
        pair[0].leaf_id, pair[1].leaf_id,
    ))
    return pairs[0], lrate, rrate, winner_side


def _count_by_family(items):
    counts = defaultdict(int)
    for c in items:
        fam = str(c.get("action_family") or "other")
        counts[fam] += 1
    return dict(counts)


def _bucket_index(depth: int) -> int:
    d = int(depth or 1)
    return 1 if d == 1 else (2 if d == 2 else 3)


def _stratified_random_bucket_select(
    candidates,
    *,
    k=12,
    per_bucket=4,
    seed=0,
    dedup_across_depths=True,
    preserve_depth_buckets=False,
):
    """Bucket by depth (D1 / D2 / D>=3) FIRST, then uniformly sample distinct questions.

    Within each depth bucket, candidates are shuffled uniformly (seeded) and
    deduplicated by `(fork_id, question_key)`. When `dedup_across_depths=True`,
    slots are drawn in round-robin `D1 -> D2 -> D3` order enforcing unique
    `question_key` (and `uid` if present) across all selected contrasts, with
    backfill if any bucket has fewer than `per_bucket` items.
    """
    rng = random.Random(seed)
    if preserve_depth_buckets:
        depth_keys = sorted({max(1, int(c.get("fork_depth", 1) or 1)) for c in candidates}) or [1, 2, 3]
        buckets = {d: [] for d in depth_keys}
        for c in candidates:
            buckets[max(1, int(c.get("fork_depth", 1) or 1))].append(c)
    else:
        depth_keys = [1, 2, 3]
        buckets = {1: [], 2: [], 3: []}
        for c in candidates:
            buckets[_bucket_index(c.get("fork_depth", 1))].append(c)

    deduped_buckets = {}
    for b_idx in depth_keys:
        items = list(buckets[b_idx])
        rng.shuffle(items)
        seen_forks = set()
        seen_q = set()
        seen_u = set()
        clean = []
        for c in items:
            fid = c.get("fork_id")
            qkey = c.get("question_key")
            uid = c.get("uid")
            if (fid and fid in seen_forks) or (qkey and qkey in seen_q) or (uid and uid in seen_u):
                continue
            if fid:
                seen_forks.add(fid)
            if qkey:
                seen_q.add(qkey)
            if uid:
                seen_u.add(uid)
            clean.append(c)
        deduped_buckets[b_idx] = clean

    # Round-robin interleave D1 -> D2 -> D3 so tail retention (`[-600:]`),
    # reversed audit sampling, and finite-k slicing stay depth-balanced.
    all_deduped = []
    max_bucket_len = max((len(deduped_buckets[b]) for b in depth_keys), default=0)
    for idx in range(max_bucket_len):
        for b_idx in depth_keys:
            if idx < len(deduped_buckets[b_idx]):
                all_deduped.append(deduped_buckets[b_idx][idx])
    if not dedup_across_depths:
        return all_deduped[:k], all_deduped

    selected = []
    used_forks = set()
    used_q = set()
    used_u = set()
    cursors = {b: 0 for b in depth_keys}
    taken_per_bucket = {b: 0 for b in depth_keys}

    def _take_next(b_idx):
        arr = deduped_buckets[b_idx]
        while cursors[b_idx] < len(arr):
            c = arr[cursors[b_idx]]
            cursors[b_idx] += 1
            fid = c.get("fork_id")
            qkey = c.get("question_key")
            uid = c.get("uid")
            if (fid and fid in used_forks) or (qkey and qkey in used_q) or (uid and uid in used_u):
                continue
            if fid:
                used_forks.add(fid)
            if qkey:
                used_q.add(qkey)
            if uid:
                used_u.add(uid)
            selected.append(c)
            taken_per_bucket[b_idx] += 1
            return True
        return False

    for _ in range(per_bucket):
        for b_idx in depth_keys:
            if len(selected) >= k:
                break
            if taken_per_bucket[b_idx] < per_bucket:
                _take_next(b_idx)

    # Backfill remaining slots up to k from non-empty buckets in round-robin order
    while len(selected) < k:
        progressed = False
        for b_idx in depth_keys:
            if len(selected) >= k:
                break
            if _take_next(b_idx):
                progressed = True
        if not progressed:
            break

    return selected, all_deduped


def select_window_reflector_contrasts(
    candidates,
    *,
    k=12,
    per_bucket=4,
    seed=0,
    balance_action_families=False,
    include_positive_rescues=False,
    zero_success_quota=0,
    natural_phase_buckets=False,
    diagnostics=None,
):
    """Uniformly sample up to k depth-stratified, distinct-question contrasts from a window."""
    del balance_action_families  # retired in T079-v2 (kept in signature for compatibility)
    if not candidates or k <= 0:
        if isinstance(diagnostics, dict):
            diagnostics.update(
                eligible_by_family={},
                deduped_by_family={},
                selected_by_family={},
                selected_by_source={},
            )
        return []

    eligible = []
    zero_success_pool = []
    for item in candidates:
        raw_source = str(item.get("contrast_source") or "")
        if raw_source == "zero_success_failure":
            if int(zero_success_quota or 0) > 0 or natural_phase_buckets:
                zero_success_pool.append(item)
            continue
        left_action = str(item.get("left_action") or "")
        right_action = str(item.get("right_action") or "")
        if _action_difference(left_action, right_action) is None:
            continue
        lrate = float(item.get("left_subtree_rate") or 0.0)
        rrate = float(item.get("right_subtree_rate") or 0.0)
        _exp_win = str(item.get("winner_side") or "").strip().lower()
        if rrate == lrate and _exp_win not in ("left", "right"):
            continue
        winner_side = _exp_win if _exp_win in ("left", "right") else ("right" if rrate > lrate else "left")
        if winner_side == "right" and not include_positive_rescues and raw_source != "noexp_fork":
            continue
        fork_depth = int(item.get("fork_depth") or 1)
        if _is_turn1_blind_guess(left_action, right_action, fork_depth, winner_side):
            continue
        contrast_source = raw_source or ("positive_rescue" if winner_side == "right" else "interference")
        action_family = "/".join(sorted([
            normalize_action(left_action)[0],
            normalize_action(right_action)[0],
        ]))
        eligible.append({
            "fork_id": str(item.get("fork_id") or ""),
            "fork_depth": fork_depth,
            "action_family": action_family,
            "contrast_source": contrast_source,
            "question_key": (
                str(item.get("data_source") or ""),
                str(item.get("task") or "").strip().casefold(),
            ),
            "item": item,
        })

    # Reserve up to `zero_success_quota` slots FIRST for task families that still
    # have ZERO winning contrasts in this window (automatic per-family annealing:
    # once a family achieves any win in the window, it stops entering Section B!).
    zs_quota = max(0, int(zero_success_quota or 0))
    solved_families = {
        str(c["item"].get("data_source") or "")
        for c in eligible
        if str(c["item"].get("data_source") or "")
    }
    added_zs = []
    if zs_quota > 0 and zero_success_pool:
        rng_zs = random.Random(seed + 17)
        # Keep only families with 0 winning contrasts in this window
        unsolved_pool = [
            it for it in zero_success_pool
            if str(it.get("data_source") or "") not in solved_families
        ]
        rng_zs.shuffle(unsolved_pool)
        seen_ds = set()
        used_tasks_zs = set()
        for it in unsolved_pool:
            if len(added_zs) >= min(zs_quota, k):
                break
            tk = str(it.get("task") or "").strip().casefold()
            ds = str(it.get("data_source") or "")
            if tk in used_tasks_zs or (ds and ds in seen_ds):
                continue
            seen_ds.add(ds)
            used_tasks_zs.add(tk)
            added_zs.append(it)
        for it in unsolved_pool:
            if len(added_zs) >= min(zs_quota, k):
                break
            tk = str(it.get("task") or "").strip().casefold()
            if tk in used_tasks_zs:
                continue
            used_tasks_zs.add(tk)
            added_zs.append(it)

    if natural_phase_buckets:
        # User-locked simplified natural-phase rule:
        # Group strictly by actual present phase depths (no fixed 3 or 4 phases).
        # Per present phase: up to `per_bucket` (4) items, prioritizing win-vs-loss
        # (1-per-family diversity first), filling shortfall with pure-failure traces
        # from that phase (unsolved families prioritized), never padding absent phases.
        rng_np = random.Random(seed + 31)
        by_depth_win = defaultdict(list)
        for c in eligible:
            by_depth_win[max(1, int(c.get("fork_depth") or 1))].append(c)
        by_depth_fail = defaultdict(list)
        for it in zero_success_pool:
            by_depth_fail[max(1, int(it.get("fork_depth") or 1))].append(it)
        present_depths = sorted(set(by_depth_win.keys()) | set(by_depth_fail.keys()))
        selected = []
        added_zs_np = []
        used_q_np = set()
        for d in present_depths:
            phase_limit = min(per_bucket, k - len(selected) - len(added_zs_np))
            if phase_limit <= 0:
                break
            w_arr = list(by_depth_win.get(d, []))
            rng_np.shuffle(w_arr)
            seen_f_d = set()
            taken_d = 0
            for c in w_arr:
                if taken_d >= phase_limit:
                    break
                ds = str(c["item"].get("data_source") or "")
                qk = c["question_key"]
                if qk in used_q_np or (ds and ds in seen_f_d):
                    continue
                selected.append(c)
                used_q_np.add(qk)
                if ds:
                    seen_f_d.add(ds)
                taken_d += 1
            for c in w_arr:
                if taken_d >= phase_limit:
                    break
                qk = c["question_key"]
                if qk in used_q_np:
                    continue
                selected.append(c)
                used_q_np.add(qk)
                taken_d += 1
            if taken_d < phase_limit and by_depth_fail.get(d):
                # Never backfill already-solved families into Section B ("0% success" header)
                f_arr = [
                    it for it in by_depth_fail[d]
                    if str(it.get("data_source") or "") not in solved_families
                ]
                rng_np.shuffle(f_arr)
                for it in f_arr:
                    if taken_d >= phase_limit:
                        break
                    qk = (str(it.get("data_source") or ""), str(it.get("task") or "").strip().casefold())
                    if qk in used_q_np:
                        continue
                    added_zs_np.append(it)
                    used_q_np.add(qk)
                    taken_d += 1
        deduped = list(selected)
        added_zs = added_zs_np
        out_items = [c["item"] for c in selected] + added_zs
    else:
        reg_k = max(0, k - len(added_zs))
        selected, deduped = _stratified_random_bucket_select(
            eligible,
            k=reg_k,
            per_bucket=per_bucket,
            seed=seed,
            dedup_across_depths=True,
        )
        out_items = [c["item"] for c in selected] + added_zs
    if isinstance(diagnostics, dict):
        diagnostics["eligible_by_family"] = _count_by_family(eligible)
        diagnostics["deduped_by_family"] = _count_by_family(deduped)
        diagnostics["selected_by_family"] = _count_by_family(selected)
        src_counts = defaultdict(int)
        for c in selected:
            src_counts[str(c.get("contrast_source") or "interference")] += 1
        if added_zs:
            src_counts["zero_success_failure"] = len(added_zs)
        diagnostics["selected_by_source"] = dict(src_counts)
    return out_items


def select_reflector_forks(
    tree,
    *,
    k=10,
    seed=0,
    zero_success_quota=0,
    sampling="random",
    balance_action_families=False,
    include_positive_rescues=False,
    diagnostics=None,
    dedup_across_depths=True,
    preserve_depth_buckets=False,
):
    """Select eligible same-state fork contrasts via depth-bucketed uniform random sampling."""
    del balance_action_families  # retired in T079-v2 (kept in signature for compatibility)
    zs_quota = max(0, int(zero_success_quota or 0))
    if sampling not in ("ranked", "random"):
        raise ValueError(f"Unknown fork sampling mode: {sampling}")
    lookup = _bank_lookup(tree.bank_snapshot)
    leaves = {leaf.leaf_id: leaf for leaf in tree.leaves}
    rates_by_uid = defaultdict(list)
    for leaf in tree.leaves:
        rates_by_uid[leaf.uid].append(leaf.reward)

    raw_candidates = []
    for audit in tree.audits:
        lnode = tree.nodes[audit["left_node_id"]]
        rnode = tree.nodes[audit["right_node_id"]]
        if lnode.depth != rnode.depth or lnode.uid != rnode.uid:
            continue
        eff_left_action, eff_right_action = _first_diverging_phase_actions(tree, audit)
        if _action_difference(eff_left_action, eff_right_action) is None:
            continue
        pair = _paired_leaves(tree, audit, leaves, include_positive_rescues=include_positive_rescues)
        if pair is None:
            continue
        (success, failure), lrate, rrate, winner_side = pair
        if _is_turn1_blind_guess(eff_left_action, eff_right_action, lnode.depth, winner_side):
            continue
        contrast_source = (
            "noexp_fork"
            if not audit.get("new_experience_ids")
            else ("positive_rescue" if winner_side == "right" else "interference")
        )
        action_family = "/".join(sorted([
            normalize_action(eff_left_action)[0],
            normalize_action(eff_right_action)[0],
        ]))
        question_key = (
            lnode.state_before.data_source,
            lnode.state_before.question.strip().casefold(),
        )
        raw_candidates.append(dict(
            uid=lnode.uid,
            question_key=question_key,
            audit=audit,
            fork_id=audit["fork_id"],
            action_distinction=1.0,
            action_family=action_family,
            winner_side=winner_side,
            contrast_source=contrast_source,
            success=success,
            failure=failure,
            root=lnode.depth == 1,
            lrate=lrate,
            rrate=rrate,
            strict=True,
            fork_depth=lnode.depth,
            left=lnode,
            right=rnode,
            eff_left_action=eff_left_action,
            eff_right_action=eff_right_action,
        ))

    selected, deduped = _stratified_random_bucket_select(
        raw_candidates,
        k=k,
        per_bucket=4,
        seed=seed,
        dedup_across_depths=dedup_across_depths,
        preserve_depth_buckets=preserve_depth_buckets,
    )
    if isinstance(diagnostics, dict):
        diagnostics["eligible_by_family"] = _count_by_family(raw_candidates)
        diagnostics["deduped_by_family"] = _count_by_family(deduped)
        diagnostics["selected_by_family"] = _count_by_family(selected)

    result = []
    for c in selected:
        audit, left, right = c["audit"], c["left"], c["right"]
        common_state = left.state_before
        depth = c["fork_depth"]
        continuous = (
            float(getattr(tree, "opsd_min_delta", 0.0) or 0.0) > 0.0
            or float(getattr(tree, "opsd_min_right_value", 0.0) or 0.0) > 0.0
            or any(0.0 < float(r) < 1.0 - 1e-6 for r in audit["left_rewards"] + audit["right_rewards"])
        )
        comparison = {"criterion": "terminal_subtree_value"}
        if depth >= 2 and not continuous and hasattr(tree, "phase_nodes_for_root"):
            def completed(leaf):
                return bool(float(leaf.reward) > 0.0 or any(
                    tree.nodes[n].depth > depth for n in leaf.node_ids if n in tree.nodes
                ))
            comparison = {
                "criterion": "local_phase",
                "left_phase_steps": len(tree.phase_nodes_for_root(audit["left_node_id"])),
                "right_phase_steps": len(tree.phase_nodes_for_root(audit["right_node_id"])),
                "left_phase_completed": any(completed(leaves[k]) for k in audit["left_leaf_ids"] if k in leaves),
                "right_phase_completed": any(completed(leaves[k]) for k in audit["right_leaf_ids"] if k in leaves),
            }
        comparison["winner_side"] = c["winner_side"]
        comparison["left_terminal_subtree_value"] = float(c["lrate"])
        comparison["right_terminal_subtree_value"] = float(c["rrate"])
        comparison["terminal_delta"] = float(c["rrate"] - c["lrate"])
        comparison["better_leaf_terminal_reward"] = float(c["success"].reward)
        comparison["worse_leaf_terminal_reward"] = float(c["failure"].reward)
        task_ids = list((common_state.task_memory or {}).get("experience_ids", []) or [])
        common_task_exps = [
            {
                "experience_id": eid,
                "trigger": lookup[eid].get("trigger") or lookup[eid].get("when_to_apply") or lookup[eid].get("title") or "",
                "recommended_action": lookup[eid].get("recommended_action") or lookup[eid].get("principle") or "",
                "avoid_action": lookup[eid].get("avoid_action") or "",
            }
            for eid in task_ids if eid in lookup
        ] if c["fork_depth"] > 1 else []
        added_exps = [
            {
                "experience_id": eid,
                "trigger": lookup[eid].get("trigger") or lookup[eid].get("when_to_apply") or lookup[eid].get("title") or "",
                "recommended_action": lookup[eid].get("recommended_action") or lookup[eid].get("principle") or "",
                "avoid_action": lookup[eid].get("avoid_action") or "",
            }
            for eid in right.new_experience_ids if eid in lookup
        ]
        result.append({
            "mode": "trajectory_pair",
            "reflector_version": "v3",
            "task": common_state.question,
            "data_source": common_state.data_source,
            "fork_id": audit["fork_id"],
            "fork_depth": c["fork_depth"],
            "divergence_depth": c["fork_depth"],
            "fork_tier": "strict",
            "leaf_success_rate": statistics.mean(rates_by_uid[c["uid"]]),
            "n_leaves": len(rates_by_uid[c["uid"]]),
            "common_task_experience": common_task_exps,
            "phase_comparison": comparison,
            "admissible_actions": getattr(common_state, "admissible_actions", None),
            "phase_scope": getattr(common_state, "last_milestone_type", ""),
            "added_experiences": added_exps,
            "common_search_history": list(common_state.history),
            "fork_observation": common_state.last_observation,
            "left_action": c.get("eff_left_action", left.action),
            "right_action": c.get("eff_right_action", right.action),
            "left_raw_response": str(getattr(left, "raw_response", "") or "")[:1000],
            "right_raw_response": str(getattr(right, "raw_response", "") or "")[:1000],
            "left_resp_tokens": int(
                sum(int(bool(x)) for x in getattr(left, "response_mask", ()) or ())
                or len(getattr(left, "response_ids", ()) or ())
            ),
            "right_resp_tokens": int(
                sum(int(bool(x)) for x in getattr(right, "response_mask", ()) or ())
                or len(getattr(right, "response_ids", ()) or ())
            ),
            "left_experience_ids": list(left.new_experience_ids),
            "right_experience_ids": list(right.new_experience_ids),
            "action_family": c["action_family"],
            "winner_side": c["winner_side"],
            "contrast_source": c["contrast_source"],
            "left_subtree_rate": c["lrate"],
            "right_subtree_rate": c["rrate"],
            "left_subtree_successes": sum(
                int((float(r) >= float(getattr(tree, "sft_reward_threshold", 0.0) or 0.0)) if float(getattr(tree, "sft_reward_threshold", 0.0) or 0.0) > 0.0 else (float(r) > 0.0))
                for r in audit["left_rewards"]
            ),
            "right_subtree_successes": sum(
                int((float(r) >= float(getattr(tree, "sft_reward_threshold", 0.0) or 0.0)) if float(getattr(tree, "sft_reward_threshold", 0.0) or 0.0) > 0.0 else (float(r) > 0.0))
                for r in audit["right_rewards"]
            ),
            "left_subtree_leaves": len(audit["left_rewards"]),
            "right_subtree_leaves": len(audit["right_rewards"]),
            "success_turns": _turn_records(tree, c["success"], lookup),
            "failed_turns": _turn_records(tree, c["failure"], lookup),
            "source_leaf_ids": [c["failure"].leaf_id, c["success"].leaf_id],
            "success_post_fork_experience_count":
                _downstream_experience_count(tree, c["success"], c["fork_depth"]),
            "failed_post_fork_experience_count":
                _downstream_experience_count(tree, c["failure"], c["fork_depth"]),
        })
    _zs_collect_cap = max(zs_quota, 4) if preserve_depth_buckets else zs_quota
    if _zs_collect_cap > 0:
        # Cold-start / pure-failure diagnostic pool for zero-win questions.
        _win_th = float(getattr(tree, "sft_reward_threshold", 0.0) or 0.0)
        zs_uids = [
            uid for uid, vals in sorted(rates_by_uid.items())
            if vals and all((float(r) < _win_th if _win_th > 0.0 else float(r) <= 0.0) for r in vals)
        ]
        rng_zs = random.Random(seed + 31)
        rng_zs.shuffle(zs_uids)
        leaves_by_uid = defaultdict(list)
        for leaf in tree.leaves:
            leaves_by_uid[leaf.uid].append(leaf)
        seen_ds = set()
        ordered_zs = []
        for uid in zs_uids:
            ds = str(leaves_by_uid[uid][0].data_source)
            if ds not in seen_ds:
                seen_ds.add(ds)
                ordered_zs.append(uid)
        for uid in zs_uids:
            if uid not in ordered_zs:
                ordered_zs.append(uid)
        fork_depths_by_node = {}
        for _audit in getattr(tree, "audits", ()) or ():
            for _k in ("left_node_id", "right_node_id"):
                _nid = _audit.get(_k)
                if _nid in tree.nodes:
                    fork_depths_by_node[_nid] = max(1, int(getattr(tree.nodes[_nid], "depth", 1) or 1))
        for uid in ordered_zs[:_zs_collect_cap]:
            uid_leaves = leaves_by_uid[uid]
            # Prefer shortest failed leaf (most focused error trace)
            rep_leaf = min(uid_leaves, key=lambda l: (len(l.node_ids), l.leaf_id))
            if not rep_leaf.node_ids:
                continue
            first_node = tree.nodes[rep_leaf.node_ids[0]]
            common_state = first_node.state_before
            # Use actual phase/fork depth (from tree.audits), NEVER raw turn-index node.depth
            # (natural rollout nodes store turn index 1..50, which would spawn phantom depth=50 buckets).
            leaf_fork_depths = [
                fork_depths_by_node[nid]
                for nid in rep_leaf.node_ids
                if nid in fork_depths_by_node
            ]
            rep_depth = max(leaf_fork_depths) if leaf_fork_depths else 1
            result.append({
                "mode": "trajectory_pair",
                "reflector_version": "v3",
                "task": common_state.question,
                "data_source": common_state.data_source,
                "fork_id": f"{uid}:zero_success_diag",
                "fork_depth": rep_depth,
                "divergence_depth": rep_depth,
                "fork_tier": "zero_success_diagnostic",
                "leaf_success_rate": 0.0,
                "n_leaves": len(uid_leaves),
                "common_task_experience": [],
                "added_experiences": [],
                "common_search_history": [],
                "fork_observation": common_state.last_observation,
                "left_action": "",
                "right_action": "",
                "left_experience_ids": [],
                "right_experience_ids": [],
                "action_family": "zero_success_diag",
                "contrast_source": "zero_success_failure",
                "winner_side": "none",
                "left_subtree_rate": 0.0,
                "right_subtree_rate": 0.0,
                "left_subtree_leaves": len(uid_leaves),
                "right_subtree_leaves": 0,
                "left_subtree_successes": 0,
                "right_subtree_successes": 0,
                "source_leaf_ids": [rep_leaf.leaf_id],
                "success_turns": [],
                "failed_turns": _turn_records(tree, rep_leaf, lookup),
            })
    return result
