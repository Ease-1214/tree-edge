"""
LLM-based experience updater for ALFWorld experience banks.

The updater consumes contrasted rollout snippets and emits structured
state-aware experiences instead of generic experiences.
"""

import json
import os
import re
import time
import threading
import queue
from typing import Any, Dict, List, Optional

try:
    from openai import OpenAI
except ImportError:
    OpenAI = None
from .experience_type_validation import validate_experience_types


class ExperienceUpdater:
    def __init__(
        self,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        model: Optional[str] = None,
        max_new_experiences_per_update: int = 5,
        max_completion_tokens: int = 2048,
        token_limit_param: str = "max_tokens",
        max_new_task_experiences: Optional[int] = None,
        max_new_step_experiences: Optional[int] = None,
    ):
        api_key = api_key or os.environ.get("EXPERIENCE_UPDATE_API_KEY")
        base_url = base_url or os.environ.get("EXPERIENCE_UPDATE_BASE_URL")
        model = model or os.environ.get("EXPERIENCE_UPDATE_MODEL")

        if not api_key or not base_url or not model:
            raise EnvironmentError(
                "ExperienceUpdater requires api_key, base_url, and model. Provide them "
                "via constructor args or EXPERIENCE_UPDATE_API_KEY, "
                "EXPERIENCE_UPDATE_BASE_URL, and EXPERIENCE_UPDATE_MODEL environment variables."
            )
        if OpenAI is None:
            raise ImportError("The 'openai' package is required to initialize ExperienceUpdater client.")

        default_timeout = float(os.environ.get("EXPERIENCE_UPDATE_TIMEOUT_SECONDS", "330.0"))
        self.client = OpenAI(api_key=api_key, base_url=base_url, max_retries=0, timeout=default_timeout)
        self._audit_request_count = 0
        if os.environ.get("T063_REFLECTOR_AUDIT") == "1":
            self.client._client.event_hooks.setdefault("request", []).append(self._audit_request)
        self.model = model
        self.max_completion_tokens = max_completion_tokens
        self.max_new_experiences_per_update = max_new_experiences_per_update
        self.max_new_task_experiences = (
            int(max_new_task_experiences) if max_new_task_experiences is not None else None
        )
        self.max_new_step_experiences = (
            int(max_new_step_experiences) if max_new_step_experiences is not None else None
        )
        self.token_limit_param = token_limit_param
        self.update_history = []
        # Safe defaults for intervals with no contrast examples.
        self.last_update_succeeded = False
        self.last_failure_reason = None
        self.last_raw_response = None
        self.last_finish_reason = None
        self.last_classification_stats = {}
        self.last_classification_decisions = []

    def _audit_request(self, request):
        self._audit_request_count += 1

    def _completion_with_deadline(self, request_kwargs, total_seconds=None):
        if total_seconds is None:
            total_seconds = float(os.environ.get("EXPERIENCE_UPDATE_DEADLINE_SECONDS", "340.0"))
        if getattr(self, "_request_thread", None) is not None and self._request_thread.is_alive():
            raise TimeoutError("Previous reflector request is still ending")
        results = queue.Queue(maxsize=1)
        deadline = time.time() + total_seconds

        transient_retries = max(0, int(os.environ.get("EXPERIENCE_UPDATE_TRANSIENT_RETRIES", "2")))

        def _is_transient_error(err) -> bool:
            status = getattr(err, "status_code", None)
            if status in (429, 502, 503, 504):
                return True
            msg = str(err)
            return any(tok in msg for tok in ("Error code: 502", "Error code: 503", "Error code: 504", "Error code: 429", "Connection reset"))

        def request():
            last_error = None
            for attempt in range(transient_retries + 1):
                remaining = deadline - time.time()
                if attempt > 0 and remaining <= 2.0:
                    break
                try:
                    req_timeout = max(0.1, remaining - 5.0) if remaining > 5.5 else max(0.1, remaining)
                    client = self.client.with_options(
                        max_retries=0, timeout=req_timeout,
                        default_headers={"X-Echo-Deadline": str(deadline)})
                    results.put((True, client.chat.completions.create(**request_kwargs)))
                    return
                except Exception as error:
                    last_error = error
                    if attempt < transient_retries and _is_transient_error(error) and (deadline - time.time()) > 15.0:
                        backoff = min(2.0 * (attempt + 1), max(0.5, deadline - time.time() - 10.0))
                        time.sleep(backoff)
                        continue
                    break
            results.put((False, last_error or TimeoutError("Reflector exceeded its total request deadline")))

        self._request_thread = threading.Thread(target=request, daemon=True)
        self._request_thread.start()
        try:
            ok, result = results.get(timeout=total_seconds)
        except queue.Empty:
            raise TimeoutError("Reflector exceeded its total request deadline") from None
        if not ok:
            raise result
        return result

    def analyze_failures(
        self,
        failed_trajectories: List[Dict],
        current_experiences: Dict,
        *,
        current_step: Optional[int] = None,
        protect_recent_steps: int = 0,
        min_exposures: Optional[int] = None,
    ) -> List[Dict]:
        self.last_classification_stats = dict(
            submitted=0, accepted=0, rejected=0,
            ambiguous=0, failed=0, invalid_type_dropped=0,
        )
        self.last_classification_decisions = []
        self.last_displayed_trajectories = []
        if not failed_trajectories:
            return []

        self.last_update_succeeded = False
        self.last_failure_reason = None
        self.last_rejected_proposals = []
        self.last_invalid_v3_dropped = 0
        try:
            next_exp_idx = self._next_exp_index(current_experiences)
            domain = self._prompt_domain(current_experiences, failed_trajectories)
            from agent_system.memory.unified_reflector import partition_two_section_examples
            max_display = 10 if domain == "webshop_v3" else 12
            displayed_trajectories, _, _ = partition_two_section_examples(
                failed_trajectories, max_display=max_display
            )
            self.last_displayed_trajectories = displayed_trajectories
            if domain == "webshop_v3":
                from agent_system.memory.webshop_reflector_v3 import build_webshop_v3_analysis_prompt
                prompt = build_webshop_v3_analysis_prompt(
                    self,
                    displayed_trajectories,
                    current_experiences,
                    next_exp_idx,
                    current_step=current_step,
                    protect_recent_steps=protect_recent_steps,
                    min_exposures=min_exposures,
                )
            elif domain == "alfworld_v3":
                from agent_system.memory.alfworld_reflector_v3 import build_alfworld_v3_analysis_prompt
                prompt = build_alfworld_v3_analysis_prompt(
                    self,
                    displayed_trajectories,
                    current_experiences,
                    next_exp_idx,
                    current_step=current_step,
                    protect_recent_steps=protect_recent_steps,
                    min_exposures=min_exposures,
                )
            elif domain == "search":
                from agent_system.memory.search_reflector_v3 import build_search_v3_analysis_prompt
                prompt = build_search_v3_analysis_prompt(
                    self,
                    displayed_trajectories,
                    current_experiences,
                    next_exp_idx,
                    current_step=current_step,
                    protect_recent_steps=protect_recent_steps,
                    min_exposures=min_exposures,
                )
            else:
                raise RuntimeError("Legacy non-tree v1 prompt path is retired; use alfworld_v3 / webshop_v3 / search.")
            self.last_prompt_domain = domain

        except (ValueError, TypeError, ImportError) as error:
            self.last_failure_reason = "prompt_" + type(error).__name__
            print(f"[ExperienceUpdater] prompt construction failed: {type(error).__name__}", flush=True)
            return []

        started = time.perf_counter()
        request_count_before = self._audit_request_count
        parsed_count = 0
        self.last_update_succeeded = False
        self.last_failure_reason = None
        self.last_raw_response = None
        self.last_finish_reason = None
        request_succeeded = False
        try:
            request_kwargs = {
                "model": self.model,
                "messages": [{"role": "user", "content": prompt}],
                self.token_limit_param: self.max_completion_tokens,
            }
            response = self._completion_with_deadline(request_kwargs)
            request_succeeded = True
            choice0 = response.choices[0]
            finish_reason = getattr(choice0, "finish_reason", None)
            self.last_finish_reason = finish_reason
            self.last_raw_response = choice0.message.content
            raw_experiences = self._parse_experiences_response(choice0.message.content)
            if finish_reason == "length" and (
                not self.last_parse_succeeded
                or getattr(self, "last_parse_used_fallback_dict", False)
            ):
                self.last_parse_succeeded = False
                self.last_update_succeeded = False
                self.last_failure_reason = "truncated_response_length"
                print(
                    "[ExperienceUpdater] Response truncated at max_completion_tokens; failing closed for retry.",
                    flush=True,
                )
                return []
            parsed_count = len(raw_experiences)
            self.last_update_succeeded = self.last_parse_succeeded
            if not self.last_parse_succeeded:
                self.last_failure_reason = "invalid_response_schema"
            if domain == "webshop_v3":
                from agent_system.memory.webshop_reflector_v3 import postprocess_webshop_v3_experiences
                _rej_ws: List[Dict] = []
                raw_experiences = postprocess_webshop_v3_experiences(
                    raw_experiences, displayed_trajectories, rejected_out=_rej_ws
                )
                self.last_rejected_proposals = _rej_ws
                self.last_invalid_v3_dropped = len(_rej_ws)
                self.last_classification_stats["submitted"] = parsed_count
                self.last_classification_stats["accepted"] = len(raw_experiences)
                self.last_classification_stats["rejected"] = len(_rej_ws)
            elif domain == "alfworld_v3":
                from agent_system.memory.alfworld_reflector_v3 import postprocess_alfworld_v3_experiences
                _rej_alf: List[Dict] = []
                raw_experiences = postprocess_alfworld_v3_experiences(
                    raw_experiences, displayed_trajectories, rejected_out=_rej_alf
                )
                self.last_rejected_proposals = _rej_alf
                self.last_invalid_v3_dropped = len(_rej_alf)
                self.last_classification_stats["submitted"] = parsed_count
                self.last_classification_stats["accepted"] = len(raw_experiences)
                self.last_classification_stats["rejected"] = len(_rej_alf)
            elif domain == "search":
                from agent_system.memory.search_reflector_v3 import postprocess_search_v3_experiences
                _rej_search: List[Dict] = []
                raw_experiences = postprocess_search_v3_experiences(
                    self, raw_experiences, displayed_trajectories, rejected_out=_rej_search
                )
                self.last_rejected_proposals = _rej_search
                self.last_invalid_v3_dropped = len(_rej_search)
                self.last_classification_stats["invalid_type_dropped"] = int(
                    getattr(self, "last_invalid_fork_type_dropped", 0)
                    + getattr(self, "last_invalid_v3_dropped", 0)
                )
                self.last_classification_stats["submitted"] = parsed_count
                self.last_classification_stats["accepted"] = len(raw_experiences)
                self.last_classification_stats["rejected"] = len(_rej_search)
                # By default, run 1 single LLM API call per reflection window.
                # Set ENABLE_EXPERIENCE_TYPE_VALIDATION=1 to enable the optional
                # second-pass type validator audit.
                enable_type_validator = os.environ.get(
                    "ENABLE_EXPERIENCE_TYPE_VALIDATION", "0"
                ).strip().lower() in ("1", "true", "yes")
                if enable_type_validator and any(t.get("fork_id") for t in failed_trajectories) and raw_experiences:
                    try:
                        raw_experiences, decisions = validate_experience_types(
                            raw_experiences, self._completion_with_deadline,
                            model=self.model,
                            token_limit_param=self.token_limit_param,
                            max_completion_tokens=self.max_completion_tokens,
                        )
                    except Exception as error:
                        self.last_classification_stats["failed"] = (
                            self.last_classification_stats["submitted"]
                        )
                        self.last_failure_reason = "classification_validation_failed"
                        self.last_update_succeeded = False
                        print("[ExperienceUpdater] classification validation failed: "
                              + type(error).__name__, flush=True)
                        return []  # fail closed; leave the live bank unchanged
                    self.last_classification_decisions = decisions
                    self.last_classification_stats["accepted"] = len(raw_experiences)
                    self.last_classification_stats["rejected"] = len(_rej_search) + sum(
                        not x["accepted"] for x in decisions
                    )
                    self.last_classification_stats["ambiguous"] = sum(
                        x["inferred_type"] == "ambiguous" for x in decisions
                    )
                    for decision in decisions:
                        if not decision["accepted"]:
                            print("[ExperienceUpdater] classification rejected: "
                                  + json.dumps(decision, ensure_ascii=False), flush=True)
            reassigned = self._reassign_exp_ids(raw_experiences, next_exp_idx)
            max_t = getattr(self, "max_new_task_experiences", None)
            max_s = getattr(self, "max_new_step_experiences", None)
            if max_t is not None or max_s is not None:
                kept = []
                n_t = n_s = 0
                for item in reassigned:
                    etype = str(item.get("experience_type") or "").strip().lower()
                    if etype == "task":
                        if max_t is None or n_t < max_t:
                            kept.append(item)
                            n_t += 1
                    elif etype == "step":
                        if max_s is None or n_s < max_s:
                            kept.append(item)
                            n_s += 1
                    else:
                        kept.append(item)
                bounded = kept
            else:
                bounded = reassigned[: self.max_new_experiences_per_update]
            self.update_history.append(
                {
                    "num_failures_analyzed": len(displayed_trajectories),
                    "num_experiences_generated": len(bounded),
                    "experience_ids": [s.get("experience_id") for s in bounded],
                }
            )
            return bounded
        except Exception as e:
            self.last_failure_reason = type(e).__name__
            api_key = getattr(getattr(self, "client", None), "api_key", None)
            safe_error = str(e).replace(api_key, "[REDACTED]") if api_key else str(e)
            print(f"[ExperienceUpdater] Error calling {self.model}: {safe_error}")
            return []
        finally:
            if os.environ.get("T063_REFLECTOR_AUDIT") == "1":
                attempts = self._audit_request_count - request_count_before
                print("T063_REFLECTOR_RESULT " + json.dumps({
                    "model": self.model,
                    "request_succeeded": request_succeeded,
                    "parsed_experiences": parsed_count,
                    "http_attempts": attempts,
                    "retry_count": max(0, attempts - 1),
                    "seconds": time.perf_counter() - started,
                }), flush=True)

    # ------------------------------------------------------------------ #
    # Prompt construction                                                 #
    # ------------------------------------------------------------------ #

    @staticmethod
    def _iter_existing_experiences(current_experiences: Dict):
        """Yield experiences from legacy and V3 banks without double-counting them.

        The initial state-aware bank stored items under ``experiences``.  V3
        stores them in ``task_experiences`` and ``step_experiences`` instead, with a
        legacy ``experience_id`` retained on step experiences.  Experience evolution has
        to understand both forms because an updated V3 bank is passed straight
        back to this updater on the next training iteration.
        """
        if not isinstance(current_experiences, dict):
            return

        seen = set()
        for pool_name in ("experiences", "task_experiences", "step_experiences"):
            pool = current_experiences.get(pool_name, []) or []
            if not isinstance(pool, list):
                continue
            for experience in pool:
                if not isinstance(experience, dict):
                    continue
                # A migration/adapter may expose the same object in two pools.
                # Deduplicate by its stable identifier and fall back to object
                # identity for identifier-free entries.
                identifier = str(experience.get("experience_id") or "")
                key = (identifier, pool_name) if not identifier else (identifier,)
                if key in seen:
                    continue
                seen.add(key)
                yield pool_name, experience

    @classmethod
    def _existing_experience_ids(cls, current_experiences: Dict) -> set[str]:
        """Return all experience IDs present in any supported bank schema."""
        ids = set()
        for _, experience in cls._iter_existing_experiences(current_experiences):
            for field in ("experience_id",):
                value = experience.get(field)
                if value is not None:
                    value = str(value)
                    if value:
                        ids.add(value)
        return ids

    def _next_exp_index(self, current_experiences: Dict) -> int:
        max_idx = 0
        pattern = re.compile(r"^exp_(\d+)$")
        for experience_id in self._existing_experience_ids(current_experiences):
            m = pattern.match(experience_id)
            if m:
                max_idx = max(max_idx, int(m.group(1)))
        # The bank retains IDs of deleted experiences in its watermark.
        # Do not propose a historical exp ID merely because it was evicted.
        marks = (current_experiences.get("metadata") or {}).get(
            "experience_id_high_watermarks", {}
        )
        if isinstance(marks, dict):
            max_idx = max(max_idx, int(marks.get("exp", 0) or 0))
        return max_idx + 1

    def _reassign_exp_ids(self, experiences: List[Dict], start_idx: int) -> List[Dict]:
        reassigned = []
        for i, exp in enumerate(experiences):
            updated = dict(exp)
            updated["experience_id"] = f"exp_{start_idx + i:06d}"
            reassigned.append(updated)
        return reassigned


    # ------------------------------------------------------------------ #
    # Search-QA prompt (T064).  The upstream EDGE release only ships the  #
    # ALFWorld prompt above; this is a domain adaptation with the same    #
    # input selection (experience_hurt contrasts) and the same JSON       #
    # schema, used identically by every method.                           #
    # ------------------------------------------------------------------ #

    SEARCH_TASK_TYPES = (
        "general",
        "direct_retrieval",
        "entity_attribute_lookup",
        "multi_hop_reasoning",
        "comparison",
        "temporal",
        "numeric",
        "list_intersection",
        "source_identification",
        "location_chain",
        "answer_normalization",
    )

    def _prompt_domain(self, current_experiences: Dict, failed_trajectories: Optional[List[Dict]] = None) -> str:
        from agent_system.memory.alfworld_reflector_v3 import ALFWORLD_TASK_TYPES
        from agent_system.memory.webshop_reflector_v3 import WEBSHOP_TASK_TYPES
        forced = os.environ.get("EDGE_REFLECTOR_PROMPT", "auto").lower()
        if forced in ("search", "alfworld", "alfworld_v3", "webshop_v3"):
            return forced
        env = ""
        if isinstance(current_experiences, dict):
            env = str((current_experiences.get("metadata") or {}).get("env") or "").lower()
        if env == "search":
            return "search"
        if env == "webshop":
            return "webshop_v3"
        ws_types = set(WEBSHOP_TASK_TYPES) - {"general"}
        if failed_trajectories:
            for tr in failed_trajectories:
                if not isinstance(tr, dict):
                    continue
                tt = str(tr.get("task_type") or tr.get("data_source") or "").lower()
                act_s = (str(tr.get("left_action") or "") + " " + str(tr.get("right_action") or "")).lower()
                if tt in ws_types or tt.startswith("webshop") or "search[" in act_s or "click[" in act_s:
                    return "webshop_v3"
        alf_types = set(ALFWORLD_TASK_TYPES) - {"general"}
        if failed_trajectories:
            is_alf = False
            is_v3_fork = False
            for tr in failed_trajectories:
                if not isinstance(tr, dict):
                    continue
                if tr.get("fork_id") or tr.get("reflector_version") == "v3":
                    is_v3_fork = True
                tt = str(tr.get("task_type") or tr.get("data_source") or "").lower()
                if tt in alf_types or tt.startswith("alfworld"):
                    is_alf = True
                if "<action>" in str(tr.get("left_action") or "") or "<action>" in str(tr.get("right_action") or ""):
                    is_alf = True
                if str(tr.get("contrast_source") or "") == "zero_success_failure":
                    is_alf = True
            if is_alf and is_v3_fork:
                return "alfworld_v3"
            if is_v3_fork or any(isinstance(tr, dict) and tr.get("search_history") is not None for tr in failed_trajectories):
                return "search"
        return "alfworld"

    @staticmethod
    def _extract_answer(text: str) -> str:
        m = re.findall(r"<answer>(.*?)</answer>", text or "", flags=re.S | re.I)
        return m[-1].strip() if m else ""

    def _experience_lookup(self, current_experiences: Dict) -> Dict[str, Dict]:
        table = {}
        for _, experience in self._iter_existing_experiences(current_experiences):
            identifier = str(experience.get("experience_id") or "")
            if identifier:
                table[identifier] = experience
        return table

    @staticmethod
    def _resolve_experience_entries(entries: Any, lookup: Dict[str, Dict]) -> List[Dict]:
        if not entries:
            return []
        if isinstance(entries, dict):
            ids = entries.get("experience_ids") or []
            if ids:
                entries = ids
            elif entries.get("trigger") or entries.get("recommended_action") or entries.get("principle"):
                entries = [entries]
            else:
                return []
        resolved = []
        for item in entries if isinstance(entries, (list, tuple)) else [entries]:
            if isinstance(item, str):
                exp = lookup.get(item, {})
                if exp:
                    resolved.append({
                        "experience_id": item,
                        "trigger": exp.get("trigger") or exp.get("when_to_apply") or exp.get("title") or "",
                        "recommended_action": exp.get("recommended_action") or exp.get("principle") or "",
                        "avoid_action": exp.get("avoid_action") or "",
                    })
                else:
                    resolved.append({"experience_id": item})
            elif isinstance(item, dict):
                eid = str(item.get("experience_id") or "")
                exp = lookup.get(eid, {}) if eid else {}
                resolved.append({
                    "experience_id": eid or "unknown",
                    "trigger": item.get("trigger") or item.get("when_to_apply") or item.get("title") or exp.get("trigger") or exp.get("when_to_apply") or exp.get("title") or "",
                    "recommended_action": item.get("recommended_action") or item.get("principle") or exp.get("recommended_action") or exp.get("principle") or "",
                    "avoid_action": item.get("avoid_action") or exp.get("avoid_action") or "",
                })
        return resolved

    def _format_search_example(self, idx: int, traj: Dict, lookup: Dict[str, Dict]) -> str:
        traj = traj or {}
        if traj.get("fork_id"):
            pair = traj.get("paired_rollout") or {}
            wo_dict = pair.get("without_experience") or {}
            wi_dict = pair.get("with_experience") or {}
            fork_depth = int(traj.get("fork_depth") or 1)
            stage_desc = (
                "root=1 (initial query planning before any search; extract a task-level experience if a generalizable question pattern exists)"
                if fork_depth == 1
                else f"internal={fork_depth} (mid-search step after reading retrieved results; extract a step-level experience grounded in the observed search state)"
            )
            common_exps = self._resolve_experience_entries(traj.get("common_task_experience"), lookup)
            added_exps = self._resolve_experience_entries(
                traj.get("added_experiences") or wi_dict.get("experience_ids"),
                lookup,
            )
            def _structured_obs(raw_text, max_chars=2400):
                from agent_system.tree.runner import parse_search_observation
                plain, docs, is_empty = parse_search_observation(raw_text)
                if not docs:
                    return plain[:max_chars]
                # Organize by Doc 1..N with capped titles and even per-doc budgeting
                # plus a strict hard cap at max_chars so extreme titles never overflow.
                safe_docs = [(t[:120], b) for t, b in docs]
                full_parts = [
                    (f"Doc {i} ({t}): {b}" if t else f"Doc {i}: {b}")
                    for i, (t, b) in enumerate(safe_docs, start=1)
                ]
                joined = "\n".join(full_parts)
                if len(joined) <= max_chars:
                    return joined
                n_docs = len(safe_docs)
                overhead = sum(len(t) + 18 for t, _ in safe_docs)
                per_body = max(40, (max_chars - overhead) // max(1, n_docs))
                parts = []
                for i, (t, b) in enumerate(safe_docs, start=1):
                    clipped = b[:per_body] + ("..." if len(b) > per_body else "")
                    parts.append(f"Doc {i} ({t}): {clipped}" if t else f"Doc {i}: {clipped}")
                return "\n".join(parts)[:max_chars]

            raw_history = traj.get("search_history") or []
            compact_history = []
            for h in raw_history:
                if isinstance(h, (list, tuple)) and len(h) >= 2:
                    compact_history.append({
                        "action": str(h[0] or "")[:800],
                        "observation": _structured_obs(h[1], max_chars=2400),
                    })
                elif isinstance(h, dict):
                    item_h = {}
                    for k, v in h.items():
                        if k == "observation":
                            item_h[k] = _structured_obs(v, max_chars=2400)
                        elif isinstance(v, str):
                            item_h[k] = v[:800]
                        else:
                            item_h[k] = v
                    compact_history.append(item_h)
                else:
                    compact_history.append(_structured_obs(h, max_chars=2400))
            anchor_obs = _structured_obs(traj.get("anchor_obs") or "", max_chars=2400)
            # Only show post-fork turns (depth >= fork_depth) in each branch to avoid
            # repeating the identical pre-fork search history three times.
            success_turns = [
                {"depth": t.get("depth"), "action": (t.get("action") or "")[:1000],
                 "observation": _structured_obs(t.get("observation") or "", max_chars=2400)}
                for t in (traj.get("success_turns") or [])
                if isinstance(t, dict) and int(t.get("depth") or fork_depth) >= fork_depth
            ]
            failed_turns = [
                {"depth": t.get("depth"), "action": (t.get("action") or "")[:1000],
                 "observation": _structured_obs(t.get("observation") or "", max_chars=2400)}
                for t in (traj.get("failed_turns") or [])
                if isinstance(t, dict) and int(t.get("depth") or fork_depth) >= fork_depth
            ]
            left_action = str(wo_dict.get("action", "") or "")[:3000]
            right_action = str(wi_dict.get("action", "") or "")[:3000]

            def _fmt_subtree_line(side_label, side_dict):
                side_dict = side_dict or {}
                succ = side_dict.get("success_leaves", side_dict.get("successes"))
                tot = side_dict.get("total")
                rv = side_dict.get("recursive_value", side_dict.get("score"))
                rv_str = f"{float(rv):.4f}" if rv is not None else "n/a"
                succ_str = f"{succ}/{tot}" if succ is not None else f"n/a/{tot}"
                return f"{side_label} subtree: real_leaf_success={succ_str}, recursive_value={rv_str}"

            from agent_system.memory.reflector_material import analyze_paired_fork_material
            mat = analyze_paired_fork_material(traj)
            winner_side = mat["winner_side"]
            left_rank = "higher_return" if winner_side == "left" else "lower_return"
            right_rank = "higher_return" if winner_side == "right" else "lower_return"
            exp_line = (
                "Experiences added to RIGHT at this fork: "
                + (json.dumps(added_exps, ensure_ascii=False) if added_exps else "none")
            )
            left_line = f"LEFT first action at fork ({left_rank}): {left_action}"
            right_line = f"RIGHT first action at fork ({right_rank}): {right_action}"
            note_lines = []
            if mat["prior_shared_experience_ids"]:
                note_lines.append("Shared prior experience IDs before fork: " + ", ".join(mat["prior_shared_experience_ids"]))
            if mat["both_sides_have_wins"]:
                note_lines.append(
                    f"Note: Both subtrees contain exact-match leaves ({mat['left_exact_wins']}/{mat['left_total_leaves']} vs {mat['right_exact_wins']}/{mat['right_total_leaves']}); compare query efficiency/reliability rather than treating the lower-return branch as impossible."
                )
            return "\n".join([
                f"\nExample {idx}:",
                f"Question: {traj.get('task', '')}",
                f"Fork ID: {traj['fork_id']}",
                f"Fork depth: {stage_desc}",
                "Common earlier task experience: " + json.dumps(common_exps, ensure_ascii=False),
                *note_lines,
                "Search history before fork: " + json.dumps(compact_history, ensure_ascii=False),
                f"Observation at fork (card-injection state):\n{anchor_obs}",
                f"Higher-return representative trajectory ({winner_side.upper()} leaf): " + json.dumps(success_turns, ensure_ascii=False),
                f"Lower-return representative trajectory ({'LEFT' if winner_side == 'right' else 'RIGHT'} leaf): " + json.dumps(failed_turns, ensure_ascii=False),
                exp_line,
                left_line,
                right_line,
                _fmt_subtree_line("LEFT", wo_dict),
                _fmt_subtree_line("RIGHT", wi_dict),
                f"Higher-return side: {winner_side.upper()}",
            ]) + "\n"
        pair = traj.get("paired_rollout", {}) or {}
        with_exp = pair.get("with_experience", {}) or {}
        without_exp = pair.get("without_experience", {}) or {}
        context = str(traj.get("anchor_obs", "") or "")
        if len(context) > 1500:
            context = "..." + context[-1500:]
        lines = [
            f"\nExample {idx}:",
            f"Question: {traj.get('task', '')}",
            f"Question type (heuristic): {traj.get('task_type', 'unknown')}",
            f"Context at this turn (tail, truncated): {context}",
            "Experiences that were injected into the failed rollout:",
        ]
        for eid in with_exp.get("experience_ids", []) or []:
            exp = lookup.get(str(eid), {})
            trig = exp.get("trigger") or exp.get("when_to_apply") or exp.get("title") or ""
            act = exp.get("recommended_action") or exp.get("principle") or ""
            lines.append(f"  [{eid}] {trig} -> {act}")
        lines.append(f"Rollout WITH experience (score={with_exp.get('score', '')}):\n  {with_exp.get('action', '')}")
        lines.append(f"Rollout WITHOUT experience (score={without_exp.get('score', '')}):\n  {without_exp.get('action', '')}")
        return "\n".join(lines) + "\n"

    UTILITY_DISPLAY_DEADZONE = 0.005
    UTILITY_MIN_EXPOSURES = 15

    @classmethod
    def format_utility_for_prompt(
        cls,
        experience: Dict,
        *,
        current_step: Optional[int] = None,
        protect_recent_steps: int = 0,
        min_exposures: Optional[int] = None,
    ) -> str:
        """Format live utility u with a near-zero neutral deadzone (hiding protected new rules as u=0.000)."""
        if current_step is not None and int(protect_recent_steps or 0) > 0:
            try:
                created = int(experience.get("created_at_step", 0) or 0)
            except (TypeError, ValueError):
                created = 0
            if (int(current_step) - created) < int(protect_recent_steps):
                return "u=0.000"
        try:
            u = float(experience.get("utility", 0.0) or 0.0)
        except (TypeError, ValueError):
            u = 0.0
        try:
            n = int(experience.get("retrieval_count", 0) or 0)
        except (TypeError, ValueError):
            n = 0
        eff_min_exp = cls.UTILITY_MIN_EXPOSURES if min_exposures is None else int(min_exposures)
        if not (u == u) or abs(u) == float("inf") or n < eff_min_exp or abs(u) < cls.UTILITY_DISPLAY_DEADZONE:
            return "u=0.000"
        return f"u={u:+.3f}"

    def _build_search_analysis_prompt(
        self,
        failed_trajectories: List[Dict],
        current_experiences: Dict,
        next_exp_idx: int,
        *,
        current_step: Optional[int] = None,
        protect_recent_steps: int = 0,
        min_exposures: Optional[int] = None,
    ) -> str:
        lookup = self._experience_lookup(current_experiences)
        examples = [
            self._format_search_example(i + 1, traj, lookup)
            for i, traj in enumerate(failed_trajectories[:12])
        ]
        existing = []
        for pool_name, experience in self._iter_existing_experiences(current_experiences):
            trigger = experience.get("trigger") or experience.get("when_to_apply") or experience.get("title") or ""
            recommended_action = experience.get("recommended_action") or experience.get("principle") or ""
            identifier = experience.get("experience_id") or "unknown-id"
            pool_tag = "task" if pool_name == "task_experiences" else "step"
            u_str = self.format_utility_for_prompt(
                experience,
                current_step=current_step,
                protect_recent_steps=protect_recent_steps,
                min_exposures=min_exposures,
            )
            existing.append(f"- [{identifier}; {experience.get('task_type', 'unknown')} | {u_str}] ({pool_tag}) {trigger} -> {recommended_action}")
        example_ids = ", ".join(f'"exp_{next_exp_idx + j:06d}"' for j in range(self.max_new_experiences_per_update))
        types = ", ".join(self.SEARCH_TASK_TYPES)
        existing_text = "\n".join(existing) if existing else "(none)"
        _max_t_cfg = getattr(self, "max_new_task_experiences", None)
        _max_s_cfg = getattr(self, "max_new_step_experiences", None)
        if _max_t_cfg is not None or _max_s_cfg is not None:
            _mt = _max_t_cfg if _max_t_cfg is not None else self.max_new_experiences_per_update
            _ms = _max_s_cfg if _max_s_cfg is not None else self.max_new_experiences_per_update
            budget_line = (
                f"Generate 0-{_mt} task experiences AND 0-{_ms} step experiences "
                f"(the task and step budgets are independent -- do not let one crowd out the other; "
                f"emit fewer or 0 if no clear transferable pattern exists)."
            )
        else:
            budget_line = f"Generate 0-{self.max_new_experiences_per_update} experiences."

        def _render(ex_list):
            return f"""You are maintaining an experience bank for a search agent that answers open-domain questions.
The agent works in turns: it reasons inside <think>...</think>, issues a search engine query inside <search>...</search>, reads the returned passages inside <information>...</information>, and finally answers inside <answer>...</answer>. A rollout is scored 1 if the final answer matches the reference and 0 otherwise.

Each example below is a controlled fork at one identical search state on the SAME question where one branch succeeded (reward=1) and the other failed (reward=0). Some forks added experience(s) to RIGHT while LEFT ran without them; others ran both branches without new experience.
Compare the winning and failing branches to extract generalizable search or answering strategies justified by clues visible BEFORE the fork action (skip if the outcome looks accidental). If a listed experience appears to have misled the failing branch, write a sharper strategy that avoids that trap.

Your job: propose NEW or revised, state-aware search strategies that would help the agent act better on NEW questions in the same situation.

Rules:
1. Pre-action clues & no copying: cite only clues visible in the question or passages BEFORE the fork action. Never copy any specific person, place, work, organization, date, number, or answer from the examples. Keep rules transferable across question topics—focus on reasoning and search structure rather than domain-specific facts. Write direct advice to the agent—never mention forks, LEFT/RIGHT, scores, or examples.
2. Actionable & causal: write clear, concise advice on what to search, verify, refine, or when to stop searching and answer, matching what actually separated success from failure (skip obviously accidental wins).
3. Expand or sharpen the bank: each entry in EXISTING EXPERIENCES shows its observed recent pass-rate delta u vs no-experience (0.000 means near zero / inconclusive).
   - Only replace an existing rule with u < 0 (action="replace", replaces_id="<id>", keeping the same task/step experience_type pool) when the examples show a clear flaw and you can write a sharper version.
   - Otherwise add new rules (action="add", replaces_id=null) only for genuinely distinct useful patterns. Avoid repeating an existing experience verbatim.
4. Classify experience_type ("task" or "step"):
   - "task": applicability depends ONLY on the initial question before any search.
   - "step": applicability depends on the retrieved passages or search history mid-search (a condition combining question structure with retrieved passage status is "step").

EXAMPLES:
{''.join(ex_list)}
EXISTING EXPERIENCES:
{existing_text}

{budget_line} Each item must contain these fields:
- action: "replace" or "add"
- replaces_id: existing experience_id to replace when action="replace", or null when action="add"
- experience_type: "task" or "step"
- trigger: one short sentence describing when this applies
- recommended_action: one or two short sentences on what to search, verify, or answer
- avoid_action: one short phrase on a specific trap to avoid (leave as "" if no distinct trap exists; do not just negate recommended_action)
- task_type: one of {types}
- retrieval_text: one short purely declarative sentence describing the question structure (for task) or passage status (for step) for vector retrieval—no imperative verbs like "Use this" or "Search for"
- source_examples: list of integer Example numbers this experience comes from (e.g., [1])

Return ONLY a JSON array of experience objects.
"""

        prompt = _render(examples)
        if len(prompt) > 180000 and len(existing) > 40:
            existing_trimmed = existing[-40:]
            existing_text = "\n".join(existing_trimmed) + f"\n... ({len(existing) - len(existing_trimmed)} earlier entries omitted)"
            prompt = _render(examples)
        trimmed_examples = list(examples)
        while len(prompt) > 180000 and len(trimmed_examples) > 1:
            trimmed_examples.pop()
            prompt = _render(trimmed_examples)
        if len(prompt) > 180000:
            raise ValueError("Reflector prompt exceeds 180000 characters")
        self.last_prompt_chars = len(prompt)
        return prompt

    _GENERIC_ANSWER_STOPWORDS = frozenset({
        "true", "false", "three", "four", "five", "seven", "eight", "nine",
        "none", "both", "same", "neither", "either", "first", "second", "third",
        "fourth", "fifth", "last", "high", "left", "right", "north", "south",
        "east", "west", "male", "female", "unknown", "other", "more", "less",
        "many", "most", "best", "main", "major", "final", "early", "late",
        # Abstract QA/domain role words that legitimately appear in reusable rules
        # (deliberately excludes nationalities, colors, titles like king/queen, and common proper answers)
        "actor", "actress", "film", "movie", "city", "town", "county", "country",
        "state", "nation", "author", "writer", "singer", "band", "album", "song",
        "book", "novel", "title", "date", "year", "month", "time", "person",
        "people", "name", "place", "event", "team", "player", "company",
        "character", "series", "episode", "season", "award", "role", "director",
        "producer", "creator", "artist", "poet", "composer", "politician",
        "leader", "member", "winner", "founder", "school", "university",
        "college", "game", "sport", "language", "genre", "type", "part",
        "number", "group", "family", "history", "story", "record", "score",
        "rank", "count", "total", "size", "rate", "value", "level", "stage",
        "round", "match", "race", "prize", "class", "style", "cast", "host",
        "coach", "judge", "district", "region", "province", "television",
    })

    @classmethod
    def _is_checkable_leak_answer(cls, ans: str) -> bool:
        low = (ans or "").strip().lower()
        if len(low) < 4:
            return False
        if low in cls._GENERIC_ANSWER_STOPWORDS:
            return False
        if low.isdigit() and len(low) <= 2:
            return False
        return True

    def _postprocess_search_experiences(self, experiences: List[Dict], failed_trajectories: List[Dict]) -> List[Dict]:
        """Map source example numbers to real trajectory ids, reset LLM-provided counters,
        and drop experiences that copy an example's winning answer entity verbatim."""
        failed_trajectories = list((failed_trajectories or [])[:12])
        answers_by_example: Dict[int, set] = {}
        all_answers = set()
        for idx_1, traj in enumerate(failed_trajectories, 1):
            ex_answers = set()
            pair = traj.get("paired_rollout", {}) or {}
            winner_side = str(traj.get("winner_side") or "").strip().lower()
            if winner_side == "right":
                sides = ("with_experience",)
            elif winner_side == "left":
                sides = ("without_experience",)
            else:
                sides = ("with_experience", "without_experience")
            for side in sides:
                ans = self._extract_answer((pair.get(side, {}) or {}).get("action", ""))
                if self._is_checkable_leak_answer(ans):
                    ex_answers.add(ans.lower())
            # Only collect winning-trajectory answers (never failed_turns wrong guesses)
            for t in traj.get("success_turns") or []:
                if not isinstance(t, dict):
                    continue
                ans = self._extract_answer(t.get("action", "") or "")
                if self._is_checkable_leak_answer(ans):
                    ex_answers.add(ans.lower())
            answers_by_example[idx_1] = ex_answers
            all_answers.update(ex_answers)

        kept = []
        self.last_answer_leak_dropped = 0
        is_v3 = any(t.get("reflector_version") == "v3" for t in failed_trajectories)
        # Fork-selected T72 extraction follows EDGE: one model call, then
        # exact-fingerprint bank upsert. No second answer-string novelty gate.
        is_edge_fork = any(t.get("fork_id") for t in failed_trajectories) and not is_v3
        self.last_invalid_v3_dropped = 0
        self.last_invalid_fork_type_dropped = 0
        for exp in experiences:
            # For T73 Fork + EDGE, invalid/missing labels are errors rather
            # than an invitation to guess from the source Fork depth.
            if is_edge_fork and exp.get("experience_type") not in ("task", "step"):
                self.last_invalid_fork_type_dropped += 1
                continue
            if is_v3:
                # LLMs may use the human-facing T/S abbreviations even when
                # asked for task/step. This is a schema alias, NOT inference
                # from fork depth or from the observed outcome.
                kind = str(exp.get("experience_type") or "").strip().lower()
                exp["experience_type"] = {
                    "t": "task", "s": "step",
                    "task-level": "task", "step-level": "step",
                    "task_experience": "task", "step_experience": "step",
                }.get(kind, kind)
                from agent_system.memory.reflector_material import parse_strict_example_index
                sources = exp.get("source_examples")
                valid_sources = (
                    isinstance(sources, list)
                    and len(sources) > 0
                    and all(parse_strict_example_index(x, len(failed_trajectories)) is not None for x in sources)
                )
                if exp.get("experience_type") not in ("task", "step") or not valid_sources:
                    # v3 MUST classify by actual strategy and cite an example;
                    # never silently infer T/S from fork depth.
                    self.last_invalid_v3_dropped += 1
                    if hasattr(self, "last_rejected_proposals") and isinstance(self.last_rejected_proposals, list):
                        _rsn = "missing_or_unresolvable_source_examples" if not valid_sources else "invalid_experience_type"
                        self.last_rejected_proposals.append({"proposal": exp, "reason": _rsn})
                    continue
            text = " ".join(
                str(exp.get(k, "")) for k in ("trigger", "recommended_action", "avoid_action", "retrieval_text")
            ) + " " + " ".join(str(c) for c in (exp.get("state_cues") or []))
            low = text.lower()
            # Active for all v3 tree-fork reflections (is_v3=True => is_edge_fork=False).
            if not is_edge_fork:
                from agent_system.memory.reflector_material import parse_strict_example_index
                cited_nums = []
                for n in (exp.get("source_examples") if isinstance(exp.get("source_examples"), list) else []):
                    ni = parse_strict_example_index(n, len(failed_trajectories) if failed_trajectories else None)
                    if ni is not None and ni in answers_by_example:
                        cited_nums.append(ni)
                check_answers = set().union(*(answers_by_example[ni] for ni in cited_nums)) if cited_nums else all_answers
                if any(re.search(rf"(?<![a-z0-9]){re.escape(a)}(?![a-z0-9])", low) for a in check_answers):
                    self.last_answer_leak_dropped += 1
                    continue
            for _fld in ("trigger", "recommended_action", "avoid_action", "retrieval_text"):
                if exp.get(_fld):
                    _s = re.sub(r"<think>.*?</think>", " ", str(exp[_fld]), flags=re.I | re.S)
                    _s = re.sub(r"</?(?:think|action)>", "", _s, flags=re.I)
                    _s = re.sub(r"(?:\s*\((?:e\.g\.,?\s*)?examples?\s+\d+(?:\s*(?:,|and|&)\s*\d+)*\)|\b(?:in|as\s+in|from|see)\s+examples?\s+\d+(?:\s*(?:,|and|&)\s*\d+)*[:,]?\s*)", " ", _s, flags=re.I)
                    exp[_fld] = re.sub(r"\s+", " ", _s).strip()
            if exp.get("task_type") not in self.SEARCH_TASK_TYPES:
                exp["task_type"] = "unknown"
            if exp.get("retrieval_text"):
                rt = str(exp["retrieval_text"]).strip()
                rt = re.sub(
                    r"^(?:use|apply)\s+this\s+(?:strategy|rule|experience|guidance)\s+(?:when|for|after|if)\s+",
                    "",
                    rt,
                    flags=re.I,
                ).strip()
                if rt:
                    exp["retrieval_text"] = rt[0].upper() + rt[1:]
            from agent_system.memory.reflector_material import parse_strict_example_index
            raw_src_list = exp.get("source_examples")
            valid_source_nums = []
            has_invalid_src = not isinstance(raw_src_list, list)
            if isinstance(raw_src_list, list):
                for n in raw_src_list:
                    ni = parse_strict_example_index(n, len(failed_trajectories) if failed_trajectories else None)
                    if ni is None:
                        has_invalid_src = True
                        continue
                    if ni not in valid_source_nums:
                        valid_source_nums.append(ni)
            if failed_trajectories and (not valid_source_nums or has_invalid_src):
                self.last_invalid_v3_dropped += 1
                if hasattr(self, "last_rejected_proposals") and isinstance(self.last_rejected_proposals, list):
                    self.last_rejected_proposals.append({"proposal": exp, "reason": "missing_or_unresolvable_source_examples"})
                continue
            exp["source_examples"] = valid_source_nums
            sources = []
            for ni in valid_source_nums:
                traj = failed_trajectories[ni - 1]
                if traj.get("source_leaf_ids"):
                    sources.extend(str(x) for x in traj["source_leaf_ids"])
                else:
                    for key in ("traj_uid", "no_exp_traj_uid"):
                        if traj.get(key):
                            sources.append(str(traj[key]))
            exp["evidence"] = {
                "positive_gain_count": 0,
                "negative_gain_count": 0,
                "source_traj_uids": sources,
                "last_updated_step": None,  # set by the trainer to the real global step
            }
            if any(x.get("mode") == "trajectory_pair" for x in failed_trajectories):
                if exp.get("experience_type") not in ("task", "step"):
                    depth = 2
                    for source in exp.get("source_examples", []) or []:
                        try:
                            depth = int(failed_trajectories[int(source) - 1].get("divergence_depth", 2))
                            break
                        except (ValueError, TypeError, IndexError):
                            continue
                    exp["experience_type"] = "task" if depth == 1 else "step"
            elif any(x.get("fork_id") for x in failed_trajectories):
                source_depths = []
                for source in exp.get("source_examples", []) or []:
                    try:
                        source_depths.append(int(failed_trajectories[int(source)-1]["fork_depth"]))
                    except (ValueError, TypeError, KeyError, IndexError):
                        continue
                if exp.get("experience_type") not in ("task", "step"):
                    exp["experience_type"] = "task" if (source_depths[0] if source_depths else failed_trajectories[0].get("fork_depth", 2)) == 1 else "step"
            exp.pop("source_examples", None)
            kept.append(exp)
        if self.last_answer_leak_dropped:
            print(f"[ExperienceUpdater] dropped {self.last_answer_leak_dropped} experiences that copied an example answer", flush=True)
        return kept


    # ------------------------------------------------------------------ #
    # Parsing                                                             #
    # ------------------------------------------------------------------ #

    def _parse_experiences_response(self, response: str) -> List[Dict]:
        self.last_parse_succeeded = False
        self.last_json_repaired = False
        self.last_parse_used_fallback_dict = False
        text = (response or "").strip()
        if not text:
            return []

        def _loads_with_repair(payload: str):
            try:
                return json.loads(payload)
            except json.JSONDecodeError:
                fixed = re.sub(
                    r'\`"([^"\n]{1,220})"',
                    lambda mm: "`" + chr(92) + '"' + mm.group(1) + chr(92) + '"',
                    payload,
                )
                if fixed == payload:
                    raise
                loaded = json.loads(fixed)
                self.last_json_repaired = True
                return loaded

        def _extract_top_level_items(raw: str):
            # 1) Prefer fenced ```json ... ``` blocks when present
            candidates = []
            for fm in re.finditer(r"```(?:json)?\s*([\s\S]*?)```", raw, flags=re.I):
                candidates.append(fm.group(1).strip())
            candidates.append(raw)
            for cand in candidates:
                if not cand:
                    continue
                try:
                    obj = _loads_with_repair(cand)
                except json.JSONDecodeError:
                    obj = None
                if isinstance(obj, list):
                    return obj
                if isinstance(obj, dict):
                    if isinstance(obj.get("experiences"), list):
                        return obj["experiences"]
                    if all(
                        isinstance(obj.get(k), str) and obj.get(k).strip()
                        for k in ("trigger", "recommended_action", "retrieval_text")
                    ):
                        return [obj]
                    # Invalid dict block: keep checking any later fenced blocks,
                    # but never steal nested arrays inside this dict.
                    continue
            # 2) Fallback: scan top-level JSON structures in order via raw_decode.
            # Advance past entire `{...}` dict spans so nested `"state_cues": []`
            # inside prose-wrapped dicts can never be mistaken for an empty `[]` reply.
            decoder = json.JSONDecoder()
            best_list = None
            pos = 0
            n = len(raw)
            while pos < n:
                next_arr = raw.find("[", pos)
                next_obj = raw.find("{", pos)
                if next_arr == -1 and next_obj == -1:
                    break
                if next_obj != -1 and (next_arr == -1 or next_obj < next_arr):
                    try:
                        obj, end = decoder.raw_decode(raw, next_obj)
                    except json.JSONDecodeError:
                        pos = next_obj + 1
                        continue
                    if isinstance(obj, dict):
                        if isinstance(obj.get("experiences"), list):
                            return obj["experiences"]
                        if all(
                            isinstance(obj.get(k), str) and obj.get(k).strip()
                            for k in ("trigger", "recommended_action", "retrieval_text")
                        ):
                            self.last_parse_used_fallback_dict = True
                            return [obj]
                    pos = end
                    continue
                idx = next_arr
                obj = None
                end = idx + 1
                try:
                    obj, end = decoder.raw_decode(raw, idx)
                except json.JSONDecodeError:
                    jend = raw.rfind("]") + 1
                    if jend > idx:
                        try:
                            obj = _loads_with_repair(raw[idx:jend])
                            end = jend
                        except json.JSONDecodeError:
                            obj = None
                if isinstance(obj, list):
                    if any(isinstance(x, dict) for x in obj):
                        return obj
                    if len(obj) == 0 and best_list is None:
                        best_list = obj
                    pos = end
                else:
                    pos = idx + 1
            return best_list

        try:
            items = _extract_top_level_items(text)
            if not isinstance(items, list):
                return []
            parsed = []
            for item in items:
                if not isinstance(item, dict):
                    continue
                if all(
                    isinstance(item.get(key), str) and item.get(key).strip()
                    for key in ("trigger", "recommended_action", "retrieval_text")
                ):
                    item.setdefault("experience_id", "")
                    item.setdefault("task_type", "unknown")
                    if item.get("avoid_action") is None:
                        item["avoid_action"] = ""
                    item.setdefault("expected_effect", "")
                    item.setdefault("state_cues", [])
                    item.setdefault("evidence", {})
                    raw_action = str(item.get("action") or "add").strip().lower()
                    item["action"] = "replace" if raw_action == "replace" else "add"
                    raw_replaces = item.get("replaces_id")
                    if item["action"] == "replace" and isinstance(raw_replaces, str) and raw_replaces.strip():
                        item["replaces_id"] = raw_replaces.strip()
                    elif item["action"] == "replace":
                        item["replaces_id"] = ""
                    else:
                        item["replaces_id"] = None
                    parsed.append(item)
            self.last_parse_succeeded = len(items) == 0 or len(parsed) > 0
            return parsed
        except json.JSONDecodeError as e:
            print(f"[ExperienceUpdater] JSON parse error: {e}")
        return []

    def get_update_summary(self) -> Dict:
        if not self.update_history:
            return {"total_updates": 0, "total_experiences_generated": 0}
        return {
            "total_updates": len(self.update_history),
            "total_experiences_generated": sum(
                h["num_experiences_generated"] for h in self.update_history
            ),
            "all_experience_ids": [
                sid for h in self.update_history for sid in h["experience_ids"]
            ],
        }
