# Copyright 2025 Nanyang Technological University (NTU), Singapore
# and the verl-agent (GiGPO) team.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from typing import List, Tuple
import re


_RE_CLOSE_TAG = re.compile(r"</(?:search|answer)>", re.IGNORECASE)
_RE_THINK_BLOCK = re.compile(r"<think>.*?</think>", re.IGNORECASE | re.DOTALL)
_RE_THINK_OPEN = re.compile(r"<think>", re.IGNORECASE)


def _strip_think_prefix(action: str) -> Tuple[str, bool]:
    """Remove all complete `<think>...</think>` blocks so tags mentioned inside
    reasoning (or in a trailing `<think>` block) are ignored. Returns
    `(cleaned_segment, has_unclosed_think)`. If an unclosed `<think>` remains,
    its body is stripped so truncated thoughts are never executed as actions."""
    cleaned = _RE_THINK_BLOCK.sub("", action)
    m_open = _RE_THINK_OPEN.search(cleaned)
    if m_open:
        return cleaned[:m_open.start()], True
    return cleaned, False


def _postprocess_action(action: str) -> str:
    """Trim everything *after* the earliest closing `</search>` or `</answer>` tag
    (case-insensitive)."""
    m = _RE_CLOSE_TAG.search(action)
    if m:
        return action[:m.end()]
    return action


def search_projection(actions: List[str]) -> Tuple[List[str], List[int]]:
    """Project a list of LLM *actions* into (`results`, `valids`).

    Extraction logic:
        1. Ignore any tags mentioned inside `<think>...</think>` when `</think>` is present.
        2. Cut at the earliest closing `</search>` or `</answer>` tag (case-insensitive).
        3. Extract the earliest complete `<search>...</search>` or `<answer>...</answer>` block.

    Validity logic: `valids[i]` flips to 0 when the post-`</think>` action text:
        1. Has no complete non-empty `<search>` or `<answer>` block.
        2. Contains both `<search>` and `<answer>` tags.
        3. Contains more than one `<search>` tag or more than one `<answer>` tag.
    """

    results: List[str] = []
    valids: List[int] = [1] * len(actions)

    # --- Pre-compiled patterns ------------------------------------------------
    re_search_block = re.compile(r"<search>(.*?)</search>", re.IGNORECASE | re.DOTALL)
    re_answer_block = re.compile(r"<answer>(.*?)</answer>", re.IGNORECASE | re.DOTALL)
    re_search_tag = re.compile(r"<search>", re.IGNORECASE)
    re_answer_tag = re.compile(r"<answer>", re.IGNORECASE)

    for i, action in enumerate(actions):
        action_segment, has_unclosed_think = _strip_think_prefix(action)
        if has_unclosed_think:
            valids[i] = 0
        trimmed_action = _postprocess_action(action_segment)

        # --- Extraction (earliest match wins) --------------------------------
        m_search = re_search_block.search(trimmed_action)
        m_answer = re_answer_block.search(trimmed_action)
        chosen_kind = None
        chosen_match = None
        if m_search and m_answer:
            if m_search.start() <= m_answer.start():
                chosen_kind, chosen_match = "search", m_search
            else:
                chosen_kind, chosen_match = "answer", m_answer
        elif m_search:
            chosen_kind, chosen_match = "search", m_search
        elif m_answer:
            chosen_kind, chosen_match = "answer", m_answer

        if chosen_match is not None:
            content = chosen_match.group(1).strip()
            results.append(f"<{chosen_kind}>{content}</{chosen_kind}>")
            if not content:
                valids[i] = 0
        else:
            results.append("")
            valids[i] = 0

        # --- Validity checks (on post-</think> segment) ----------------------
        n_search = len(re_search_tag.findall(action_segment))
        n_answer = len(re_answer_tag.findall(action_segment))

        if n_search and n_answer:
            valids[i] = 0
            continue
        if n_search > 1 or n_answer > 1:
            valids[i] = 0

    return results, valids
