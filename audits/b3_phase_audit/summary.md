# Tree-EDGE B3 Reflector Phase-Level Audit Summary (Complete 16-Call Delivery)

## 1. Candidate Isolation & Scope
- Independent B3 directories:
  - `251`: `/home/zehao/echo-collab/T079/review-b3-alfworld-20261130`, `/home/zehao/echo-collab/T079/review-b3-webshop-20261130`
  - `248`: `/home/zehao/echo-collab/T079/review-b3-alfworld-20261130`
- Versions A, B, B2, Search-QA, Utility, OPSD, and all live training runs/configs/banks were NOT modified.

## 2. Code Changes (B2 -> B3)
- `agent_system/tree/reflector_selection_v3.py`:
  - Preserved D1 terminal comparison, ALFWorld D>=2 `local_phase` selection (phase completion primary, >=2-step margin secondary), and WebShop terminal comparison.
  - Added explicit `winner_side`, `left_terminal_subtree_value`, `right_terminal_subtree_value`, and `terminal_delta` into `phase_comparison`.
- `agent_system/tree/edge_fork_adapter.py`:
  - Preserved `delta` as terminal subtree value difference while adding `terminal_delta`, `comparison_criterion`, and `terminal_effect`.
  - Fixed `effect` and `contrast_source` under `local_phase` so phase wins with 0:0 terminal outcomes are labeled accurately (`effect="helped"` / `"harmed"`) and forks without added experiences are strictly `contrast_source="noexp_fork"`, `effect="none"`.
- `agent_system/memory/phase_reflector_evidence.py`:
  - Under `local_phase`, presents current-phase completion/step counts and phase winner as PRIMARY evidence and terminal subtree values as supplementary context only; missing legacy metadata is labeled `criterion="not_recorded"` without fabrication.
- `agent_system/memory/alfworld_reflector_v3.py`:
  - Added instruction not to equate fewer steps mechanically with a better policy under `local_phase`, judging actual current-phase actions/observations first.

## 3. Offline CPU Verification (21/21 Passed)
- `review-b3-alfworld-20261130`: **13/13 passed** (`test_review_b3.py` 9/9 + `test_review_b.py` 4/4).
- `review-b3-webshop-20261130`: **8/8 passed** (`test_review_b3.py` 1/1 + `test_review_b.py` 4/4 + `test_review_a.py` 3/3).
- Full output: `tests/b3_offline_pytest_results.txt`.

## 4. ALFWorld Real No-Update Phase-Tree Rollout Material Collection
- Historical `tree-private/alfworld-trajs-step*.json` truncated observations to 240 chars and lacked `admissible_actions`, so two genuine no-update rollout windows were collected on `248` GPUs `0-3` using existing formal LoRA checkpoints + `alfworld_phase_tree_loop` + B3 `select_reflector_forks`:
  - **`alf_w1_s60_early_gap`** (`global_step_60`, empty bank `0T+0S`, 28 train games):
    - Selected: `12` (`D1: 4, D2: 4, D3: 3, D4: 1`), `local_phase: 8` (`one_phase_done_one_fail: 6`, `both_phase_done_ge2_step_margin: 2`), `noexp_fork: 12` (total candidates: `18`).
  - **`alf_w2_s130_covered_interference`** (`global_step_130`, `experience_bank_step130.json` `13T+18S`, 36 train games):
    - Selected: `12` (`D1: 4, D2: 4, D3: 3, D4: 1`), `local_phase: 8` (**`both_terminal_fail_0_0_phase_win: 2`**, `one_phase_done_one_fail: 2`, `both_phase_done_ge2_step_margin: 6`), `noexp_fork: 9, interference: 2, positive_rescue: 1` (total candidates: `16`).
  - Note on `phase_vs_terminal_disagree`: in the 64 real ALFWorld episodes rolled out without fabrication, `0` natural forks exhibited opposite strict phase winner vs strict terminal winner (offline test Case 3 covers this path deterministically; `both_terminal_fail_0_0_phase_win` and `1:1` terminal ties with local-phase winners ARE present in the real rollouts).

## 5. Real Reflector API Verification (16/16 Calls Completed)
Fixed model/params across all 16 calls: `gpt-6.1-sol`, `max_tokens=2048`, `1T+2S` output cap (`max_new_experiences_per_update=3`).

### 5.1 ALFWorld (8 Calls)
| Window | Version | Rep | Elapsed | Finish | Parsed | Postprocessed | Output `(type, task_type, phase_scope, action)` |
| :--- | :--- | ---: | ---: | :--- | ---: | ---: | :--- |
| `alf_w1_s60_early_gap` | `A` | 1 | 11.62s | `stop` | 3 | 3 | `[['task', 'pick_and_place_simple', None, 'add'], ['step', 'look_at_obj_in_light', 'process', 'add'], ['step', 'pick_two_obj_and_place', 'pick', 'add']]` |
| `alf_w1_s60_early_gap` | `A` | 2 | 9.93s | `stop` | 0 | 0 | `[]` |
| `alf_w1_s60_early_gap` | `B3` | 1 | 9.33s | `stop` | 2 | 2 | `[['step', 'look_at_obj_in_light', 'pick', 'add'], ['step', 'pick_two_obj_and_place', 'place', 'add']]` |
| `alf_w1_s60_early_gap` | `B3` | 2 | 9.12s | `stop` | 2 | 2 | `[['step', 'look_at_obj_in_light', 'pick', 'add'], ['step', 'pick_two_obj_and_place', 'place', 'add']]` |
| `alf_w2_s130_covered_interference` | `A` | 1 | 14.88s | `stop` | 2 | 2 | `[['step', 'look_at_obj_in_light', 'process', 'replace'], ['step', 'pick_two_obj_and_place', 'pick', 'add']]` |
| `alf_w2_s130_covered_interference` | `A` | 2 | 15.94s | `stop` | 1 | 1 | `[['step', 'pick_cool_then_place_in_recep', 'pick', 'add']]` |
| `alf_w2_s130_covered_interference` | `B3` | 1 | 14.5s | `stop` | 1 | 1 | `[['step', 'pick_two_obj_and_place', 'pick', 'add']]` |
| `alf_w2_s130_covered_interference` | `B3` | 2 | 17.36s | `stop` | 1 | 1 | `[['step', 'pick_cool_then_place_in_recep', 'pick', 'add']]` |

### 5.2 WebShop (8 Calls — Preserved Unchanged)
| Window | Version | Rep | Elapsed | Finish | Parsed | Postprocessed | Output `(type, task_type, action)` |
| :--- | :--- | ---: | ---: | :--- | ---: | ---: | :--- |
| `ws_step5_early_gap` | `A` | 1 | 13.33s | `stop` | 3 | 3 | `[['task', 'init', 'add'], ['step', 'search_results', 'add'], ['step', 'item_page', 'add']]` |
| `ws_step5_early_gap` | `A` | 2 | 13.0s | `stop` | 3 | 3 | `[['task', 'init', 'add'], ['step', 'search_results', 'add'], ['step', 'item_page', 'add']]` |
| `ws_step5_early_gap` | `B3` | 1 | 16.49s | `stop` | 3 | 3 | `[['task', 'init', 'add'], ['step', 'search_results', 'add'], ['step', 'item_page', 'add']]` |
| `ws_step5_early_gap` | `B3` | 2 | 15.58s | `stop` | 3 | 3 | `[['task', 'init', 'add'], ['step', 'search_results', 'add'], ['step', 'item_page', 'add']]` |
| `ws_step70_covered_interference` | `A` | 1 | 10.28s | `stop` | 1 | 1 | `[['step', 'item_page', 'replace']]` |
| `ws_step70_covered_interference` | `A` | 2 | 8.35s | `stop` | 0 | 0 | `[]` |
| `ws_step70_covered_interference` | `B3` | 1 | 32.17s | `stop` | 1 | 1 | `[['task', 'init', 'add']]` |
| `ws_step70_covered_interference` | `B3` | 2 | 30.63s | `stop` | 1 | 1 | `[['task', 'init', 'add']]` |

## 6. Failure Records & Known Limitations
- API transport errors across 16 calls: **0**.
- Parser failures: `0` (details in `api_audit/failure_records.json`).
- No manual or AI experience quality scoring is included; raw prompts, raw responses, parsed JSONs, and postprocessed cards are provided in full under `api_audit/`.
