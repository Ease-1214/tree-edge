# Tree-EDGE Unified Repository — Dual-AI Change & Verification Checklist

Repository root: `C:\Users\12538\Documents\Codex\2026-11-30\ai-1-2-3-4-5\work\tree-edge-unified`
Branch: `main`

This checklist locks the exact scope and per-commit acceptance contract agreed between the Project Lead, Gemini (Builder), and Codex (Independent Reviewer), incorporating all cross-check corrections.

---

## Locked Global Invariants (Protected Across All Commits)
1. **Competence-gated counterfactual stage trees**: 4 Plain rollouts (`max_trigger_pass=3`), domain-natural decision stages (`Search-QA` search turns `D1..D3`; `ALFWorld` target milestones `pick/process/place` `D1..D4`; `WebShop` page stages `init -> search_results -> item_page -> backtrack` `D1..D4`).
2. **Training recipe & domain capacities**: Outer production launcher values preserved (`LoRA lr=2e-5`, `edge_distillation.coef=0.20`, `top_k=20`, `sft.coef=0.05`, `sft_difficulty_weighting=True`, `sft_length_normalize=True`; WebShop `0.5*attr + 0.5*exact` convex reward, `opsd_min_delta=0.10`, `opsd_min_right_value=0.999`, `sft_reward_threshold=0.999`; bank capacity `200` Task + `200` Step per domain).
3. **Runtime retrieval & synthesis quotas untouched in main commits**:
   - WebShop Task query keeps existing `"Shopping goal: "` prefix (`build_webshop_task_query` unchanged, per 64-goal retrieval cross-check).
   - Runtime Step queries (`build_alfworld_step_query`, `build_webshop_step_query` `obs_snip[:360]`) and scope filters (`@pick/@process/@place` milestone binding, `search_results`/`item_page` page routing) remain unchanged unless explicitly tracked in Commit 3 (`D4` blank `init` page).
   - Per-window synthesis quotas remain at production values (`ALFWorld`: `1T + 2S`, `WebShop`: `2T + 2S`, `Search-QA`: `2T + 4S`); WebShop window selection budget remains `k = 9` (never forced-padded when `D4` has fewer than `per_bucket` eligible forks).

---

## Commit-by-Commit Specification & Codex Verification Contract

### Commit 1 · Baseline 3-Domain Unification (`原配置三仓合一`)
- **Scope**:
  - Merge `tree-edge-alfworld-v3.2` (`A`), `tree-edge-webshop-v3.2` (`W`), and `tree-edge-t79-v3.2` (`Q`) into one repository without changing domain training/eval behavior.
  - Reconcile shared modules:
    - `agent_system/environments/env_manager.py`: union of `A`'s `AlfWorldEnvironmentManager(skip_experience_retrieval)` and `W`'s `WebshopEnvironmentManager(skip_experience_retrieval, HTTP client, webshop_task_score)`.
    - `agent_system/environments/env_package/{alfworld,webshop}/projection.py`: preserve strict `end_idx <= start_idx` tag-order checks from `A` and `W`; lazy-load `build_*_envs` in `env_package/{alfworld,webshop}/__init__.py` so pure-Python projection/tree tests run without simulator binaries.
    - `agent_system/memory/experience_memory.py`: preserve `A`'s `phase_scope` & `_norm_experience_scope` (no-op when `phase_scope` is absent on `W`/`Q`) and standard `denom = 1 + n`.
    - `agent_system/memory/experience_updater.py`: union of `W`'s 3-domain dispatcher (`webshop_v3`, `alfworld_v3`, `search`) + `Q`'s `min_exposures` pass-through and Search `<think>`/`Example N` surface sanitization.
    - `agent_system/tree/runner.py`: `W` phase-loop dispatcher + `Q`'s `sft_length_normalize=bool(...)` in Search `TreeRollout(...)`.
    - `agent_system/tree/training.py`: domain-exact defaults (`Search`: `k=12, per_bucket=4, replace_min_exposures=30`; `ALFWorld`: `k=10, per_bucket=3, replace_min_exposures=15`, pre-fix `_eff_neg_thresh` preserved strictly in Commit 1 for clean diff isolation; `WebShop`: `k=9, per_bucket=3, replace_min_exposures=15`).
    - `agent_system/tree/loss.py`, `verl/utils/replica_sync.py`, `verl/workers/actor/dp_actor.py`: unified weighted-active KD denominator (mathematically identical to `Q`'s `active.sum()` when `w == 1.0` on Search, and preserves relative step weights on multi-step phases); clarify `loss.py` denominator comment.
    - `scripts/start_{alfworld_1.5b_248,webshop_1.5b_251,search_7b_31}.sh`: portable `REPO_DIR` outer launchers.
- **Verification & Artifacts**:
  - Script: `tests/verify_commit1_merge.py`
  - Manifest & Receipt: `docs/commit1_merge_manifest.json`, `docs/commit1_verification.json`
  - Checks: `59/59` WebShop SFT row-weight steps (`abs_tol=1e-10`), unit (`w=1.0`) vs non-unit (`w=[0.5,0.5,0.25]`) KD loss & gradient scale invariance (`abs_tol=1e-6`), `A/W/Q` projection tag checks, bank snapshot loading, and `18/18` alignment pytest cases across all 3 domains.

### Commit 2 · Deterministic Bugfixes (`确定性实现纠错`)
- **Scope**:
  1. `agent_system/tree/training.py`: remove `ALFWorld`'s `max(float(neg_thresh), -0.005)` override so inactive-window negative streak uses the configured `eviction_utility_threshold`.
  2. `agent_system/memory/webshop_reflector_v3.py`: remove `_is_pure_init_search` English-phrase silent `Step -> Task` rewrite while keeping valid enum normalization (`task` on `search_results/item_page -> general`; `step` on `init -> general`).
  3. `agent_system/tree/reflector_selection_v3.py`:
     - Initialize BOTH `cursors = {b: 0 for b in depth_keys}` AND `taken_per_bucket = {b: 0 for b in depth_keys}` in `_stratified_random_bucket_select` (fixing `KeyError: 4`).
     - Round-robin interleave across `present_depths` in `natural_phase_buckets=True` within existing `k=9` (`WebShop`) / `k=10` (`ALFWorld`) budget (never padding absent or low-count `D4` buckets; only preventing tail starvation when `D4` has eligible items).
     - Compute `diagnostics["selected_by_family"]` and `diagnostics["selected_by_source"]` strictly from the final sliced `out_items` list.
  4. **Single shared `displayed_examples` contract**:
     - `ExperienceUpdater` / `alfworld_reflector_v3` / `webshop_reflector_v3` slice ONCE into `displayed_examples`, pass that exact list to prompt formatting AND postprocessing, record `len(displayed_examples)` as analyzed count, and **reject any new proposed card that resolves to `0` valid `source_examples` within `1..len(displayed_examples)`** across all 3 domains (boundary test: 12 input items with 10 displayed rejects `#11`/`#12`; 9 displayed accepts `#9`).
  5. `tests/tree/test_webshop_phase_tree.py`: fix legacy repo import path and update `test_2` to the published 4-stage transition contract.
- **Verification**: `tests/verify_commit2_bugfixes.py` + `docs/commit2_verification.json`.

### Commit 3 · Reflector Factual Material & Observation Completeness (`反思材料与观测纠错`)
- **Scope**:
  1. Explicitly separate and render in paired Reflector records (`ALFWorld`, `WebShop`, `Search-QA`):
     - Card-injection fork anchor observation & shared/newly-injected card IDs;
     - Actual Step-0 actions on LEFT and RIGHT;
     - First diverging step index, LEFT vs RIGHT diverging actions, and each side's pre-action observation at that step (resolving the `17/112` identical-Step-0 attribution shift);
     - Exact winning leaf counts (`wins/total`) AND recursive subtree values on both sides (never labeling a `1/2` branch as a total branch failure), plus explicit tag when both sides contain winning leaves (faster/higher-rate comparison).
  2. WebShop `0`-exact-win failure diagnostic examples: display `exact_wins=0` alongside the representative leaf's actual fractional environment score (`0.5556`, `0.6667`, etc.) from receipt/leaf metadata, with missing counterfactual side marked `N/A`.
  3. WebShop `D4` return-to-home (`init`) tracking & routing: distinguish blank search-bar `init` recovery (`backtrack_init`) from `search_results` item-list recovery (`backtrack_results`) so `init` pages are not mislabeled or routed as 10-item `search_results` lists.
  4. Observation display caps for Reflector formatting ONLY (runtime Actor/retrieval unchanged):
     - `ALFWorld`: `400` chars (`98 -> 0` clipped across `2,541` archived observations).
     - `WebShop`: `1,200` chars (`411/697 -> 697/697` locatable next-clicked controls visible), with explicit `[... truncated N chars]` marker when > `1,200`.
- **Verification**: `tests/verify_commit3_materials.py` + `docs/commit3_verification.json` (replaying all `112` paired forks + `4` zero-exact-win WebShop items + live token-cost/completeness check on an independent WebShop window).

### Commit 4 · Spoiler-Free Reflector Prompts & Blind-Review Package (`去题解定稿与双盲评测包`)
- **Scope**:
  1. Remove pre-written benchmark trap solutions from `alfworld_reflector_v3.py` and `webshop_reflector_v3.py` while keeping:
     - Exact existing JSON schema (`"action": "add | replace"`, `"replaces_id"`, exact domain `task_type` enums);
     - Valid environment action syntax (generic `<obj> <id>` / `<recep> <id>`, zero appliance-trap spoilers);
     - Explicit Step milestone boundary (*ALFWorld Step card serves the single milestone phase at its cited fork and may include the sequential actions needed to complete that phase, stopping at that phase boundary*);
     - Explicit permission to return `{"experiences": []}` (or `[]`) when outcome differences reflect luck rather than pre-action cues.
  2. Generate the **Controlled A/B Blind-Review Bundle** (`With-Spoilers` vs `Spoiler-Free` on identical Commit-3 materials, identical input bank, identical model & quotas, across `S5` cold-start + independent later window for `ALFWorld` and `WebShop`, also tagging faster/both-succeeded pairs):
     - Shuffled anonymized cards + cited trajectories written to `docs/commit4_blind_review_pack.json` (for Codex blind scoring);
     - Sealed key written separately to a local non-handoff file until Codex completes blind scoring.

### Step 5 (Post-Audit Optional Micro-Test) · Actor Conflict-Fallback Clause (`执行端防错卡微测`)
- **Scope**: Isolated offline test (not mixed into Commits 1–4) comparing current Actor header vs keeping the exact `<think>/<action>` silent ban while prepending `Apply these tips silently only if they match your task, recent actions, and current observation; if they conflict, follow your current observation.` across all 8 WebShop states + ALFWorld matched/mismatched states, reported for Project Lead sign-off before GPU launch.
