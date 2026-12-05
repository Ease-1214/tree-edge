# Pre-Registered 7B Late-Stage Entropy Guardrail & LR-Decay Rule (Tree-EDGE `unified-v1`)

- **Pre-Registration Timestamp**: `2026-12-03 17:06 CST (UTC+8)`
- **Run State at Registration**:
  - **WebShop 7B** (`tree-edge-webshop-7b-v1`, W&B `o6ttpqtg`, server `251`): **Step 1 in progress** (0 actor updates completed; `step_metrics.jsonl` not yet written).
  - **Search-QA 7B** (`tree-edge-search-7b-v1`, W&B `tiz0zxqr`, server `31`): **Step 32 / 200** (early training; first validation at S50).
  - **ALFWorld 7B** (server `248`): **Not yet launched**.
- **Purpose**: Establish a transparent, pre-registered intervention protocol (before observing any 7B late-stage metrics) to handle potential late-stage Adam + constant-LR over-sharpening identified in the WebShop 1.5B `ext200` diagnostic (S155–S200).

---

## 1. Default Rule (No Intervention)
All three domains run under the exact 100% unified hyperparameter specification:
- `lr = 2e-5` (constant), `kl_loss_coef = 0.001`, `opsd_coef = 0.20`, `sft_coef = 0.05`, binary outcome reward, `save_freq = 5`.
- If the guardrail trigger below is **not** activated during training, the run completes normally to its fixed horizon (`150` steps for WebShop / ALFWorld, `200` steps for Search-QA) and the **final step checkpoint** is reported in the main table.

## 2. Pre-Registered Guardrail Trigger Condition
Monitoring begins after 60% of the training horizon (`step >= 90` for 150-step runs; `step >= 120` for 200-step runs). The guardrail triggers **if and only if** **both** of the following hold simultaneously:
1. **Sustained entropy collapse**: Rolling 10-step mean policy entropy (`actor/entropy_expanded`) drops below **`0.32`** (or drops by `> 40%` relative to its mid-training plateau at steps 50–80) **and** stays monotonically declining for at least 10 consecutive steps; **AND**
2. **Simultaneous divergence / over-sharpening signature**: Either (a) `actor/kl_loss` increases by `> +0.20` over the same 10-step window alongside response-length contraction (`> 15%` drop in `response_length/mean`), **or** (b) validation success rate drops by `> 2.0 pp` from its preceding validation checkpoint while entropy is below `0.32`.

*(Note: A normal smooth decline in entropy accompanied by improving or stable validation score does NOT trigger the guardrail.)*

## 3. Pre-Registered Recovery Action (Triggered Only Once)
If and only if Section 2 is triggered at step `t_trig`:
1. **Rollback checkpoint**: Resume from the last healthy saved checkpoint `t_res` (`save_freq = 5`) immediately preceding the onset of the 10-step collapse window (`t_res <= t_trig - 10`, where entropy was still `>= 0.35` and validation had not degraded).
2. **Schedule change (single parameter only)**: Keep all algorithmic coefficients (`kl=0.001`, `opsd=0.20`, `sft=0.05`), data sampling, and tree/reflector rules **strictly unchanged**; replace only the constant learning rate with a **linear learning-rate decay** from `2e-5` at `t_res` to `0` at the fixed horizon `T` (`150` or `200`).
3. **Reporting & Transparency**:
   - Report the resulting final step `T` checkpoint (never cherry-pick an intermediate best-val checkpoint).
   - Explicitly disclose in the paper / Appendix whether the pre-registered guardrail triggered (with `t_trig`, `t_res`, and the pre-rollback trajectory).

