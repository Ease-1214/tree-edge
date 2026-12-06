import json
import re
import time
from collections import defaultdict
from pathlib import Path
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_ID = "Qwen/Qwen2.5-7B-Instruct"

SYS_PROMPT = (
    "You are an experience applicability judge for an agentic RL system.\n"
    "Determine whether the experience is clearly applicable to the current decision.\n"
    "A clearly applicable experience must satisfy its essential applicability conditions "
    "using information available before the decision.\n"
    "Do not confuse topical similarity with applicability.\n"
    "Do not predict whether the policy will successfully execute the guidance or whether "
    "the experience will improve final reward.\n"
    "If an essential condition is contradicted or cannot be established, do not classify "
    "the experience as clearly applicable.\n\n"
    "Output format (EXACTLY one line starting with the single-character code):\n"
    "2 | <brief reason>   (Clearly Applicable)\n"
    "1 | <brief reason>   (Partially Applicable)\n"
    "0 | <brief reason>   (Inapplicable)\n"
    "U | <brief reason>   (Insufficient Information)\n"
    "Start your response IMMEDIATELY with one of: 2, 1, 0, U."
)


def build_user_msg(p):
    msg = (
        f"Domain: {p['domain']} ({p['pool']})\n"
        f"Decision-time context:\n{p['full_pre_decision_context'][:2400]}\n\n"
        f"Candidate Experience:\n"
        f"- Trigger: {p['card_orig_trigger']}\n"
        f"- Recommended action: {p['card_recommended_action']}\n"
    )
    if p.get("card_avoid_action"):
        msg += f"- Avoid action: {p['card_avoid_action']}\n"
    msg += "\nClassify applicability (start immediately with 2, 1, 0, or U):"
    return msg


def main():
    base = Path("/tmp/exp014")
    pairs = json.loads((base / "exp014_all_1356_pairs.json").read_text(encoding="utf-8-sig"))
    print(f"[Group D] Loading {MODEL_ID} in bfloat16 on cuda:0 for {len(pairs)} pairs...", flush=True)

    torch.cuda.reset_peak_memory_stats()
    tok = AutoTokenizer.from_pretrained(MODEL_ID, padding_side="left", local_files_only=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID, torch_dtype=torch.bfloat16, local_files_only=True
    ).to("cuda:0").eval()

    # Exact token IDs for 4 discrete class codes
    id_2 = tok.encode("2", add_special_tokens=False)[-1]
    id_1 = tok.encode("1", add_special_tokens=False)[-1]
    id_0 = tok.encode("0", add_special_tokens=False)[-1]
    id_U = tok.encode("U", add_special_tokens=False)[-1]
    code_ids = [id_2, id_1, id_0, id_U]
    print(f"[Group D] Class token IDs (2,1,0,U): {code_ids}", flush=True)

    prompts = []
    tok_lens = []
    for p in pairs:
        txt = tok.apply_chat_template(
            [{"role": "system", "content": SYS_PROMPT}, {"role": "user", "content": build_user_msg(p)}],
            tokenize=False,
            add_generation_prompt=True,
        )
        prompts.append(txt)
        tok_lens.append(len(tok.encode(txt, add_special_tokens=False)))

    # Warmup
    w_in = tok([prompts[0]], return_tensors="pt", padding=True, truncation=True, max_length=2048).to("cuda:0")
    with torch.no_grad():
        _ = model.generate(**w_in, max_new_tokens=24, do_sample=False, pad_token_id=tok.pad_token_id)
    torch.cuda.synchronize()

    # Batched inference (batch_size=16) capturing BOTH first-token class logits AND short generated rationale
    batch_size = 16
    d_out = {}
    t0 = time.perf_counter()
    with torch.no_grad():
        for i in range(0, len(pairs), batch_size):
            b_prompts = prompts[i:i + batch_size]
            enc = tok(b_prompts, return_tensors="pt", padding=True, truncation=True, max_length=2048).to("cuda:0")
            gen = model.generate(
                **enc,
                max_new_tokens=28,
                do_sample=False,
                return_dict_in_generate=True,
                output_scores=True,
                pad_token_id=tok.pad_token_id,
            )
            # First generated step logits
            first_logits = gen.scores[0]  # [B, V]
            cls_logits = first_logits[:, code_ids].float()  # [B, 4] for [2, 1, 0, U]
            cls_probs = torch.softmax(cls_logits, dim=-1)
            in_len = enc["input_ids"].shape[1]
            gen_texts = tok.batch_decode(gen.sequences[:, in_len:], skip_special_tokens=True)

            for j, p in enumerate(pairs[i:i + batch_size]):
                raw_txt = gen_texts[j].strip()
                m = re.match(r"^\s*([210Uu])\b(?:\s*[:|\-]\s*)?(.*)$", raw_txt, flags=re.S)
                if m:
                    c_ch = m.group(1).upper()
                    pred_lbl = {"2": 2, "1": 1, "0": 0, "U": -1}[c_ch]
                    reason = m.group(2).strip().splitlines()[0][:160] if m.group(2).strip() else ""
                else:
                    # Fallback to argmax of 4 class logits
                    best_i = int(torch.argmax(cls_logits[j]).item())
                    pred_lbl = [2, 1, 0, -1][best_i]
                    reason = raw_txt.splitlines()[0][:160]
                d_out[p["pair_key"]] = {
                    "pred_label": pred_lbl,
                    "prob_2": round(float(cls_probs[j, 0].item()), 6),
                    "prob_1": round(float(cls_probs[j, 1].item()), 6),
                    "prob_0": round(float(cls_probs[j, 2].item()), 6),
                    "prob_U": round(float(cls_probs[j, 3].item()), 6),
                    "logit_2_minus_0": round(float((cls_logits[j, 0] - cls_logits[j, 2]).item()), 4),
                    "raw_output": raw_txt[:200],
                    "reason": reason,
                    "input_tokens": tok_lens[i + j],
                }
            if (i // batch_size) % 15 == 0:
                print(f"  [Group D] {min(i + batch_size, len(pairs))}/{len(pairs)} done", flush=True)
    torch.cuda.synchronize()
    d_batch_elapsed = time.perf_counter() - t0

    # Measure per-query latency (single forward-pass 1-token classification per query's full pool, AND full generation estimate)
    by_q = defaultdict(list)
    for idx, p in enumerate(pairs):
        by_q[p["query_id"]].append(idx)
    q_lat_1tok_ms = []
    with torch.no_grad():
        for qid, idxs in by_q.items():
            # Chunk at 16 if pool > 16 to avoid OOM
            torch.cuda.synchronize()
            tq0 = time.perf_counter()
            for k in range(0, len(idxs), 16):
                b_pr = [prompts[m] for m in idxs[k:k + 16]]
                enc = tok(b_pr, return_tensors="pt", padding=True, truncation=True, max_length=2048).to("cuda:0")
                _ = model(**enc).logits[:, -1, code_ids]
            torch.cuda.synchronize()
            q_lat_1tok_ms.append((time.perf_counter() - tq0) * 1000.0)

    q_lat_1tok_ms.sort()
    peak_vram_gb = round(torch.cuda.max_memory_allocated() / (1024 ** 3), 3)
    d_cost = {
        "model": MODEL_ID,
        "params": "7.6B",
        "dtype": "bfloat16",
        "gpu": torch.cuda.get_device_name(0),
        "n_pairs": len(pairs),
        "n_queries_nonempty": len(q_lat_1tok_ms),
        "avg_input_tokens": round(sum(tok_lens) / len(tok_lens), 1),
        "p95_input_tokens": sorted(tok_lens)[int(0.95 * len(tok_lens))],
        "batch_size": batch_size,
        "gen_28tok_total_s": round(d_batch_elapsed, 3),
        "gen_28tok_throughput_pairs_per_s": round(len(pairs) / d_batch_elapsed, 1),
        "cls_1tok_query_mean_ms": round(sum(q_lat_1tok_ms) / len(q_lat_1tok_ms), 2),
        "cls_1tok_query_p95_ms": round(q_lat_1tok_ms[int(0.95 * len(q_lat_1tok_ms))], 2),
        "cls_1tok_throughput_pairs_per_s": round(len(pairs) / (sum(q_lat_1tok_ms) / 1000.0), 1),
        "peak_vram_gb": peak_vram_gb,
    }
    print("[Group D Cost]", json.dumps(d_cost), flush=True)

    (base / "exp014_group_d_scores.json").write_text(json.dumps({"cost": d_cost, "scores": d_out}, ensure_ascii=False, indent=2), encoding="utf-8")
    print("DONE Group D", flush=True)


if __name__ == "__main__":
    main()
