import base64
import json
import math
import struct
import time
import urllib.request
from collections import defaultdict
from pathlib import Path
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

EMBED_URL = "http://127.0.0.1:29700/embed"
RERANKER_PATH = "/home/zehao/Qwen3-Reranker-0.6B"

INSTRUCT = (
    "Determine whether the experience is clearly applicable to the current decision. "
    "A clearly applicable experience must satisfy its essential applicability conditions "
    "using information available before the decision. Do not confuse topical similarity "
    "with applicability. Do not predict whether the policy will successfully execute the "
    "guidance or whether the experience will improve final reward. If an essential condition "
    "is contradicted or cannot be established, do not classify the experience as clearly applicable."
)

SYSTEM_PREFIX = (
    "<|im_start|>system\n"
    "Judge whether the Document meets the requirements based on the Query and "
    'the Instruct provided. Note that the answer can only be "yes" or "no".'
    "<|im_end|>\n<|im_start|>user\n"
)
ASSISTANT_SUFFIX = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"


def encode_texts(texts):
    uniq = []
    idx_map = {}
    inv = []
    for t in texts:
        if t not in idx_map:
            idx_map[t] = len(uniq)
            uniq.append(t)
        inv.append(idx_map[t])
    all_u = []
    t0 = time.perf_counter()
    for i in range(0, len(uniq), 128):
        chunk = uniq[i:i + 128]
        payload = json.dumps({"texts": chunk, "normalize": True, "client": "exp014_B"}).encode("utf-8")
        req = urllib.request.Request(EMBED_URL, data=payload, headers={"Content-Type": "application/json"}, method="POST")
        with urllib.request.urlopen(req, timeout=120) as resp:
            body = json.loads(resp.read().decode("utf-8"))
        rows, dim = body["shape"]
        vals = struct.unpack(f"<{rows * dim}f", base64.b64decode(body["data"]))
        for r in range(rows):
            all_u.append(vals[r * dim:(r + 1) * dim])
    elapsed = time.perf_counter() - t0
    return [all_u[i] for i in inv], elapsed


def format_exp_doc(p):
    doc = f"Trigger (when to apply): {p['card_orig_trigger']}\nRecommended action: {p['card_recommended_action']}"
    if p.get("card_avoid_action"):
        doc += f"\nAvoid action: {p['card_avoid_action']}"
    return doc


def main():
    base = Path("/tmp/exp014")
    pairs = json.loads((base / "exp014_all_1356_pairs.json").read_text(encoding="utf-8-sig"))
    print(f"[B+C] Loaded {len(pairs)} pairs", flush=True)

    # ===== GROUP B: Active Embedding + Full Pre-Decision Context + Retrieval Text =====
    b_texts = []
    for p in pairs:
        b_texts.append(p["full_pre_decision_context"])
        b_texts.append(p["a_retrieval_text"])
    b_vecs, b_elapsed = encode_texts(b_texts)
    b_scores = {}
    for i, p in enumerate(pairs):
        qv = b_vecs[2 * i]
        cv = b_vecs[2 * i + 1]
        b_scores[p["pair_key"]] = round(sum(x * y for x, y in zip(qv, cv)), 6)
    print(f"[Group B] Scored {len(b_scores)} pairs in {b_elapsed:.3f}s", flush=True)

    # ===== GROUP C: Qwen3-Reranker-0.6B on CUDA (bfloat16) =====
    torch.cuda.reset_peak_memory_stats()
    tok = AutoTokenizer.from_pretrained(RERANKER_PATH, padding_side="left")
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(RERANKER_PATH, torch_dtype=torch.bfloat16).to("cuda:0").eval()
    yes_id = tok.convert_tokens_to_ids("yes")
    no_id = tok.convert_tokens_to_ids("no")

    prefix_ids = tok.encode(SYSTEM_PREFIX, add_special_tokens=False)
    suffix_ids = tok.encode(ASSISTANT_SUFFIX, add_special_tokens=False)
    max_len = 2048

    # Build tokenized inputs per pair (preserving Document/Trigger before truncating Query!)
    encoded_seqs = []
    tok_lens = []
    for p in pairs:
        doc = format_exp_doc(p)
        q_part = f"<Instruct>: {INSTRUCT}\n<Query>: {p['full_pre_decision_context']}\n"
        d_part = f"<Document>: {doc}"
        d_ids = tok.encode(d_part, add_special_tokens=False)[:512]
        budget_q = max_len - len(prefix_ids) - len(suffix_ids) - len(d_ids)
        q_ids = tok.encode(q_part, add_special_tokens=False)[:max(64, budget_q)]
        seq = prefix_ids + q_ids + d_ids + suffix_ids
        encoded_seqs.append(seq)
        tok_lens.append(len(seq))

    # Warmup
    with torch.no_grad():
        w_ids = torch.tensor([encoded_seqs[0]], device="cuda:0")
        _ = model(input_ids=w_ids)
    torch.cuda.synchronize()

    # Batched inference (batch_size=32) for throughput measurement
    batch_size = 32
    c_scores = {}
    t0 = time.perf_counter()
    with torch.no_grad():
        for i in range(0, len(pairs), batch_size):
            b_seqs = encoded_seqs[i:i + batch_size]
            ml = max(len(s) for s in b_seqs)
            pad_id = tok.pad_token_id
            ids_mat = [[pad_id] * (ml - len(s)) + s for s in b_seqs]
            mask_mat = [[0] * (ml - len(s)) + [1] * len(s) for s in b_seqs]
            ids_t = torch.tensor(ids_mat, dtype=torch.long, device="cuda:0")
            mask_t = torch.tensor(mask_mat, dtype=torch.long, device="cuda:0")
            logits = model(input_ids=ids_t, attention_mask=mask_t, logits_to_keep=1).logits[:, -1, :]
            y_l = logits[:, yes_id].float()
            n_l = logits[:, no_id].float()
            probs = torch.softmax(torch.stack([n_l, y_l], dim=-1), dim=-1)[:, 1]
            for j, p in enumerate(pairs[i:i + batch_size]):
                c_scores[p["pair_key"]] = {
                    "prob_yes": round(float(probs[j].item()), 6),
                    "yes_logit": round(float(y_l[j].item()), 4),
                    "no_logit": round(float(n_l[j].item()), 4),
                    "logit_diff": round(float((y_l[j] - n_l[j]).item()), 4),
                    "input_tokens": tok_lens[i + j],
                }
    torch.cuda.synchronize()
    c_batch_elapsed = time.perf_counter() - t0

    # Per-query latency measurement (running each query's full pool as one real online batch)
    by_q = defaultdict(list)
    for idx, p in enumerate(pairs):
        by_q[p["query_id"]].append(idx)
    q_latencies_ms = []
    with torch.no_grad():
        for qid, idxs in by_q.items():
            torch.cuda.synchronize()
            tq0 = time.perf_counter()
            for k in range(0, len(idxs), 16):
                b_seqs = [encoded_seqs[m] for m in idxs[k:k + 16]]
                ml = max(len(s) for s in b_seqs)
                pad_id = tok.pad_token_id
                ids_t = torch.tensor([[pad_id] * (ml - len(s)) + s for s in b_seqs], dtype=torch.long, device="cuda:0")
                mask_t = torch.tensor([[0] * (ml - len(s)) + [1] * len(s) for s in b_seqs], dtype=torch.long, device="cuda:0")
                _ = model(input_ids=ids_t, attention_mask=mask_t, logits_to_keep=1).logits[:, -1, :]
            torch.cuda.synchronize()
            q_latencies_ms.append((time.perf_counter() - tq0) * 1000.0)

    q_latencies_ms.sort()
    peak_vram_gb = round(torch.cuda.max_memory_allocated() / (1024 ** 3), 3)
    c_cost = {
        "model": "Qwen3-Reranker-0.6B",
        "params": "0.6B",
        "dtype": "bfloat16",
        "gpu": torch.cuda.get_device_name(0),
        "n_pairs": len(pairs),
        "n_queries_nonempty": len(q_latencies_ms),
        "avg_input_tokens": round(sum(tok_lens) / len(tok_lens), 1),
        "p95_input_tokens": sorted(tok_lens)[int(0.95 * len(tok_lens))],
        "batch_size": batch_size,
        "batch_total_s": round(c_batch_elapsed, 3),
        "throughput_pairs_per_s": round(len(pairs) / c_batch_elapsed, 1),
        "query_mean_ms": round(sum(q_latencies_ms) / len(q_latencies_ms), 2),
        "query_p95_ms": round(q_latencies_ms[int(0.95 * len(q_latencies_ms))], 2),
        "peak_vram_gb": peak_vram_gb,
        "b_embed_total_s": round(b_elapsed, 3),
    }
    print("[Group C Cost]", json.dumps(c_cost), flush=True)

    (base / "exp014_group_b_scores.json").write_text(json.dumps(b_scores, ensure_ascii=False, indent=2), encoding="utf-8")
    (base / "exp014_group_c_scores.json").write_text(json.dumps({"cost": c_cost, "scores": c_scores}, ensure_ascii=False, indent=2), encoding="utf-8")
    print("DONE B+C", flush=True)


if __name__ == "__main__":
    main()
