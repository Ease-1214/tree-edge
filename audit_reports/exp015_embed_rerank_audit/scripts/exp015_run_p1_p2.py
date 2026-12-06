import json
import time
from pathlib import Path
import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoModelForCausalLM, AutoTokenizer

EMBED_PATH = "/home/zehao/Qwen3-Embedding-0.6B"
RERANK_PATH = "/home/zehao/Qwen3-Reranker-0.6B"

P1_INST = (
    "Given the agent's current task and state, retrieve an experience whose "
    "essential applicability conditions are satisfied at the current decision point."
)

SHORT_RERANK_INST = (
    "Determine whether the candidate experience's applicability conditions "
    "are strictly satisfied at the agent's current decision point."
)

SYSTEM_PREFIX = (
    "<|im_start|>system\n"
    "Judge whether the Document meets the requirements based on the Query and "
    'the Instruct provided. Note that the answer can only be "yes" or "no".'
    "<|im_end|>\n<|im_start|>user\n"
)
ASSISTANT_SUFFIX = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"


def last_token_pool(last_hidden_states: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
    left_padding = (attention_mask[:, -1].sum() == attention_mask.shape[0])
    if left_padding:
        return last_hidden_states[:, -1]
    sequence_lengths = attention_mask.sum(dim=1) - 1
    batch_size = last_hidden_states.shape[0]
    return last_hidden_states[torch.arange(batch_size, device=last_hidden_states.device), sequence_lengths]


def encode_official_qwen3(model, tok, texts, batch_size=64, max_len=4096):
    uniq = list(dict.fromkeys(texts))
    eos = tok.eos_token
    emb_map = {}
    with torch.no_grad():
        for i in range(0, len(uniq), batch_size):
            chunk = [t + eos for t in uniq[i:i + batch_size]]
            enc = tok(chunk, padding=True, truncation=True, max_length=max_len, return_tensors="pt")
            enc = {k: v.to("cuda:0") for k, v in enc.items()}
            out = model(**enc)
            vecs = F.normalize(last_token_pool(out.last_hidden_state, enc["attention_mask"]).float(), p=2, dim=1).cpu()
            for j, orig_t in enumerate(uniq[i:i + batch_size]):
                emb_map[orig_t] = vecs[j]
    return emb_map


def main():
    base = Path("/tmp/exp015")
    pairs = json.loads((base / "exp014_all_1356_pairs.json").read_text(encoding="utf-8-sig"))
    cd_list = json.loads((base / "exp011_cards_cd_mapping.json").read_text(encoding="utf-8-sig"))
    cd_by_key = {c["card_key"]: c for c in cd_list}

    # ===== P1: Official Qwen3-Embedding-0.6B (explicit EOS + last_token_pool) =====
    print("[P1] Loading Qwen3-Embedding-0.6B...", flush=True)
    e_tok = AutoTokenizer.from_pretrained(EMBED_PATH, padding_side="left")
    e_model = AutoModel.from_pretrained(EMBED_PATH, torch_dtype=torch.bfloat16).to("cuda:0").eval()

    q0_list, q1_list, q2_list = [], [], []
    a_list, d_list, c_list = [], [], []
    for p in pairs:
        ck = f"{p['domain']}||{p['pool']}||{p['exp_id']}"
        cd = cd_by_key[ck]
        q0 = p["orig_query_text"]
        q1 = f"Instruct: {P1_INST}\nQuery: {q0}"
        q2 = f"Instruct: {P1_INST}\nQuery: {p['full_pre_decision_context']}"
        q0_list.append(q0); q1_list.append(q1); q2_list.append(q2)
        a_list.append(p["a_retrieval_text"])
        d_list.append(cd["D_specialized_retrieval_text"])
        c_list.append(cd["C_optimized_trigger"])

    t0 = time.perf_counter()
    emb_map = encode_official_qwen3(e_model, e_tok, q0_list + q1_list + q2_list + a_list + d_list + c_list, batch_size=64)
    p1_s = time.perf_counter() - t0
    print(f"[P1] Encoded {len(emb_map)} unique texts in {p1_s:.2f}s", flush=True)

    p1_scores = {}
    for i, p in enumerate(pairs):
        pk = p["pair_key"]
        vq0, vq1, vq2 = emb_map[q0_list[i]], emb_map[q1_list[i]], emb_map[q2_list[i]]
        va, vd, vc = emb_map[a_list[i]], emb_map[d_list[i]], emb_map[c_list[i]]
        p1_scores[pk] = {
            "Q0_eos_A": round(float(torch.dot(vq0, va).item()), 6),
            "Q0_eos_D": round(float(torch.dot(vq0, vd).item()), 6),
            "Q1_A": round(float(torch.dot(vq1, va).item()), 6),
            "Q1_D": round(float(torch.dot(vq1, vd).item()), 6),
            "Q2_A": round(float(torch.dot(vq2, va).item()), 6),
            "Q2_D": round(float(torch.dot(vq2, vd).item()), 6),
            "Q2_C": round(float(torch.dot(vq2, vc).item()), 6),
        }

    del e_model
    torch.cuda.empty_cache()

    # ===== P2: Qwen3-Reranker-0.6B with Short Instruction =====
    print("[P2] Loading Qwen3-Reranker-0.6B for short-instruction comparison...", flush=True)
    r_tok = AutoTokenizer.from_pretrained(RERANK_PATH, padding_side="left")
    if r_tok.pad_token is None:
        r_tok.pad_token = r_tok.eos_token
    r_model = AutoModelForCausalLM.from_pretrained(RERANK_PATH, torch_dtype=torch.bfloat16).to("cuda:0").eval()
    yes_id = r_tok.convert_tokens_to_ids("yes")
    no_id = r_tok.convert_tokens_to_ids("no")
    prefix_ids = r_tok.encode(SYSTEM_PREFIX, add_special_tokens=False)
    suffix_ids = r_tok.encode(ASSISTANT_SUFFIX, add_special_tokens=False)
    max_len = 2048

    seqs = []
    for p in pairs:
        doc = f"Trigger (when to apply): {p['card_orig_trigger']}\nRecommended action: {p['card_recommended_action']}"
        if p.get("card_avoid_action"):
            doc += f"\nAvoid action: {p['card_avoid_action']}"
        d_ids = r_tok.encode(f"<Document>: {doc}", add_special_tokens=False)[:512]
        budget_q = max_len - len(prefix_ids) - len(suffix_ids) - len(d_ids)
        q_ids = r_tok.encode(f"<Instruct>: {SHORT_RERANK_INST}\n<Query>: {p['full_pre_decision_context']}\n", add_special_tokens=False)[:max(64, budget_q)]
        seqs.append(prefix_ids + q_ids + d_ids + suffix_ids)

    p2_short = {}
    t1 = time.perf_counter()
    with torch.no_grad():
        for i in range(0, len(pairs), 32):
            b_seqs = seqs[i:i + 32]
            ml = max(len(s) for s in b_seqs)
            pad_id = r_tok.pad_token_id
            ids_t = torch.tensor([[pad_id] * (ml - len(s)) + s for s in b_seqs], dtype=torch.long, device="cuda:0")
            mask_t = torch.tensor([[0] * (ml - len(s)) + [1] * len(s) for s in b_seqs], dtype=torch.long, device="cuda:0")
            logits = r_model(input_ids=ids_t, attention_mask=mask_t, logits_to_keep=1).logits[:, -1, :]
            y_l = logits[:, yes_id].float()
            n_l = logits[:, no_id].float()
            probs = torch.softmax(torch.stack([n_l, y_l], dim=-1), dim=-1)[:, 1]
            for j, p in enumerate(pairs[i:i + 32]):
                p2_short[p["pair_key"]] = round(float(probs[j].item()), 6)
    p2_s = time.perf_counter() - t1
    print(f"[P2] Scored 1356 pairs with short instruction in {p2_s:.2f}s", flush=True)

    (base / "exp015_p1_p2_scores.json").write_text(
        json.dumps({"p1_scores": p1_scores, "p2_short_rerank": p2_short}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print("DONE P1+P2", flush=True)


if __name__ == "__main__":
    main()
