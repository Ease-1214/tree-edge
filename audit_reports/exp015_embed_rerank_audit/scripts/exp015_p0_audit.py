import base64
import json
import struct
import urllib.request
from pathlib import Path
import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer

MODEL_PATH = "/home/zehao/Qwen3-Embedding-0.6B"
EMBED_URL = "http://127.0.0.1:29700/embed"

def call_http_embed(texts):
    payload = json.dumps({"texts": texts, "normalize": True, "client": "exp015_p0"}).encode("utf-8")
    req = urllib.request.Request(EMBED_URL, data=payload, headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=120) as resp:
        body = json.loads(resp.read().decode("utf-8"))
    rows, dim = body["shape"]
    vals = struct.unpack(f"<{rows * dim}f", base64.b64decode(body["data"]))
    return [vals[r * dim:(r + 1) * dim] for r in range(rows)]

def last_token_pool(last_hidden_states: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
    left_padding = (attention_mask[:, -1].sum() == attention_mask.shape[0])
    if left_padding:
        return last_hidden_states[:, -1]
    sequence_lengths = attention_mask.sum(dim=1) - 1
    batch_size = last_hidden_states.shape[0]
    return last_hidden_states[torch.arange(batch_size, device=last_hidden_states.device), sequence_lengths]

def main():
    mp = Path(MODEL_PATH)
    cfg_info = {}
    for fname in ("modules.json", "1_Pooling/config.json", "config_sentence_transformers.json", "sentence_bert_config.json"):
        fp = mp / fname
        if fp.exists():
            cfg_info[fname] = json.loads(fp.read_text(encoding="utf-8"))

    # Load 10 diverse real pairs from EXP-014
    pairs = json.loads(Path("/tmp/exp015/exp014_all_1356_pairs.json").read_text(encoding="utf-8-sig"))
    # Pick 10 spanning all 6 slices (including longest Search-QA Step!)
    by_sl = {}
    for p in pairs:
        sl = f"{p['domain']}/{p['pool']}"
        by_sl.setdefault(sl, []).append(p)
    sample = []
    for sl in sorted(by_sl.keys()):
        arr = sorted(by_sl[sl], key=lambda x: -len(x["orig_query_text"]))
        sample.append(arr[0])
        if len(arr) > 1:
            sample.append(arr[len(arr) // 2])
    sample = sample[:10]

    q_texts = [p["orig_query_text"] for p in sample]
    d_texts = [p["a_retrieval_text"] for p in sample]
    all_texts = q_texts + d_texts

    # 1. HTTP service: batch vs single
    http_batch = call_http_embed(all_texts)
    http_single = [call_http_embed([t])[0] for t in all_texts]
    single_vs_batch_diffs = [
        max(abs(a - b) for a, b in zip(v1, v2))
        for v1, v2 in zip(http_batch, http_single)
    ]
    norms = [sum(x * x for x in v) ** 0.5 for v in http_batch]

    # 2. Independent Official HF Qwen3-Embedding reference (left padding + EOS + last_token_pool + L2 norm)
    tok = AutoTokenizer.from_pretrained(MODEL_PATH, padding_side="left")
    model = AutoModel.from_pretrained(MODEL_PATH, torch_dtype=torch.bfloat16).to("cuda:0").eval()
    max_len = 8192
    enc = tok(all_texts, padding=True, truncation=True, max_length=max_len, return_tensors="pt")
    # Official Qwen3-Embedding appends EOS if not already ending with EOS! Let's check BOTH with and without explicit EOS!
    eos_id = tok.eos_token_id
    tok_lens = [int(m.sum().item()) for m in enc["attention_mask"]]
    ends_with_eos = [int(ids[-1].item()) == eos_id for ids in enc["input_ids"]]

    with torch.no_grad():
        out_no_eos = model(**{k: v.to("cuda:0") for k, v in enc.items()})
        emb_no_eos = F.normalize(last_token_pool(out_no_eos.last_hidden_state, enc["attention_mask"].to("cuda:0")).float(), p=2, dim=1).cpu().tolist()

    # With explicit EOS appended to each text (Qwen3-Embedding official HF README appends tok.eos_token)
    enc_eos = tok([t + tok.eos_token for t in all_texts], padding=True, truncation=True, max_length=max_len, return_tensors="pt")
    with torch.no_grad():
        out_eos = model(**{k: v.to("cuda:0") for k, v in enc_eos.items()})
        emb_eos = F.normalize(last_token_pool(out_eos.last_hidden_state, enc_eos["attention_mask"].to("cuda:0")).float(), p=2, dim=1).cpu().tolist()

    def cos(a, b): return sum(x * y for x, y in zip(a, b))

    vec_cos_no_eos = [round(cos(h, r), 6) for h, r in zip(http_batch, emb_no_eos)]
    vec_cos_eos = [round(cos(h, r), 6) for h, r in zip(http_batch, emb_eos)]

    pair_compare = []
    for i, p in enumerate(sample):
        s_http = round(cos(http_batch[i], http_batch[10 + i]), 6)
        s_ref_no_eos = round(cos(emb_no_eos[i], emb_no_eos[10 + i]), 6)
        s_ref_eos = round(cos(emb_eos[i], emb_eos[10 + i]), 6)
        pair_compare.append({
            "pair_key": p["pair_key"],
            "slice": f"{p['domain']}/{p['pool']}",
            "q_tokens": tok_lens[i],
            "d_tokens": tok_lens[10 + i],
            "sim_http": s_http,
            "sim_ref_no_eos": s_ref_no_eos,
            "sim_ref_eos": s_ref_eos,
            "diff_http_vs_no_eos": round(s_http - s_ref_no_eos, 6),
            "diff_http_vs_eos": round(s_http - s_ref_eos, 6),
        })

    # Also check SentenceTransformer's own max_seq_length and tokenizer padding_side
    from sentence_transformers import SentenceTransformer
    st = SentenceTransformer(MODEL_PATH, device="cpu")
    st_info = {
        "max_seq_length": st.max_seq_length,
        "tokenizer_padding_side": st.tokenizer.padding_side,
        "tokenizer_add_eos": getattr(st.tokenizer, "add_eos_token", None),
        "prompts": getattr(st, "prompts", {}),
        "modules": [type(m).__name__ for m in st],
    }

    res = {
        "model_files": cfg_info,
        "sentence_transformer_info": st_info,
        "tok_ends_with_eos_without_explicit": ends_with_eos,
        "http_norms_min_max": [round(min(norms), 6), round(max(norms), 6)],
        "http_single_vs_batch_max_abs_diff": round(max(single_vs_batch_diffs), 6),
        "vec_cos_http_vs_ref_no_eos_min_max": [min(vec_cos_no_eos), max(vec_cos_no_eos)],
        "vec_cos_http_vs_ref_eos_min_max": [min(vec_cos_eos), max(vec_cos_eos)],
        "pair_compare": pair_compare,
    }
    print(json.dumps(res, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
