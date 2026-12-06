import argparse
import json
import random
import re
import time
from collections import defaultdict
from pathlib import Path
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

PAIRWISE_SYS = (
    "You are judging whether a candidate experience is clearly applicable to the current decision.\n"
    "A clearly applicable experience must satisfy its essential applicability conditions "
    "using information available before the decision. Do not confuse topical similarity with applicability. "
    "Do not predict whether the policy will execute it well or improve final reward. "
    "If an essential condition is contradicted or cannot be established, answer No.\n"
    "Answer ONLY with a single word: Yes or No."
)

LISTWISE_SYS = (
    "You are selecting at most ONE clearly applicable experience from a numbered candidate list.\n"
    "A clearly applicable experience must satisfy its essential applicability conditions "
    "using information available before the decision. Do not confuse topical similarity with applicability. "
    "If NO candidate clearly satisfies its essential applicability conditions, output NONE.\n"
    "Output ONLY the single candidate number (e.g. 1, 2, ...) or NONE. Output nothing else."
)


def build_pairwise_user(p):
    msg = (
        f"Domain: {p['domain']} ({p['pool']})\n"
        f"Decision-time context:\n{p['full_pre_decision_context'][:2200]}\n\n"
        f"Candidate Experience:\n"
        f"- Trigger: {p['card_orig_trigger']}\n"
        f"- Recommended action: {p['card_recommended_action']}\n"
    )
    if p.get("card_avoid_action"):
        msg += f"- Avoid action: {p['card_avoid_action']}\n"
    msg += "\nDoes this experience clearly apply right now? (Yes or No):"
    return msg


def build_listwise_user(q_ctx, domain, pool, ordered_cands):
    lines = [
        f"Domain: {domain} ({pool})",
        f"Decision-time context:\n{q_ctx[:1800]}",
        "",
        "Candidate Experiences:",
    ]
    for idx, c in enumerate(ordered_cands, start=1):
        line = f"[{idx}] Trigger: {c['card_orig_trigger']} | Do: {c['card_recommended_action']}"
        if c.get("card_avoid_action"):
            line += f" | Avoid: {c['card_avoid_action']}"
        lines.append(line)
    lines.append(f"\nOutput ONLY ONE number (1-{len(ordered_cands)}) of the clearly applicable experience, or NONE:")
    return "\n".join(lines)


def run_pairwise(model, tok, pairs, yes_id, no_id, batch_size, max_len=2048):
    prompts = [
        tok.apply_chat_template(
            [{"role": "system", "content": PAIRWISE_SYS}, {"role": "user", "content": build_pairwise_user(p)}],
            tokenize=False,
            add_generation_prompt=True,
        )
        for p in pairs
    ]
    tok_lens = [len(tok.encode(pr, add_special_tokens=False)) for pr in prompts]
    scores = {}
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    with torch.no_grad():
        for i in range(0, len(pairs), batch_size):
            enc = tok(prompts[i:i + batch_size], return_tensors="pt", padding=True, truncation=True, max_length=max_len).to("cuda:0")
            logits = model(**enc, logits_to_keep=1).logits[:, -1, :]
            y_l = logits[:, yes_id].float()
            n_l = logits[:, no_id].float()
            probs = torch.softmax(torch.stack([n_l, y_l], dim=-1), dim=-1)[:, 1]
            for j, p in enumerate(pairs[i:i + batch_size]):
                scores[p["pair_key"]] = {
                    "prob_yes": round(float(probs[j].item()), 6),
                    "yes_logit": round(float(y_l[j].item()), 4),
                    "no_logit": round(float(n_l[j].item()), 4),
                    "input_tokens": tok_lens[i + j],
                }
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0
    return scores, {"n_pairs": len(pairs), "elapsed_s": round(elapsed, 3), "throughput_pairs_per_s": round(len(pairs) / max(1e-6, elapsed), 1), "avg_tokens": round(sum(tok_lens) / max(1, len(tok_lens)), 1)}


def run_listwise(model, tok, q_groups, n_perms=3, batch_size=8, max_len=4096):
    """Run Listwise selection over 3 random permutations per query."""
    rng = random.Random(2026016)
    jobs = []
    for qid, qrs in q_groups:
        dom, pool = qrs[0]["domain"], qrs[0]["pool"]
        q_ctx = qrs[0]["full_pre_decision_context"]
        for perm_i in range(n_perms):
            order = list(qrs)
            rng.shuffle(order)
            pr = tok.apply_chat_template(
                [{"role": "system", "content": LISTWISE_SYS}, {"role": "user", "content": build_listwise_user(q_ctx, dom, pool, order)}],
                tokenize=False,
                add_generation_prompt=True,
            )
            jobs.append((qid, perm_i, order, pr))

    tok_lens = [len(tok.encode(j[3], add_special_tokens=False)) for j in jobs]
    out_by_q = defaultdict(list)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    with torch.no_grad():
        for i in range(0, len(jobs), batch_size):
            b_jobs = jobs[i:i + batch_size]
            enc = tok([j[3] for j in b_jobs], return_tensors="pt", padding=True, truncation=True, max_length=max_len).to("cuda:0")
            in_len = enc["input_ids"].shape[1]
            gen = model.generate(**enc, max_new_tokens=8, do_sample=False, pad_token_id=tok.pad_token_id)
            texts = tok.batch_decode(gen[:, in_len:], skip_special_tokens=True)
            for k, (qid, perm_i, order, _pr) in enumerate(b_jobs):
                raw = texts[k].strip()
                k_max = len(order)
                if re.match(r"^NONE\b", raw, flags=re.I):
                    choice_eid = None
                    chosen_pos = None
                    status = "none"
                else:
                    m = re.match(r"^\[?(\d+)\]?\b", raw)
                    if m and 1 <= int(m.group(1)) <= k_max:
                        chosen_pos = int(m.group(1))
                        choice_eid = order[chosen_pos - 1]["exp_id"]
                        status = "selected"
                    else:
                        choice_eid = None
                        chosen_pos = None
                        status = "format_fail"
                out_by_q[qid].append({
                    "perm": perm_i,
                    "n_cands": k_max,
                    "raw": raw[:40],
                    "status": status,
                    "chosen_pos": chosen_pos,
                    "chosen_exp_id": choice_eid,
                    "input_tokens": tok_lens[i + k],
                })
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0
    return dict(out_by_q), {
        "n_calls": len(jobs),
        "n_queries": len(q_groups),
        "elapsed_s": round(elapsed, 3),
        "mean_ms_per_query_single_perm": round(1000.0 * elapsed / max(1, len(jobs)), 2),
        "avg_tokens": round(sum(tok_lens) / max(1, len(tok_lens)), 1),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["1.5b", "7b"], required=True)
    args = ap.parse_args()

    base = Path("/tmp/exp016")
    all_pairs = json.loads((base / "exp014_all_1356_pairs.json").read_text(encoding="utf-8-sig"))

    if args.mode == "1.5b":
        model_id = "/home/zehao/model/Qwen2.5-1.5B-Instruct"
        doms = ("webshop", "alfworld")
        adapters = {
            "ws_s10": "/home/zehao/runs/tree-edge/tree-edge-webshop-1.5b-final-v1/checkpoints/global_step_10/actor/lora_adapter",
            "ws_s50": "/home/zehao/runs/tree-edge/tree-edge-webshop-1.5b-final-v1/checkpoints/global_step_50/actor/lora_adapter",
            "ws_s130": "/home/zehao/runs/tree-edge/tree-edge-webshop-1.5b-final-v1/checkpoints/global_step_130/actor/lora_adapter",
            "alf_s10": "/tmp/exp016/adapters/alf_s10",
            "alf_s50": "/tmp/exp016/adapters/alf_s50",
            "alf_s120": "/tmp/exp016/adapters/alf_s120",
        }
        era_to_adapter = {
            ("webshop", "early"): "ws_s10", ("webshop", "mid"): "ws_s50", ("webshop", "late"): "ws_s130",
            ("alfworld", "early"): "alf_s10", ("alfworld", "mid"): "alf_s50", ("alfworld", "late"): "alf_s120",
        }
        pw_bs, lw_bs = 32, 16
    else:
        model_id = "Qwen/Qwen2.5-7B-Instruct"
        doms = ("search_qa",)
        adapters = {
            "sqa_s10": "/tmp/exp016/adapters/sqa_s10",
            "sqa_s50": "/tmp/exp016/adapters/sqa_s50",
            "sqa_s100": "/tmp/exp016/adapters/sqa_s100",
        }
        era_to_adapter = {
            ("search_qa", "early"): "sqa_s10", ("search_qa", "mid"): "sqa_s50", ("search_qa", "late"): "sqa_s100",
        }
        pw_bs, lw_bs = 8, 4

    sub_pairs = [p for p in all_pairs if p["domain"] in doms]
    by_q = defaultdict(list)
    for p in sub_pairs:
        by_q[p["query_id"]].append(p)
    q_groups = sorted(by_q.items())

    print(f"[{args.mode}] Loading {model_id} for {len(sub_pairs)} pairs / {len(q_groups)} queries...", flush=True)
    torch.cuda.reset_peak_memory_stats()
    tok = AutoTokenizer.from_pretrained(model_id, padding_side="left", local_files_only=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    base_model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=torch.bfloat16, local_files_only=True).to("cuda:0").eval()
    yes_id = tok.encode("Yes", add_special_tokens=False)[-1]
    no_id = tok.encode("No", add_special_tokens=False)[-1]

    # 1. Base model (no LoRA)
    pw_base, pw_base_cost = run_pairwise(base_model, tok, sub_pairs, yes_id, no_id, batch_size=pw_bs)
    lw_base, lw_base_cost = run_listwise(base_model, tok, q_groups, n_perms=3, batch_size=lw_bs)
    print(f"[{args.mode}] BASE done: pw={pw_base_cost} | lw={lw_base_cost}", flush=True)

    # 2. Load first adapter with PeftModel, then load_adapter for the rest (zero base reload!)
    ad_names = list(adapters.keys())
    peft_model = PeftModel.from_pretrained(base_model, adapters[ad_names[0]], adapter_name=ad_names[0]).eval()
    for an in ad_names[1:]:
        peft_model.load_adapter(adapters[an], adapter_name=an)

    # Contemporaneous LoRA-matched scores + cross-checkpoint stability scores
    pw_lora_matched = {}
    lw_lora_matched = {}
    pw_by_ckpt = {}
    lw_by_ckpt = {}

    for an in ad_names:
        peft_model.set_adapter(an)
        dom_prefix = "webshop" if an.startswith("ws_") else ("alfworld" if an.startswith("alf_") else "search_qa")
        dom_pairs = [p for p in sub_pairs if p["domain"] == dom_prefix]
        dom_qgroups = [(qid, qrs) for qid, qrs in q_groups if qrs[0]["domain"] == dom_prefix]

        # For 1.5B (fast: only 68-168 pairs!), run EVERY checkpoint on ALL pairs of its domain for full stability matrix!
        # For 7B (1,120 pairs), run pairwise on its contemporaneous era + late stability subset (20 late queries), and listwise on ALL 60 queries!
        if args.mode == "1.5b":
            sc_pw, c_pw = run_pairwise(peft_model, tok, dom_pairs, yes_id, no_id, batch_size=pw_bs)
            sc_lw, c_lw = run_listwise(peft_model, tok, dom_qgroups, n_perms=3, batch_size=lw_bs)
        else:
            # Contemporaneous era pairs + 20 late queries for stability comparison across S10/S50/S100
            era_match = {"sqa_s10": "early", "sqa_s50": "mid", "sqa_s100": "late"}[an]
            eval_pairs = [p for p in dom_pairs if p["era"] in (era_match, "late")]
            sc_pw, c_pw = run_pairwise(peft_model, tok, eval_pairs, yes_id, no_id, batch_size=pw_bs)
            sc_lw, c_lw = run_listwise(peft_model, tok, dom_qgroups, n_perms=3, batch_size=lw_bs)

        pw_by_ckpt[an] = sc_pw
        lw_by_ckpt[an] = sc_lw
        print(f"[{args.mode}] ADAPTER {an} done: pw={c_pw} | lw={c_lw}", flush=True)

        # Populate strictly contemporaneous lora_matched
        for p in dom_pairs:
            if era_to_adapter[(p["domain"], p["era"])] == an:
                pw_lora_matched[p["pair_key"]] = sc_pw[p["pair_key"]]
        for qid, qrs in dom_qgroups:
            if era_to_adapter[(qrs[0]["domain"], qrs[0]["era"])] == an:
                lw_lora_matched[qid] = sc_lw[qid]

    peak_vram_gb = round(torch.cuda.max_memory_allocated() / (1024 ** 3), 3)
    out = {
        "mode": args.mode,
        "model_id": model_id,
        "peak_vram_gb": peak_vram_gb,
        "base_cost": {"pairwise": pw_base_cost, "listwise": lw_base_cost},
        "pairwise_base": pw_base,
        "listwise_base": lw_base,
        "pairwise_lora_matched": pw_lora_matched,
        "listwise_lora_matched": lw_lora_matched,
        "pairwise_by_ckpt": pw_by_ckpt,
        "listwise_by_ckpt": lw_by_ckpt,
    }
    out_path = base / f"exp016_actor_{args.mode}.json"
    out_path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[{args.mode}] WROTE {out_path} (peak_vram={peak_vram_gb} GB)", flush=True)


if __name__ == "__main__":
    main()
