"""Step 1: Hugging Face transformers, PyTorch FP16 on the GPU. The baseline every other step is compared with.

Writes per-run timing records, the greedy reference tokens (results/tokens/hf_<model>.json),
reference logits for the first generated positions (models/ref/, used by step 5) and perplexity.
"""
import argparse
import json
import time

import numpy as np
import torch

import common as C


# safetensors sizes of the downloaded checkpoints (s0 deletes the 3B / 4B ones after the GGUF conversion)
CHECKPOINT_BYTES = {"llama-3.2-3b": 4965799096 + 1459729952, "gemma-3-4b": 4961251752 + 3639026128}


def fits(model):
    """Weights in 16 bit against the memory that is free right now."""
    idx = C.hf_dir(model) / "model.safetensors.index.json"
    if not C.hf_dir(model).exists():
        total = CHECKPOINT_BYTES[model]
    elif idx.exists():
        total = json.loads(idx.read_text())["metadata"]["total_size"]  # bf16 bytes, same as fp16
    else:
        total = (C.hf_dir(model) / "model.safetensors").stat().st_size
    avail = (7546 - C.ram_used_mb()) * 1e6
    return total, avail


@torch.inference_mode()
def prefill(model, ids):
    x = torch.tensor([ids], device="cuda")
    out = model(input_ids=x, use_cache=True)
    nxt = out.logits[0, -1].argmax().item()
    return out.past_key_values, nxt, out.logits[0, -1].float()


@torch.inference_mode()
def decode(model, past, tok, pos, n, keep_logits=0):
    toks, logits = [], []
    for i in range(n):
        x = torch.tensor([[tok]], device="cuda")
        out = model(input_ids=x, past_key_values=past, use_cache=True,
                    cache_position=torch.tensor([pos + i], device="cuda"))
        past = out.past_key_values
        lg = out.logits[0, -1]
        tok = lg.argmax().item()
        toks.append(tok)
        if i < keep_logits:
            logits.append(lg.float().cpu().numpy())
    return toks, logits


def run_bench(model, tok, mon, name, args):
    for p, n in C.BENCH_CONFIGS:
        ids = C.bench_prompt_ids(tok, p)
        for rep in range(C.REPEATS):
            mark = f"p{p}_n{n}_{rep}"
            mon.start(mark)
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            past, first, _ = prefill(model, ids)
            torch.cuda.synchronize()
            t1 = time.perf_counter()
            _, _ = decode(model, past, first, p, n - 1)
            torch.cuda.synchronize()
            t2 = time.perf_counter()
            mon.stop(mark)
            C.write_result({"step": "1_hf", "runtime": "transformers", "model": name, "quant": args.dtype,
                            "config": f"p{p}_n{n}", "rep": rep, "prompt_tokens": p, "gen_tokens": n,
                            "ttft_ms": round((t1 - t0) * 1000, 2), "prefill_tok_s": round(p / (t1 - t0), 1),
                            "decode_tok_s": round((n - 1) / (t2 - t1), 2), **mon.window(mark)})


@torch.inference_mode()
def run_agreement(model, tok, name, dtype):
    gen, ref_logits = [], []
    for i, text in enumerate(C.prompts()):
        ids = C.chat_ids(tok, text)
        past, first, lg0 = prefill(model, ids)
        toks, lgs = decode(model, past, first, len(ids), C.AGREE_NEW_TOKENS - 1, keep_logits=8 if i == 0 else 0)
        gen.append([first] + toks)
        if i == 0:
            ref_logits = [lg0.cpu().numpy()] + lgs
    data = {"prompts": [C.chat_ids(tok, t) for t in C.prompts()], "generated": gen, "dtype": dtype,
            "text": [tok.decode(g) for g in gen]}
    C.save_tokens(f"hf_{dtype}", name, data)
    # the reference for the other steps: FP16, except Gemma 3, which is a BF16 model (run_all runs BF16 last)
    C.save_tokens("hf", name, data)
    (C.MODELS_DIR / "ref").mkdir(exist_ok=True)
    np.save(C.MODELS_DIR / "ref" / f"hf_logits_{name}.npy", np.stack(ref_logits).astype(np.float32))
    return gen


@torch.inference_mode()
def run_ppl(model, tok):
    nll, cnt = 0.0, 0
    half = C.PPL_CTX // 2
    for ch in C.ppl_chunks(tok):
        x = torch.tensor([ch], device="cuda")
        lg = model(input_ids=x).logits[0].float()
        lp = torch.log_softmax(lg[half:-1], dim=-1)
        tgt = x[0, half + 1:]
        nll -= lp.gather(1, tgt[:, None]).sum().item()
        cnt += tgt.numel()
    return float(np.exp(nll / cnt)), cnt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=list(C.MODELS))
    ap.add_argument("--dtype", default="fp16", choices=["fp16", "bf16"])
    args = ap.parse_args()
    name = args.model
    need, avail = fits(name)
    if need + 0.6e9 > avail:
        C.write_result({"step": "1_hf", "runtime": "transformers", "model": name, "quant": args.dtype,
                        "type": "summary", "status": "does_not_fit",
                        "note": f"weights {need/1e9:.2f} GB in 16-bit, {avail/1e9:.2f} GB of RAM free"})
        return
    from transformers import AutoModelForCausalLM
    torch.manual_seed(C.SEED)
    mon = C.Tegra()
    dtype = torch.float16 if args.dtype == "fp16" else torch.bfloat16
    t0 = time.perf_counter()
    model = AutoModelForCausalLM.from_pretrained(C.hf_dir(name), dtype=dtype, device_map="cuda").eval()
    load_s = time.perf_counter() - t0
    tok = C.load_tokenizer(name)
    # warm-up: kernels, allocator
    past, f, _ = prefill(model, C.bench_prompt_ids(tok, 32))
    decode(model, past, f, 32, 8)
    run_bench(model, tok, mon, name, args)
    gen = run_agreement(model, tok, name, args.dtype)
    ppl, n = run_ppl(model, tok)
    mon.close()
    C.write_result({"step": "1_hf", "runtime": "transformers", "model": name, "quant": args.dtype,
                    "type": "summary", "status": "ok", "load_s": round(load_s, 1),
                    "file_mb": round(C.file_mb(C.hf_dir(name)), 1), "ppl": round(ppl, 4), "ppl_tokens": n,
                    "torch_peak_alloc_mb": round(torch.cuda.max_memory_allocated() / 1e6),
                    "sample_text": tok.decode(gen[0])[:300], **mon.summary()})


if __name__ == "__main__":
    main()
