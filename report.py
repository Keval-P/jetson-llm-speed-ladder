"""Builds results/tables.md from results/results.jsonl: medians of the repeated runs, nothing else.

Roofline: in batch-1 decode every weight is read once per generated token, so the upper bound on decode speed is
memory bandwidth / bytes of weights. Orin Nano 8 GB: 102 GB/s (LPDDR5, 128-bit, 3199 MHz).
"""
import json
from collections import defaultdict

import common as C

BW = 102e9
STEP_NAMES = {"1_hf": "1. transformers (PyTorch)", "2_llamacpp": "2. llama.cpp", "3_mlc": "3. MLC LLM",
              "4_trt": "4. TensorRT Edge-LLM", "5_cuda": "5. pure CUDA"}
MODEL_ORDER = ["llama-3.2-1b", "gemma-3-1b", "llama-3.2-3b", "gemma-3-4b"]
QUANT_ORDER = ["fp16", "bf16", "F16", "Q8_0", "int8", "Q4_K_M", "Q4_0", "int4_awq", "int4"]
VAR_ORDER = ["naive", "warp", "vec", "fused", "graph", "splitk", "multirow", "dp4a"]


def load():
    rows = [json.loads(l) for l in open(C.RESULTS / "results.jsonl")]
    runs, summ = defaultdict(list), {}
    for r in rows:
        if r.get("type") == "summary":
            summ[(r["step"], r["model"], r["quant"])] = r  # last summary wins
        else:
            runs[(r["step"], r["model"], r["quant"], r.get("variant"), r["config"])].append(r)
    return runs, summ


def med(rs, k):
    v = C.median([r.get(k) for r in rs])
    return v


def f(x, nd=1):
    if x is None:
        return "–"
    if isinstance(x, (int, float)):
        return f"{x:,.{nd}f}"
    return str(x)


def best_variant(runs, step, model, quant):
    if step != "5_cuda":
        return None
    have = {k[3] for k in runs if k[0] == step and k[1] == model and k[2] == quant}
    for v in reversed(VAR_ORDER):
        if v in have:
            return v


def sort_key(k):
    step, model, quant = k
    return (step, MODEL_ORDER.index(model) if model in MODEL_ORDER else 9,
            QUANT_ORDER.index(quant) if quant in QUANT_ORDER else 9)


def main():
    runs, summ = load()
    keys = sorted({(k[0], k[1], k[2]) for k in runs} | set(summ), key=sort_key)
    out = []
    out.append("## Main table (median of 3 runs)\n")
    out.append("Decode and prefill in tokens/s, TTFT in ms (prompt of 128 / 512 tokens), peak RAM = system memory in use "
               "above idle during the runs (MB; the first ~0.85 GB of GPU allocations do not show in it, see "
               "results/gpu_mem_accounting.json). PPL = perplexity on the wikitext-2 excerpt (lower is better). "
               "Agree = greedy tokens identical to transformers FP16, mean common prefix over 5 prompts x 64 tokens.\n")
    out.append("| Step | Model | Weights | Decode p128/n128 | Decode p512/n256 | Prefill 128 | Prefill 512 | TTFT 128 | TTFT 512 "
               "| Peak RAM | File MB | PPL | Agree (prefix /64) | GPU % | Power W | Decode vs roofline |")
    out.append("|" + "---|" * 16)
    for k in keys:
        step, model, quant = k
        s = summ.get(k, {})
        if s.get("status") not in (None, "ok"):
            note = s.get("note", "").split("; supported model types")[0]
            note = note.replace("FP16 build failed: ", "").replace("build failed: ", "")
            out.append(f"| {STEP_NAMES.get(step, step)} | {model} | {quant} | **{s.get('status').replace('_', ' ')}** "
                       f"| {note[:170]} |" + " |" * 10)
            continue
        v = best_variant(runs, *k)
        a = runs.get((step, model, quant, v, "p128_n128"), [])
        b = runs.get((step, model, quant, v, "p512_n256"), [])
        if not a and not b:
            continue
        d1 = med(a, "decode_tok_s")
        size = s.get("file_mb") or (a[0].get("weight_mb") if a else None)
        wbytes = s.get("weights_mb") or size
        roof = BW / (wbytes * 1e6) if wbytes else None
        label = quant + (f" ({v})" if v else "")
        out.append(f"| {STEP_NAMES.get(step, step)} | {model} | {label} | {f(d1)} | {f(med(b, 'decode_tok_s'))} "
                   f"| {f(med(a, 'prefill_tok_s'), 0)} | {f(med(b, 'prefill_tok_s'), 0)} | {f(med(a, 'ttft_ms'), 0)} "
                   f"| {f(med(b, 'ttft_ms'), 0)} | {f(s.get('peak_ram_delta_mb'), 0)} | {f(size, 0)} "
                   f"| {f(s.get('ppl'), 2)} | {f(s.get('agree_prefix_mean'))} | {f(med(a, 'gpu_util_pct'), 0)} "
                   f"| {f(med(a, 'power_in_w'))} | {f(100 * d1 / roof, 0) + ' %' if d1 and roof else '–'} |")

    # pure CUDA ladder
    out.append("\n## Pure CUDA engine: one optimisation at a time (decode tokens/s, median of 3)\n")
    for model in MODEL_ORDER:
        ks = [k for k in runs if k[0] == "5_cuda" and k[1] == model]
        if not ks:
            continue
        out.append(f"\n### {model}\n")
        out.append("| Weights | Variant | Decode p128/n128 | ms/token | vs previous | vs naive FP16 | Decode p512/n256 "
                   "| Prefill 512 | Roofline % |")
        out.append("|" + "---|" * 9)
        base, prev = None, None
        for quant in ["fp16", "int8", "int4"]:
            for v in VAR_ORDER:
                a = runs.get(("5_cuda", model, quant, v, "p128_n128"))
                b = runs.get(("5_cuda", model, quant, v, "p512_n256"), [])
                if not a:
                    continue
                d = med(a, "decode_tok_s")
                base = base or d
                roof = BW / (a[0]["weight_mb"] * 1e6)
                out.append(f"| {quant} | {v} | {f(d)} | {f(1000 / d, 2)} | {f(d / prev, 2) + '×' if prev else '–'} "
                           f"| {f(d / base, 1)}× | {f(med(b, 'decode_tok_s'))} | {f(med(b, 'prefill_tok_s'), 0)} "
                           f"| {f(100 * d / roof, 0)} % |")
                prev = d

    # llama-bench
    out.append("\n## llama-bench (tokens/s, median of 3 repetitions)\n")
    out.append("| Model | GGUF | pp128 | pp512 | tg128 | tg256 |")
    out.append("|---|---|---|---|---|---|")
    for k in keys:
        s = summ.get(k, {})
        lb = s.get("llama_bench")
        if lb:
            out.append(f"| {k[1]} | {k[2]} | {f(lb.get('pp128'), 0)} | {f(lb.get('pp512'), 0)} | {f(lb.get('tg128'))} "
                       f"| {f(lb.get('tg256'))} |")
    # quality detail
    out.append("\n## Quality detail\n")
    out.append("| Step | Model | Weights | PPL | Prompts fully identical (64 tokens) | Same tokens % | Shortest common prefix "
               "| Logits max abs diff | Top-1 agreement (9 positions) |")
    out.append("|" + "---|" * 9)
    for k in keys:
        s = summ.get(k, {})
        if s.get("status") != "ok":
            continue
        out.append(f"| {STEP_NAMES.get(k[0], k[0])} | {k[1]} | {k[2]} | {f(s.get('ppl'), 3)} "
                   f"| {s.get('agree_full_match', '–')}/{s.get('agree_prompts', '–')} | {f(s.get('agree_same_pct'))} "
                   f"| {f(s.get('agree_prefix_min'), 0)} | {f(s.get('logits_max_abs_diff'), 3)} "
                   f"| {s.get('logits_top1_agree', '–')} |")
    (C.RESULTS / "tables.md").write_text("\n".join(out) + "\n")
    print("\n".join(out))


if __name__ == "__main__":
    main()
