"""Step 5: the hand-written CUDA engine in cuda/.

Runs the optimisation ladder (one engine variant at a time, each adding one change), then for every weight
precision: greedy tokens against the transformers baseline, logits against the baseline logits, and perplexity.
"""
import argparse
import json
import subprocess
import time

import numpy as np

import common as C

ENGINE = C.ROOT / "cuda" / "llm_engine"
FP16_LADDER = ["naive", "warp", "vec", "fused", "graph", "splitk", "multirow"]
QUANT_LADDER = ["vec", "splitk", "multirow", "dp4a"]


def best(quant):
    return "multirow" if quant == "fp16" else "dp4a"


def weights(model, quant):
    return C.MODELS_DIR / "cuda" / f"{model}-{quant}.bin"


def token_files(model):
    tok = C.load_tokenizer(model)
    d = C.MODELS_DIR / "cuda" / "tokens"
    d.mkdir(parents=True, exist_ok=True)
    files = {"bench": d / f"{model}_bench.txt", "chat": d / f"{model}_chat.txt", "ppl": d / f"{model}_ppl.txt",
             "chat0": d / f"{model}_chat0.txt"}
    files["bench"].write_text(" ".join(map(str, C.bench_prompt_ids(tok, 512))) + "\n")
    chats = [C.chat_ids(tok, t) for t in C.prompts()]
    files["chat"].write_text("".join(" ".join(map(str, c)) + "\n" for c in chats))
    files["chat0"].write_text(" ".join(map(str, chats[0])) + "\n")
    files["ppl"].write_text("".join(" ".join(map(str, c)) + "\n" for c in C.ppl_chunks(tok)))
    return files


def run(args, timeout=3600):
    r = subprocess.run([str(ENGINE)] + [str(a) for a in args], capture_output=True, text=True, timeout=timeout)
    if r.returncode != 0:
        raise RuntimeError(r.stderr[-2000:])
    return r.stdout


def bench(model, quant, variant, files, mon):
    for p, n in C.BENCH_CONFIGS:
        out = run(["--weights", weights(model, quant), "--mode", "bench", "--tokens", files["bench"],
                   "--prompt-len", p, "--gen", n, "--reps", C.REPEATS, "--variant", variant, "--ctx", 2048])
        for line in out.splitlines():
            if line.startswith("RESULT "):
                d = json.loads(line[7:])
                win = mon.window_t(d.pop("t_start"), d.pop("t_end"))
                C.write_result({"step": "5_cuda", "runtime": "pure CUDA", "model": model, "quant": quant,
                                "variant": variant, "config": f"p{p}_n{n}", **d, **win})


def quality(model, quant, files, variant):
    res = {}
    # greedy tokens for the five chat prompts
    out = run(["--weights", weights(model, quant), "--mode", "generate", "--tokens", files["chat"],
               "--gen", C.AGREE_NEW_TOKENS, "--variant", variant])
    gen = [list(map(int, l.split()[2:])) for l in out.splitlines() if l.startswith("TOKENS ")]
    tok = C.load_tokenizer(model)
    C.save_tokens(f"cuda_{quant}_{variant}", model, {"generated": gen, "text": [tok.decode(g) for g in gen]})
    ref = C.load_ref_tokens(model)
    if ref:
        res.update(C.agreement(ref, gen))
    # logits after the prompt and after 8 greedy steps, against transformers FP16
    ref_path = C.MODELS_DIR / "ref" / f"hf_logits_{model}.npy"
    if ref_path.exists():
        ref_l = np.load(ref_path)
        tmp = C.MODELS_DIR / "cuda" / "logits.bin"
        run(["--weights", weights(model, quant), "--mode", "logits", "--tokens", files["chat0"], "--gen", len(ref_l),
             "--out", tmp, "--variant", variant])
        eng = np.fromfile(tmp, dtype=np.float32).reshape(len(ref_l), -1)
        res["logits_max_abs_diff"] = round(float(np.abs(eng - ref_l).max()), 4)
        res["logits_mean_abs_diff"] = round(float(np.abs(eng - ref_l).mean()), 5)
        res["logits_top1_agree"] = f"{int((eng.argmax(1) == ref_l.argmax(1)).sum())}/{len(ref_l)}"
    out = run(["--weights", weights(model, quant), "--mode", "ppl", "--tokens", files["ppl"], "--variant", variant])
    for line in out.splitlines():
        if line.startswith("RESULT "):
            d = json.loads(line[7:])
            res["ppl"], res["ppl_tokens"] = d["ppl"], d["ppl_tokens"]
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=list(C.MODELS))
    ap.add_argument("--quants", default="fp16,int8,int4")
    ap.add_argument("--skip-ladder", action="store_true")
    a = ap.parse_args()
    files = token_files(a.model)
    for quant in a.quants.split(","):
        if not weights(a.model, quant).exists():
            C.write_result({"step": "5_cuda", "runtime": "pure CUDA", "model": a.model, "quant": quant,
                            "type": "summary", "status": "missing_weights"})
            continue
        mon = C.Tegra()
        ladder = FP16_LADDER if quant == "fp16" else QUANT_LADDER
        if a.skip_ladder:
            ladder = [best(quant)]
        for v in ladder:
            bench(a.model, quant, v, files, mon)
        mon.close()
        q = quality(a.model, quant, files, best(quant))
        if quant != "fp16":  # also the weight-only path (activations stay in float)
            q.update({k + "_multirow": v for k, v in quality(a.model, quant, files, "multirow").items()})
        C.write_result({"step": "5_cuda", "runtime": "pure CUDA", "model": a.model, "quant": quant, "type": "summary",
                        "status": "ok", "variant": best(quant), "file_mb": round(C.file_mb(weights(a.model, quant)), 1),
                        **q, **mon.summary()})


if __name__ == "__main__":
    main()
