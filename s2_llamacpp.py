"""Step 2: llama.cpp, CUDA build, GGUF models.

Three measurements per GGUF file:
  1. llama-bench: pp128, pp512, tg128, tg256, 3 repetitions each (median of the per-repetition rates).
  2. End to end through llama-server, fed the same token ids as every other step: TTFT seen by the client,
     prefill and decode rates from the server, peak RAM, GPU load and power from tegrastats, greedy tokens.
  3. llama-perplexity on the fixed wikitext-2 excerpt (8 windows of 512 tokens).
"""
import argparse
import json
import re
import subprocess
import time
import urllib.request

import common as C

BIN = C.ROOT / "llama.cpp" / "build" / "bin"
PORT = 8091


def llama_bench(gguf):
    cmd = [str(BIN / "llama-bench"), "-m", str(gguf), "-ngl", "99", "-p", "128,512", "-n", "128,256",
           "-r", str(C.REPEATS), "-o", "json"]
    out = subprocess.run(cmd, capture_output=True, text=True, timeout=3600)
    rows = json.loads(out.stdout)
    res = {}
    for r in rows:
        key = f"pp{r['n_prompt']}" if r["n_gen"] == 0 else f"tg{r['n_gen']}"
        res[key] = round(C.median(r["samples_ts"]), 2)
        res[key + "_all"] = [round(x, 2) for x in r["samples_ts"]]
    res["build"] = rows[0].get("build_commit")
    res["flash_attn"] = rows[0].get("flash_attn")
    return res


def post(path, body, stream=False):
    req = urllib.request.Request(f"http://127.0.0.1:{PORT}{path}", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    return urllib.request.urlopen(req, timeout=600)


def completion_stream(ids, n):
    """Streams one completion; returns client TTFT, server timings and the generated token ids."""
    body = {"prompt": ids, "n_predict": n, "temperature": 0.0, "top_k": 1, "seed": C.SEED, "cache_prompt": False,
            "ignore_eos": True, "stream": True, "return_tokens": True, "samplers": ["top_k"]}
    t0 = time.perf_counter()
    ttft, toks, final = None, [], None
    with post("/completion", body) as r:
        for line in r:
            line = line.decode().strip()
            if not line.startswith("data:"):
                continue
            d = json.loads(line[5:])
            if ttft is None and (d.get("tokens") or d.get("content")):
                ttft = time.perf_counter() - t0
            toks += d.get("tokens") or []
            if d.get("stop"):
                final = d
    return ttft, final, toks


def server_run(gguf, name, quant, mon):
    proc = subprocess.Popen([str(BIN / "llama-server"), "-m", str(gguf), "-ngl", "99", "-c", "2048", "-np", "1",
                             "--port", str(PORT), "--host", "127.0.0.1", "--seed", str(C.SEED)],
                            stdout=subprocess.DEVNULL, stderr=open(C.ROOT / "logs" / f"server_{name}_{quant}.log", "w"))
    try:
        for _ in range(600):
            try:
                if urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=1).status == 200:
                    break
            except Exception:
                time.sleep(0.5)
        tok = C.load_tokenizer(name)
        completion_stream(C.bench_prompt_ids(tok, 32), 8)  # warm-up
        for p, n in C.BENCH_CONFIGS:
            ids = C.bench_prompt_ids(tok, p)
            for rep in range(C.REPEATS):
                mark = f"p{p}_n{n}_{rep}"
                mon.start(mark)
                ttft, fin, toks = completion_stream(ids, n)
                mon.stop(mark)
                tm = fin["timings"]
                C.write_result({"step": "2_llamacpp", "runtime": "llama.cpp", "model": name, "quant": quant,
                                "config": f"p{p}_n{n}", "rep": rep, "prompt_tokens": tm["prompt_n"],
                                "gen_tokens": tm["predicted_n"], "ttft_ms": round(ttft * 1000, 2),
                                "prefill_tok_s": round(tm["prompt_per_second"], 1),
                                "decode_tok_s": round(tm["predicted_per_second"], 2), **mon.window(mark)})
        gen = []
        for text in C.prompts():
            _, _, toks = completion_stream(C.chat_ids(tok, text), C.AGREE_NEW_TOKENS)
            gen.append(toks)
        C.save_tokens(f"llamacpp_{quant}", name, {"generated": gen, "text": [tok.decode(g) for g in gen]})
        return gen
    finally:
        proc.terminate()
        proc.wait(30)


def perplexity(gguf):
    cmd = [str(BIN / "llama-perplexity"), "-m", str(gguf), "-ngl", "99", "-f", str(C.DATA / "wikitext2_test_excerpt.txt"),
           "-c", str(C.PPL_CTX), "--chunks", str(C.PPL_CHUNKS), "-b", str(C.PPL_CTX)]
    out = subprocess.run(cmd, capture_output=True, text=True, timeout=1800)
    m = re.search(r"Final estimate: PPL = ([\d.]+)", out.stdout + out.stderr)
    return float(m.group(1)) if m else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=list(C.MODELS))
    ap.add_argument("--quant", required=True, help="F16, Q8_0, Q4_K_M, Q4_0")
    a = ap.parse_args()
    gguf = C.gguf_path(a.model, a.quant)
    (C.ROOT / "logs").mkdir(exist_ok=True)
    if not gguf.exists():
        C.write_result({"step": "2_llamacpp", "runtime": "llama.cpp", "model": a.model, "quant": a.quant,
                        "type": "summary", "status": "missing_model"})
        return
    lb = llama_bench(gguf)
    mon = C.Tegra()
    gen = server_run(gguf, a.model, a.quant, mon)
    mon.close()
    ref = C.load_ref_tokens(a.model)
    agree = C.agreement(ref, gen) if ref else {}
    ppl = perplexity(gguf)
    C.write_result({"step": "2_llamacpp", "runtime": "llama.cpp", "model": a.model, "quant": a.quant, "type": "summary",
                    "status": "ok", "file_mb": round(C.file_mb(gguf), 1), "ppl": ppl,
                    "llama_bench": lb, **agree, **mon.summary()})


if __name__ == "__main__":
    main()
