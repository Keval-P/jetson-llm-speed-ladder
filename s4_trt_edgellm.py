"""Step 4: TensorRT Edge-LLM (the TensorRT-LLM runtime for Jetson), built from source in ~/tensorrt-llm.

FP16: engine built straight from the checkpoint (trtedge build).
INT4 AWQ: trtedge quantize (ModelOpt, calibration on the board) then trtedge build with the INT4 weights
externalised, as the Edge-LLM docs prescribe for INT4 on Orin.
Speed comes from llm_bench (synthetic prompts of exactly 128 / 512 tokens, EOS ignored); greedy output for the
five chat prompts comes from llm_inference.
"""
import argparse
import csv
import json
import os
import re
import shutil
import subprocess
import time

from pathlib import Path

import common as C

EDGE = os.path.expanduser("~/tensorrt-llm/TensorRT-Edge-LLM")
BIN = f"{EDGE}/build/bin"
TRTEDGE = str(C.ROOT / "venv_trt" / "bin" / "python")
# Gemma 3 is not in Edge-LLM 0.12's supported-model list (Gemma 4 is); the 1B build is attempted to record the error
UNSUPPORTED = {"gemma-3-4b": "Gemma 3 is not supported by TensorRT Edge-LLM 0.12 (see the gemma-3-1b build error); "
                             "the 4B checkpoint would also need 8.6 GB in 16 bit to build"}


AWQ_SAMPLES = 64     # calibration sequences; the default 512 ran the 8 GB board out of memory during the AWQ search
MIN_AVAIL_MB = 800   # stop a job rather than let the board run out of memory


def sh(cmd, log, timeout=7200, env=None):
    """Runs a command; kills it if available memory falls below MIN_AVAIL_MB (returns -999 then)."""
    with open(log, "w") as f:
        p = subprocess.Popen(cmd, stdout=f, stderr=subprocess.STDOUT, cwd=EDGE, env=env)
        t0 = time.time()
        while p.poll() is None:
            if 7546 - C.ram_used_mb() < MIN_AVAIL_MB:
                p.kill()
                p.wait()
                f.write(f"\nSTOPPED: available memory fell below {MIN_AVAIL_MB} MB\n")
                return -999
            if time.time() - t0 > timeout:
                p.kill()
                return -998
            time.sleep(0.5)
    return p.returncode


def tail(log, n=4):
    lines = open(log).read().strip().splitlines()
    err = [l for l in lines if l.startswith(("STOPPED", "ValueError", "RuntimeError", "torch.OutOfMemoryError"))]
    return (err[-1] if err else " | ".join(lines[-n:]))[:400]


def build(model, quant, logs):
    """Returns (engine_dir, checkpoint_dir) or raises with the reason."""
    out = C.MODELS_DIR / "trt" / f"{model}-{quant}"
    eng = out / "engine"
    ckpt = C.hf_dir(model)
    if quant == "int4_awq":
        ckpt = out / "checkpoint"
        if not (ckpt / "config.json").exists():
            t0 = time.time()
            rc = sh([TRTEDGE, str(C.ROOT / "trt_quantize.py"), "quantize", "llm", "--model-dir", str(C.hf_dir(model)),
                     "--output-dir", str(ckpt), "--quantization", "int4_awq", "--num-samples", str(AWQ_SAMPLES)],
                    logs / f"trt_quantize_{model}.log")
            if rc != 0:
                raise RuntimeError("quantize failed: " + tail(logs / f"trt_quantize_{model}.log"))
            print(f"quantize {time.time() - t0:.0f} s")
    if not (eng / "config.json").exists():
        cmd = [TRTEDGE, "-m", "tensorrt_edgellm.cli", "build", "--model-dir", str(ckpt), "--engine-dir", str(eng),
               "--max-input-len", "1024", "--max-kv-cache-capacity", "2048", "--max-batch-size", "1"]
        if quant == "int4_awq":
            cmd += ["--externalize-weights", "int4_ffn"]
        t0 = time.time()
        rc = sh(cmd, logs / f"trt_build_{model}_{quant}.log")
        if rc != 0:
            shutil.rmtree(eng, ignore_errors=True)
            raise RuntimeError("build failed: " + tail(logs / f"trt_build_{model}_{quant}.log"))
        print(f"build {time.time() - t0:.0f} s")
    return eng, ckpt


def parse_iterations(out):
    """Per iteration: prefill GPU time and the mean decode-round GPU time (invocations.csv), wall time (requests.csv)."""
    inv = list(csv.DictReader(open(out / "invocations.csv")))
    req = {int(r["iteration"]): r for r in csv.DictReader(open(out / "requests.csv"))}
    its = sorted({int(r["iteration"]) for r in inv})
    res = []
    for it in its:
        rows = [r for r in inv if int(r["iteration"]) == it]
        pre = [float(r["gpu_ms"]) for r in rows if r["stage"] == "llm_prefill"]
        dec = [float(r["gpu_ms"]) for r in rows if r["stage"] == "decode_round"]
        res.append({"prefill_ms": sum(pre), "decode_ms_per_tok": sum(dec) / len(dec), "decode_rounds": len(dec),
                    "wall_ms": float(req[it]["wall_ms"]) if it in req else None,
                    "output_tokens": int(req[it]["output_tokens"]) if it in req else None})
    return res


def bench(model, quant, eng, ckpt, mon, logs):
    for p, n in C.BENCH_CONFIGS:
        out = C.MODELS_DIR / "trt" / "bench" / f"{model}-{quant}-p{p}-n{n}"
        shutil.rmtree(out, ignore_errors=True)
        out.parent.mkdir(parents=True, exist_ok=True)
        mark = f"{quant}_p{p}"
        log = logs / f"trt_bench_{model}_{quant}_p{p}.log"
        mon.start(mark)
        rc = sh([f"{BIN}/llm_bench", "--engine-dir", str(eng), "--checkpoint-dir", str(ckpt), "--output-dir",
                 str(out), "--mode", "generate", "--input-len", str(p), "--osl", str(n), "--warmup", "3",
                 "--iterations", str(C.REPEATS), "--seed", str(C.SEED)], log, timeout=1800)
        mon.stop(mark)
        if rc != 0:
            raise RuntimeError("llm_bench failed: " + tail(log))
        win = mon.window(mark)
        for rep, r in enumerate(parse_iterations(out)):
            # TTFT here is the GPU time of the prefill stage (llm_bench has no client-side clock)
            C.write_result({"step": "4_trt", "runtime": "TensorRT Edge-LLM", "model": model, "quant": quant,
                            "config": f"p{p}_n{n}", "rep": rep, "prompt_tokens": p, "gen_tokens": r["output_tokens"],
                            "ttft_ms": round(r["prefill_ms"], 2), "prefill_tok_s": round(p / r["prefill_ms"] * 1000, 1),
                            "decode_tok_s": round(1000 / r["decode_ms_per_tok"], 2), "wall_ms": r["wall_ms"], **win})


def generate(model, quant, eng, ckpt, logs):
    tok = C.load_tokenizer(model)
    # the prompt is formatted here (fixed date, same text as the other steps) and passed raw
    req = {"batch_size": 1, "temperature": 0.0, "top_k": 1, "max_generate_length": C.AGREE_NEW_TOKENS,
           "apply_chat_template": False,
           "requests": [{"messages": [{"role": "user", "content": C.chat_text(tok, t)}]} for t in C.prompts()]}
    d = C.MODELS_DIR / "trt" / "gen"
    d.mkdir(parents=True, exist_ok=True)
    inp, outp = d / f"{model}-{quant}-in.json", d / f"{model}-{quant}-out.json"
    inp.write_text(json.dumps(req))
    sh([f"{BIN}/llm_inference", "--engine-dir", str(eng), "--checkpoint-dir", str(ckpt), "--input-file", str(inp),
        "--output-file", str(outp)], logs / f"trt_infer_{model}_{quant}.log", timeout=1800)
    res = json.loads(outp.read_text())
    sent = [r.get("formatted_complete_request") for r in res.get("responses", [])]
    texts = [r.get("output_text") or r.get("text") or json.dumps(r)[:2000] for r in res.get("responses", res)]
    gen = [tok(t, add_special_tokens=False)["input_ids"][:C.AGREE_NEW_TOKENS] for t in texts]
    C.save_tokens(f"trt_{quant}", model, {"generated": gen, "text": texts, "sent": sent,
                                          "note": "token ids re-tokenised from text"})
    return gen


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=list(C.MODELS))
    ap.add_argument("--quants", default="fp16,int4_awq")
    a = ap.parse_args()
    logs = C.ROOT / "logs"
    base = {"step": "4_trt", "runtime": "TensorRT Edge-LLM", "model": a.model, "type": "summary"}
    failed = None
    for quant in a.quants.split(","):
        if failed:
            C.write_result({**base, "quant": quant, "status": "build_failed", "note": "FP16 build failed: " + failed})
            continue
        if a.model in UNSUPPORTED:
            C.write_result({**base, "quant": quant, "status": "unsupported", "note": UNSUPPORTED[a.model]})
            continue
        if not C.hf_dir(a.model).exists():
            C.write_result({**base, "quant": quant, "status": "does_not_fit",
                            "note": "needs the 16-bit checkpoint in GPU memory (6.4 GB) to build or to calibrate AWQ"})
            continue
        try:
            eng, ckpt = build(a.model, quant, logs)
        except Exception as e:  # recorded as a result, not hidden
            C.write_result({**base, "quant": quant, "status": "build_failed", "note": str(e)[:600]})
            if quant == "fp16":
                failed = str(e)[:300]
            continue
        mon = C.Tegra()
        bench(a.model, quant, eng, ckpt, mon, logs)
        mon.close()
        gen = generate(a.model, quant, eng, ckpt, logs)
        ref = C.load_ref_tokens(a.model)
        C.write_result({**base, "quant": quant, "status": "ok",
                        "file_mb": round(C.file_mb(eng) + sum(C.file_mb(f) for f in Path(ckpt).glob("*.safetensors")), 1),
                        # what decode reads per token: the checkpoint weights (INT4 layers + FP16 LM head for AWQ)
                        "weights_mb": round(sum(C.file_mb(f) for f in Path(ckpt).glob("*.safetensors")), 1),
                        **(C.agreement(ref, gen) if ref else {}), **mon.summary()})


if __name__ == "__main__":
    main()
