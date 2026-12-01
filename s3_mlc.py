"""Step 3: MLC LLM, q4f16_1 (4-bit weights in groups of 32, FP16 activations).

There is no MLC LLM build for JetPack 7 / CUDA 13 (no wheel on the Jetson AI Lab index, no JetPack 7 container),
so this runs the newest jetson-containers image, dustynv/mlc:0.20.0-r36.4.0 (built for JetPack 6, CUDA 12.6),
on the JetPack 7 board. The container brings its own CUDA 12.6 runtime; the host's CUDA 13 driver runs it.
The model is converted and compiled inside the container (mlc/mlc_bench.py), the host side measures tegrastats.
"""
import argparse
import json
import os
import subprocess

import common as C

IMAGE = "dustynv/mlc:0.20.0-r36.4.0"
CONV = {"llama-3.2-1b": "llama-3", "llama-3.2-3b": "llama-3", "gemma-3-1b": "gemma3_instruction",
        "gemma-3-4b": "gemma3_instruction"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=list(C.MODELS))
    a = ap.parse_args()
    base = {"step": "3_mlc", "runtime": "MLC LLM", "model": a.model, "quant": "q4f16_1"}
    if not C.hf_dir(a.model).exists():
        C.write_result({**base, "type": "summary", "status": "not_run",
                        "note": "safetensors checkpoint removed for disk space (MLC converts from the HF checkpoint)"})
        return
    tok = C.load_tokenizer(a.model)
    jobs = {"bench": C.bench_prompt_ids(tok, 512), "configs": C.BENCH_CONFIGS, "repeats": C.REPEATS,
            "chat": [C.chat_ids(tok, t) for t in C.prompts()], "agree_tokens": C.AGREE_NEW_TOKENS, "seed": C.SEED}
    mdir = C.MODELS_DIR / "mlc"
    (mdir / "home").mkdir(parents=True, exist_ok=True)
    (mdir / f"jobs_{a.model}.json").write_text(json.dumps(jobs))
    out = f"/work/models/mlc/{a.model}-q4f16_1"
    # The GPU comes in through CDI (the JetPack 7 host driver). The image puts CUDA 12.6's forward-compatibility
    # libcuda (/usr/local/cuda/compat) first on LD_LIBRARY_PATH; that library is for the JetPack 6 driver and
    # cuInit fails with "operation not supported" (801), so the path is set without it. Running as the calling
    # user keeps the converted model files owned by that user.
    uid = f"{os.getuid()}:{os.getgid()}"
    cmd = ["docker", "run", "--rm", "--device", "nvidia.com/gpu=all", "--network", "host", "--user", uid,
           "-e", "LD_LIBRARY_PATH=/usr/local/lib/python3.10/dist-packages/tvm:/usr/local/cuda/lib64",
           "-e", "HOME=/work/models/mlc/home", "-v", f"{C.ROOT}:/work", IMAGE,
           "python3", "/work/mlc/mlc_bench.py", "--hf", f"/work/models/hf/{C.MODELS[a.model]['hf']}", "--out", out,
           "--conv", CONV[a.model], "--jobs", f"/work/models/mlc/jobs_{a.model}.json"]
    mon = C.Tegra()
    log = open(C.ROOT / "logs" / f"s3_mlc_{a.model}.log", "w")
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=log, text=True)
    texts, prep = None, {}
    for line in p.stdout:
        log.write(line)
        log.flush()
        if not line.startswith("RESULT "):
            continue
        d = json.loads(line[7:])
        kind = d.pop("kind")
        if kind == "prep":
            prep = d
        elif kind == "bench":
            win = mon.window_t(d.pop("t_start"), d.pop("t_end"))
            C.write_result({**base, **d, **win})
        elif kind == "chat":
            texts = d["texts"]
    rc = p.wait()
    mon.close()
    if rc != 0 or texts is None:
        C.write_result({**base, "type": "summary", "status": "failed", "note": f"exit {rc}, see logs/s3_mlc_{a.model}.log"})
        return
    gen = [tok(t, add_special_tokens=False)["input_ids"][:C.AGREE_NEW_TOKENS] for t in texts]
    C.save_tokens("mlc_q4f16_1", a.model, {"generated": gen, "text": texts, "note": "token ids re-tokenised from text"})
    ref = C.load_ref_tokens(a.model)
    size = sum(C.file_mb(f) for f in (mdir / f"{a.model}-q4f16_1").glob("params_shard_*.bin"))
    C.write_result({**base, "type": "summary", "status": "ok", "file_mb": round(size, 1), **prep,
                    **(C.agreement(ref, gen) if ref else {}), **mon.summary()})


if __name__ == "__main__":
    main()
