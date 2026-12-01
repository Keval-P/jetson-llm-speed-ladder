"""Runs inside the MLC LLM container: convert the checkpoint to q4f16_1, compile the model library for the GPU,
then time completions fed with the same token ids as the other steps. Prints RESULT lines for s3_mlc.py.

  python3 mlc_bench.py --hf /work/models/hf/Llama-3.2-1B-Instruct --out /work/models/mlc/llama-3.2-1b-q4f16_1 \
      --conv llama-3 --jobs /work/models/mlc/jobs.json
"""
import argparse
import json
import os
import subprocess
import time


def run(cmd):
    print("+", " ".join(cmd), flush=True)
    t0 = time.time()
    subprocess.run(cmd, check=True)
    return time.time() - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hf", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--conv", required=True)
    ap.add_argument("--jobs", required=True, help="json: bench prompts (token ids) and chat prompts")
    ap.add_argument("--quant", default="q4f16_1")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    lib = os.path.join(a.out, "lib.so")
    times = {}
    if not os.path.exists(os.path.join(a.out, "tensor-cache.json")) and not os.path.exists(
            os.path.join(a.out, "ndarray-cache.json")):
        times["convert_s"] = run(["mlc_llm", "convert_weight", a.hf, "--quantization", a.quant, "-o", a.out])
    if not os.path.exists(os.path.join(a.out, "mlc-chat-config.json")):
        run(["mlc_llm", "gen_config", a.hf, "--quantization", a.quant, "--conv-template", a.conv,
             "--context-window-size", "2048", "--prefill-chunk-size", "512", "--max-batch-size", "1", "-o", a.out])
    if not os.path.exists(lib):
        times["compile_s"] = run(["mlc_llm", "compile", os.path.join(a.out, "mlc-chat-config.json"), "--device",
                                  "cuda", "-o", lib])
    print("RESULT " + json.dumps({"kind": "prep", **times}), flush=True)

    from mlc_llm import MLCEngine
    from mlc_llm.serve import EngineConfig
    jobs = json.load(open(a.jobs))
    # The prefix cache is off: the timed runs repeat the same prompt, and with the cache on, every repeat after the
    # first only prefills the last token (TTFT 20 ms, measured once by mistake).
    eng = MLCEngine(a.out, model_lib=lib, mode="interactive", engine_config=EngineConfig(prefix_cache_mode="disable"))

    def complete(ids, n):
        t0 = time.time()
        ttft, usage, text = None, None, ""
        for ch in eng.completions.create(prompt=ids, max_tokens=n, temperature=0.0, stream=True, seed=jobs["seed"],
                                         stream_options={"include_usage": True},
                                         extra_body={"debug_config": {"ignore_eos": True}}):
            if ch.choices and ch.choices[0].text:
                if ttft is None:
                    ttft = time.time() - t0
                text += ch.choices[0].text
            if getattr(ch, "usage", None):
                usage = ch.usage
        return ttft, usage, text

    complete(jobs["bench"][:32], 8)  # warm-up
    for p, n in jobs["configs"]:
        ids = jobs["bench"][:p]
        for rep in range(jobs["repeats"]):
            w0 = time.time()
            ttft, u, _ = complete(ids, n)
            w1 = time.time()
            ud = u.model_dump() if hasattr(u, "model_dump") else dict(u)
            ex = ud.get("extra") or {}
            print("RESULT " + json.dumps({
                "kind": "bench", "config": f"p{p}_n{n}", "rep": rep, "prompt_tokens": ud.get("prompt_tokens"),
                "gen_tokens": ud.get("completion_tokens"), "ttft_ms": round(ttft * 1000, 2),
                "prefill_tok_s": round(ex.get("prefill_tokens_per_s", 0), 1),
                "decode_tok_s": round(ex.get("decode_tokens_per_s", 0), 2), "t_start": w0, "t_end": w1}), flush=True)
    texts = []
    for ids in jobs["chat"]:
        _, _, t = complete(ids, jobs["agree_tokens"])
        texts.append(t)
    print("RESULT " + json.dumps({"kind": "chat", "texts": texts}), flush=True)
    eng.terminate()


if __name__ == "__main__":
    main()
