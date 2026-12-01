"""Shared pieces for every step: model list, prompts, the perplexity text, a tegrastats monitor and result output.

Every step script writes one JSON line per measured run to results/results.jsonl with the fields
step, runtime, model, quant, config (p128_n128 / p512_n256 / ...), rep, and the metrics.
"""
import json
import os
import re
import statistics
import subprocess
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
MODELS_DIR = Path(os.environ.get("LLM_MODELS", ROOT / "models"))
RESULTS = ROOT / "results"
DATA = ROOT / "data"

# Ungated mirrors of the original checkpoints (same weights as meta-llama/* and google/*).
MODELS = {
    "llama-3.2-1b": {"hf": "Llama-3.2-1B-Instruct", "repo": "unsloth/Llama-3.2-1B-Instruct"},
    "llama-3.2-3b": {"hf": "Llama-3.2-3B-Instruct", "repo": "unsloth/Llama-3.2-3B-Instruct"},
    "gemma-3-1b": {"hf": "gemma-3-1b-it", "repo": "unsloth/gemma-3-1b-it"},
    "gemma-3-4b": {"hf": "gemma-3-4b-it", "repo": "unsloth/gemma-3-4b-it"},
}

SEED = 1234
# benchmark shapes: prompt length, generated tokens
BENCH_CONFIGS = [(128, 128), (512, 256)]
REPEATS = int(os.environ.get("REPEATS", 3))
AGREE_NEW_TOKENS = 64          # greedy tokens compared against the transformers baseline
PPL_CTX = 512                  # perplexity window, scored like llama-perplexity (second half of each window)
PPL_CHUNKS = 8


def hf_dir(model):
    return MODELS_DIR / "hf" / MODELS[model]["hf"]


def gguf_path(model, quant):
    return MODELS_DIR / "gguf" / f"{model}-{quant}.gguf"


def load_tokenizer(model):
    """From the checkpoint folder, or from models/tok/ when the checkpoint was deleted (3B / 4B, see step 0)."""
    from transformers import AutoTokenizer
    d = hf_dir(model)
    if not (d / "tokenizer_config.json").exists():
        d = MODELS_DIR / "tok" / d.name
    return AutoTokenizer.from_pretrained(d)


def prompts():
    return json.loads((DATA / "prompts.json").read_text())


# The Llama 3.2 chat template writes today's date into the system header, which would make the prompt (and the
# greedy output) depend on the day a step runs. Every step uses this fixed date (the template's own default).
CHAT_DATE = "26 Jul 2024"


def chat_text(tok, text):
    return tok.apply_chat_template([{"role": "user", "content": text}], add_generation_prompt=True, tokenize=False,
                                   date_string=CHAT_DATE)


def chat_ids(tok, text):
    """Token ids of one user turn with the model's chat template and the generation prompt."""
    ids = tok.apply_chat_template([{"role": "user", "content": text}], add_generation_prompt=True, tokenize=True,
                                  date_string=CHAT_DATE)
    if isinstance(ids, dict) or hasattr(ids, "keys"):
        ids = ids["input_ids"]
    return list(ids)


def bench_prompt_ids(tok, n):
    """A prompt of exactly n tokens: BOS followed by the start of the perplexity text."""
    body = tok(ppl_text(), add_special_tokens=False)["input_ids"]
    return [tok.bos_token_id] + body[: n - 1]


def ppl_text():
    return (DATA / "wikitext2_test_excerpt.txt").read_text()


def ppl_chunks(tok):
    """Exactly what llama-perplexity does: BOS + text tokens, cut into windows of PPL_CTX, the first token of every
    window replaced by BOS; the second half of each window is scored."""
    ids = [tok.bos_token_id] + tok(ppl_text(), add_special_tokens=False)["input_ids"]
    chunks = []
    for c in range(PPL_CHUNKS):
        w = ids[c * PPL_CTX:(c + 1) * PPL_CTX]
        if len(w) < PPL_CTX:
            break
        w = [tok.bos_token_id] + w[1:]
        chunks.append(w)
    return chunks


def median(xs):
    xs = [x for x in xs if x is not None]
    return statistics.median(xs) if xs else None


def write_result(rec, name="results.jsonl"):
    RESULTS.mkdir(exist_ok=True)
    rec = {"time": time.strftime("%Y-%m-%d %H:%M:%S"), **rec}
    with open(RESULTS / name, "a") as f:
        f.write(json.dumps(rec) + "\n")
    print("RESULT " + json.dumps(rec), flush=True)


def ram_used_mb():
    m = {}
    for line in open("/proc/meminfo"):
        k, v = line.split(":")
        m[k] = int(v.split()[0])
    return (m["MemTotal"] - m["MemAvailable"]) / 1024


def file_mb(path):
    p = Path(path)
    if p.is_dir():
        return sum(f.stat().st_size for f in p.rglob("*") if f.is_file()) / 1e6
    return p.stat().st_size / 1e6


class Tegra:
    """Runs tegrastats in the background. RAM is system memory in use (CPU and GPU share it on Jetson)."""
    RE_RAM = re.compile(r"RAM (\d+)/(\d+)MB")
    RE_GPU = re.compile(r"GR3D_FREQ (\d+)%")
    RE_VIN = re.compile(r"VDD_IN (\d+)mW")
    RE_CG = re.compile(r"VDD_CPU_GPU_CV (\d+)mW")

    def __init__(self, interval_ms=100):
        self.samples = []   # (t, ram_mb, gpu_pct, vin_mw, cpugpu_mw)
        self.baseline_ram = ram_used_mb()
        self.proc = subprocess.Popen(["tegrastats", "--interval", str(interval_ms)], stdout=subprocess.PIPE,
                                     stderr=subprocess.DEVNULL, text=True)
        self.th = threading.Thread(target=self._read, daemon=True)
        self.th.start()
        self.marks = {}
        self._settle()

    def _settle(self, quiet_mb=40, quiet_s=2.0, max_s=30.0):
        """Memory freed by the previous process can take a few seconds to show up as free. Wait until the
        tegrastats RAM figure stays within quiet_mb for quiet_s, and use that as the idle baseline."""
        t0 = time.time()
        while time.time() - t0 < max_s:
            time.sleep(0.5)
            now = time.time()
            s = [x[1] for x in self.samples if x[0] >= now - quiet_s]
            if now - t0 >= quiet_s and len(s) >= 5 and max(s) - min(s) <= quiet_mb:
                break
        s = [x[1] for x in self.samples if x[0] >= time.time() - quiet_s] or [ram_used_mb()]
        self.baseline_ram = min(s)

    def _read(self):
        for line in self.proc.stdout:
            t = time.time()
            try:
                ram = int(self.RE_RAM.search(line).group(1))
                gpu = int(self.RE_GPU.search(line).group(1))
                vin = int(self.RE_VIN.search(line).group(1))
                cg = int(self.RE_CG.search(line).group(1))
            except AttributeError:
                continue
            self.samples.append((t, ram, gpu, vin, cg))

    def start(self, name):
        self.marks[name] = [time.time(), None]

    def stop(self, name):
        self.marks[name][1] = time.time()

    def window(self, name):
        t0, t1 = self.marks[name]
        return self.window_t(t0, t1 or time.time())

    def window_t(self, t0, t1):
        s = [x for x in self.samples if t0 <= x[0] <= t1]
        if not s:
            return {}
        return {
            "gpu_util_pct": round(statistics.mean(x[2] for x in s), 1),
            "power_in_w": round(statistics.mean(x[3] for x in s) / 1000, 2),
            "power_cpu_gpu_w": round(statistics.mean(x[4] for x in s) / 1000, 2),
            "n_samples": len(s),
        }

    def peak_ram_mb(self):
        if not self.samples:
            return None
        return max(x[1] for x in self.samples)

    def close(self):
        self.proc.terminate()
        try:
            self.proc.wait(2)
        except subprocess.TimeoutExpired:
            self.proc.kill()

    def summary(self):
        peak = self.peak_ram_mb()
        return {"peak_ram_used_mb": peak, "idle_ram_used_mb": round(self.baseline_ram),
                "peak_ram_delta_mb": round(peak - self.baseline_ram) if peak else None}


def agreement(ref_tokens, tokens):
    """Per prompt: length of the common prefix and share of equal positions."""
    out = []
    for r, t in zip(ref_tokens, tokens):
        n = min(len(r), len(t))
        prefix = next((i for i in range(n) if r[i] != t[i]), n)
        same = sum(1 for i in range(n) if r[i] == t[i])
        out.append({"prefix": prefix, "same_pct": round(100 * same / max(n, 1), 1), "n": n})
    return {
        "agree_prefix_mean": round(statistics.mean(o["prefix"] for o in out), 1),
        "agree_prefix_min": min(o["prefix"] for o in out),
        "agree_same_pct": round(statistics.mean(o["same_pct"] for o in out), 1),
        "agree_full_match": sum(1 for o in out if o["prefix"] == o["n"]),
        "agree_prompts": len(out),
    }


def load_ref_tokens(model):
    p = RESULTS / "tokens" / f"hf_{model}.json"
    if not p.exists():
        return None
    return json.loads(p.read_text())["generated"]


def save_tokens(name, model, data):
    d = RESULTS / "tokens"
    d.mkdir(parents=True, exist_ok=True)
    (d / f"{name}_{model}.json").write_text(json.dumps(data))
