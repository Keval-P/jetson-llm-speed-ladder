"""Convert a Hugging Face Llama 3.2 or Gemma 3 (text) checkpoint into the flat file the CUDA engine loads.

  python export_weights.py --hf models/hf/Llama-3.2-1B-Instruct --out models/cuda/llama-3.2-1b-fp16.bin --quant fp16

Layout (all little endian, every tensor starts on a 64-byte boundary):
  header: 64 int32 / float32 words (see HEADER below)
  inv_freq_global[head_dim/2] f32, inv_freq_local[head_dim/2] f32, layer_is_local[n_layers] i32
  embedding / tied LM head [vocab, dim] as a weight (W)
  final_norm[dim] f32
  per layer: attn_norm, [gemma: q_norm, k_norm, post_attn_norm, post_ffn_norm], ffn_norm (f32),
             W qkv [(nh + 2 nkv) * hd, dim], W o [dim, nh * hd], W gate_up [2 * hidden, dim], W down [dim, hidden]
A weight W [N, K] is stored as
  fp16: half[N*K]
  int8: int8[N*K] then half scale[N*K/32]       (groups of 32 along K, scale = absmax / 127: the Q8_0 recipe)
  int4: uint8[N*K/2] then half scale[N*K/32]    (groups of 32, q in 0..15, w = (q - 8) * scale: the Q4_0 recipe;
                                                 byte i of a group holds element 2i in the low and 2i+1 in the high nibble)
Gemma norm weights are stored as (1 + w) so the kernels apply every RMSNorm the same way.
"""
import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open

MAGIC = 0x4C4C4D57
QUANTS = {"fp16": 0, "int8": 1, "int4": 2}
GROUP = 32


def load_tensors(hf):
    hf = Path(hf)
    files = sorted(hf.glob("*.safetensors"))
    t = {}
    for f in files:
        with safe_open(f, "pt") as s:
            for k in s.keys():
                if "vision" in k or "multi_modal" in k:
                    continue
                kk = k.replace("language_model.model.", "model.").replace("model.language_model.", "model.")
                t[kk] = s.get_tensor(k)
    return t


def llama3_inv_freq(cfg, hd):
    base = cfg["rope_theta"]
    inv = 1.0 / (base ** (np.arange(0, hd, 2, dtype=np.float64) / hd))
    rs = cfg.get("rope_scaling") or {}
    if rs.get("rope_type") == "llama3":
        factor, lo, hi = rs["factor"], rs["low_freq_factor"], rs["high_freq_factor"]
        old = rs["original_max_position_embeddings"]
        lo_wl, hi_wl = old / lo, old / hi
        wl = 2 * math.pi / inv
        out = np.where(wl > lo_wl, inv / factor, inv)
        smooth = (old / wl - lo) / (hi - lo)
        smoothed = (1 - smooth) * out / factor + smooth * out
        medium = ~(wl < hi_wl) & ~(wl > lo_wl)
        inv = np.where(medium, smoothed, out)
    elif rs.get("rope_type") == "linear":
        inv = inv / rs["factor"]
    return inv.astype(np.float32)


def quantize(w, quant):
    """w: float32 tensor [N, K] -> list of byte blobs."""
    w = w.float()
    if quant == "fp16":
        return [w.half().numpy().tobytes()]
    N, K = w.shape
    g = w.reshape(N, K // GROUP, GROUP)
    if quant == "int8":
        amax = g.abs().amax(-1, keepdim=True)
        d = amax / 127.0
        q = torch.where(d > 0, torch.round(g / d.clamp_min(1e-30)), torch.zeros_like(g)).clamp(-127, 127)
        return [q.to(torch.int8).reshape(N, K).numpy().tobytes(), d.squeeze(-1).half().numpy().tobytes()]
    # int4, Q4_0 recipe: the value with the largest magnitude maps to -8
    idx = g.abs().argmax(-1, keepdim=True)
    mx = torch.gather(g, -1, idx)
    d = mx / -8.0
    inv = torch.where(d != 0, 1.0 / d, torch.zeros_like(d))
    q = torch.clamp(torch.floor(g * inv + 8.5), 0, 15).to(torch.uint8).reshape(N, K)
    packed = (q[:, 0::2] | (q[:, 1::2] << 4)).contiguous()
    return [packed.numpy().tobytes(), d.squeeze(-1).half().numpy().tobytes()]


class Writer:
    def __init__(self, path):
        self.f = open(path, "wb")

    def align(self):
        pad = (-self.f.tell()) % 64
        self.f.write(b"\0" * pad)

    def raw(self, b):
        self.align()
        self.f.write(b)

    def f32(self, t):
        self.raw(np.ascontiguousarray(np.asarray(t, dtype=np.float32)).tobytes())

    def weight(self, w, quant):
        for blob in quantize(w, quant):
            self.raw(blob)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hf", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--quant", choices=list(QUANTS), default="fp16")
    a = ap.parse_args()
    cfg = json.loads((Path(a.hf) / "config.json").read_text())
    cfg = cfg.get("text_config", cfg)
    gemma = cfg["model_type"].startswith("gemma3")
    T = load_tensors(a.hf)
    dim, L = cfg["hidden_size"], cfg["num_hidden_layers"]
    nh, nkv = cfg["num_attention_heads"], cfg["num_key_value_heads"]
    hd = cfg.get("head_dim") or dim // nh
    hidden, vocab = cfg["intermediate_size"], cfg["vocab_size"]
    if gemma:
        types = cfg.get("layer_types") or [
            "full_attention" if (i + 1) % cfg.get("sliding_window_pattern", 6) == 0 else "sliding_attention"
            for i in range(L)]
        local = [1 if t == "sliding_attention" else 0 for t in types]
        inv_g = llama3_inv_freq(cfg, hd)
        inv_l = llama3_inv_freq({"rope_theta": cfg.get("rope_local_base_freq", 10000.0)}, hd)
        window = cfg["sliding_window"]
        attn_scale = cfg["query_pre_attn_scalar"] ** -0.5
        embed_scale = dim ** 0.5
        eps = cfg["rms_norm_eps"]
    else:
        local = [0] * L
        inv_g = inv_l = llama3_inv_freq(cfg, hd)
        window, attn_scale, embed_scale, eps = 0, hd ** -0.5, 1.0, cfg["rms_norm_eps"]

    hdr = np.zeros(64, dtype=np.int32)
    hdr[:13] = [MAGIC, 1, 1 if gemma else 0, dim, L, nh, nkv, hd, hidden, vocab, QUANTS[a.quant], GROUP, window]
    hdr_f = hdr.view(np.float32)
    hdr_f[13], hdr_f[14], hdr_f[15] = eps, embed_scale, attn_scale

    def norm(name):
        w = T[name].float()
        return (1.0 + w) if gemma else w

    W = Writer(a.out)
    W.f.write(hdr.tobytes())
    W.f32(inv_g)
    W.f32(inv_l)
    W.raw(np.asarray(local, dtype=np.int32).tobytes())
    emb = T["model.embed_tokens.weight"]
    W.weight(emb, a.quant)
    W.f32(norm("model.norm.weight"))
    for i in range(L):
        p = f"model.layers.{i}."
        W.f32(norm(p + "input_layernorm.weight"))
        if gemma:
            W.f32(norm(p + "self_attn.q_norm.weight"))
            W.f32(norm(p + "self_attn.k_norm.weight"))
            W.f32(norm(p + "post_attention_layernorm.weight"))
            W.f32(norm(p + "post_feedforward_layernorm.weight"))
            W.f32(norm(p + "pre_feedforward_layernorm.weight"))
        else:
            W.f32(norm(p + "post_attention_layernorm.weight"))
        qkv = torch.cat([T[p + "self_attn.q_proj.weight"], T[p + "self_attn.k_proj.weight"],
                         T[p + "self_attn.v_proj.weight"]], 0)
        W.weight(qkv, a.quant)
        W.weight(T[p + "self_attn.o_proj.weight"], a.quant)
        W.weight(torch.cat([T[p + "mlp.gate_proj.weight"], T[p + "mlp.up_proj.weight"]], 0), a.quant)
        W.weight(T[p + "mlp.down_proj.weight"], a.quant)
    W.align()
    size = W.f.tell()
    W.f.close()
    print(json.dumps({"out": a.out, "quant": a.quant, "bytes": size, "gemma": gemma, "dim": dim, "layers": L,
                      "untied_lm_head_ignored": "lm_head.weight" in T}))


if __name__ == "__main__":
    main()
