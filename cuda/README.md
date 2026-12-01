# The pure CUDA engine

`engine.cu` is a single-file C++/CUDA decoder for Llama 3.2 and Gemma 3 text models at batch size 1. It has no
dependency beyond the CUDA runtime: no cuBLAS, no TensorRT, no PyTorch. Tokenizing is left to the Python driver
(`../s5_pure_cuda.py`); the engine reads and writes token ids.

```bash
./build.sh                                   # nvcc -O3 -arch=sm_87
python export_weights.py --hf ../models/hf/Llama-3.2-1B-Instruct --out ../models/cuda/llama-3.2-1b-int4.bin --quant int4
./llm_engine --weights ../models/cuda/llama-3.2-1b-int4.bin --mode bench --tokens prompt.txt \
             --prompt-len 128 --gen 128 --reps 3 --variant dp4a
```

Modes: `bench` (timed prefill + decode), `generate` (greedy tokens for each line of the token file), `logits`
(raw logits for the first positions, for comparison with transformers) and `ppl` (perplexity over windows).

## Weight file

`export_weights.py` writes a flat file: a 256-byte header, RoPE inverse frequencies (the Llama 3 frequency
scaling is applied here, in Python), then every tensor 64-byte aligned in a fixed order. Q/K/V are concatenated into
one matrix and gate/up into another, so the fused kernels read them with one pointer. The embedding table is also
the LM head (both models tie them), so it is stored once. Gemma's RMSNorm weights are stored as `1 + w`.

| Format | Layout | Bytes per weight |
|---|---|---|
| fp16 | row-major half | 2 |
| int8 | int8 + one FP16 scale per 32 weights, scale = absmax/127 (the Q8_0 recipe) | 1.0625 |
| int4 | two weights per byte + one FP16 scale per 32 weights, `w = (q - 8) * scale` (the Q4_0 recipe) | 0.5625 |

The engine loads the file with `mmap` and copies it into a single `cudaMalloc` allocation in 64 MB pieces, then
drops the pages, so the weights are never held twice in memory.

## What runs per token

Residual stream in FP32, activations in FP32, KV cache in FP16, every dot product accumulated in FP32.

1. embedding row lookup (dequantised on the fly), times `sqrt(dim)` for Gemma
2. per layer: RMSNorm → QKV product → [Gemma: per-head RMSNorm on q and k] → RoPE (rotate-half) → K/V written to
   the cache → attention over the cache (Gemma: sliding window of 512 on 5 of every 6 layers, RoPE base 10 000
   there, 1 000 000 on the global layers) → output product → residual [Gemma: post-attention RMSNorm first] →
   RMSNorm → gate/up product → SiLU (Llama) or tanh-GELU (Gemma) times up → down product → residual
3. final RMSNorm → LM head → sampler (greedy argmax; temperature sampling with the Gumbel-max trick is there but
   not used in the measurements). The sampler writes the next token and advances the position in GPU memory, so
   a decode step needs nothing from the CPU.

The prompt goes through a tensor-core GEMM (WMMA, 64×64 tiles, weights dequantised into shared memory) instead of
the matrix-vector kernels, and through the same fused attention kernel with one block per (head, token).

## The variants (`--variant`)

Each adds one thing to the previous one. Results are in the top-level README.

| Variant | Change |
|---|---|
| `naive` | one thread per output row; q, k, v, gate and up are five separate products; RoPE, cache write, attention scores, softmax, weighted sum, SwiGLU and residual add are all separate kernels |
| `warp` | one warp per output row: neighbouring lanes read neighbouring weights, so loads are coalesced |
| `vec` | each lane reads 16 bytes per load (8 FP16 / 16 INT8 / 32 INT4 weights) |
| `fused` | QKV in one product, RoPE + cache write in one kernel, attention in one kernel, gate/up + activation in one product, residual add in the product's epilogue: 8 kernels per layer instead of 17 |
| `graph` | the whole decode step (every layer, LM head, sampler) captured once as a CUDA graph and replayed |
| `splitk` | flash-decoding: attention for one head split over 8 blocks along the sequence, merged by a second kernel |
| `multirow` | each warp computes 4 rows (8 for INT4) and reuses the activations it loaded; INT8/INT4 weights become floats with a byte-permute trick (`0x4B0000XX` read as a float is 8 388 608 + XX) instead of int-to-float instructions |
| `dp4a` | INT8/INT4 only: the activation vector is quantised to int8 per 32 values before each product and the dot products use `dp4a` (4 int8 multiply-adds per instruction), the way llama.cpp runs its quantised matrix-vector products |

`multirow` is still weight-only quantisation (activations stay FP32). `dp4a` also rounds the activations to 8 bits,
which is why the README reports quality for both.
