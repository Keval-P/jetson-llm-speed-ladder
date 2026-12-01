# Small LLMs on Jetson Orin Nano: from transformers down to a hand-written CUDA engine

Four small chat models (Llama 3.2 1B and 3B, Gemma 3 1B and 4B), one Jetson Orin Nano 8 GB, and five ways to run
them, each one closer to the hardware: Hugging Face transformers, llama.cpp, MLC LLM, TensorRT Edge-LLM and a
single-file C++/CUDA engine written for this project. Every step is measured the same way: prefill and decode
speed, time to first token, memory, power, and whether the output still matches the reference.

## Improvements

| Metric | Step 1: transformers FP16 | Best result | Improvement |
|---|---|---|---|
| Llama 3.2 1B, decode tokens/s (128-token prompt, 128 new tokens) | 20.3 | 102.7 (pure CUDA, INT4, dp4a) | **5.1×** |
| Gemma 3 1B, decode tokens/s | 7.5 | 95.3 (pure CUDA, INT4, dp4a) | **12.7×** |
| Llama 3.2 1B, decode at full 16-bit quality | 20.3 | 38.0 (TensorRT Edge-LLM FP16), 36.4 (pure CUDA FP16) | **1.9×** / 1.8× |
| Llama 3.2 1B, time to first token, 512-token prompt | 227 ms | 113 ms (TensorRT Edge-LLM FP16) | **2.0×** less |
| Pure CUDA engine, first version to last (Llama 1B) | 6.0 tok/s (naive FP16) | 102.7 tok/s (INT4 dp4a) | **17×** |
| Pure CUDA INT4 against MLC LLM q4f16_1 (same 4.5 bits per weight) | 75.1 (MLC) | 102.7 | **1.37×** (Gemma: 62.4 → 95.3, 1.53×) |
| Pure CUDA INT4 against llama.cpp Q4_0 (same 4-bit block format) | 82.0 (llama.cpp) | 102.7 | **1.25×** (Gemma: 68.4 → 95.3, 1.39×) |

Measured on a Jetson Orin Nano Super 8 GB developer kit, JetPack 7.2.1 (L4T R39.2.1, CUDA 13.2), power mode
MAXN_SUPER, GPU clock 1020 MHz and memory clock 3199 MHz (both already pinned in this power mode), nothing else
running. Each timed configuration ran 3 times; the tables show the median. All raw numbers are in
`results/results.jsonl`; `report.py` turns them into `results/tables.md`, which is where every table below comes
from.

## The steps

| Step | Runtime | Weights tried | File |
|---|---|---|---|
| 1 | Hugging Face transformers 5.17 + PyTorch 2.14 (CUDA 13.2), own prefill/decode loop with KV cache | FP16 (Gemma also BF16) | `s1_hf_transformers.py` |
| 2 | llama.cpp (commit e1b9f46) built with CUDA for sm_87; `llama-bench` plus `llama-server` driven by my own client | F16, Q8_0, Q4_K_M, Q4_0 | `s2_llamacpp.py` |
| 3 | MLC LLM 0.20 in the `dustynv/mlc:0.20.0-r36.4.0` container (JetPack 6 build) | q4f16_1 | `s3_mlc.py`, `mlc/mlc_bench.py` |
| 4 | TensorRT Edge-LLM 0.12 (TensorRT 10.16), built from source | FP16, INT4 AWQ | `s4_trt_edgellm.py` |
| 5 | Hand-written C++/CUDA engine, no cuBLAS / TensorRT / PyTorch | FP16, INT8, INT4 | `s5_pure_cuda.py`, `cuda/` |

The same inputs go into every step:

- **Speed**: a 128-token prompt with 128 new tokens, and a 512-token prompt with 256 new tokens. Prompts are fixed
  token ids (the start of the wikitext-2 test text), fed as ids so every runtime sees exactly the same input. End
  of sequence is ignored so every run generates the full count. Greedy decoding.
- **Agreement**: 5 chat prompts (`data/prompts.json`), formatted with each model's chat template, 64 greedy
  tokens each, compared token by token with transformers FP16. "Prefix" is how many tokens match before the first
  difference.
- **Perplexity**: 8 windows of 512 tokens from the wikitext-2 test split (`data/wikitext2_test_excerpt.txt`),
  scoring the second half of each window, exactly as `llama-perplexity` does. My implementation gives 14.2365
  for Llama 1B in transformers FP16 and llama.cpp's own tool gives 14.2421 on the F16 GGUF, so the numbers across
  steps are comparable.
- **Power, GPU load and memory** come from `tegrastats` sampled every 100 ms during the timed runs.

The models come from the ungated `unsloth/*` mirrors, which carry the original weights
(`unsloth/Llama-3.2-1B-Instruct`, `unsloth/gemma-3-1b-it`, ...). The official repositories
(`meta-llama/Llama-3.2-*-Instruct`, `google/gemma-3-*-it`) are gated: to use them instead, run `hf auth login`
and accept both licences on the model pages.

## Results

### Main table

Median of 3 runs. Decode and prefill in tokens/s, TTFT (time to first token) in ms. "Roofline" is the decode
speed as a share of what the memory bus allows (see below). PPL is perplexity, lower is better. Agree is the mean
common prefix with transformers FP16, out of 64 tokens.

| Step | Model | Weights | Decode p128/n128 | Decode p512/n256 | Prefill 128 | Prefill 512 | TTFT 128 | TTFT 512 | Peak RAM above idle, MB | File MB | PPL | Agree /64 | Power W | Roofline |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1. transformers | llama-3.2-1b | FP16 | 20.3 | 20.0 | 1,950 | 2,255 | 66 | 227 | 2,851 | 2,489 | 14.24 | (ref) | 14.9 | 49 % |
| 2. llama.cpp | llama-3.2-1b | F16 | 29.4 | 29.3 | 2,363 | 3,084 | 55 | 167 | 3,102 | 2,480 | 14.24 | 53.4 | 18.9 | 71 % |
| 2. llama.cpp | llama-3.2-1b | Q8_0 | 58.2 | 57.6 | 2,348 | 2,893 | 56 | 178 | 1,805 | 1,321 | 14.23 | 50.0 | 20.1 | 75 % |
| 2. llama.cpp | llama-3.2-1b | Q4_K_M | 65.5 | 64.8 | 2,220 | 2,534 | 59 | 203 | 1,225 | 808 | 14.87 | 32.4 | 18.5 | 52 % |
| 2. llama.cpp | llama-3.2-1b | Q4_0 | 82.0 | 80.8 | 2,478 | 2,775 | 53 | 186 | 1,198 | 771 | 16.09 | 16.0 | 19.1 | 62 % |
| 3. MLC LLM | llama-3.2-1b | q4f16_1 | 75.1 | 74.1 | 2,625 | 2,809 | 50 | 184 | 1,721 | 695 | – | 14.2 | 19.8 | 51 % |
| 4. TensorRT Edge-LLM | llama-3.2-1b | FP16 | 38.0 | 37.5 | 2,895 | 4,550 | 44 | 113 | 2,128 | 2,496 | – | 64.0 | 11.1 | 92 % |
| 4. TensorRT Edge-LLM | llama-3.2-1b | INT4 AWQ | 70.9 | 69.5 | 3,706 | 4,102 | 35 | 125 | 1,304 | 2,120 | – | 13.6 | 11.3 | 72 % |
| 5. pure CUDA | llama-3.2-1b | FP16 (multirow) | 36.4 | 34.3 | 976 | 756 | 131 | 677 | 2,071 | 2,472 | 14.24 | 53.4 | 19.6 | 88 % |
| 5. pure CUDA | llama-3.2-1b | INT8 (dp4a) | 63.8 | 57.6 | 920 | 710 | 139 | 721 | 504 | 1,313 | 14.22 | 53.6 | 19.0 | 82 % |
| 5. pure CUDA | llama-3.2-1b | INT4 (dp4a) | **102.7** | **87.7** | 1,015 | 764 | 126 | 670 | 574 | 695 | 16.45 | 11.6 | 18.3 | 70 % |
| 1. transformers | gemma-3-1b | FP16 | 7.5 | 7.2 | 899 | 2,468 | 142 | 207 | 3,464 | 2,039 | 28.57 | (ref) | 9.4 | 15 % |
| 1. transformers | gemma-3-1b | BF16 | 7.5 | 7.3 | 907 | 2,291 | 141 | 224 | 3,474 | 2,039 | 28.58 | – | 9.5 | 15 % |
| 2. llama.cpp | gemma-3-1b | F16 | 25.5 | 25.4 | 1,550 | 2,594 | 84 | 199 | 2,839 | 2,007 | 28.59 | 42.2 | 16.9 | 50 % |
| 2. llama.cpp | gemma-3-1b | Q8_0 | 50.8 | 50.2 | 1,723 | 2,843 | 75 | 182 | 1,584 | 1,069 | 28.42 | 48.0 | 16.8 | 53 % |
| 2. llama.cpp | gemma-3-1b | Q4_K_M | 58.5 | 57.9 | 1,627 | 2,527 | 80 | 204 | 1,384 | 806 | 29.10 | 23.8 | 16.9 | 46 % |
| 2. llama.cpp | gemma-3-1b | Q4_0 | 68.4 | 67.8 | 1,775 | 2,713 | 74 | 190 | 1,137 | 720 | 33.30 | 11.4 | 16.6 | 48 % |
| 3. MLC LLM | gemma-3-1b | q4f16_1 | 62.4 | 62.0 | 2,220 | 2,877 | 59 | 180 | 2,071 | 563 | – | 9.8 | 16.8 | 34 % |
| 4. TensorRT Edge-LLM | gemma-3-1b | FP16 / INT4 AWQ | **build failed**: `unsupported model_type 'gemma3_text'` | | | | | | | | | | | |
| 5. pure CUDA | gemma-3-1b | FP16 (multirow) | 43.4 | 40.1 | 1,302 | 1,134 | 98 | 452 | 1,884 | 2,000 | 28.57 | 42.2 | 19.0 | 85 % |
| 5. pure CUDA | gemma-3-1b | INT8 (dp4a) | 68.0 | 60.3 | 1,284 | 1,084 | 100 | 472 | 355 | 1,063 | 28.43 | 36.6 | 17.6 | 71 % |
| 5. pure CUDA | gemma-3-1b | INT4 (dp4a) | **95.3** | **80.8** | 1,442 | 1,184 | 89 | 432 | 172 | 563 | 34.45 | 11.4 | 16.3 | 53 % |
| 1. transformers | llama-3.2-3b | FP16 | **does not fit**: 6.43 GB of weights, 5.48 GB of RAM free | | | | | | | | | | | |
| 2. llama.cpp | llama-3.2-3b | Q8_0 | 23.9 | 23.4 | 909 | 1,054 | 142 | 487 | 4,134 | 3,422 | 10.93 | – | 20.9 | 80 % |
| 2. llama.cpp | llama-3.2-3b | Q4_K_M | 27.1 | 26.6 | 855 | 916 | 151 | 560 | 2,807 | 2,019 | 11.24 | – | 18.9 | 54 % |
| 4. TensorRT Edge-LLM | llama-3.2-3b | FP16 / INT4 AWQ | **does not fit**: both the build and the AWQ calibration load the 6.4 GB 16-bit checkpoint into GPU memory | | | | | | | | | | | |
| 1. transformers | gemma-3-4b | FP16 | **does not fit**: 8.60 GB of weights, 5.42 GB of RAM free | | | | | | | | | | | |
| 2. llama.cpp | gemma-3-4b | Q8_0 | 18.3 | 18.0 | 548 | 779 | 235 | 659 | 5,242 | 4,130 | 18.18 | – | 20.0 | 74 % |
| 2. llama.cpp | gemma-3-4b | Q4_K_M | 20.1 | 19.7 | 567 | 727 | 227 | 706 | 3,526 | 2,490 | 17.82 | – | 17.9 | 49 % |
| 4. TensorRT Edge-LLM | gemma-3-4b | | **not supported** (Gemma 3, as for 1B) | | | | | | | | | | | |

Notes on the columns:

- **TTFT** is measured by the client from sending the request to receiving the first token for transformers,
  llama.cpp (HTTP streaming to `llama-server` on the same board) and MLC (streaming from `MLCEngine`), and is the GPU time of the prefill stage for
  TensorRT Edge-LLM (its benchmark tool has no client clock) and the CUDA engine. So TensorRT and the CUDA engine
  are reported without any request overhead.
- **Peak RAM above idle** is the highest `tegrastats` RAM figure during the step minus the figure just before it.
  Treat it as a relative measure. On this board the first ~0.85 GB of GPU allocations do not show up in the
  kernel's free memory at all: `tools/gpu_mem_accounting.py` allocates GPU memory in 256 MiB steps and MemFree
  does not move for the first 768 MiB, then drops 166 MB at 1024 MiB and 1191 MB at 2048 MiB
  (`results/gpu_mem_accounting.json`). This is why the CUDA engine's INT4 row (695 MB of weights) shows only
  574 MB. Small GPU footprints are under-counted by up to that amount, large ones by roughly that amount.
- **File MB** for TensorRT INT4 AWQ includes the engine and the externalised weights (2,120 MB). The INT4 weights
  are 1,043 MB, because Edge-LLM keeps the 128k × 2048 output layer in FP16 (525 MB on its own). The roofline column
  uses the 1,043 MB.
- **GPU load** (in `results/tables.md`) is 94–99 % for every llama.cpp and CUDA engine run, 59 % for transformers
  on Llama and 23 % on Gemma, and about 35 % for TensorRT Edge-LLM, even though its FP16 decode runs at 92 % of the
  roofline; I did not find out why the counter reads low for it.
- Agreement for the 3B and 4B models is not given because there is no transformers reference for them (they do
  not fit); perplexity is the quality measure there.

### The roofline

At batch size 1, generating one token means reading every weight once, and the board's LPDDR5 delivers about
102 GB/s (128-bit bus at 3199 MHz). So the ceiling on decode speed is 102 GB/s divided by the bytes of weights:

| Llama 3.2 1B weights | Bytes per token | Ceiling | Best measured | Share |
|---|---|---|---|---|
| FP16 | 2,472 MB | 41.3 tok/s | 38.0 (TensorRT), 36.4 (CUDA engine) | 92 %, 88 % |
| INT8 (8.5 bits per weight) | 1,313 MB | 77.7 tok/s | 63.8 (CUDA engine) | 82 % |
| INT4 (4.5 bits per weight) | 695 MB | 146.7 tok/s | 102.7 (CUDA engine) | 70 % |

The tied embedding is counted once: both models share it with the output layer, which is read in full every
token, while the embedding lookup reads only one row. The KV cache adds a little on top (16 layers × 8 KV heads ×
64 × 2 × 2 bytes = 32 KB per token of context for Llama 1B), which is why the 512/256 runs are slower than the
128/128 runs.

FP16 decode is already close to the ceiling in both TensorRT and my engine; there is little left to win there. The
4-bit formats are further from it because the arithmetic needed to unpack the weights starts to matter at this
point: the GPU has to do the same work per weight in a quarter of the time.

### Pure CUDA engine: one optimisation at a time

Each row adds one change to the row above (details in `cuda/README.md`). Decode tokens/s, prompt 128, 128 new
tokens, median of 3.

| Weights | Variant | Llama 3.2 1B | ms/token | vs previous | Gemma 3 1B | vs previous |
|---|---|---|---|---|---|---|
| FP16 | `naive`: one thread per output row, 17 kernels per layer | 6.0 | 167.2 | – | 6.0 | – |
| FP16 | `warp`: one warp per row, coalesced loads | 31.9 | 31.3 | 5.34× | 38.1 | 6.37× |
| FP16 | `vec`: 16-byte loads | 35.1 | 28.5 | 1.10× | 39.0 | 1.02× |
| FP16 | `fused`: QKV, RoPE+cache, attention, gate/up+activation fused, 8 kernels per layer | 35.0 | 28.6 | 1.00× | 32.3 | 0.83× |
| FP16 | `graph`: whole decode step as one CUDA graph | 35.5 | 28.2 | 1.01× | 33.2 | 1.03× |
| FP16 | `splitk`: flash-decoding, attention split over 8 blocks along the sequence | 36.7 | 27.2 | 1.03× | 44.0 | 1.32× |
| FP16 | `multirow`: each warp computes 4 rows | 36.4 | 27.5 | 0.99× | 43.4 | 0.99× |
| INT8 | `vec` | 40.1 | 25.0 | – | 41.9 | – |
| INT8 | `splitk` | 42.5 | 23.6 | 1.06× | 46.5 | 1.11× |
| INT8 | `multirow` + byte-permute dequantisation | 60.9 | 16.4 | 1.43× | 66.2 | 1.42× |
| INT8 | `dp4a`: activations to int8, integer dot products | 63.8 | 15.7 | 1.05× | 68.0 | 1.03× |
| INT4 | `vec` | 23.3 | 43.0 | – | 25.6 | – |
| INT4 | `splitk` | 24.1 | 41.5 | 1.03× | 27.8 | 1.09× |
| INT4 | `multirow` (8 rows per warp) + byte-permute dequantisation | 78.7 | 12.7 | 3.27× | 72.2 | 2.59× |
| INT4 | `dp4a` | **102.7** | 9.7 | 1.31× | **95.3** | 1.32× |

With the 512-token prompt and 256 new tokens the last rows are 87.7 (Llama) and 80.8 (Gemma); the full table with
both configurations and prefill is in `results/tables.md`.

What each step shows:

- **naive → warp (5–6×)** is the only change that matters for FP16. With one thread per row, neighbouring threads
  read addresses a whole row apart, so every load is its own memory transaction. One warp per row makes the 32 lanes
  read 32 neighbouring values. After this the FP16 engine is already at 77 % of the roofline.
- **vec (1.02–1.10×)**: 16-byte loads cut the number of load instructions; a small gain because the warp version
  was already mostly limited by memory.
- **fused and graph (0.83–1.03×)**: going from 17 to 8 kernels per layer and launching the whole step as one graph
  saves launch overhead, and against ~28 ms of weight reading per token there isn't much of it to save. For Gemma,
  `fused` is slower. The fused attention kernel runs one block per head, and Gemma 1B has only 4 query heads, so
  attention runs on at most 4 of the GPU's 8 SMs, while the separate score / softmax / weighted-sum kernels spread
  the work wider. Splitting attention along the sequence (`splitk`) removes that limit, and that is where Gemma
  gains 32 %.
- **multirow** does nothing for FP16 (the loads were already the limit) and everything for the quantised weights.
- **INT4 `vec` is slower than FP16 (23 vs 35 tok/s)**, even though it reads 3.5× fewer bytes. Each 4-bit weight
  was turned into a float with an int-to-float conversion, which runs at a quarter of the normal arithmetic rate on
  this GPU, so the kernel became compute-bound. Two changes fix it. The byte-permute trick builds the float
  directly: put the 4-bit value into the low byte of `0x4B000000`, read the word as a float (8,388,608 + value), and
  subtract 8,388,608 + 8 in one instruction. And with 8 rows per warp, each activation value loaded from memory is
  used 8 times. Together: 3.3× for INT4, 1.4× for INT8.
- **dp4a (1.05–1.32×)**: the activation vector is rounded to int8 in blocks of 32 before each matrix product, and
  the products use `dp4a` (four int8 multiply-adds in one instruction). It is the same scheme llama.cpp uses for its
  quantised matrix-vector kernels. This takes most of the remaining arithmetic out of the inner loop, and INT4
  reaches 70 % of the roofline.

### llama-bench

llama.cpp's own benchmark, for reference (tokens/s, median of 3 repetitions). Its decode numbers are 1–5 % above the
server-based ones in the main table, which include the HTTP streaming.

| Model | GGUF | pp128 | pp512 | tg128 | tg256 |
|---|---|---|---|---|---|
| llama-3.2-1b | F16 | 2,420 | 3,057 | 29.7 | 29.7 |
| llama-3.2-1b | Q8_0 | 2,456 | 2,909 | 59.4 | 59.4 |
| llama-3.2-1b | Q4_K_M | 2,305 | 2,564 | 67.2 | 67.2 |
| llama-3.2-1b | Q4_0 | 2,594 | 2,838 | 84.5 | 84.5 |
| gemma-3-1b | F16 | 2,349 | 3,159 | 26.0 | 26.0 |
| gemma-3-1b | Q8_0 | 2,677 | 3,431 | 52.6 | 52.6 |
| gemma-3-1b | Q4_K_M | 2,478 | 2,983 | 60.8 | 60.8 |
| gemma-3-1b | Q4_0 | 2,673 | 3,194 | 71.9 | 71.8 |
| llama-3.2-3b | Q8_0 | 933 | 1,061 | 24.1 | 24.1 |
| llama-3.2-3b | Q4_K_M | 880 | 925 | 27.4 | 27.4 |
| gemma-3-4b | Q8_0 | 804 | 939 | 18.6 | 18.6 |
| gemma-3-4b | Q4_K_M | 742 | 817 | 20.4 | 20.4 |

### Quality

| Step | Model | Weights | PPL | Prompts identical for all 64 tokens | Same tokens % | Logits max abs diff vs transformers | Top-1 (9 positions) |
|---|---|---|---|---|---|---|---|
| 1. transformers | llama-3.2-1b | FP16 | 14.236 | reference | | | |
| 2. llama.cpp | llama-3.2-1b | F16 | 14.242 | 4/5 | 84.7 | – | – |
| 2. llama.cpp | llama-3.2-1b | Q8_0 | 14.232 | 2/5 | 81.9 | – | – |
| 2. llama.cpp | llama-3.2-1b | Q4_K_M | 14.869 | 1/5 | 50.6 | – | – |
| 2. llama.cpp | llama-3.2-1b | Q4_0 | 16.090 | 0/5 | 25.9 | – | – |
| 4. TensorRT Edge-LLM | llama-3.2-1b | FP16 | – | 5/5 | 100.0 | – | – |
| 4. TensorRT Edge-LLM | llama-3.2-1b | INT4 AWQ | – | 1/5 | 24.7 | – | – |
| 5. pure CUDA | llama-3.2-1b | FP16 | 14.238 | 4/5 | 84.7 | 0.045 | 9/9 |
| 5. pure CUDA | llama-3.2-1b | INT8, `multirow` (weight-only) | 14.220 | – | 99.1 | – | – |
| 5. pure CUDA | llama-3.2-1b | INT8, `dp4a` | 14.220 | 4/5 | 83.8 | 0.431 | 9/9 |
| 5. pure CUDA | llama-3.2-1b | INT4, `dp4a` | 16.449 | 0/5 | 23.7 | 6.079 | 9/9 |
| 1. transformers | gemma-3-1b | FP16 | 28.570 | reference | | | |
| 2. llama.cpp | gemma-3-1b | F16 / Q8_0 / Q4_K_M / Q4_0 | 28.587 / 28.422 / 29.096 / 33.300 | 3 / 3 / 1 / 0 of 5 | 72.5 / 81.2 / 46.6 / 24.7 | – | – |
| 5. pure CUDA | gemma-3-1b | FP16 / INT8 / INT4 | 28.572 / 28.434 / 34.447 | 3 / 2 / 0 of 5 | 72.5 / 60.0 / 25.3 | 0.785 / 1.399 / 12.163 | 9/9 each |

- **The engine is correct.** In FP16 its logits differ from transformers by at most 0.045 on Llama (prefill plus 8
  decode steps), the top-1 token agrees at all 9 positions, and perplexity is 14.238 against 14.236. Its greedy
  tokens agree with transformers exactly as well as llama.cpp F16's do (4/5 prompts, 84.7 % of tokens). For Gemma the
  reference was run in both FP16 and BF16 (the model was trained in BF16); the engine keeps the residual stream in
  FP32, so differences of up to 0.8 in the logits come from the reference's own rounding, and perplexity matches to
  0.002.
- **Greedy text drifts even when nothing is wrong.** llama.cpp F16, which computes the same function, keeps only
  4 of 5 Llama prompts identical for 64 tokens: one rounding difference flips a near-tie and the continuation goes
  its own way. TensorRT FP16 was the only runtime to match transformers on all 5.
- **8-bit is free, 4-bit is not.** Q8_0 and the engine's INT8 have the same perplexity as FP16 (14.22–14.24). With
  weight-only INT8 (`multirow`) the engine's tokens match transformers 99.1 % of the time. With 4-bit weights,
  perplexity rises: Q4_K_M by 4 % (14.87) and the plain Q4_0 format, which the engine also uses, by 13 % (16.09 in
  llama.cpp, 16.45 in the engine). Gemma 1B suffers more: 33.3 and 34.4 against 28.6. After the first few tokens the
  4-bit answers are different text (about a quarter of positions match). They are still fluent answers (the generated
  text is in `results/tokens/`), but they are not the model you started with. Q4_K_M is the better 4-bit format
  for quality at 80 % of Q4_0's speed.
- Perplexity in the engine runs through the prefill path (the tensor-core GEMM), which is the same for `multirow`
  and `dp4a`, so only one value is given per weight format.

## Where the time goes

Nsight Systems kernel summary of one INT4 `dp4a` run of the engine on Llama 3.2 1B (128-token prompt, 128 new
tokens; `tools/profile_engine.sh`, raw report in `results/profile/`). The decode kernels ran 135 times (128
tokens plus warm-up), so per generated token:

| Kernel | ms per token | Share | What it does |
|---|---|---|---|
| `gemv_dp4a` (QKV, output, down, LM head) | 4.84 | 49 % | matrix-vector products, 49 per token |
| `gemv_dp4a` with gate/up + SiLU | 3.30 | 34 % | the fused gate/up product, 16 per token |
| `attn_split_kernel` + `attn_merge_kernel` | 0.99 | 10 % | attention over the KV cache |
| `rmsnorm_kernel` | 0.33 | 3 % | 33 norms |
| `quantize_x_kernel` | 0.16 | 2 % | activations to int8 for `dp4a` |
| `sample_kernel` | 0.10 | 1 % | argmax over 128,256 logits |
| RoPE + cache write, embedding | 0.09 | 1 % | |
| **Sum** | **9.81** | | measured under the profiler: 10.12 ms per token (98.8 tok/s) |

- 83 % of the time is spent reading weights, as it should be. The 8.14 ms of matrix-vector products move the 695 MB
  of weights at about 85 GB/s, 84 % of the bus's 102 GB/s. The rest is the kernels' own start and end: each product
  is only 16–200 µs long, and the GPU idles briefly at each boundary.
- Attention is the part that grows. At 128–256 tokens of context it is 10 % of the step; with the 512-token prompt
  the decode step goes from 9.74 to 11.41 ms (102.7 → 87.7 tok/s), and the weight reads have not changed.
- Everything else (norms, quantising activations, sampling, RoPE) adds up to 0.7 ms, 7 % of the step. Fusing more
  of it would gain at most that.
- Prefill (not in the table) is 9.4 % of this profile, in `gemm_kernel` (1.1 ms per call), and is the part with
  the most room left; see the lessons below.

## MLC LLM

MLC LLM has no build for JetPack 7 / CUDA 13: no wheel on the Jetson AI Lab package index, and the
jetson-containers images stop at JetPack 6 (L4T r36). What does work is running the newest JetPack 6 image,
`dustynv/mlc:0.20.0-r36.4.0` (MLC LLM 0.20, CUDA 12.6), on the JetPack 7 board, with two changes
(`s3_mlc.py`):

- The GPU is passed in through CDI (`--device nvidia.com/gpu=all`), which mounts the host's JetPack 7 driver
  libraries.
- `LD_LIBRARY_PATH` is set without `/usr/local/cuda/compat`. The image puts CUDA 12.6's forward-compatibility
  `libcuda` first, and that library fails on the JetPack 7 driver with `cuInit` error 801 ("operation not
  supported"). Without it, the CUDA 12.6 runtime in the container runs on the host's CUDA 13.2 driver.

Inside the container the model is converted to `q4f16_1` (4-bit weights in groups of 32 with FP16 scales, the
same 4.5 bits per weight as Q4_0 and the engine's INT4), compiled for sm_87 (341 s for Gemma 3 1B), and timed
through `MLCEngine` with token-id prompts. Gemma 3 is supported (`gemma3_text`); its conversation template is
called `gemma_instruction` in this version.

Results: 75.1 tokens/s for Llama 1B and 62.4 for Gemma 1B, between llama.cpp's Q4_K_M and Q4_0. MLC's prefill is
good (2,625 / 2,809 tokens/s on Llama, close to llama.cpp) and its time to first token is 50 ms at 128 tokens.
The engine is 1.37× faster in decode on Llama and 1.53× on Gemma with the same number of bits per weight. MLC has
no perplexity tool, so quality is only the token agreement, which is in the same range as the other 4-bit formats.

Two things to know when measuring MLC. Its prefix cache is on by default: when the same prompt is sent again, it
prefills only the last token, so repeated timing runs report a time to first token of 20 ms. The first Llama run
was measured that way and thrown away (`results/dropped_rows.jsonl`); `mlc/mlc_bench.py` now turns the cache off.
And the image needs about 20 GB of disk once unpacked.

## TensorRT Edge-LLM

TensorRT-LLM itself does not target Orin; NVIDIA's runtime for Jetson is TensorRT Edge-LLM, here version 0.12
built from source (`~/tensorrt-llm/TensorRT-Edge-LLM`, commit 513dcd1) with its Python tools in an isolated
virtual environment (`setup_trt_venv.sh`).

- **Llama 3.2 1B FP16 works well**: 38.0 tokens/s (92 % of the roofline, the best FP16 result here), the fastest
  prefill (4,550 tokens/s at 512) and the shortest time to first token, and greedy output identical to
  transformers on all 5 prompts.
- **INT4 AWQ** reaches 70.9 tokens/s. Two things hold it back. The output layer stays in FP16 (525 MB of the
  1,043 MB read per token), and the INT4 build has to use `--externalize-weights int4_ffn` on Orin. Quantising
  needed two changes to fit in 8 GB: the calibration data loader is forced to batch size 1 (`trt_quantize.py`; the
  default batch of 16 materialises 2 GB of logits), and 64 calibration samples instead of 512 (the AWQ search with
  512 drove free memory down to about 120 MB and I stopped it). Quantising took 594 s.
- **Gemma 3 fails** at the export step: `ValueError: unsupported model_type 'gemma3_text'`. Edge-LLM 0.12 does not
  support Gemma 3 text models yet.
- **Llama 3.2 3B does not fit**: the export and the AWQ calibration both load the 16-bit checkpoint (6.4 GB)
  onto the GPU, and the board has about 5.5 GB free. Building it on a larger machine and copying the engine over
  would probably work, but that was outside the scope here.

## Lessons learned

- **Batch-1 decode is a memory-bandwidth problem.** Every runtime that does its job well lands between 70 and
  92 % of `102 GB/s ÷ bytes of weights`. To go faster you read fewer bytes, which is quantisation, and you pay for it
  in quality. Everything else (fusion, graphs, split-K) is worth a few percent.
- **Fewer bytes is not automatically faster.** My first INT4 kernel was slower than FP16 because unpacking the
  weights cost more than the memory it saved. With 102 GB/s and about 2 TFLOP/s of FP32 (1024 cores at 1020 MHz) there are
  only ~20 floating-point operations to spend per byte read, and a 4-bit weight is half a byte. The int-to-float conversion runs at a quarter of the normal rate, so it alone
  was enough to make the kernel compute-bound.
- **The quality cost of 4-bit is real on 1B models.** Q8_0 / INT8 is indistinguishable from FP16 in perplexity;
  Q4_0 costs 13 % on Llama 1B and 17–21 % on Gemma 1B. For these sizes, INT8 at 50–68 tokens/s is the sensible
  default, and Q4_K_M is the compromise if 4-bit speed is needed.
- **Prefill is a different problem, and my engine is bad at it.** Prefill is matrix–matrix work and should run
  on tensor cores. My simple WMMA kernel (64×64 tiles, weights dequantised into shared memory) reaches about
  1,000 tokens/s, against 2,400–3,100 for llama.cpp and 2,900–4,550 for TensorRT, and it gets slower with longer
  prompts because the prefill attention is a plain per-token kernel. For a chat application that sends long prompts,
  TensorRT's 113 ms to first token on a 512-token prompt beats my 670 ms by far more than my decode beats it.
- **transformers is CPU-bound on this board.** For Llama 1B the GPU is busy 59 % of the time at 20 tokens/s. For
  Gemma 3 1B (26 layers, extra norms, sliding-window bookkeeping) it is 23 % at 7.5 tokens/s: Python spends more
  time launching kernels than the GPU spends running them. The same Gemma weights run 3.4× faster in llama.cpp
  F16 and 5.8× faster in my engine without any quantisation.
- **Small models have few heads, and that changes kernel design.** Gemma 3 1B has 4 query heads. Any kernel that
  parallelises attention over heads alone uses half the GPU; splitting along the sequence is required, not optional.
- **Reproducibility traps.** Llama 3.2's chat template inserts today's date into the system prompt, so the token
  ids changed at midnight in the middle of a run and agreement dropped from 100 % to 74 %. The scripts now pin the
  date (`CHAT_DATE` in `common.py`). Also, TensorRT Edge-LLM's prefill timing was erratic with one warm-up
  iteration and stable with three.
- **Memory numbers on Jetson need care.** CPU and GPU share the 8 GB, and the first ~0.85 GB of GPU allocations do
  not show in the kernel's free memory (see the note under the main table). File size is the more reliable measure
  of what a model needs.

## Blocked or not run

| What | Why |
|---|---|
| transformers, Llama 3.2 3B and Gemma 3 4B | 16-bit weights (6.43 / 8.60 GB) are larger than the free memory (~5.4 GB) |
| TensorRT Edge-LLM, Gemma 3 1B and 4B | `unsupported model_type 'gemma3_text'` in Edge-LLM 0.12 |
| TensorRT Edge-LLM, Llama 3.2 3B | the build and AWQ calibration load the 6.4 GB 16-bit checkpoint on the GPU |
| MLC LLM, Llama 3.2 3B and Gemma 3 4B | not run: MLC converts from the 16-bit checkpoint, and those were deleted after the GGUF conversion because the board's disk was over 90 % full |
| pure CUDA engine, 3B / 4B models | not attempted, the engine targets the 1B models (the code is general; the 3B / 4B INT4 weights would fit) |
| Agreement for 3B / 4B | no transformers reference (does not fit); perplexity is given instead |

## Running it

```bash
# on the Jetson, in this folder
python3 -m venv --system-site-packages venv     # needs torch + transformers with CUDA (the measurements used
                                                # torch 2.14.1+cu132, transformers 5.17)
./build_llamacpp.sh                             # llama.cpp with CUDA, sm_87 (clone it here first, see the script)
./s0_prepare_models.sh                          # download checkpoints, GGUF conversion, CUDA engine weight files
./setup_trt_venv.sh                             # TensorRT Edge-LLM tools (needs the Edge-LLM source checkout)
(cd cuda && ./build.sh)                         # the CUDA engine
docker pull dustynv/mlc:0.20.0-r36.4.0          # MLC LLM (about 20 GB on disk once unpacked; needs the
                                                # nvidia CDI spec, which JetPack 7 installs)
./run_all.sh                                    # every step, then results/tables.md
```

- `run_all.sh` runs one heavy job at a time; a full run takes a few hours, most of it in AWQ calibration,
  perplexity and the CUDA variant ladder. `REPEATS=1 ./run_all.sh` is a quicker check.
- The clocks are already fixed in MAXN_SUPER on this board; on a board where they are not,
  `sudo jetson_clocks` first gives stable numbers.
- `tools/profile_engine.sh <model> <quant> <variant>` writes an Nsight Systems kernel summary for one engine
  run, and `tools/gpu_mem_accounting.py` reproduces the GPU-memory accounting measurement.
- Nothing in `models/` is part of the folder: it is about 40 GB with every file and is rebuilt by
  `s0_prepare_models.sh`.

## Files

| Path | What |
|---|---|
| `common.py` | models, prompts, perplexity windows, `tegrastats` monitor, agreement, result writer |
| `s0_prepare_models.sh` | downloads, GGUF conversion and quantisation, engine weight export |
| `s1_hf_transformers.py` … `s5_pure_cuda.py` | the five steps |
| `mlc/mlc_bench.py` | runs inside the MLC container |
| `trt_quantize.py`, `setup_trt_venv.sh` | TensorRT Edge-LLM quantisation wrapper and environment |
| `cuda/` | the engine (`engine.cu`), weight exporter, build script, its own README |
| `report.py` | `results/results.jsonl` → `results/tables.md` |
| `results/` | raw results, tables, generated tokens per step, profiles |
| `data/` | chat prompts and the wikitext-2 excerpt |

## License

The code in this folder is under the MIT license (`LICENSE`). `data/wikitext2_test_excerpt.txt` is an excerpt of
the WikiText-2 test set, which is under CC BY-SA 4.0. No model weights are included; Llama 3.2 is under the Llama
3.2 Community License and Gemma 3 under the Gemma Terms of Use, and the downloads in `s0_prepare_models.sh` are
subject to those.
