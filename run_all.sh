#!/bin/bash
# Runs every step for every model, one heavy job at a time, and writes results/results.jsonl and results/tables.md.
# Run s0_prepare_models.sh first (models), build llama.cpp (build_llamacpp.sh) and the engine (cuda/build.sh).
# Run it on an otherwise idle board. Each timed configuration is repeated REPEATS times (default 3).
cd "$(dirname "$0")"
export PATH=/usr/local/cuda/bin:$PATH
PY=${PY:-venv/bin/python}
mkdir -p results logs

# 1. transformers FP16 (the 3B / 4B models are recorded as not fitting; Gemma 3 is also run in BF16)
for m in llama-3.2-1b gemma-3-1b llama-3.2-3b gemma-3-4b; do
  $PY s1_hf_transformers.py --model $m > logs/s1_$m.log 2>&1
done
$PY s1_hf_transformers.py --model gemma-3-1b --dtype bf16 > logs/s1_gemma-3-1b_bf16.log 2>&1

# 2. llama.cpp
for m in llama-3.2-1b gemma-3-1b; do
  for q in F16 Q8_0 Q4_K_M Q4_0; do $PY s2_llamacpp.py --model $m --quant $q > logs/s2_${m}_$q.log 2>&1; done
done
for m in llama-3.2-3b gemma-3-4b; do
  for q in Q8_0 Q4_K_M; do $PY s2_llamacpp.py --model $m --quant $q > logs/s2_${m}_$q.log 2>&1; done
done

# 3. MLC LLM, inside the dustynv/mlc container (docker pull dustynv/mlc:0.20.0-r36.4.0 first)
for m in llama-3.2-1b gemma-3-1b llama-3.2-3b gemma-3-4b; do
  $PY s3_mlc.py --model $m > logs/s3_$m.log 2>&1
done

# 4. TensorRT Edge-LLM
for m in llama-3.2-1b llama-3.2-3b gemma-3-1b gemma-3-4b; do
  $PY s4_trt_edgellm.py --model $m > logs/s4_$m.log 2>&1
done

# 5. pure CUDA engine
for m in llama-3.2-1b gemma-3-1b; do
  $PY s5_pure_cuda.py --model $m > logs/s5_$m.log 2>&1
done

$PY report.py > /dev/null
echo ALL_DONE
