#!/bin/bash
# Step 0: download the four checkpoints, build the GGUF files and the CUDA engine weight files.
# Everything lands in models/ (about 40 GB with every file; nothing in models/ is part of the repository).
#
# The checkpoints come from ungated mirrors that carry the original weights (unsloth/*). The originals,
# meta-llama/Llama-3.2-*-Instruct and google/gemma-3-*-it, need `hf auth login` and accepting the licences.
set -e
cd "$(dirname "$0")"
PY=${PY:-venv/bin/python}
HF=${HF:-~/tensorrt-llm/venv/bin/hf}
LCPP=llama.cpp
mkdir -p models/hf models/gguf models/cuda logs

# 1. checkpoints (safetensors)
for r in unsloth/Llama-3.2-1B-Instruct unsloth/gemma-3-1b-it unsloth/Llama-3.2-3B-Instruct unsloth/gemma-3-4b-it; do
  n=$(basename $r)
  [ -f models/hf/$n/config.json ] && ls models/hf/$n/*.safetensors >/dev/null 2>&1 && continue
  $HF download $r --local-dir models/hf/$n --exclude "*.gguf" --exclude "original/*"
done

# 2. GGUF: convert to F16 with llama.cpp's converter, then quantise.
#    1B models: F16, Q8_0, Q4_K_M and Q4_0 (Q4_0 / Q8_0 use the same block format as the CUDA engine's INT4 / INT8).
#    3B / 4B models: Q8_0 and Q4_K_M; the F16 intermediate is deleted to save disk, and so are their safetensors
#    (KEEP_HF=1 keeps them): in 16 bit neither fits in this board's memory for transformers or TensorRT, and the
#    CUDA engine targets the 1B models. The large models are done first so the disk never fills up.
declare -A SRC=([llama-3.2-1b]=Llama-3.2-1B-Instruct [gemma-3-1b]=gemma-3-1b-it
                [llama-3.2-3b]=Llama-3.2-3B-Instruct [gemma-3-4b]=gemma-3-4b-it)
for m in llama-3.2-3b gemma-3-4b llama-3.2-1b gemma-3-1b; do
  f16=models/gguf/$m-F16.gguf
  case $m in *1b) quants="Q8_0 Q4_K_M Q4_0"; keep=1;; *) quants="Q8_0 Q4_K_M"; keep=0;; esac
  need=0; for q in $quants; do [ -f models/gguf/$m-$q.gguf ] || need=1; done
  [ $keep = 1 ] && [ ! -f $f16 ] && need=1
  [ $need = 0 ] && continue
  [ -f $f16 ] || PYTHONPATH=$LCPP/gguf-py $PY $LCPP/convert_hf_to_gguf.py models/hf/${SRC[$m]} --outtype f16 --outfile $f16
  for q in $quants; do
    [ -f models/gguf/$m-$q.gguf ] || $LCPP/build/bin/llama-quantize $f16 models/gguf/$m-$q.gguf $q > logs/quantize_$m-$q.log 2>&1
  done
  if [ $keep = 0 ]; then
    rm -f $f16
    # keep the tokenizer (the llama.cpp step feeds token ids), then drop the checkpoint
    mkdir -p models/tok/${SRC[$m]}
    cp models/hf/${SRC[$m]}/{config.json,tokenizer*,special_tokens_map.json,generation_config.json} models/tok/${SRC[$m]}/ 2>/dev/null || true
    [ "${KEEP_HF:-0}" = 1 ] || rm -rf models/hf/${SRC[$m]}
  fi
done

# 3. weight files for the CUDA engine (1B models)
for m in llama-3.2-1b gemma-3-1b; do
  for q in fp16 int8 int4; do
    [ -f models/cuda/$m-$q.bin ] || $PY cuda/export_weights.py --hf models/hf/${SRC[$m]} --out models/cuda/$m-$q.bin --quant $q
  done
done
ls -la models/gguf models/cuda
