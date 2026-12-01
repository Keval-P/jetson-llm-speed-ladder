#!/bin/bash
# Builds llama.cpp with CUDA for Orin (sm_87). The measurements used llama.cpp at commit e1b9f46.
#   git clone https://github.com/ggml-org/llama.cpp && (cd llama.cpp && git checkout e1b9f46)
cd "$(dirname "$0")"/llama.cpp
export PATH=/usr/local/cuda/bin:$PATH
cmake -S . -B build -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=87 -DCMAKE_BUILD_TYPE=Release -DLLAMA_CURL=OFF -DGGML_CUDA_F16=ON
cmake --build build -j4 --target llama-bench llama-cli llama-perplexity llama-quantize llama-simple llama-completion llama-server 2>&1 | tail -30
echo BUILD_DONE
