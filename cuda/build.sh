#!/bin/bash
# Builds the engine for Orin (sm_87).
cd "$(dirname "$0")"
/usr/local/cuda/bin/nvcc -O3 -std=c++17 -arch=sm_87 -lineinfo -o llm_engine engine.cu
