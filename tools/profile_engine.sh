#!/bin/bash
# Kernel time breakdown of one decode run of the CUDA engine (prompt 128, 128 new tokens), with Nsight Systems.
# Writes results/profile/<model>_<quant>_<variant>_kernels.csv (nsys cuda_gpu_kern_sum report).
# Usage: tools/profile_engine.sh llama-3.2-1b int4 dp4a
cd "$(dirname "$0")/.."
m=$1; q=$2; v=$3
mkdir -p results/profile
out=results/profile/${m}_${q}_${v}
nsys profile -t cuda --cuda-graph-trace=node -o /tmp/prof_${m}_${q}_${v} -f true \
  cuda/llm_engine --weights models/cuda/$m-$q.bin --mode bench --tokens models/cuda/tokens/${m}_bench.txt \
  --prompt-len 128 --gen 128 --reps 1 --variant $v --ctx 2048 > ${out}_engine.txt
nsys stats -q -r cuda_gpu_kern_sum -f csv -o $out /tmp/prof_${m}_${q}_${v}.nsys-rep > /dev/null
mv ${out}_cuda_gpu_kern_sum.csv ${out}_kernels.csv
rm -f /tmp/prof_${m}_${q}_${v}.nsys-rep /tmp/prof_${m}_${q}_${v}.sqlite
echo "$out"_kernels.csv
