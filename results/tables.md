## Main table (median of 3 runs)

Decode and prefill in tokens/s, TTFT in ms (prompt of 128 / 512 tokens), peak RAM = system memory in use above idle during the runs (MB; the first ~0.85 GB of GPU allocations do not show in it, see results/gpu_mem_accounting.json). PPL = perplexity on the wikitext-2 excerpt (lower is better). Agree = greedy tokens identical to transformers FP16, mean common prefix over 5 prompts x 64 tokens.

| Step | Model | Weights | Decode p128/n128 | Decode p512/n256 | Prefill 128 | Prefill 512 | TTFT 128 | TTFT 512 | Peak RAM | File MB | PPL | Agree (prefix /64) | GPU % | Power W | Decode vs roofline |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1. transformers (PyTorch) | llama-3.2-1b | fp16 | 20.3 | 20.0 | 1,950 | 2,255 | 66 | 227 | 2,851 | 2,489 | 14.24 | – | 59 | 14.9 | 49 % |
| 1. transformers (PyTorch) | gemma-3-1b | fp16 | 7.5 | 7.2 | 899 | 2,468 | 142 | 207 | 3,464 | 2,039 | 28.57 | – | 23 | 9.4 | 15 % |
| 1. transformers (PyTorch) | gemma-3-1b | bf16 | 7.5 | 7.3 | 907 | 2,291 | 141 | 224 | 3,474 | 2,039 | 28.58 | – | 24 | 9.5 | 15 % |
| 1. transformers (PyTorch) | llama-3.2-3b | fp16 | **does not fit** | weights 6.43 GB in 16-bit, 5.48 GB of RAM free | | | | | | | | | | |
| 1. transformers (PyTorch) | gemma-3-4b | fp16 | **does not fit** | weights 8.60 GB in 16-bit, 5.42 GB of RAM free | | | | | | | | | | |
| 2. llama.cpp | llama-3.2-1b | F16 | 29.4 | 29.3 | 2,363 | 3,084 | 55 | 167 | 3,102 | 2,480 | 14.24 | 53.4 | 98 | 18.9 | 71 % |
| 2. llama.cpp | llama-3.2-1b | Q8_0 | 58.2 | 57.6 | 2,348 | 2,893 | 56 | 178 | 1,805 | 1,321 | 14.23 | 50.0 | 96 | 20.1 | 75 % |
| 2. llama.cpp | llama-3.2-1b | Q4_K_M | 65.5 | 64.8 | 2,220 | 2,534 | 59 | 203 | 1,225 | 808 | 14.87 | 32.4 | 96 | 18.5 | 52 % |
| 2. llama.cpp | llama-3.2-1b | Q4_0 | 82.0 | 80.8 | 2,478 | 2,775 | 53 | 186 | 1,198 | 771 | 16.09 | 16.0 | 95 | 19.1 | 62 % |
| 2. llama.cpp | gemma-3-1b | F16 | 25.5 | 25.4 | 1,550 | 2,594 | 84 | 199 | 2,839 | 2,007 | 28.59 | 42.2 | 97 | 16.9 | 50 % |
| 2. llama.cpp | gemma-3-1b | Q8_0 | 50.8 | 50.2 | 1,723 | 2,843 | 75 | 182 | 1,584 | 1,069 | 28.42 | 48.0 | 95 | 16.8 | 53 % |
| 2. llama.cpp | gemma-3-1b | Q4_K_M | 58.5 | 57.9 | 1,627 | 2,527 | 80 | 204 | 1,384 | 806 | 29.10 | 23.8 | 95 | 16.9 | 46 % |
| 2. llama.cpp | gemma-3-1b | Q4_0 | 68.4 | 67.8 | 1,775 | 2,713 | 74 | 190 | 1,137 | 720 | 33.30 | 11.4 | 94 | 16.6 | 48 % |
| 2. llama.cpp | llama-3.2-3b | Q8_0 | 23.9 | 23.4 | 909 | 1,054 | 142 | 487 | 4,134 | 3,422 | 10.93 | – | 98 | 20.9 | 80 % |
| 2. llama.cpp | llama-3.2-3b | Q4_K_M | 27.1 | 26.6 | 855 | 916 | 151 | 560 | 2,807 | 2,019 | 11.24 | – | 98 | 18.9 | 54 % |
| 2. llama.cpp | gemma-3-4b | Q8_0 | 18.3 | 18.0 | 548 | 779 | 235 | 659 | 5,242 | 4,130 | 18.18 | – | 97 | 20.0 | 74 % |
| 2. llama.cpp | gemma-3-4b | Q4_K_M | 20.1 | 19.7 | 567 | 727 | 227 | 706 | 3,526 | 2,490 | 17.82 | – | 97 | 17.9 | 49 % |
| 3. MLC LLM | llama-3.2-1b | q4f16_1 | 75.1 | 74.1 | 2,625 | 2,809 | 50 | 184 | 1,721 | 695 | – | 14.2 | 98 | 19.8 | 51 % |
| 3. MLC LLM | gemma-3-1b | q4f16_1 | 62.4 | 62.0 | 2,220 | 2,877 | 59 | 180 | 2,071 | 563 | – | 9.8 | 98 | 16.8 | 34 % |
| 3. MLC LLM | llama-3.2-3b | q4f16_1 | **not run** | safetensors checkpoint removed for disk space (MLC converts from the HF checkpoint) | | | | | | | | | | |
| 3. MLC LLM | gemma-3-4b | q4f16_1 | **not run** | safetensors checkpoint removed for disk space (MLC converts from the HF checkpoint) | | | | | | | | | | |
| 4. TensorRT Edge-LLM | llama-3.2-1b | fp16 | 38.0 | 37.5 | 2,895 | 4,550 | 44 | 113 | 2,128 | 2,496 | – | 64.0 | 35 | 11.1 | 92 % |
| 4. TensorRT Edge-LLM | llama-3.2-1b | int4_awq | 70.9 | 69.5 | 3,706 | 4,102 | 35 | 125 | 1,304 | 2,120 | – | 13.6 | 33 | 11.3 | 72 % |
| 4. TensorRT Edge-LLM | gemma-3-1b | fp16 | **build failed** | ValueError: unsupported model_type 'gemma3_text' | | | | | | | | | | |
| 4. TensorRT Edge-LLM | gemma-3-1b | int4_awq | **build failed** | ValueError: unsupported model_type 'gemma3_text' | | | | | | | | | | |
| 4. TensorRT Edge-LLM | llama-3.2-3b | fp16 | **does not fit** | needs the 16-bit checkpoint in GPU memory (6.4 GB) to build or to calibrate AWQ | | | | | | | | | | |
| 4. TensorRT Edge-LLM | llama-3.2-3b | int4_awq | **does not fit** | needs the 16-bit checkpoint in GPU memory (6.4 GB) to build or to calibrate AWQ | | | | | | | | | | |
| 4. TensorRT Edge-LLM | gemma-3-4b | fp16 | **unsupported** | Gemma 3 is not supported by TensorRT Edge-LLM 0.12 (see the gemma-3-1b build error); the 4B checkpoint would also need 8.6 GB in 16 bit to build | | | | | | | | | | |
| 4. TensorRT Edge-LLM | gemma-3-4b | int4_awq | **unsupported** | Gemma 3 is not supported by TensorRT Edge-LLM 0.12 (see the gemma-3-1b build error); the 4B checkpoint would also need 8.6 GB in 16 bit to build | | | | | | | | | | |
| 5. pure CUDA | llama-3.2-1b | fp16 (multirow) | 36.4 | 34.3 | 976 | 756 | 131 | 677 | 2,071 | 2,472 | 14.24 | 53.4 | 99 | 19.6 | 88 % |
| 5. pure CUDA | llama-3.2-1b | int8 (dp4a) | 63.8 | 57.6 | 920 | 710 | 139 | 721 | 504 | 1,313 | 14.22 | 53.6 | 99 | 19.0 | 82 % |
| 5. pure CUDA | llama-3.2-1b | int4 (dp4a) | 102.7 | 87.7 | 1,015 | 764 | 126 | 670 | 574 | 695 | 16.45 | 11.6 | 99 | 18.3 | 70 % |
| 5. pure CUDA | gemma-3-1b | fp16 (multirow) | 43.4 | 40.1 | 1,302 | 1,134 | 98 | 452 | 1,884 | 2,000 | 28.57 | 42.2 | 99 | 19.0 | 85 % |
| 5. pure CUDA | gemma-3-1b | int8 (dp4a) | 68.0 | 60.3 | 1,284 | 1,084 | 100 | 472 | 355 | 1,063 | 28.43 | 36.6 | 99 | 17.6 | 71 % |
| 5. pure CUDA | gemma-3-1b | int4 (dp4a) | 95.3 | 80.8 | 1,442 | 1,184 | 89 | 432 | 172 | 563 | 34.45 | 11.4 | 99 | 16.3 | 53 % |

## Pure CUDA engine: one optimisation at a time (decode tokens/s, median of 3)


### llama-3.2-1b

| Weights | Variant | Decode p128/n128 | ms/token | vs previous | vs naive FP16 | Decode p512/n256 | Prefill 512 | Roofline % |
|---|---|---|---|---|---|---|---|---|
| fp16 | naive | 6.0 | 167.22 | – | 1.0× | 5.9 | 726 | 14 % |
| fp16 | warp | 31.9 | 31.34 | 5.34× | 5.3× | 29.4 | 756 | 77 % |
| fp16 | vec | 35.1 | 28.45 | 1.10× | 5.9× | 32.1 | 756 | 85 % |
| fp16 | fused | 35.0 | 28.56 | 1.00× | 5.9× | 30.4 | 756 | 85 % |
| fp16 | graph | 35.5 | 28.15 | 1.01× | 5.9× | 30.8 | 757 | 86 % |
| fp16 | splitk | 36.7 | 27.23 | 1.03× | 6.1× | 34.6 | 756 | 89 % |
| fp16 | multirow | 36.4 | 27.51 | 0.99× | 6.1× | 34.3 | 756 | 88 % |
| int8 | vec | 40.1 | 24.96 | 1.10× | 6.7× | 36.2 | 707 | 52 % |
| int8 | splitk | 42.5 | 23.55 | 1.06× | 7.1× | 39.7 | 708 | 55 % |
| int8 | multirow | 60.9 | 16.41 | 1.43× | 10.2× | 55.3 | 709 | 78 % |
| int8 | dp4a | 63.8 | 15.68 | 1.05× | 10.7× | 57.6 | 710 | 82 % |
| int4 | vec | 23.3 | 42.96 | 0.37× | 3.9× | 21.9 | 756 | 16 % |
| int4 | splitk | 24.1 | 41.51 | 1.03× | 4.0× | 23.2 | 756 | 16 % |
| int4 | multirow | 78.7 | 12.71 | 3.27× | 13.2× | 69.6 | 763 | 54 % |
| int4 | dp4a | 102.7 | 9.74 | 1.31× | 17.2× | 87.7 | 764 | 70 % |

### gemma-3-1b

| Weights | Variant | Decode p128/n128 | ms/token | vs previous | vs naive FP16 | Decode p512/n256 | Prefill 512 | Roofline % |
|---|---|---|---|---|---|---|---|---|
| fp16 | naive | 6.0 | 167.22 | – | 1.0× | 5.9 | 1,057 | 12 % |
| fp16 | warp | 38.1 | 26.27 | 6.37× | 6.4× | 33.7 | 1,134 | 75 % |
| fp16 | vec | 39.0 | 25.64 | 1.02× | 6.5× | 34.4 | 1,135 | 76 % |
| fp16 | fused | 32.3 | 30.92 | 0.83× | 5.4× | 21.6 | 1,135 | 63 % |
| fp16 | graph | 33.2 | 30.15 | 1.03× | 5.5× | 22.0 | 1,134 | 65 % |
| fp16 | splitk | 44.0 | 22.75 | 1.32× | 7.3× | 40.6 | 1,135 | 86 % |
| fp16 | multirow | 43.4 | 23.06 | 0.99× | 7.3× | 40.1 | 1,134 | 85 % |
| int8 | vec | 41.9 | 23.87 | 0.97× | 7.0× | 36.6 | 1,080 | 44 % |
| int8 | splitk | 46.5 | 21.50 | 1.11× | 7.8× | 42.8 | 1,081 | 48 % |
| int8 | multirow | 66.2 | 15.11 | 1.42× | 11.1× | 58.9 | 1,084 | 69 % |
| int8 | dp4a | 68.0 | 14.70 | 1.03× | 11.4× | 60.3 | 1,084 | 71 % |
| int4 | vec | 25.6 | 39.14 | 0.38× | 4.3× | 23.5 | 1,162 | 14 % |
| int4 | splitk | 27.8 | 35.93 | 1.09× | 4.7× | 26.4 | 1,163 | 15 % |
| int4 | multirow | 72.2 | 13.85 | 2.59× | 12.1× | 63.5 | 1,182 | 40 % |
| int4 | dp4a | 95.3 | 10.49 | 1.32× | 15.9× | 80.8 | 1,184 | 53 % |

## llama-bench (tokens/s, median of 3 repetitions)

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

## Quality detail

| Step | Model | Weights | PPL | Prompts fully identical (64 tokens) | Same tokens % | Shortest common prefix | Logits max abs diff | Top-1 agreement (9 positions) |
|---|---|---|---|---|---|---|---|---|
| 1. transformers (PyTorch) | llama-3.2-1b | fp16 | 14.236 | –/– | – | – | – | – |
| 1. transformers (PyTorch) | gemma-3-1b | fp16 | 28.570 | –/– | – | – | – | – |
| 1. transformers (PyTorch) | gemma-3-1b | bf16 | 28.585 | –/– | – | – | – | – |
| 2. llama.cpp | llama-3.2-1b | F16 | 14.242 | 4/5 | 84.7 | 11 | – | – |
| 2. llama.cpp | llama-3.2-1b | Q8_0 | 14.232 | 2/5 | 81.9 | 12 | – | – |
| 2. llama.cpp | llama-3.2-1b | Q4_K_M | 14.869 | 1/5 | 50.6 | 0 | – | – |
| 2. llama.cpp | llama-3.2-1b | Q4_0 | 16.090 | 0/5 | 25.9 | 0 | – | – |
| 2. llama.cpp | gemma-3-1b | F16 | 28.587 | 3/5 | 72.5 | 0 | – | – |
| 2. llama.cpp | gemma-3-1b | Q8_0 | 28.422 | 3/5 | 81.2 | 0 | – | – |
| 2. llama.cpp | gemma-3-1b | Q4_K_M | 29.096 | 1/5 | 46.6 | 0 | – | – |
| 2. llama.cpp | gemma-3-1b | Q4_0 | 33.300 | 0/5 | 24.7 | 0 | – | – |
| 2. llama.cpp | llama-3.2-3b | Q8_0 | 10.932 | –/– | – | – | – | – |
| 2. llama.cpp | llama-3.2-3b | Q4_K_M | 11.237 | –/– | – | – | – | – |
| 2. llama.cpp | gemma-3-4b | Q8_0 | 18.179 | –/– | – | – | – | – |
| 2. llama.cpp | gemma-3-4b | Q4_K_M | 17.825 | –/– | – | – | – | – |
| 3. MLC LLM | llama-3.2-1b | q4f16_1 | – | 0/5 | 25.9 | 0 | – | – |
| 3. MLC LLM | gemma-3-1b | q4f16_1 | – | 0/5 | 16.3 | 0 | – | – |
| 4. TensorRT Edge-LLM | llama-3.2-1b | fp16 | – | 5/5 | 100.0 | 64 | – | – |
| 4. TensorRT Edge-LLM | llama-3.2-1b | int4_awq | – | 1/5 | 24.7 | 0 | – | – |
| 5. pure CUDA | llama-3.2-1b | fp16 | 14.238 | 4/5 | 84.7 | 11 | 0.045 | 9/9 |
| 5. pure CUDA | llama-3.2-1b | int8 | 14.220 | 4/5 | 83.8 | 12 | 0.431 | 9/9 |
| 5. pure CUDA | llama-3.2-1b | int4 | 16.449 | 0/5 | 23.7 | 0 | 6.079 | 9/9 |
| 5. pure CUDA | gemma-3-1b | fp16 | 28.572 | 3/5 | 72.5 | 0 | 0.785 | 9/9 |
| 5. pure CUDA | gemma-3-1b | int8 | 28.434 | 2/5 | 60.0 | 0 | 1.399 | 9/9 |
| 5. pure CUDA | gemma-3-1b | int4 | 34.447 | 0/5 | 25.3 | 0 | 12.163 | 9/9 |
