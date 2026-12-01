#!/bin/bash
# Python environment for TensorRT Edge-LLM quantization and engine builds, kept apart from other environments.
# It does not see the system site-packages (their scipy / pandas are built for NumPy 1.x); only the system
# TensorRT Python bindings are linked in. Expects the Edge-LLM source build in ~/tensorrt-llm/TensorRT-Edge-LLM
# (C++ runtime in build/, Python package installed editable in ~/tensorrt-llm/venv).
set -e
cd "$(dirname "$0")"
EDGE=~/tensorrt-llm/TensorRT-Edge-LLM
/usr/bin/python3 -m venv venv_trt
P=venv_trt/bin/pip
SP=venv_trt/lib/python3.12/site-packages
for p in /usr/lib/python3.12/dist-packages/tensorrt*; do ln -sf $p $SP/; done
$P install -q --no-index --find-links ~/wheels/torch torch torchvision numpy
$P install -q "cuda-python>=12.6,<14" nanobind-backend==1.0.0 nanobind==3.1.0 prompt-toolkit
$P install -q transformers==5.17.0 huggingface-hub==1.15.0 safetensors==0.8.0 datasets==5.0.0 tqdm einops \
   onnx==1.19.0 onnxscript==0.7.1 onnx-graphsurgeon==0.6.1 peft==0.19.1 accelerate omegaconf "pulp<4" ninja \
   pydantic regex "scipy>=1.15" rich pandas pyyaml psutil packaging requests cffi
$P install -q --no-deps nvidia-modelopt==0.45.0
# the package is already installed editable (scikit-build) in ~/tensorrt-llm/venv: reuse its import hook
S=~/tensorrt-llm/venv/lib/python3.12/site-packages
cp $S/_tensorrt_edgellm_editable.pth $S/_tensorrt_edgellm_editable.py $SP/
cp -r $S/tensorrt_edgellm-0.12.0.dist-info $SP/
venv_trt/bin/python -c "import torch, modelopt, tensorrt, tensorrt_edgellm.quantization.quantize; print(torch.__version__, modelopt.__version__, tensorrt.__version__)"
