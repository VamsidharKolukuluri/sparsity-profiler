#!/usr/bin/env bash
# Reproduces every number in the README on CPU. Profiles were run with 4 threads,
# sweeps with 2 (to share the machine); results do not depend on the thread count.
set -euo pipefail
export OMP_NUM_THREADS=2
SP="uv run sparsity-profiler"
VISION="mobilenet_v2 mobilenet_v3_large resnet50 ssdlite320_mobilenet_v3_large vit_b_16"
# 1) operator-level profiling: 500 Imagenette val images (50/class), 32x512 WikiText-2 tokens
$SP profile --model $VISION --eval-per-class 50 --threads 4
$SP profile --model qwen2.5-0.5b --lm-eval-windows 32 --threads 4
# 2) threshold sweeps: 300 val images (30/class), calibrated on 100 *train* images;
#    LM: 32x512 test tokens, calibrated on 8x512 *train* tokens
$SP sweep --model mobilenet_v2 mobilenet_v3_large resnet50 ssdlite320_mobilenet_v3_large \
  --eval-per-class 30 --calib-per-class 10 --threads 2
$SP sweep --model qwen2.5-0.5b --lm-eval-windows 32 --lm-calib-windows 8 --threads 2
$SP sweep --model vit_b_16 --eval-per-class 30 --calib-per-class 10 --threads 2
# 3) figures + markdown report
$SP report
