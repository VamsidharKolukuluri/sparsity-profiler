#!/usr/bin/env bash
# Reproduces every number in the README (CPU, 4 threads; ~1-1.5 h on an M3 Pro).
set -euo pipefail
SP="uv run sparsity-profiler"
VISION="mobilenet_v2 mobilenet_v3_large resnet50 ssdlite320_mobilenet_v3_large vit_b_16"
# 1) operator-level profiling: 500 Imagenette val images (50/class), 32x512 WikiText-2 tokens
$SP profile --model $VISION --eval-per-class 50
$SP profile --model qwen2.5-0.5b --lm-eval-windows 32
# 2) threshold sweeps: 300 val images (30/class), calibrated on 100 train images
$SP sweep --model mobilenet_v2 mobilenet_v3_large resnet50 ssdlite320_mobilenet_v3_large \
  --eval-per-class 30 --calib-per-class 10
$SP sweep --model qwen2.5-0.5b --lm-eval-windows 32 --lm-calib-windows 8
$SP sweep --model vit_b_16 --eval-per-class 30 --calib-per-class 10
# 3) figures + markdown report
$SP report
