#!/bin/bash
# Test script for predict_correctness.py

cd /workspace/reasoning_docker_final

CUDA_VISIBLE_DEVICES=3 python3 predict_correctness.py \
    --prompt "Find the sum of all positive integers \$n\$ such that \$n^2 - 5n + 6 = 0\$." \
    --model Qwen/Qwen3-8B \
    --classifier Qwen-Qwen3-8B_all_xgb.pickle \
    --num-samples 4 \
    --max-tokens 2048 \
    --device cuda
