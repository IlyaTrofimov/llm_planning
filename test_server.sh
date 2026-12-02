#!/bin/bash
# Test script for the web server

cd "$(dirname "$0")"

CUDA_VISIBLE_DEVICES=3 python3 server.py \
    --model Qwen/Qwen3-8B \
    --classifier Qwen-Qwen3-8B_all_xgb.pickle \
    --port 8891 \
    --device cuda
