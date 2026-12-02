#!/bin/bash
# Test script for the OpenAI-compatible /v1/chat/completions endpoint
#
# Start the server first:
#   CUDA_VISIBLE_DEVICES=3 python3 server.py \
#       --model Qwen/Qwen3-8B \
#       --classifier Qwen-Qwen3-8B_all_xgb.pickle \
#       --port 8891 --device cuda \
#       [--api-key YOUR_SECRET_KEY]
#
# Then run this script:
#   bash test_openai_endpoint.sh [port] [api_key]

PORT="${1:-8891}"
API_KEY="${2:-}"
HOST="http://localhost:${PORT}"

# Build auth header if API key is provided
AUTH_HEADER=""
if [ -n "$API_KEY" ]; then
    AUTH_HEADER="-H \"Authorization: Bearer ${API_KEY}\""
fi

echo "=== Test 1: GET /v1/models ==="
if [ -n "$API_KEY" ]; then
    curl -s "${HOST}/v1/models" -H "Authorization: Bearer ${API_KEY}" | python3 -m json.tool
else
    curl -s "${HOST}/v1/models" | python3 -m json.tool
fi
echo ""

echo "=== Test 2: POST /v1/chat/completions (default n=8) ==="
if [ -n "$API_KEY" ]; then
    curl -s "${HOST}/v1/chat/completions" \
        -H "Content-Type: application/json" \
        -H "Authorization: Bearer ${API_KEY}" \
        -d '{
            "model": "Qwen/Qwen3-8B",
            "messages": [
                {"role": "user", "content": "Find the remainder when 1*2 + 2*3 + ... + 99*100 is divided by 1000."}
            ],
            "n": 4,
            "max_tokens": 2048,
            "temperature": 0.8
        }' | python3 -m json.tool
else
    curl -s "${HOST}/v1/chat/completions" \
        -H "Content-Type: application/json" \
        -d '{
            "model": "Qwen/Qwen3-8B",
            "messages": [
                {"role": "user", "content": "Find the remainder when 1*2 + 2*3 + ... + 99*100 is divided by 1000."}
            ],
            "n": 4,
            "max_tokens": 2048,
            "temperature": 0.8
        }' | python3 -m json.tool
fi
echo ""

echo "=== Test 3: POST /v1/chat/completions with system+user messages ==="
if [ -n "$API_KEY" ]; then
    curl -s "${HOST}/v1/chat/completions" \
        -H "Content-Type: application/json" \
        -H "Authorization: Bearer ${API_KEY}" \
        -d '{
            "messages": [
                {"role": "system", "content": "You are a helpful math tutor."},
                {"role": "user", "content": "What is 2+2?"}
            ],
            "n": 2,
            "temperature": 0.6
        }' | python3 -m json.tool
else
    curl -s "${HOST}/v1/chat/completions" \
        -H "Content-Type: application/json" \
        -d '{
            "messages": [
                {"role": "system", "content": "You are a helpful math tutor."},
                {"role": "user", "content": "What is 2+2?"}
            ],
            "n": 2,
            "temperature": 0.6
        }' | python3 -m json.tool
fi
echo ""

echo "=== Test 4: Error case — empty messages ==="
if [ -n "$API_KEY" ]; then
    curl -s "${HOST}/v1/chat/completions" \
        -H "Content-Type: application/json" \
        -H "Authorization: Bearer ${API_KEY}" \
        -d '{"messages": []}' | python3 -m json.tool
else
    curl -s "${HOST}/v1/chat/completions" \
        -H "Content-Type: application/json" \
        -d '{"messages": []}' | python3 -m json.tool
fi
echo ""

echo "Done."
