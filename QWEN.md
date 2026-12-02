# QWEN.md — LLM Planning Project

## Project Overview

This project uses **QK (Query-Key) attention scores** from transformer models to predict the correctness of generated reasoning samples for competition math problems. The core idea: generate N candidate solutions from an LLM, extract attention-based features, and use an XGBoost classifier to select the most likely correct answer.

The system provides:
- **Training pipeline** — generate trajectories (vLLM), collect QK attention scores, train XGBoost classifiers
- **Inference CLI** — `predict_correctness.py` for single-problem prediction
- **Web server** — Flask app with a browser UI and an OpenAI-compatible `/v1/chat/completions` endpoint

## Architecture

```
┌─────────────────────────────────────────────────────────────┐
│  collect_training_data.py                                    │
│  Step 1: vLLM generates N trajectories per problem           │
│  Step 2: QK hooks extract attention scores per (layer,head) │
│  Output: JSONL trajectories + QK JSON scores                 │
├─────────────────────────────────────────────────────────────┤
│  accuracy_analysis.py                                        │
│  Loads QK data, builds feature matrix (QK scores + len/freq)│
│  Trains XGBClassifier / XGBRanker with GroupKFold CV         │
│  Output: pickled (StandardScaler, classifier) per model      │
├─────────────────────────────────────────────────────────────┤
│  server.py / predict_correctness.py                          │
│  Runtime: load model + classifier, generate samples,         │
│  compute QK features, predict correctness, return best answer│
└─────────────────────────────────────────────────────────────┘
```

### Feature Vector (per sample)

Each sample's feature vector is: `[log_length, answer_frequency, qk_scores...]`

- `log_length` — log of generated text length
- `answer_frequency` — how many samples produced the same `\boxed{}` answer
- `qk_scores` — QK dot-product scores for spec `Q:last_token × K:problem_last` across all (layer, head) pairs

### Supported Models

| Model Key | Layers | Heads | Classifier File |
|---|---|---|---|
| `Qwen-Qwen3-8B` | 36 | 32 | `Qwen-Qwen3-8B_all_xgb.pickle` |
| `Qwen-Qwen3-14B` | 40 | 40 | `Qwen-Qwen3-14B_all_xgb.pickle` |
| `deepseek-ai-DeepSeek-R1-Distill-Qwen-7B` | 28 | 28 | `deepseek-ai-DeepSeek-R1-Distill-Qwen-7B_all_xgb.pickle` |
| `deepseek-ai-DeepSeek-R1-Distill-Qwen-14B` | 48 | 40 | `deepseek-ai-DeepSeek-R1-Distill-Qwen-14B_all_xgb.pickle` |
| `openai-gpt-oss-20b` | 24 | 64 | `openai-gpt-oss-20b_all_xgb.pickle` |

### Supported Datasets

| Dataset | Problems | CSV File |
|---|---|---|
| `MATH500` | 500 | `SC_QK/data/math500.csv` |
| `AIME_2025` | 30 | `SC_QK/data/AIME2025.csv` |
| `AIME_2026` | 30 | `SC_QK/data/aime_2026.csv` |
| `HMMT_FEB_2026` | 33 | `SC_QK/data/hmmt_feb_2026.csv` |
| `gpqa_diamond` | 198 | `SC_QK/data/gpqa_diamond.csv` |

## Directory Structure

```
llm_planning/
├── server.py                    # Flask web server (UI + OpenAI API)
├── predict_correctness.py       # CLI inference script
├── collect_training_data.py     # Trajectory generation + QK collection pipeline
├── accuracy_analysis.py         # XGBoost training and cross-validation
├── *_all_xgb.pickle             # Trained classifiers (StandardScaler + XGB)
├── xgb_all_results.pickle       # CV results summary
├── SC_QK/                       # QK attention score utilities
│   ├── qk_utils/                # Core QK computation (hooks, tokenization, metrics)
│   ├── scorers/                 # Scorer registry
│   ├── logits_utils/            # Logit-based utilities
│   ├── data/                    # Dataset CSVs (problem, answer)
│   └── outputs/                 # Generated JSONL trajectories and QK JSON files
├── Dockerfile                   # PyTorch + CUDA base image
├── docker-compose.yml           # Single-service GPU deployment
├── docker_build.sh              # Docker build/run helper
├── test_server.sh               # Manual server launch script
├── test_predict.sh              # Manual CLI inference test
└── test_openai_endpoint.sh      # curl tests for /v1/ endpoints
```

## Building and Running

### Prerequisites

- Python 3.10+ with PyTorch (CUDA recommended)
- Dependencies: `flask`, `transformers`, `accelerate`, `xgboost`, `scikit-learn`, `numpy`, `math_verify`, `vllm` (for data collection)

### Docker (recommended)

```bash
# Build and start (foreground)
bash docker_build.sh

# Build and start (background)
bash docker_build.sh --detached

# Force rebuild
bash docker_build.sh --rebuild
```

The server runs on port **8891** by default.

### Local (no Docker)

```bash
# Start the web server
CUDA_VISIBLE_DEVICES=0 python server.py \
    --model Qwen/Qwen3-8B \
    --classifier Qwen-Qwen3-8B_all_xgb.pickle \
    --port 8891 \
    --device cuda

# Optional: require API key for /v1/ endpoints
    --api-key YOUR_SECRET_KEY

# CLI inference
python predict_correctness.py \
    --prompt "Your math problem here" \
    --model Qwen/Qwen3-8B \
    --classifier Qwen-Qwen3-8B_all_xgb.pickle \
    --num-samples 8
```

### Data Collection Pipeline

```bash
# Full pipeline: generate trajectories + collect QK scores
python collect_training_data.py \
    --model Qwen-Qwen3-8B \
    --dataset AIME_2025 \
    --num-samples 8

# Skip generation (reuse existing JSONL), only collect QK
python collect_training_data.py \
    --model Qwen-Qwen3-8B \
    --dataset AIME_2025 \
    --skip-generation

# Train XGBoost classifier (all datasets combined)
python accuracy_analysis.py --all-datasets

# Train per-dataset classifiers
python accuracy_analysis.py

# Fast mode (50 estimators for quick testing)
python accuracy_analysis.py --fast

# Use XGBRanker instead of XGBClassifier
python accuracy_analysis.py --rank
```

### Testing

```bash
# Test the OpenAI-compatible endpoint
bash test_openai_endpoint.sh [port] [api_key]

# Test CLI prediction
bash test_predict.sh

# Test server launch
bash test_server.sh
```

## API Endpoints

### Web UI
- `GET/POST /` — Interactive browser interface

### OpenAI-Compatible API
- `GET /v1/models` — List available models
- `POST /v1/chat/completions` — Generate best answer

The `/v1/chat/completions` endpoint generates N internal samples, scores them with the QK classifier, and returns only the single best answer. The `n` parameter controls how many samples to draw (default: 8). Response includes a `system_fingerprint` field with the correctness probability.

## Key Design Decisions

- **Single model instance** — The same transformer model serves both generation and QK hook computation (forward passes with registered hooks on `q_proj`/`k_proj`)
- **GroupKFold CV** — Cross-validation groups by problem (not sample) to avoid data leakage between train/test splits
- **Answer extraction** — Answers are parsed from `\boxed{...}` markers; the last boxed answer in a trajectory is used
- **Answer verification** — Uses `math_verify` library for symbolic math comparison against gold answers
- **Classifier pickles** — Each pickle contains a tuple of `(StandardScaler, XGBClassifier)` trained on all datasets combined
