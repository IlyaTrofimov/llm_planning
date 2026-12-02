# LLM Planning with QK Attention Scores

Predict the correctness of LLM-generated reasoning samples using Query-Key (QK) attention scores from transformer models. Generate N candidate solutions, extract attention-based features, and use XGBoost to select the most likely correct answer.

## Quick Start

### Docker (Recommended)

```bash
# Build and start in background
bash docker_build.sh --detached

# Server runs on http://localhost:8891
```

### Local Installation

```bash
# Install dependencies
pip install flask transformers accelerate xgboost scikit-learn numpy math_verify torchvision

# Start server
python server.py \
    --model Qwen/Qwen3-8B \
    --classifier Qwen-Qwen3-8B_all_xgb.pickle \
    --port 8891 \
    --device cuda
```

## Usage

### Web Interface

Open http://localhost:8891 in your browser to access the interactive UI.

### OpenAI-Compatible API

```bash
# List models
curl http://localhost:8891/v1/models

# Generate answer with correctness prediction
curl http://localhost:8891/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "Qwen/Qwen3-8B",
    "messages": [{"role": "user", "content": "Your math problem here"}],
    "n": 8
  }'
```

The API generates N samples internally, scores them with the QK classifier, and returns the best answer with correctness probability in the `system_fingerprint` field.

### CLI Inference

```bash
python predict_correctness.py \
    --prompt "Your math problem here" \
    --model Qwen/Qwen3-8B \
    --classifier Qwen-Qwen3-8B_all_xgb.pickle \
    --num-samples 8
```

## How It Works

1. **Generation**: Sample N solutions from the LLM
2. **Feature Extraction**: For each sample, compute:
   - Log length of generated text
   - Answer frequency (how many samples produced the same `\boxed{}` answer)
   - QK attention scores from all (layer, head) pairs
3. **Classification**: XGBoost predicts correctness probability for each sample
4. **Selection**: Return the sample with highest predicted probability

### QK Attention Scores

The system hooks into the transformer's attention mechanism to capture Query-Key dot products. For each sample, it extracts scores for the last query token against the last problem token across all layers and heads. These scores capture how well the model's attention focuses on relevant problem information when generating the final answer.

## Supported Models

| Model | Layers | Heads | Classifier |
|-------|--------|-------|------------|
| Qwen/Qwen3-8B | 36 | 32 | `Qwen-Qwen3-8B_all_xgb.pickle` |
| Qwen/Qwen3-14B | 40 | 40 | `Qwen-Qwen3-14B_all_xgb.pickle` |
| deepseek-ai/DeepSeek-R1-Distill-Qwen-7B | 28 | 28 | `deepseek-ai-DeepSeek-R1-Distill-Qwen-7B_all_xgb.pickle` |
| deepseek-ai/DeepSeek-R1-Distill-Qwen-14B | 48 | 40 | `deepseek-ai-DeepSeek-R1-Distill-Qwen-14B_all_xgb.pickle` |
| openai/gpt-oss-20b | 24 | 64 | `openai-gpt-oss-20b_all_xgb.pickle` |

## Training Your Own Classifier

### 1. Collect Training Data

```bash
# Generate trajectories and collect QK scores
python collect_training_data.py \
    --model Qwen/Qwen3-8B \
    --dataset AIME_2025 \
    --num-samples 8
```

Available datasets: `MATH500`, `AIME_2025`, `AIME_2026`, `HMMT_FEB_2026`, `gpqa_diamond`

### 2. Train Classifier

```bash
# Train on all datasets combined
python accuracy_analysis.py --all-datasets

# Or train per-dataset
python accuracy_analysis.py

# Fast mode for testing (50 estimators)
python accuracy_analysis.py --fast

# Use XGBRanker instead of XGBClassifier
python accuracy_analysis.py --rank
```

Output: `Qwen-Qwen3-8B_all_xgb.pickle` (contains StandardScaler + XGBClassifier)

## Docker Configuration

### GPU Selection

Edit `docker-compose.yml` to target a specific GPU:

```yaml
environment:
  - NVIDIA_VISIBLE_DEVICES=6  # Change to your GPU index
deploy:
  resources:
    reservations:
      devices:
        - driver: nvidia
          device_ids: ['6']  # Must match NVIDIA_VISIBLE_DEVICES
          capabilities: [gpu]
```

### Model Storage

Models are cached in `./models/huggingface` (mounted from `~/.cache/huggingface`).

## Project Structure

```
llm_planning/
├── server.py                    # Flask web server (UI + OpenAI API)
├── predict_correctness.py       # CLI inference script
├── collect_training_data.py     # Trajectory generation + QK collection
├── accuracy_analysis.py         # XGBoost training and cross-validation
├── *_all_xgb.pickle             # Trained classifiers
├── SC_QK/                       # QK attention utilities
│   ├── qk_utils/                # Core QK computation
│   ├── data/                    # Dataset CSVs
│   └── outputs/                 # Generated trajectories
├── Dockerfile                   # PyTorch + CUDA base image
└── docker-compose.yml           # GPU deployment config
```

## Requirements

- Python 3.10+
- PyTorch 2.6.0+ with CUDA
- NVIDIA GPU with 16GB+ VRAM (for 8B models)
- Docker (optional, recommended)

## Testing

```bash
# Test OpenAI endpoint
bash test_openai_endpoint.sh

# Test CLI prediction
bash test_predict.sh

# Test server launch
bash test_server.sh
```

## API Key Protection (Optional)

Require API key for `/v1/` endpoints:

```bash
python server.py \
    --model Qwen/Qwen3-8B \
    --classifier Qwen-Qwen3-8B_all_xgb.pickle \
    --api-key YOUR_SECRET_KEY
```

Then include in requests:

```bash
curl http://localhost:8891/v1/chat/completions \
  -H "Authorization: Bearer YOUR_SECRET_KEY" \
  -H "Content-Type: application/json" \
  -d '...'
```

## Troubleshooting

### CUDA Out of Memory

- Reduce `--num-samples` (default: 8)
- Use a smaller model (8B instead of 14B)
- Ensure no other processes are using the GPU (`nvidia-smi`)

### Model Loading Fails

- Check GPU memory: `nvidia-smi`
- Verify CUDA compatibility: PyTorch 2.6.0 requires CUDA 12.4+
- Ensure model files are downloaded: `huggingface-cli download Qwen/Qwen3-8B`

### Docker GPU Access

- Verify NVIDIA Container Toolkit is installed
- Check `docker-compose.yml` GPU configuration
- View logs: `docker compose logs -f`

## Citation

This project implements the QK attention scoring method for LLM output selection. For technical details on the approach, see the project documentation.

## License

[Add your license here]
