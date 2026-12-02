"""
Combined pipeline: generate trajectories (vLLM) + collect QK attention scores.

Usage:
    python collect_training_data.py --model Qwen-Qwen3-8B --dataset AIME_2025
    python collect_training_data.py --model Qwen-Qwen3-8B --dataset AIME_2025 --num-samples 16
    python collect_training_data.py --model Qwen-Qwen3-8B --dataset AIME_2025 --skip-generation  # QK only, reuse existing JSONL

Outputs (in SC_QK/outputs/):
    {dataset}-{model_key}.jsonl   — trajectories with boxed answers
    qk_{dataset}-{model_key}.json — per-(layer, head) QK dot-product scores
"""

import argparse
import csv
import gc
import json
import os
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import torch
from tqdm import tqdm

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
SCRIPT_DIR = Path(__file__).resolve().parent
SC_QK_DIR = SCRIPT_DIR / "SC_QK"
DATA_DIR = SC_QK_DIR / "data"
OUTPUT_DIR = SC_QK_DIR / "outputs"

# Ensure qk_utils / logits_utils / scorers are importable
sys.path.insert(0, str(SC_QK_DIR))

os.environ["REQUESTS_CA_BUNDLE"] = "/etc/ssl/certs/ca-certificates.crt"
os.environ["SSL_CERT_FILE"] = "/etc/ssl/certs/ca-certificates.crt"

csv.field_size_limit(sys.maxsize)

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
MODELS_CONFIG = {
    "Qwen-Qwen3-8B": (36, 32),
    "Qwen-Qwen3-14B": (40, 40),
    "deepseek-ai-DeepSeek-R1-Distill-Qwen-7B": (28, 28),
    "deepseek-ai-DeepSeek-R1-Distill-Qwen-14B": (48, 40),
    "openai-gpt-oss-20b": (24, 64),
}

DATASET_CSV = {
    "MATH500": "math500.csv",
    "AIME_2025": "AIME2025.csv",
    "AIME_2026": "aime_2026.csv",
    "HMMT_FEB_2026": "hmmt_feb_2026.csv",
    "gpqa_diamond": "gpqa_diamond.csv",
}


def model_key_to_hf(key: str) -> str:
    """Convert model key (e.g. 'Qwen-Qwen3-8B') to HF model id ('Qwen/Qwen3-8B')."""
    return key.replace("-", "/", 1)


# ---------------------------------------------------------------------------
# Step 1: vLLM generation (from run_vllm_retry_forqk.py)
# ---------------------------------------------------------------------------
def build_prompt(problem: str, tokenizer) -> str:
    messages = [
        {
            "role": "system",
            "content": (
                "You are an expert competition mathematician. "
                "Solve the problem step by step. "
                "Then output only the final result as \\boxed{{}}. "
                "Do not include any other text."
            ),
        },
        {"role": "user", "content": problem},
    ]
    return tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )


def extract_boxed_answer(text: str) -> str:
    matches = re.findall(r"(?:boxed{)(.*)(?:})", text)
    return matches[-1] if matches else ""


def sample_trajectories_with_retry(
    llm,
    prompt: str,
    num_samples: int,
    temperature: float,
    top_p: float,
    max_tokens: int,
    max_extra_attempts: int = 3,
) -> tuple:
    from vllm import SamplingParams

    trajectories: List[Dict[str, Any]] = []
    valid_answers: List[str] = []
    remaining_needed = num_samples
    attempts = 0
    global_sample_index = 0

    while remaining_needed > 0 and attempts <= max_extra_attempts:
        attempts += 1
        sampling_params = SamplingParams(
            temperature=temperature,
            top_p=top_p,
            max_tokens=max_tokens,
            n=num_samples,
            stop=None,
        )
        outputs = llm.generate([prompt], sampling_params)
        output = outputs[0]

        for out in output.outputs:
            text = out.text
            parsed = extract_boxed_answer(text)
            has_boxed = bool(parsed)
            if has_boxed:
                trajectories.append({
                    "sample_index": global_sample_index,
                    "attempt_index": attempts,
                    "raw_text": text,
                    "parsed_answer": parsed,
                    "has_boxed": has_boxed,
                })
                global_sample_index += 1
                valid_answers.append(parsed)
                remaining_needed -= 1
                if remaining_needed == 0:
                    break

    return trajectories, valid_answers


def run_generation(
    csv_path: str,
    output_path: str,
    model_name: str,
    num_samples: int,
    temperature: float,
    top_p: float,
    max_tokens: int,
    tensor_parallel_size: int,
    max_model_len: int,
    gpu_memory_utilization: float,
    max_num_seqs: int,
    max_extra_attempts: int,
    limit: Optional[int],
) -> None:
    from transformers import AutoTokenizer
    from vllm import LLM

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    llm = LLM(
        model=model_name,
        tensor_parallel_size=tensor_parallel_size,
        max_model_len=max_model_len,
        gpu_memory_utilization=gpu_memory_utilization,
        max_num_seqs=max_num_seqs,
    )

    problems: List[Dict[str, Any]] = []
    with open(csv_path, "r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        if "problem" not in reader.fieldnames or "answer" not in reader.fieldnames:
            raise ValueError("CSV must contain 'problem' and 'answer' columns.")
        for row in reader:
            problems.append({"problem": row["problem"], "gold_answer": row["answer"]})
            if limit is not None and len(problems) >= limit:
                break

    print(f"[generation] Loaded {len(problems)} problems from {csv_path}")

    out_f = open(output_path, "w", encoding="utf-8")
    for idx, item in enumerate(problems):
        print(f"\n=== Problem {idx + 1}/{len(problems)} ===")
        prompt = build_prompt(item["problem"], tokenizer)

        trajectories, valid_answers = sample_trajectories_with_retry(
            llm=llm,
            prompt=prompt,
            num_samples=num_samples,
            temperature=temperature,
            top_p=top_p,
            max_tokens=max_tokens,
            max_extra_attempts=max_extra_attempts,
        )

        record = {
            "problem_index": idx,
            "problem": item["problem"],
            "gold_answer": item["gold_answer"],
            "requested_num_samples": num_samples,
            "num_valid_samples": len(valid_answers),
            "valid_answers": valid_answers,
            "trajectories": trajectories,
        }
        out_f.write(json.dumps(record, ensure_ascii=False) + "\n")
        out_f.flush()

    out_f.close()
    print(f"[generation] Wrote {output_path}")

    # Free vLLM memory before QK collection
    del llm, tokenizer
    gc.collect()
    torch.cuda.empty_cache()


# ---------------------------------------------------------------------------
# Step 2: QK attention score collection (from collect_qk_stats.py)
# ---------------------------------------------------------------------------
SPAN_ALIASES = {"problem_span", "think_span", "post_think_span"}


def build_specs_for_math_prompt():
    from qk_utils.qk_metrics import QKSpec, SpanFilter

    base_specs = [
        QKSpec(q_alias="last_token", k_alias="problem_last", mode="token"),
    ]
    newline_filter = SpanFilter(kind="char_eq", value="\n\n")
    newline_specs = []
    for spec in base_specs:
        if spec.mode != "span":
            continue
        q_filter = newline_filter if spec.q_alias in SPAN_ALIASES else None
        k_filter = newline_filter if spec.k_alias in SPAN_ALIASES else None
        if q_filter is None and k_filter is None:
            continue
        newline_specs.append(
            QKSpec(
                q_alias=spec.q_alias,
                k_alias=spec.k_alias,
                mode="span",
                q_filter=q_filter,
                k_filter=k_filter,
            )
        )
    return base_specs + newline_specs


def process_generation_qk(hooks_model, tokenizer, device, problem, output_text, qk_config, specs):
    from qk_utils.tokenization_gpt_utils import special_tokenize
    from qk_utils.qk_metrics import derive_qk_scores

    toks = special_tokenize(
        tokenizer=tokenizer, problem=problem, output_text=output_text, device=device
    )
    with torch.no_grad():
        _, captured = hooks_model(toks.inputs)

    per_spec_scores = derive_qk_scores(
        hook_outputs=captured,
        token_positions=toks,
        qk_config=qk_config,
        specs=specs,
    )
    del toks, captured
    return per_spec_scores


def run_qk_collection(
    jsonl_path: str,
    qk_json_path: str,
    model_name: str,
    device: str,
) -> None:
    from transformers import AutoTokenizer
    from qk_utils.qk_hooks_model import QKHooksModel, get_qk_config
    from qk_utils.qk_metrics import spec_base_name

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    device_t = torch.device(device)

    tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True)
    hooks_model = QKHooksModel(model_name, device)
    model_config = hooks_model.pretrained.model.config
    qk_config = get_qk_config(model_config)
    specs = build_specs_for_math_prompt()

    # Load JSONL
    data = []
    with open(jsonl_path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                data.append(json.loads(line))
    n_rows = len(data)
    print(f"[qk] Loaded {n_rows} rows from {jsonl_path}")

    L = qk_config["L"]
    H = qk_config["H"]

    scores_dict: Dict[str, Dict[str, List[List[float]]]] = {}
    for spec in specs:
        base_name = spec_base_name(spec)
        scores_dict[base_name] = {}
        for l in range(L):
            for h in range(H):
                scores_dict[base_name][f"{l}_{h}"] = []

    for ridx in tqdm(range(n_rows), desc="[qk] Processing rows"):
        example = data[ridx]
        problem = example["problem"]
        generations = [
            t["raw_text"] for t in example["trajectories"] if t.get("has_boxed")
        ]

        if not generations:
            for base_name in scores_dict:
                for lh in scores_dict[base_name]:
                    scores_dict[base_name][lh].append([])
            continue

        row_values = {
            bn: {f"{l}_{h}": [] for l in range(L) for h in range(H)}
            for bn in scores_dict
        }

        for gen_text in generations:
            spec_scores = process_generation_qk(
                hooks_model=hooks_model,
                tokenizer=tokenizer,
                device=device_t,
                problem=problem,
                output_text=str(gen_text),
                qk_config=qk_config,
                specs=specs,
            )
            for bn, arr in spec_scores.items():
                for l in range(L):
                    for h in range(H):
                        row_values[bn][f"{l}_{h}"].append(float(arr[l, h]))
            del spec_scores
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        for bn in scores_dict:
            for lh in scores_dict[bn]:
                scores_dict[bn][lh].append(row_values[bn][lh])

    # Validate row counts
    for bn, layer_head_dict in scores_dict.items():
        for lh, rows in layer_head_dict.items():
            if len(rows) != n_rows:
                raise RuntimeError(f"{bn}[{lh}] has {len(rows)} rows, expected {n_rows}")

    with open(qk_json_path, "w", encoding="utf-8") as f:
        json.dump(scores_dict, f)
    print(f"[qk] Saved QK scores to {qk_json_path}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(
        description="Generate trajectories + collect QK attention scores for XGB training."
    )
    parser.add_argument("--model", required=True, choices=list(MODELS_CONFIG.keys()),
                        help="Model key, e.g. Qwen-Qwen3-8B")
    parser.add_argument("--dataset", required=True, choices=list(DATASET_CSV.keys()),
                        help="Dataset name, e.g. AIME_2025")

    # Generation args
    parser.add_argument("--num-samples", type=int, default=8)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--max-tokens", type=int, default=4096)
    parser.add_argument("--max-extra-attempts", type=int, default=5)
    parser.add_argument("--limit", type=int, default=None,
                        help="Process only first N problems (for testing)")

    # vLLM resource args
    parser.add_argument("--tensor-parallel-size", type=int, default=2)
    parser.add_argument("--max-model-len", type=int, default=32768)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.6)
    parser.add_argument("--max-num-seqs", type=int, default=4)

    # QK collection args
    parser.add_argument("--device", type=str, default="cuda")

    # Skip flags
    parser.add_argument("--skip-generation", action="store_true",
                        help="Skip vLLM generation, reuse existing JSONL")
    parser.add_argument("--skip-qk", action="store_true",
                        help="Skip QK collection, only generate trajectories")

    args = parser.parse_args()

    # Resolve paths
    hf_model_id = model_key_to_hf(args.model)
    csv_filename = DATASET_CSV[args.dataset]
    csv_path = DATA_DIR / csv_filename

    if not csv_path.exists():
        print(f"ERROR: CSV not found: {csv_path}")
        print("Restore data files with: git checkout HEAD -- SC_QK/data")
        sys.exit(1)

    jsonl_path = OUTPUT_DIR / f"{args.dataset}-{args.model}.jsonl"
    qk_path = OUTPUT_DIR / f"qk_{args.dataset}-{args.model}.json"

    print(f"Model:    {args.model} → {hf_model_id}")
    print(f"Dataset:  {args.dataset} → {csv_path}")
    print(f"JSONL:    {jsonl_path}")
    print(f"QK JSON:  {qk_path}")
    print()

    # Step 1: Generation
    if not args.skip_generation:
        print("=" * 60)
        print("STEP 1: Generating trajectories with vLLM")
        print("=" * 60)
        run_generation(
            csv_path=str(csv_path),
            output_path=str(jsonl_path),
            model_name=hf_model_id,
            num_samples=args.num_samples,
            temperature=args.temperature,
            top_p=args.top_p,
            max_tokens=args.max_tokens,
            tensor_parallel_size=args.tensor_parallel_size,
            max_model_len=args.max_model_len,
            gpu_memory_utilization=args.gpu_memory_utilization,
            max_num_seqs=args.max_num_seqs,
            max_extra_attempts=args.max_extra_attempts,
            limit=args.limit,
        )
    else:
        if not jsonl_path.exists():
            print(f"ERROR: --skip-generation but JSONL not found: {jsonl_path}")
            sys.exit(1)
        print(f"[skip-generation] Reusing existing {jsonl_path}")

    # Step 2: QK collection
    if not args.skip_qk:
        print()
        print("=" * 60)
        print("STEP 2: Collecting QK attention scores")
        print("=" * 60)
        run_qk_collection(
            jsonl_path=str(jsonl_path),
            qk_json_path=str(qk_path),
            model_name=hf_model_id,
            device=args.device,
        )
    else:
        print(f"[skip-qk] Skipping QK collection")

    print()
    print("Done. Output files:")
    print(f"  {jsonl_path}")
    if not args.skip_qk:
        print(f"  {qk_path}")


if __name__ == "__main__":
    main()
