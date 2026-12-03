"""
Predict correctness of generated samples using QK attention scores and a trained classifier.

Usage:
    python predict_correctness.py --prompt "Your math problem here" --model Qwen/Qwen3-8B \
        --classifier Qwen-Qwen3-8B_all_xgb.pickle --num-samples 8
"""

import argparse
import os
import pickle
import re
import sys
from typing import List, Dict, Any

# Add SC_QK to path so qk_utils imports work from any directory
_script_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(_script_dir, 'SC_QK'))

import numpy as np
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from sklearn.preprocessing import StandardScaler

from qk_utils.qk_hooks_model import get_qk_config
from qk_utils.tokenization_gpt_utils import special_tokenize
from qk_utils.qk_metrics import QKSpec, derive_qk_scores

os.environ["REQUESTS_CA_BUNDLE"] = "/etc/ssl/certs/ca-certificates.crt"
os.environ["SSL_CERT_FILE"] = "/etc/ssl/certs/ca-certificates.crt"


SYSTEM_PROMPT = (
    "You are an expert competition mathematician. "
    "Solve the problem step by step. "
    "Then output only the final result as \\boxed{{}}. "
    "Do not include any other text."
)

CHAT_PROMPT_TEMPLATE = "{problem}\n\nSolution:\n"


def extract_boxed(text: str) -> List[str]:
    """Extract answers from \\boxed{...} markers in text."""
    results = []
    for match in re.finditer(r"\\boxed\{", text):
        start = match.end()
        depth = 1
        i = start
        while i < len(text) and depth > 0:
            if text[i] == '{':
                depth += 1
            elif text[i] == '}':
                depth -= 1
            i += 1
        if depth == 0:
            results.append(text[start:i-1])
    return results


def build_prompt(problem: str, tokenizer) -> str:
    """Build chat prompt with system message."""
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": problem},
    ]
    return tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )


def generate_samples(
    model,
    tokenizer,
    prompt: str,
    num_samples: int,
    max_tokens: int = 4096,
    temperature: float = 0.8,
    top_p: float = 0.95,
    device: str = "cuda",
    skip_special_tokens: bool = True,
) -> List[str]:
    """Generate N samples from the model."""
    inputs = tokenizer(prompt, return_tensors="pt").to(device)

    outputs = model.generate(
        **inputs,
        max_new_tokens=max_tokens,
        do_sample=True,
        temperature=temperature,
        top_p=top_p,
        num_return_sequences=num_samples,
        pad_token_id=tokenizer.eos_token_id,
    )
    
    # Decode only the generated part
    input_len = inputs["input_ids"].shape[1]
    samples = []
    for output in outputs:
        generated_tokens = output[input_len:]
        text = tokenizer.decode(generated_tokens, skip_special_tokens=skip_special_tokens)
        samples.append(text)
    
    return samples


def main():
    parser = argparse.ArgumentParser(description="Predict correctness of generated samples")
    parser.add_argument("--prompt", type=str, required=True, help="Math problem to solve")
    parser.add_argument("--model", type=str, required=True, help="HF model name or path")
    parser.add_argument("--classifier", type=str, required=True, help="Path to trained classifier pickle")
    parser.add_argument("--num-samples", type=int, default=8, help="Number of samples to generate")
    parser.add_argument("--max-tokens", type=int, default=4096, help="Max tokens to generate")
    parser.add_argument("--temperature", type=float, default=0.8, help="Sampling temperature")
    parser.add_argument("--top-p", type=float, default=0.95, help="Top-p sampling")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--skip-special-tokens", type=lambda x: x.lower() in ("true", "1", "yes"),
                        default=True, help="Strip special tokens from decoded output (default: true)")
    args = parser.parse_args()
    
    device = torch.device(args.device)
    
    # Load classifier
    print(f"Loading classifier from {args.classifier}")
    with open(args.classifier, 'rb') as f:
        ss, clf = pickle.load(f)
    
    # Load model and tokenizer
    print(f"Loading model {args.model}")
    tokenizer = AutoTokenizer.from_pretrained(args.model, use_fast=True)
    
    # Load model for both generation and QK hooks (single instance to save memory)
    from transformers import AutoModelForCausalLM
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        torch_dtype=torch.float16 if device.type == "cuda" else torch.float32,
        low_cpu_mem_usage=True,
    )
    model = model.to(device)
    model.eval()
    model.config.use_cache = False
    
    # Register hooks for QK score computation
    from collections import OrderedDict
    selected_out = OrderedDict()
    hooks = []
    
    for i in range(len(model.model.layers)):
        hooks.append(
            model.model.layers[i].self_attn.q_proj.register_forward_hook(
                lambda _module, _input, output, layer_idx=i: selected_out.update({f"query_vec_{layer_idx}": output.detach().to("cpu")})
            )
        )
        hooks.append(
            model.model.layers[i].self_attn.k_proj.register_forward_hook(
                lambda _module, _input, output, layer_idx=i: selected_out.update({f"key_vec_{layer_idx}": output.detach().to("cpu")})
            )
        )
    
    model_config = model.config
    qk_config = get_qk_config(model_config)
    
    L = qk_config["L"]
    H = qk_config["H"]
    
    # Build prompt
    prompt = build_prompt(args.prompt, tokenizer)
    
    # Generate samples
    print(f"\nGenerating {args.num_samples} samples...")
    samples = generate_samples(
        model,
        tokenizer,
        prompt,
        args.num_samples,
        max_tokens=args.max_tokens,
        temperature=args.temperature,
        top_p=args.top_p,
        device=str(device),
        skip_special_tokens=args.skip_special_tokens,
    )
    
    # Parse answers
    answers = []
    for sample in samples:
        boxed = extract_boxed(sample)
        answer = boxed[-1] if boxed else "?"
        answers.append(answer)
    
    # Compute answer frequencies
    from collections import Counter
    answer_counts = Counter(answers)
    
    # Compute features for each sample
    print("Computing QK scores and features...")
    features_list = []
    
    for i, (sample, answer) in enumerate(zip(samples, answers)):
        # Feature 1: log length
        len_feat = np.log(len(sample))
        
        # Feature 2: frequency
        freq_feat = answer_counts[answer] / len(samples)
        
        # Features 3+: QK scores (computed inline using the model with hooks)
        spec = QKSpec(q_alias="last_token", k_alias="problem_last", mode="token")
        
        toks = special_tokenize(
            tokenizer=tokenizer,
            problem=args.prompt,
            output_text=sample,
            device=device,
        )
        
        selected_out.clear()
        with torch.no_grad():
            _ = model(**toks.inputs, use_cache=False)
        
        per_spec_scores = derive_qk_scores(
            hook_outputs=OrderedDict((k, v) for k, v in selected_out.items()),
            token_positions=toks,
            qk_config=qk_config,
            specs=[spec],
        )
        
        del toks
        
        spec_name = "K:problem_last;Q:last_token"
        qk_scores = per_spec_scores[spec_name].flatten()
        
        # Concatenate: [len, freq, qk_scores...]
        features = np.concatenate([[len_feat, freq_feat], qk_scores])
        features_list.append(features)
        
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    
    X = np.vstack(features_list)
    
    # Scale and predict
    X_scaled = ss.transform(X)
    predictions = clf.predict_proba(X_scaled)[:, 1]
    
    # Print results
    print("\n" + "="*80)
    print("RESULTS")
    print("="*80)
    
    for i, (sample, answer, pred) in enumerate(zip(samples, answers, predictions)):
        print(f"\n--- Sample {i+1} ---")
        print(f"Parsed answer: {answer}")
        print(f"Predicted correctness: {pred:.4f}")
        print(f"\nFull generation:\n{sample[:500]}{'...' if len(sample) > 500 else ''}")
    
    print("\n" + "="*80)
    print(f"Summary: {len(samples)} samples generated")
    print(f"Average predicted correctness: {predictions.mean():.4f}")
    print("="*80)


if __name__ == "__main__":
    main()
