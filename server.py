"""
Web server for predicting correctness of generated samples using QK attention scores.

Usage:
    python server.py --model Qwen/Qwen3-8B --classifier Qwen-Qwen3-8B_all_xgb.pickle --port 5000
"""

import argparse
import os
import sys
from collections import OrderedDict
from collections import Counter

# Add SC_QK to path
_script_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(_script_dir, 'SC_QK'))

import numpy as np
import pickle
import re
import torch
from flask import Flask, render_template, request, jsonify
from transformers import AutoTokenizer, AutoModelForCausalLM

from qk_utils.qk_hooks_model import get_qk_config
from qk_utils.tokenization_gpt_utils import special_tokenize
from qk_utils.qk_metrics import QKSpec, derive_qk_scores

os.environ["REQUESTS_CA_BUNDLE"] = "/etc/ssl/certs/ca-certificates.crt"
os.environ["SSL_CERT_FILE"] = "/etc/ssl/certs/ca-certificates.crt"

app = Flask(__name__)

# Global variables for model and classifier
tokenizer = None
model = None
classifier = None
scaler = None
qk_config = None
device = None

SYSTEM_PROMPT = (
    "You are an expert competition mathematician. "
    "Solve the problem step by step. "
    "Then output only the final result as \\boxed{{}}. "
    "Do not include any other text."
)


def extract_boxed(text: str):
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


def build_prompt(problem: str):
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


def generate_samples(prompt, num_samples, max_tokens, temperature, top_p):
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
    
    input_len = inputs["input_ids"].shape[1]
    samples = []
    for output in outputs:
        generated_tokens = output[input_len:]
        text = tokenizer.decode(generated_tokens, skip_special_tokens=True)
        samples.append(text)
    
    return samples


def compute_features(problem, samples):
    """Compute features for each sample."""
    answers = []
    for sample in samples:
        boxed = extract_boxed(sample)
        answer = boxed[-1] if boxed else "?"
        answers.append(answer)
    
    answer_counts = Counter(answers)
    
    features_list = []
    for sample, answer in zip(samples, answers):
        len_feat = np.log(len(sample))
        freq_feat = answer_counts[answer]
        
        spec = QKSpec(q_alias="last_token", k_alias="problem_last", mode="token")
        
        toks = special_tokenize(
            tokenizer=tokenizer,
            problem=problem,
            output_text=sample,
            device=device,
        )
        
        selected_out = OrderedDict()
        
        # Register hooks for this forward pass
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
        
        with torch.no_grad():
            _ = model(**toks.inputs, use_cache=False)
        
        # Remove hooks
        for hook in hooks:
            hook.remove()
        
        per_spec_scores = derive_qk_scores(
            hook_outputs=OrderedDict((k, v) for k, v in selected_out.items()),
            token_positions=toks,
            qk_config=qk_config,
            specs=[spec],
        )
        
        del toks
        
        spec_name = "K:problem_last;Q:last_token"
        qk_scores = per_spec_scores[spec_name].flatten()
        
        features = np.concatenate([[len_feat, freq_feat], qk_scores])
        features_list.append(features)
        
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    
    return answers, features_list


@app.route('/', methods=['GET', 'POST'])
def index():
    if request.method == 'POST':
        problem = request.form.get('problem', '')
        num_samples = int(request.form.get('num_samples', 8))
        max_tokens = int(request.form.get('max_tokens', 2048))
        temperature = float(request.form.get('temperature', 0.8))
        top_p = float(request.form.get('top_p', 0.95))
        
        if not problem:
            return render_template('index.html', error="Please enter a problem")
        
        try:
            # Build prompt
            prompt = build_prompt(problem)
            
            # Generate samples
            samples = generate_samples(prompt, num_samples, max_tokens, temperature, top_p)
            
            # Compute features
            answers, features_list = compute_features(problem, samples)
            
            # Predict
            X = np.vstack(features_list)
            X_scaled = scaler.transform(X)
            predictions = classifier.predict_proba(X_scaled)[:, 1]
            
            # Prepare results
            results = []
            for i, (sample, answer, pred) in enumerate(zip(samples, answers, predictions)):
                results.append({
                    'index': i + 1,
                    'answer': answer,
                    'prediction': float(pred),
                    'text': sample[:1000] + ('...' if len(sample) > 1000 else '')
                })

            # Pick the sample with the highest predicted probability
            best_idx = int(np.argmax(predictions))
            best_answer = answers[best_idx]
            best_probability = float(predictions[best_idx])

            return render_template('index.html',
                                 problem=problem,
                                 results=results,
                                 best_answer=best_answer,
                                 best_probability=best_probability,
                                 num_samples=num_samples)
        
        except Exception as e:
            return render_template('index.html', error=f"Error: {str(e)}")
    
    return render_template('index.html')


def load_model_and_classifier(model_name, classifier_path, device_str):
    """Load model and classifier."""
    global tokenizer, model, classifier, scaler, qk_config, device
    
    device = torch.device(device_str)
    
    print(f"Loading classifier from {classifier_path}")
    with open(classifier_path, 'rb') as f:
        scaler, classifier = pickle.load(f)
    
    print(f"Loading model {model_name}")
    tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True)
    
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=torch.float16 if device.type == "cuda" else torch.float32,
        device_map="auto",
        low_cpu_mem_usage=True,
    )
    model.eval()
    model.config.use_cache = False
    
    model_config = model.config
    qk_config = get_qk_config(model_config)
    
    print("Model and classifier loaded successfully")


def main():
    parser = argparse.ArgumentParser(description="Web server for correctness prediction")
    parser.add_argument("--model", type=str, required=True, help="HF model name or path")
    parser.add_argument("--classifier", type=str, required=True, help="Path to trained classifier pickle")
    parser.add_argument("--port", type=int, default=5000, help="Port to run server on")
    parser.add_argument("--host", type=str, default="0.0.0.0", help="Host to bind to")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    
    # Load model and classifier
    load_model_and_classifier(args.model, args.classifier, args.device)
    
    # Run server
    print(f"\nStarting server on {args.host}:{args.port}")
    print(f"Open http://localhost:{args.port} in your browser")
    app.run(host=args.host, port=args.port, debug=False)


if __name__ == "__main__":
    main()
