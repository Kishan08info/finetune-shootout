"""Evaluate one shootout arm (or the untouched base model).

Metrics, all on the held-out eval set (data/eval.jsonl) and completion
prompts (data/prompts.jsonl) — never on training sentences:
  - eval perplexity: exp(mean per-token loss over eval sentences)
  - completion accuracy: greedy generation (max 10 new tokens) from each
    prompt; correct if the expected value appears in the generated text
    (case-insensitive). A correct completion means the model learned the
    fact well enough to reproduce its value from a phrasing it never saw
    in training.

Usage:
  python src/evaluate.py --method base     # untouched distilgpt2
  python src/evaluate.py --method full --checkpoint checkpoints/full
  python src/evaluate.py --method lora --checkpoint checkpoints/lora
  python src/evaluate.py --method qlora --checkpoint checkpoints/qlora

Writes <checkpoint>/eval.json (or results/base_eval.json for the base).
"""
import os

os.environ["NO_PROXY"] = "localhost,127.0.0.1"
os.environ["no_proxy"] = "localhost,127.0.0.1"
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import argparse
import json
import math
import time
from pathlib import Path

import torch
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
)

ROOT = Path(__file__).resolve().parent.parent
BASE_MODEL = "distilgpt2"
MAX_NEW_TOKENS = 10


def load_model(method, checkpoint):
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
    tokenizer.pad_token = tokenizer.eos_token
    if method == "base":
        model = AutoModelForCausalLM.from_pretrained(BASE_MODEL, torch_dtype=torch.float32)
        return model, tokenizer
    if method == "full":
        model = AutoModelForCausalLM.from_pretrained(checkpoint, torch_dtype=torch.float32)
        return model, tokenizer
    # lora / qlora: base + adapter
    from peft import PeftModel

    if method == "qlora":
        bnb = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float32,
        )
        base = AutoModelForCausalLM.from_pretrained(BASE_MODEL, quantization_config=bnb)
    else:
        base = AutoModelForCausalLM.from_pretrained(BASE_MODEL, torch_dtype=torch.float32)
    model = PeftModel.from_pretrained(base, checkpoint)
    return model, tokenizer


def eval_perplexity(model, tokenizer, rows):
    model.eval()
    total_loss, total_tokens = 0.0, 0
    with torch.no_grad():
        for row in rows:
            ids = tokenizer(row["text"], return_tensors="pt").input_ids
            out = model(input_ids=ids, labels=ids)
            n = ids.shape[1]
            total_loss += out.loss.item() * n
            total_tokens += n
    mean_loss = total_loss / total_tokens
    return math.exp(mean_loss), mean_loss


def eval_completions(model, tokenizer, prompts):
    model.eval()
    correct, details = 0, []
    with torch.no_grad():
        for p in prompts:
            ids = tokenizer(p["prompt"], return_tensors="pt").input_ids
            out = model.generate(
                ids, max_new_tokens=MAX_NEW_TOKENS, do_sample=False,
                pad_token_id=tokenizer.eos_token_id,
            )
            gen = tokenizer.decode(out[0][ids.shape[1]:], skip_special_tokens=True)
            ok = p["expected"].lower() in gen.lower()
            correct += int(ok)
            details.append({
                "fact_id": p["fact_id"], "prompt": p["prompt"],
                "expected": p["expected"], "generated": gen.strip(), "correct": ok,
            })
    return correct / len(prompts), correct, details


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", choices=["base", "full", "lora", "qlora"], required=True)
    ap.add_argument("--checkpoint", default=None)
    args = ap.parse_args()
    if args.method != "base" and not args.checkpoint:
        ap.error("--checkpoint is required unless --method base")

    torch.manual_seed(42)
    torch.set_num_threads(4)
    t0 = time.time()

    model, tokenizer = load_model(args.method, args.checkpoint)
    eval_rows = [json.loads(l) for l in (ROOT / "data" / "eval.jsonl").read_text().splitlines()]
    prompts = [json.loads(l) for l in (ROOT / "data" / "prompts.jsonl").read_text().splitlines()]

    ppl, mean_loss = eval_perplexity(model, tokenizer, eval_rows)
    acc, n_correct, details = eval_completions(model, tokenizer, prompts)

    result = {
        "method": args.method,
        "eval_sentences": len(eval_rows),
        "eval_prompts": len(prompts),
        "eval_mean_loss": round(mean_loss, 4),
        "eval_perplexity": round(ppl, 2),
        "completion_accuracy": round(acc, 4),
        "completion_correct": f"{n_correct}/{len(prompts)}",
        "eval_seconds": round(time.time() - t0, 1),
        "per_prompt": details,
    }
    out_dir = Path(args.checkpoint) if args.checkpoint else (ROOT / "results")
    out_name = "eval.json" if args.checkpoint else f"{args.method}_eval.json"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / out_name).write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"[{args.method}] eval perplexity {ppl:.2f} (loss {mean_loss:.4f}),"
          f" completion {n_correct}/{len(prompts)} = {acc:.3f},"
          f" {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
