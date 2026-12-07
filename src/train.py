"""Train one arm of the fine-tune shootout.

Methods (same base model distilgpt2, same data, same epochs, same eval):
  full   -- update all ~82M parameters (AdamW)
  lora   -- freeze the base, train LoRA adapters (r=8) on c_attn + c_proj
  qlora  -- base loaded in 4-bit NF4 (bitsandbytes), train the same LoRA adapters

Usage:
  python src/train.py --method full --epochs 3 --out checkpoints/full

Writes <out>/metrics.json (losses, wall time, peak RSS, param counts) and
saves the model (full weights for `full`; adapter only for `lora`/`qlora`).

Environment note: this VM's egress proxy breaks huggingface_hub unless the
no_proxy list is short, so the script pins NO_PROXY/no_proxy up front.
"""
import os

os.environ["NO_PROXY"] = "localhost,127.0.0.1"
os.environ["no_proxy"] = "localhost,127.0.0.1"
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import argparse
import json
import resource
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    get_linear_schedule_with_warmup,
)

ROOT = Path(__file__).resolve().parent.parent
BASE_MODEL = "distilgpt2"
SEED = 42
BATCH = 8
LORA_R = 8
LORA_ALPHA = 16
LORA_DROPOUT = 0.05
LR = {"full": 5e-5, "lora": 2e-4, "qlora": 2e-4}


class FactDataset(Dataset):
    def __init__(self, path, tokenizer, max_len=64):
        self.rows = []
        for line in Path(path).read_text(encoding="utf-8").splitlines():
            text = json.loads(line)["text"]
            ids = tokenizer(text, add_special_tokens=False).input_ids
            ids = ids[:max_len]
            self.rows.append(ids)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        return self.rows[i]


def collate(batch, pad_id):
    maxlen = max(len(x) for x in batch)
    input_ids, labels, attn = [], [], []
    for ids in batch:
        pad = maxlen - len(ids)
        input_ids.append(ids + [pad_id] * pad)
        labels.append(ids + [-100] * pad)
        attn.append([1] * len(ids) + [0] * pad)
    return (
        torch.tensor(input_ids),
        torch.tensor(labels),
        torch.tensor(attn),
    )


def peak_rss_mb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", choices=["full", "lora", "qlora"], required=True)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--out", required=True)
    ap.add_argument("--lr", type=float, default=None)
    args = ap.parse_args()

    torch.manual_seed(SEED)
    torch.set_num_threads(4)
    t_start = time.time()
    rss_before = peak_rss_mb()

    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
    tokenizer.pad_token = tokenizer.eos_token

    lr = args.lr if args.lr is not None else LR[args.method]

    if args.method == "qlora":
        bnb = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float32,
        )
        model = AutoModelForCausalLM.from_pretrained(BASE_MODEL, quantization_config=bnb)
        from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=False)
        peft_config = LoraConfig(
            r=LORA_R, lora_alpha=LORA_ALPHA, lora_dropout=LORA_DROPOUT,
            target_modules=["c_attn", "c_proj"], task_type="CAUSAL_LM",
        )
        model = get_peft_model(model, peft_config)
    elif args.method == "lora":
        model = AutoModelForCausalLM.from_pretrained(BASE_MODEL, torch_dtype=torch.float32)
        from peft import LoraConfig, get_peft_model

        peft_config = LoraConfig(
            r=LORA_R, lora_alpha=LORA_ALPHA, lora_dropout=LORA_DROPOUT,
            target_modules=["c_attn", "c_proj"], task_type="CAUSAL_LM",
        )
        model = get_peft_model(model, peft_config)
    else:
        model = AutoModelForCausalLM.from_pretrained(BASE_MODEL, torch_dtype=torch.float32)

    model.config.use_cache = False
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[{args.method}] total params: {total_params:,}  trainable: {trainable_params:,}"
          f"  ({100 * trainable_params / total_params:.2f}%)", flush=True)

    ds = FactDataset(ROOT / "data" / "train.jsonl", tokenizer)
    loader = DataLoader(
        ds, batch_size=BATCH, shuffle=True,
        generator=torch.Generator().manual_seed(SEED),
        collate_fn=lambda b: collate(b, tokenizer.pad_token_id),
    )
    opt = torch.optim.AdamW(
        (p for p in model.parameters() if p.requires_grad), lr=lr)
    total_steps = len(loader) * args.epochs
    sched = get_linear_schedule_with_warmup(opt, int(0.1 * total_steps), total_steps)

    model.train()
    epoch_losses = []
    step = 0
    for epoch in range(args.epochs):
        tot, n = 0.0, 0
        for input_ids, labels, attn in loader:
            out = model(input_ids=input_ids, labels=labels, attention_mask=attn)
            out.loss.backward()
            opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)
            tot += out.loss.item()
            n += 1
            step += 1
        avg = tot / n
        epoch_losses.append(avg)
        print(f"[{args.method}] epoch {epoch + 1}/{args.epochs} train loss {avg:.4f}"
              f"  ({time.time() - t_start:.0f}s elapsed)", flush=True)

    out_dir = ROOT / args.out
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.method == "full":
        model.save_pretrained(out_dir)
    else:
        model.save_pretrained(out_dir)  # peft saves adapter only
    tokenizer.save_pretrained(out_dir)

    size_mb = sum(p.stat().st_size for p in out_dir.rglob("*") if p.is_file()) / 1e6
    metrics = {
        "method": args.method,
        "base_model": BASE_MODEL,
        "epochs": args.epochs,
        "batch_size": BATCH,
        "lr": lr,
        "lora_r": LORA_R if args.method in ("lora", "qlora") else None,
        "total_params": total_params,
        "trainable_params": trainable_params,
        "trainable_pct": 100 * trainable_params / total_params,
        "epoch_train_losses": epoch_losses,
        "final_train_loss": epoch_losses[-1],
        "train_seconds": round(time.time() - t_start, 1),
        "peak_rss_mb": round(peak_rss_mb(), 1),
        "checkpoint_mb": round(size_mb, 2),
    }
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(f"[{args.method}] done in {metrics['train_seconds']}s, peak RSS"
          f" {metrics['peak_rss_mb']} MB, checkpoint {metrics['checkpoint_mb']} MB", flush=True)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
