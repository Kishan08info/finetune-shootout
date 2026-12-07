"""Tests for the fine-tune shootout.

Run after `python run_shootout.py`:
    python -m pytest tests/ -v

Checks the data contract (splits, prompts), the training contract
(trainable params, checkpoint sizes) and the eval contract (fine-tuning
beats the untouched base on both metrics). No training happens here.
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def load_jsonl(path):
    return [json.loads(l) for l in Path(path).read_text().splitlines()]


def test_data_splits():
    train = load_jsonl(ROOT / "data" / "train.jsonl")
    ev = load_jsonl(ROOT / "data" / "eval.jsonl")
    prompts = load_jsonl(ROOT / "data" / "prompts.jsonl")
    assert len(train) == 80
    assert len(ev) == 40
    assert len(prompts) == 39  # 1 fact's eval sentence starts with its value
    assert len(train) + len(ev) == 120
    # no sentence appears in both splits (no leakage of exact strings)
    assert not ({r["text"] for r in train} & {r["text"] for r in ev})
    # every eval fact was trained on (different paraphrase)
    train_facts = {r["fact_id"] for r in train}
    assert {r["fact_id"] for r in ev} <= train_facts
    # every prompt's expected value is in its eval sentence, prompt is a prefix
    ev_by_fact = {r["fact_id"]: r["text"] for r in ev}
    for p in prompts:
        sent = ev_by_fact[p["fact_id"]]
        assert sent.startswith(p["prompt"])
        assert p["expected"] in sent


def test_train_metrics():
    full = json.loads((ROOT / "checkpoints" / "full" / "metrics.json").read_text())
    lora = json.loads((ROOT / "checkpoints" / "lora" / "metrics.json").read_text())
    qlora = json.loads((ROOT / "checkpoints" / "qlora" / "metrics.json").read_text())
    # full fine-tune trains everything
    assert full["trainable_params"] == full["total_params"] == 81_912_576
    assert full["trainable_pct"] == 100.0
    # LoRA and QLoRA train the identical adapter
    assert lora["trainable_params"] == qlora["trainable_params"] == 405_504
    assert lora["trainable_pct"] < 1.0
    assert qlora["trainable_pct"] < 1.0
    # same hyperparams across arms (10 epochs: a 3-epoch pilot left LoRA
    # barely moved, loss 5.79 -> 5.45, so the shootout runs 10)
    assert lora["epochs"] == qlora["epochs"] == full["epochs"] == 10
    assert lora["lr"] == qlora["lr"]
    # losses decrease over epochs for every arm
    for m in (full, lora, qlora):
        losses = m["epoch_train_losses"]
        assert len(losses) == 10
        assert losses[-1] < losses[0]


def test_checkpoint_sizes():
    full_mb = json.loads((ROOT / "checkpoints" / "full" / "metrics.json").read_text())["checkpoint_mb"]
    lora_mb = json.loads((ROOT / "checkpoints" / "lora" / "metrics.json").read_text())["checkpoint_mb"]
    qlora_mb = json.loads((ROOT / "checkpoints" / "qlora" / "metrics.json").read_text())["checkpoint_mb"]
    assert full_mb > 300  # fp32 copy of all 82M params
    assert lora_mb < 10    # adapter only
    assert qlora_mb < 10   # adapter only (4-bit base is not stored in the checkpoint)
    assert full_mb > 50 * lora_mb
    # adapter weights actually exist on disk
    assert (ROOT / "checkpoints" / "lora" / "adapter_model.safetensors").exists()
    assert (ROOT / "checkpoints" / "qlora" / "adapter_model.safetensors").exists()
    assert (ROOT / "checkpoints" / "full" / "model.safetensors").exists()


def test_eval_beats_base():
    summary = json.loads((ROOT / "results" / "summary.json").read_text())
    base = summary["base"]
    for method in ("full", "lora", "qlora"):
        ev = summary[method]["eval"]
        # fine-tuning must help on held-out paraphrases of trained facts
        assert ev["eval_perplexity"] < base["eval_perplexity"], method
        assert ev["completion_accuracy"] >= base["completion_accuracy"], method
        assert ev["eval_prompts"] == 39
        assert ev["eval_sentences"] == 40
    # QLoRA must stay close to LoRA (same adapters, 4-bit base): within 5pp
    # on completion accuracy and within 15% on perplexity
    lo, ql = summary["lora"]["eval"], summary["qlora"]["eval"]
    assert abs(lo["completion_accuracy"] - ql["completion_accuracy"]) <= 0.05
    assert abs(lo["eval_perplexity"] - ql["eval_perplexity"]) / lo["eval_perplexity"] <= 0.15


def test_summary_comparison_rows():
    summary = json.loads((ROOT / "results" / "summary.json").read_text())
    methods = [r["method"] for r in summary["comparison"]]
    assert methods == ["base", "full", "lora", "qlora"]
    for r in summary["comparison"]:
        assert r["eval_perplexity"] > 0
        assert 0.0 <= r["completion_accuracy"] <= 1.0
