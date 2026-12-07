"""Run the full shootout: baseline eval + train/eval all three methods.

Runs, in order (same base model, same data, same 3 epochs everywhere):
  1. base   -- untouched distilgpt2, eval only
  2. full   -- train + eval
  3. lora   -- train + eval
  4. qlora  -- train + eval

Writes results/summary.json with every method's train + eval metrics side
by side, and prints a comparison table. Each step is a subprocess call to
src/train.py / src/evaluate.py so the numbers come from the same code the
user runs by hand. Re-running this script reproduces summary.json apart
from wall-clock timings (and QLoRA load time).
"""
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
VENV_PY = Path.home() / "workspace" / "ml-projects" / "venv" / "bin" / "python"
METHODS = ["full", "lora", "qlora"]
EPOCHS = 10


def run(cmd):
    print(f"$ {' '.join(str(c) for c in cmd)}", flush=True)
    r = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
    # show the last lines so progress is visible, keep full log on failure
    tail = "\n".join((r.stdout + r.stderr).splitlines()[-6:])
    print(tail, flush=True)
    if r.returncode != 0:
        print(r.stdout)
        print(r.stderr)
        raise SystemExit(f"command failed ({r.returncode}): {cmd[2:]}")


def main():
    results_dir = ROOT / "results"
    results_dir.mkdir(exist_ok=True)

    # 1. baseline
    run([VENV_PY, "src/evaluate.py", "--method", "base"])
    summary = {"base": json.loads((results_dir / "base_eval.json").read_text())}

    # 2-4. train + eval each method
    for m in METHODS:
        run([VENV_PY, "src/train.py", "--method", m, "--epochs", str(EPOCHS),
             "--out", f"checkpoints/{m}"])
        run([VENV_PY, "src/evaluate.py", "--method", m,
             "--checkpoint", f"checkpoints/{m}"])
        train = json.loads((ROOT / "checkpoints" / m / "metrics.json").read_text())
        ev = json.loads((ROOT / "checkpoints" / m / "eval.json").read_text())
        summary[m] = {"train": train, "eval": ev}

    # comparison table
    rows = []
    for m, s in summary.items():
        ev = s if m == "base" else s["eval"]
        tr = s.get("train", {})
        rows.append({
            "method": m,
            "trainable_params": tr.get("trainable_params"),
            "trainable_pct": tr.get("trainable_pct"),
            "train_seconds": tr.get("train_seconds"),
            "peak_rss_mb": tr.get("peak_rss_mb"),
            "checkpoint_mb": tr.get("checkpoint_mb"),
            "final_train_loss": tr.get("final_train_loss"),
            "eval_perplexity": ev["eval_perplexity"],
            "eval_mean_loss": ev["eval_mean_loss"],
            "completion_accuracy": ev["completion_accuracy"],
            "completion_correct": ev["completion_correct"],
        })
    summary["comparison"] = rows
    (results_dir / "summary.json").write_text(json.dumps(summary, indent=2))

    print(f"\n== shootout comparison ({EPOCHS} epochs, distilgpt2, 80 train / 40 eval) ==")
    print(f"{'method':<7} {'trainable':>10} {'train s':>8} {'ckpt MB':>8}"
          f" {'eval ppl':>9} {'complete':>9}")
    for r in rows:
        tp = f"{r['trainable_params']:,}" if r["trainable_params"] else "—"
        ts = f"{r['train_seconds']:.0f}" if r["train_seconds"] else "—"
        ck = f"{r['checkpoint_mb']:.1f}" if r["checkpoint_mb"] else "—"
        print(f"{r['method']:<7} {tp:>10} {ts:>8} {ck:>8}"
              f" {r['eval_perplexity']:>9.2f} {r['completion_accuracy']:>9.3f}")
    print("\nsummary.json written.")


if __name__ == "__main__":
    main()
