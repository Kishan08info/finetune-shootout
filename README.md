# LoRA vs QLoRA vs Full Fine-Tune — Shootout

Same base model, same data, same eval set — three ways to fine-tune, measured
side by side on cost *and* quality.

**Base model:** distilgpt2 (82M params) — small enough to full-fine-tune on CPU.
**Task:** teach the model 40 synthetic facts about the fictional company
"Northwind Analytics" (the same fictional company used in projects 17–19,
21, 27–31), then test whether it learned the *facts*, not the exact strings.
**Methods:** full fine-tuning, LoRA, QLoRA (4-bit NF4 base + LoRA).

> **Status:** all three methods were actually trained and evaluated on CPU in
> this repo. Every number below comes from a real run (`results/summary.json`).
> Nothing is a projection or a Colab-only script — unlike Project 2 (LoRA
> fine-tuning), whose full GPU run was never executed, this shootout runs
> end to end on CPU.

## Why this project

Fine-tuning shows up in the latest AI Engineer job descriptions as a core
skill, not a nice-to-have — Medtronic ("SFT, LoRA, QLoRA, PEFT"), Instant
Lawyer ("fine-tune and evaluate LLMs"), Molex ("fine-tune and deploy LLMs"),
Bright Vision ("fine-tuning workflows — supervised, preference-based, RL"),
7Seventy ("evaluating, fine-tuning, and deploying LLMs"). The question
interviewers actually ask is not "can you fine-tune" but "which method, and
what does it cost you" — this project answers that with measurements.

## The experiment

- **Data** (`data/`): 40 facts × 3 paraphrases = 120 sentences, seeded
  (seed 42). For each fact, 2 paraphrases train, 1 is held out for eval —
  so the eval tests fact learning, not string memorisation. 39 completion
  prompts are prefixes of held-out sentences (e.g. `"The Growth plan
  costs"` → `"$89"`); the model must produce the value from a phrasing it
  never saw in training. `python data/generate_data.py` regenerates it.
- **Same everything:** 10 epochs, batch 8, AdamW, same data order (seed 42).
  Full FT lr 5e-5; LoRA/QLoRA lr 2e-4, rank 8, alpha 16, dropout 0.05,
  target modules `c_attn` + `c_proj` (in GPT-2 that covers attention qkv/out
  **and** the MLP out-projection, since both are named `c_proj`).
- **Metrics:** held-out perplexity on 40 eval sentences, completion accuracy
  on 39 prompts (greedy decoding, correct if the expected value appears in
  the generation), plus trainable params, wall-clock train time, peak RSS,
  and checkpoint size on disk.

## Results (10 epochs, CPU, 4 cores)

| method | trainable params | train time | peak RSS | checkpoint | eval perplexity ↓ | completion ↑ |
|---|---|---|---|---|---|---|
| base (no fine-tune) | — | — | — | — | 318.40 | 0/39 (0.000) |
| **full** | 81,912,576 (100%) | 257 s | 2,297 MB | 331.2 MB | **10.16** | **11/39 (0.282)** |
| **lora** | 405,504 (0.49%) | 115 s | 1,566 MB | 5.2 MB | 35.22 | 3/39 (0.077) |
| **qlora** | 405,504 (0.49%) | 126 s | 1,592 MB | 5.2 MB | 35.62 | 3/39 (0.077) |

Final train loss: full 1.59, LoRA 3.73, QLoRA 3.76. (Base eval loss 5.76.)

## Findings

1. **Full fine-tuning wins on accuracy, by a lot.** 3.5× lower perplexity
   than LoRA (10.16 vs 35.22) and nearly 4× the completions (11/39 vs
   3/39). When the job is teaching a model *new facts*, updating every
   weight beats updating 0.5% of them.
2. **LoRA/QLoRA win on cost, by more.** 202× fewer trainable parameters,
   64× smaller checkpoint (5.2 MB adapter vs a 331 MB full copy), ~2×
   faster training, ~1.5× less peak RAM. One base model + many tiny task
   adapters is the deployment story.
3. **QLoRA ≈ LoRA — the 4-bit base costs almost nothing here.**
   Perplexity 35.62 vs 35.22, identical 3/39 completions, same three facts
   correct (`hq`, `mobile`, `support_hours`), train loss curves tracking
   within 0.12 all 10 epochs (within 0.05 from epoch 4 on). NF4 quantization buys a ~4× smaller base
   model in memory without measurable accuracy loss on this task.
4. **LoRA learns new facts slowly — it needs the epochs.** A 3-epoch pilot
   (same setup, archived in `results/pilot_3epochs/`) left LoRA at
   perplexity 199.50 and 1/39 completions while full FT was already at
   28.09 / 5/39. LoRA is a good tool for style/format adaptation; for
   memorising new knowledge it needs more steps — which is why the shootout
   runs 10 epochs. This matches the literature: parameter-efficient methods
   underperform full FT on knowledge-intensive adaptation.
5. **LoRA's wins are a subset of full FT's.** The 3 facts LoRA completes
   are all among full FT's 11 — LoRA learned the easiest facts (short,
   distinctive values) and missed the rest.

## How to run it

```bash
# uses the shared venv (torch, transformers, peft, bitsandbytes)
~/workspace/ml-projects/venv/bin/python data/generate_data.py
~/workspace/ml-projects/venv/bin/python run_shootout.py   # ~13 min on CPU
~/workspace/ml-projects/venv/bin/python -m pytest tests/ -v
```

Single arms by hand:

```bash
~/workspace/ml-projects/venv/bin/python src/train.py --method lora --epochs 10 --out checkpoints/lora
~/workspace/ml-projects/venv/bin/python src/evaluate.py --method lora --checkpoint checkpoints/lora
~/workspace/ml-projects/venv/bin/python src/evaluate.py --method base   # untouched model
```

Reproducibility: the shootout was re-run from scratch (checkpoints deleted)
and every metric field reproduced exactly — train losses, eval losses,
perplexities, completion accuracies and per-prompt generations are
byte-identical between the two runs (`results/summary_run1.json` vs
`results/summary.json`). Only wall-clock times, peak RSS and checkpoint
size in the second decimal vary run to run.

## What this is NOT

- Not production fine-tuning experience: synthetic data, a 82M-parameter
  model, CPU-only, 120 sentences. The *comparison method* is the real
  skill — same base, same data, same eval, cost tracked alongside quality.
- Not a claim that LoRA is worse in general: on larger datasets and for
  style/format tasks LoRA routinely matches full FT. This result is
  specific to memorising new facts from tiny data.
- The QLoRA arm is real 4-bit NF4 via bitsandbytes 0.50.2, loaded and
  trained on CPU (bitsandbytes' CPU 4-bit path; it warns that the
  `kernels` package is missing and falls back — `pip install kernels`
  would speed it up). No GPU was used anywhere.

## Environment note

This VM's egress proxy breaks `huggingface_hub` downloads unless the
`no_proxy` list is short — `src/train.py` and `src/evaluate.py` pin
`NO_PROXY`/`no_proxy` to `localhost,127.0.0.1` before importing
`transformers`. The model downloads once to `~/.cache/huggingface`.

## Interview talking points (60 seconds)

> "I fine-tuned the same 82M model three ways on the same 40 facts and
> measured both sides of the trade-off. Full fine-tuning learned the facts
> best — 11 out of 39 completions right, perplexity 10 versus 35 for LoRA.
> But it trains 202× more parameters and ships a 331 MB checkpoint, while
> LoRA trains half a percent of the weights, finishes in half the time,
> and ships a 5 MB adapter. And QLoRA — the 4-bit base plus the same
> adapters — matched LoRA exactly, so the quantization was free. So the
> rule I take away: full fine-tuning when you need the model to learn new
> facts and you can afford the copy; LoRA or QLoRA when you need many
> task adapters off one base model, and give it enough epochs — at 3
> epochs LoRA had barely learned anything."

## Project layout

```
data/generate_data.py     seeded dataset (40 facts x 3 paraphrases)
src/train.py              one trainer, --method full|lora|qlora
src/evaluate.py           held-out perplexity + completion accuracy
run_shootout.py           baseline + all three arms, writes results/summary.json
tests/test_shootout.py    data / training / eval contract (5 tests)
results/summary.json      full comparison (this run)
results/pilot_3epochs/    the 3-epoch pilot that motivated 10 epochs
checkpoints/              trained weights (gitignored: 331 MB full copy)
```
