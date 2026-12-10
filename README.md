# A Tiny LLM, End to End: Train → Shrink → Serve

Taking **Qwen2.5-0.5B-Instruct** (0.5B params, runs on an 8GB MacBook) from a
useless base model to a deployable date/time extractor — and documenting what a
small model *can* and *cannot* do at each step.

```
"Today is 2 December 2026. Customer: Call me next Friday at 4 PM."
        ↓
2026-12-11T16:00:00+05:30
```

Everything runs locally on an Apple M2, 8GB RAM, with MLX + LoRA.

---

## The three studies

| # | Study | Question | Headline result |
|---|---|---|---|
| 1 | **[Fine-tuning](FINETUNING.md)** | Can a 0.5B model learn this task? | **7% → 100%** exact-match over 5 stages; arithmetic is the wall, a hybrid (model extracts, code computes) breaks it |
| 2 | **[Quantization](QUANTIZATION.md)** | How small/fast can the shipping model get? | INT4 is **3.6× smaller, 1.6× faster, 0 accuracy loss** |
| 3 | **[Batching](BATCHING.md)** | How do we serve many users at once? | Batching to B=8 **doubles throughput and halves P95 latency**; knee ≈ B=16 |

Read them in order — each builds on the last (fine-tune → fuse + quantize →
batch-serve the quantized model).

---

## Quick start

```bash
# env (Apple Silicon only — MLX)
python3 -m venv .venv && ./.venv/bin/pip install -r requirements.txt

# base model into models/qwen2.5-0.5b-instruct/
# from HuggingFace: Qwen/Qwen2.5-0.5B-Instruct

./.venv/bin/python eval_hybrid.py ./adapters/hybrid   # the 100% hybrid model
./.venv/bin/python quantize.py                        # Phase 1: FP16/INT8/INT4
./.venv/bin/python bench_batch.py                     # Phase 2: batching metrics
./.venv/bin/python exp_concurrency.py                 # Phase 2b: 8-user test
```

Full training walkthrough is in **[FINETUNING.md](FINETUNING.md)**.

---

## Repo layout

```
datagen.py            Shared library: generators, prompt templates, the Python
                      intent resolver. Train & test import from here so their
                      date conventions can never drift.
gen_testset.py        Builds the 100-case held-out test set -> testcases.jsonl
testcases.jsonl       The test set (every stage is scored on this).

build_plain.py        \
build_cot.py           | Per-stage dataset builders -> data/<stage>/
build_timestamp.py     |
build_hybrid.py       /

verify_core.py        \  Independent label gates. Re-derive each answer FROM THE
verify_timestamp.py    | TEXT and check invariants (day deltas, weekdays, real
verify_hybrid.py      /  dates, timezone rule). Must pass before training.

eval_plain.py         \  Evaluators (strict exact match on testcases.jsonl).
eval_timestamp.py      | eval_plain also runs the base-model baseline and CoT.
eval_hybrid.py        /  eval_hybrid = model extract + Python resolve.

quantize.py           Phase 1: fuse hybrid adapter -> FP16/INT8/INT4, then
                      benchmark size, tokens/sec, and exact-match accuracy.
bench_batch.py        Phase 2: sequential / static / dynamic batching across
                      batch sizes 1-8 -> req/s, tok/s, P50/P95, RAM, queue wait.
exp_concurrency.py    Phase 2b: 8 users sequential vs dynamic-batched, plus a
                      concurrency sweep to find the throughput knee.

data/<stage>/         train.jsonl + valid.jsonl per stage
adapters/<stage>/     the trained LoRA adapter per stage (base model untouched)
models/               base + fused/quantized models (gitignored — ~1GB base)
.venv/                MLX environment (gitignored)
```

---

*Hardware: Apple M2, 8GB RAM · MLX + LoRA · Qwen2.5-0.5B-Instruct*
