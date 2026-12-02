# Fine-Tuning a Tiny LLM for Date/Time Extraction

Teaching **Qwen2.5-0.5B-Instruct** (a 0.5-billion-parameter model that runs on an
8GB MacBook) to turn natural scheduling language into a machine-readable
timestamp — and discovering, stage by stage, exactly what a small model *can*
and *cannot* learn.

```
"Today is 2 December 2026. Customer: Call me next Friday at 4 PM."
        ↓
2026-12-11T16:00:00+05:30
```

**Final result: 7% → 100% exact-match accuracy** across five stages, on a
held-out 100-case test set.

---

## Problem statement

Given a message and today's date, extract **when** the customer wants to be
contacted — the date, the time, and the timezone — resolving relative
expressions like *"next Friday"*, *"in 3 days"*, *"this coming Monday"*, and
*"on October 31"*. Tuned for **IST**: if no timezone is stated, default to IST
(+05:30); otherwise map the stated one (GMT/UTC +00:00, EST −05:00, PST −08:00,
CET +01:00).

Constraints: must run and train **locally on an Apple M2, 8GB RAM** — so MLX
(Apple's Metal framework) with LoRA, and the smallest model that could plausibly
do the job.

---

## What we did

A standard fine-tuning loop, repeated with a different target design each stage:

1. **Generate** labelled data from a single source of truth (`datagen.py`) so the
   train and test sets can never disagree on conventions.
2. **Verify** every label with *independent* code that re-derives the answer from
   the text (a hard gate — 0 errors before any training runs).
3. **Train** a LoRA adapter with `mlx_lm.lora` (the base model is never modified;
   each stage produces a separate adapter in `adapters/`).
4. **Evaluate** on the same 100-case held-out test set (zero overlap with
   training) using strict **exact match**.
5. **Read the failures**, form a hypothesis about *why*, and redesign.

---

## The five stages

| Stage | Target design | Date | Time | TZ | **Exact** |
|---|---|---|---|---|---|
| **0 · Base** | (no fine-tuning) | 31% | 63% | 41% | **7%** |
| **1 · Plain** | `{date, time, timezone}` JSON | 50% | 100% | 100% | **50%** |
| **2 · CoT** | reasoning, then JSON | 65% | 99% | 99% | **65%** |
| **3 · Timestamp** | one ISO-8601 timestamp + IST | 71% | 100% | 100% | **71%** |
| **4 · Hybrid** | model extracts intent, **code computes** | **100%** | **100%** | **100%** | **🏆 100%** |

### Stage 0 — Base model
**Learned:** nothing (no training). It emits valid JSON but can't reason about
dates. **Failed:** `next Friday` → returned today; `in 6 days` → went *backwards*;
`4 PM` → `15:00`; invented timezones. **Why:** it has never seen the task.

### Stage 1 — Plain fine-tune
**Learned:** the output format and classification, *perfectly* — **time 63→100%,
timezone 41→100%**. The 12h→24h bug and timezone hallucination vanished.
**Failed:** date arithmetic (50%). **Why:** format and pattern-matching are
learnable from 1000 examples; multi-step day arithmetic is not.

### Stage 2 — Chain-of-thought
**Learned:** to "count out loud" (state today, find the offset, handle the month
boundary) → **date 50→65%**. **Failed:** produced *impossible* dates like
`Feb 30`, `Nov 33`. **Why:** a flaw in the reasoning design — the "same-month"
branch never mentioned month length, so the model never learned to *check*
validity. CoT structures the thinking but the model still does the raw adds.

### Stage 3 — Timestamp + IST
**Learned:** one clean timestamp output; a *fixed* CoT that always states the
month length and checks it; the IST-default timezone rule → **timezone 100%,
valid-date 99%, date 71%**. **Failed:** the remaining misses were the model's
**own arithmetic**: it literally reasons `"15+4=29"`, `"9+20=39"`. **Why:** this
is a hard capacity wall. The *procedure* is flawless; a 0.5B model is just not a
reliable calculator. ~71% is the ceiling for a pure-LLM approach here.

### Stage 4 — Hybrid (the breakthrough)
**Insight:** every Stage-3 failure was arithmetic — and the model *already*
identified the expression correctly every single time (it read "in 4 days"
right, then botched `15+4`). So **stop making it do math.**

```
"in 4 days at 9 AM IST"   (today 2027-08-15)
        │
        ▼  Qwen2.5-0.5B (fine-tuned)  — EXTRACT only, no arithmetic
   {"rel":"offset_days","n":4,"time":"09:00","tz":"IST"}
        │
        ▼  Python datetime resolver (resolve_intent)  — does ALL the math
   2027-08-15 + 4 days  →  2027-08-19T09:00:00+05:30
```

The model does what it's good at (reading fuzzy language); a ~15-line
deterministic resolver does what *code* is good at (exact arithmetic). Code never
miscounts and never produces `Feb 30`. Result: **100% on every metric.** Training
loss collapsed to ~0 because pure extraction is trivial to learn.

**This is the production-correct pattern:** a small LLM for the natural-language
part, plain code for the exact part. The tiny model still runs on the Mac, and
you still get one timestamp out.

---

## Why the hybrid, in one line

Fine-tuning reliably teaches a small model **format, classification, and
procedure** — but *not* reliable **arithmetic**. So delegate: let the model do
the part it's genuinely good at (understanding the sentence), and let code do the
part it will always get right (computing the date).

---

## Ablation — is the hybrid *architecture* alone enough?

The hybrid moves the math to code. Fair question: **do we even need the
fine-tune, or does the Python resolver carry it?** So we ran the **base model
through the exact same hybrid pipeline** — same intent prompt, same resolver
doing all the arithmetic — with **no fine-tuning**.

| Setup | Date | Time | Offset | **Exact** |
|---|---|---|---|---|
| Base model, plain prompt (Stage 0) | 31% | 63% | 41% | **7%** |
| **Base model + Python resolver** (architecture only) | 26% | 49% | 51% | **12%** |
| Fine-tuned, pure LLM (Stage 3) | 71% | 100% | 100% | **71%** |
| **Fine-tuned + Python resolver** (hybrid) | 100% | 100% | 100% | **🏆 100%** |

**Handing the base model the Python crutch barely helped: 7% → 12%.** The
resolver's math is perfect — but the base model feeds it *garbage intent*:
it classifies almost everything as `next_weekday`, hallucinates weekdays like
`"afternoon"`, drops the timezone, and even emits invalid values like
`"rel":"next_weekdays"` that **crash** the resolver. Garbage in, garbage out.

So the architecture is **not** the magic on its own:

```
architecture alone (base + resolver) ......... 12%   ← not enough
fine-tuning alone (pure LLM, Stage 3) ........ 71%   ← hits the arithmetic wall
architecture + fine-tuning (hybrid) .......... 100%  ← both
```

Fine-tuning makes the **extraction** reliable; the architecture makes the
**math** exact. Neither alone gets you there — the clever design only pays off
once the model is trained to feed it clean intent.

```bash
./.venv/bin/python eval_hybrid.py      # no adapter = base model → 12/100
```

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

data/<stage>/         train.jsonl + valid.jsonl per stage
adapters/<stage>/     the trained LoRA adapter per stage (base model untouched)
models/               base model (gitignored — ~1GB)
.venv/                MLX environment (gitignored)
```

---

## Reproduce

```bash
# env (Apple Silicon only — MLX)
python3 -m venv .venv && ./.venv/bin/pip install -r requirements.txt

# base model (into models/qwen2.5-0.5b-instruct/)
# downloaded from HuggingFace: Qwen/Qwen2.5-0.5B-Instruct

# one stage, end to end (hybrid shown):
./.venv/bin/python build_hybrid.py
./.venv/bin/python verify_hybrid.py                      # gate: must be 0 bad
./.venv/bin/python -m mlx_lm.lora \
    --model ./models/qwen2.5-0.5b-instruct --train --data ./data/hybrid \
    --fine-tune-type lora --num-layers 16 --batch-size 4 --iters 500 \
    --learning-rate 1e-4 --max-seq-length 512 --mask-prompt \
    --adapter-path ./adapters/hybrid
./.venv/bin/python eval_hybrid.py ./adapters/hybrid      # -> 100/100
```

**Gotcha worth remembering:** the intent system prompt is ~250 tokens. Training at
`--max-seq-length 256` truncated the target off the end, and with `--mask-prompt`
there were no target tokens left → **NaN loss**. Always keep max-seq longer than
the full example.

---

*Hardware: Apple M2, 8GB RAM · MLX + LoRA · Qwen2.5-0.5B-Instruct*
