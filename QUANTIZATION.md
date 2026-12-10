# Phase 1 — Quantization

> Part 2 of 3 · [Overview](README.md) · [Fine-tuning](FINETUNING.md) · **Quantization** · [Batching](BATCHING.md)

[Fine-tuning](FINETUNING.md) produced the shipping model: the **hybrid** —
Qwen2.5-0.5B extracts an intent JSON, a Python resolver does the date math, for
**100%** exact-match. The next question is **how small and fast can it get.**

We fuse the LoRA adapter into the base, then quantize the merged weights to INT8
and INT4 with MLX (`mlx_lm convert -q`), and score all three on the same 100-case
test set — same prompts, greedy decode, same Python resolver.

| Precision | Size | vs FP16 | Speed | **Exact** | Δacc |
|---|---|---|---|---|---|
| FP16 (bf16) | 942 MB | 1.00x | 53 tok/s | **100/100** | — |
| INT8 | 501 MB | 0.53x | 68 tok/s | **100/100** | 0 |
| INT4 | 265 MB | 0.28x | 87 tok/s | **100/100** | 0 |

**INT4 is 3.6× smaller and 1.6× faster at zero accuracy loss.** The reason it's
free here is the hybrid architecture: the model only has to emit a short intent
JSON (classify + copy a few tokens), and the Python resolver does the math. That
job is easy enough that 4-bit weights carry it perfectly — the arithmetic, which
*is* precision-sensitive, was already moved out of the model in Stage 4.

> **Caveat:** zero degradation is a property of *this* task, not of 4-bit in
> general. A model made to do the arithmetic itself (Stage 1–3) would be far more
> likely to crack under INT4. Quantization is free *because* the hybrid made the
> model's job trivial.

```bash
./.venv/bin/python quantize.py           # build variants (if missing) + benchmark
./.venv/bin/python quantize.py --rebuild # force re-fuse + re-quantize
```

`quantize.py` writes the three variants to `models/hybrid-fp16`, `models/hybrid-int8`,
`models/hybrid-int4` (gitignored). Those same models feed [Phase 2 —
Batching](BATCHING.md), which can run on any of them.

---

*Hardware: Apple M2, 8GB RAM · MLX · Qwen2.5-0.5B-Instruct hybrid*
