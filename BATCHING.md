# Phase 2 — Batching

> Part 3 of 3 · [Overview](README.md) · [Fine-tuning](FINETUNING.md) · [Quantization](QUANTIZATION.md) · **Batching**

[Quantization](QUANTIZATION.md) made one request cheaper; batching makes *many*
requests cheaper by running them through the GPU together. We push the same 100
prompts through four strategies (fused FP16 hybrid, `max_tokens=120`, greedy):

- **Sequential** — `generate()` one at a time (concurrency 1).
- **Static B** — `batch_generate()` on fixed chunks of B; a chunk must finish
  before the next starts, so the batch waits for its slowest member.
- **Dynamic B** — `BatchGenerator` continuous batching, concurrency capped at B:
  a finished slot is refilled with the next queued request the moment a sequence
  stops (no waiting for the slowest).

Latency model: **all 100 requests arrive at t=0** (a burst) and each strategy
drains the queue at its own concurrency. We record every request's start and
finish and report the six serving metrics:

| Strategy | req/s | tok/s | P50 lat | P95 lat | queue wait | peak RAM |
|---|---|---|---|---|---|---|
| Sequential | 1.77 | 52 | 28.7 s | 53.6 s | 28.3 s | 1.29 GB |
| Static B=1 | 1.74 | 51 | 28.7 s | 54.5 s | 28.4 s | 1.26 GB |
| Static B=2 | 1.58 | 46 | 31.7 s | 60.7 s | 31.0 s | 1.39 GB |
| Static B=4 | 2.53 | 74 | 20.5 s | 37.8 s | 18.9 s | 1.46 GB |
| **Static B=8** | **3.65** | **107** | **15.1 s** | **🏆 25.7 s** | **12.4 s** | 1.65 GB |
| Dynamic B=4 | 2.38 | 70 | 22.5 s | 40.4 s | 20.8 s | 1.52 GB |
| Dynamic B=8 | 3.29 | 97 | 16.4 s | 29.8 s | 14.5 s | 1.75 GB |

Four honest findings from this workload:

1. **Under burst load, batching cuts latency *and* raises throughput — not a
   trade-off.** Bigger batches drain the queue faster, so P50/P95 *drop*: B=8
   halves P95 (54 s → 26 s) while doubling throughput. The textbook
   latency↔throughput trade only shows for a *single* request's service time; the
   queue-wait term dominates here, and it shrinks with concurrency (28 s → 12 s).
2. **B=2 is a loss.** 1.58 req/s, *below* sequential's 1.77. On a 0.5B model the
   padding + batched-attention overhead of two sequences isn't paid back until
   B≥4. Small batches can cost more than they save.
3. **Static beats dynamic here, and uses less RAM.** Outputs are short (~29 tok)
   and nearly uniform, so a clean padded batch wastes little padding and skips
   continuous batching's per-step scheduling overhead. Dynamic's refill advantage
   needs **heterogeneous** lengths — where static stalls on one long output while
   dynamic refills freed slots — which this task doesn't have. Dynamic also keeps
   more KV state in flight (1.75 vs 1.65 GB at B=8).
4. **Latency's price is RAM.** The B=8 win costs +0.4 GB over sequential
   (1.29 → 1.65 GB) — the real ceiling on an 8 GB machine, and why B grows the
   peak monotonically.

```bash
./.venv/bin/python bench_batch.py                      # fused FP16 hybrid
./.venv/bin/python bench_batch.py ./models/hybrid-int4 # stack with Phase 1
```

> Single run on an M2 / 8GB; B=1,2 numbers are within noise of each other. The
> shape — flat to B=2, then latency and throughput both improving ~2× by B=8 — is
> the stable takeaway.

---

## 8 users: sequential vs concurrent — the four questions

A pointed version: **8 users hit the model at once.** Serve them one-at-a-time,
or together with dynamic batching?

| 8 users | total | latency min / avg / max | peak RAM |
|---|---|---|---|
| Sequential | 4.41 s | 0.54 / 2.44 / 4.41 s | 1.26 GB |
| **Dynamic batch** | **2.09 s** | 1.69 / **1.95** / **2.09** s | 1.65 GB |

1. **Does total time decrease?** Yes — **4.4 s → 2.1 s (2.1×)**. Eight requests
   share the same forward passes instead of running back-to-back.
2. **Does individual latency increase?** It depends on the baseline:
   - vs running **alone**: yes — **0.55 s → 1.95 s (3.5×)**. A batched request
     shares the GPU, so each decode step is slower. This is the real cost.
   - vs waiting in a **serial queue**: no — avg **2.44 s → 1.95 s**, and the *tail*
     collapses: slowest user **4.41 s → 2.09 s**. Batching also makes latency
     **fair** (0.54–4.41 s spread → a tight 1.69–2.09 s): no user is stuck behind
     seven others.
3. **How much memory does batching consume?** **+0.38 GB** (1.26 → 1.65 GB) to
   hold 8 concurrent KV caches — the price of concurrency, and the eventual
   ceiling on a small box.
4. **When does throughput stop improving?** Sweeping concurrency over a 32-request
   pool:

   | B | 1 | 2 | 4 | 8 | 16 | 32 |
   |---|---|---|---|---|---|---|
   | tok/s | 55 | 46 | 65 | 98 | 125 | 135 |
   | gain | — | −16% | +40% | +52% | +28% | **+7%** |
   | RAM | 1.25 | 1.40 | 1.48 | 1.75 | 1.88 | 1.92 GB |

   Throughput climbs hard through **B=16**, then flattens at **B=32 (+7%)** —
   the GPU is compute-bound by then and extra concurrency barely helps (while RAM
   keeps creeping up). **Practical knee: B≈16.** (The B=2 dip is the same
   small-batch overhead from the main table — padding before parallelism pays.)

```bash
./.venv/bin/python exp_concurrency.py                      # 8-user test + sweep
./.venv/bin/python exp_concurrency.py ./models/hybrid-int4
```

---

*Hardware: Apple M2, 8GB RAM · MLX · Qwen2.5-0.5B-Instruct hybrid*
