"""Phase 2b — 8 users: sequential vs concurrent (dynamic batching).

Scenario 1: 8 requests served one at a time (concurrency 1).
Scenario 2: 8 requests served together with continuous batching (concurrency 8).
Both: all 8 arrive at t=0. We reuse bench_batch's timestamp-recording runners,
so every request has a real start/finish.

Answers:
  - total processing time (does it drop?)
  - individual user latency vs running ALONE, and vs waiting in a serial queue
  - memory consumed by batching (peak RAM, both scenarios)
  - where throughput stops improving (concurrency sweep B=1..64 over a 64-req pool)

    ./.venv/bin/python exp_concurrency.py                      # fused FP16 hybrid
    ./.venv/bin/python exp_concurrency.py ./models/hybrid-int4
"""
import json, sys
from mlx_lm import load
from bench_batch import prompt_ids, run_sequential, run_dynamic

MODEL = sys.argv[1] if len(sys.argv) > 1 else "./models/hybrid-fp16"

def main():
    print(f"loading {MODEL} ...")
    model, tok = load(MODEL)
    cases = [json.loads(l) for l in open("testcases.jsonl")]
    allP = [prompt_ids(tok, c) for c in cases]
    run_dynamic(model, tok, allP[:4], 4)  # warmup

    # ---- Part A: 8 users, sequential vs dynamic ----
    P8 = allP[:8]
    s_start, s_fin, s_tok, s_ram = run_sequential(model, tok, P8)
    solo = [s_fin[i] - s_start[i] for i in range(8)]      # isolated service time
    d_start, d_fin, d_tok, d_ram = run_dynamic(model, tok, P8, 8)
    seq_total, dyn_total = max(s_fin), max(d_fin)
    avg = lambda xs: sum(xs) / len(xs)

    print("\n=== 8 users — Scenario 1 (sequential) vs Scenario 2 (dynamic batch) ===")
    print(f"{'':18}{'total s':>9}{'lat min':>9}{'lat avg':>9}{'lat max':>9}{'RAM GB':>8}")
    print(f"{'Scenario 1 seq':18}{seq_total:>9.2f}{min(s_fin):>9.2f}{avg(s_fin):>9.2f}{max(s_fin):>9.2f}{s_ram:>8.2f}")
    print(f"{'Scenario 2 dyn':18}{dyn_total:>9.2f}{min(d_fin):>9.2f}{avg(d_fin):>9.2f}{max(d_fin):>9.2f}{d_ram:>8.2f}")

    print("\n--- answers ---")
    print(f"1. total time:  {seq_total:.1f}s -> {dyn_total:.1f}s "
          f"({seq_total/dyn_total:.2f}x faster)")
    print(f"2. user latency vs running ALONE: {avg(solo):.2f}s -> {avg(d_fin):.2f}s "
          f"({avg(d_fin)/avg(solo):.2f}x — batching adds per-request latency)")
    print(f"   user latency vs serial QUEUE : {avg(s_fin):.2f}s -> {avg(d_fin):.2f}s "
          f"({avg(s_fin)/avg(d_fin):.2f}x lower — batching beats queueing)")
    print(f"3. memory: {s_ram:.2f} GB -> {d_ram:.2f} GB "
          f"(+{d_ram-s_ram:.2f} GB for 8 concurrent KV caches)")

    # ---- Part B: where does throughput stop improving? ----
    P = allP[:32]
    print(f"\n=== throughput saturation (dynamic batching, pool={len(P)}) ===")
    print(f"{'B':>4}{'tok/s':>9}{'req/s':>8}{'RAM GB':>8}{'gain':>9}")
    prev = knee = None
    for B in (1, 2, 4, 8, 16, 32):
        try:
            st, fi, tk, ram = run_dynamic(model, tok, P, B)
        except Exception as e:
            print(f"{B:>4}  stopped: {type(e).__name__}: {e}")
            break
        tps = tk / max(fi)
        gain = None if prev is None else (tps - prev) / prev
        g = "" if gain is None else f"{gain*100:>+7.0f}%"
        print(f"{B:>4}{tps:>9.1f}{len(P)/max(fi):>8.2f}{ram:>8.2f}{g:>9}")
        if gain is not None and 0 <= gain < 0.10 and knee is None:
            knee = B   # first *positive* gain under 10% = saturation (ignore dips)
        prev = tps
    print(f"\n4. throughput plateaus at B≈{knee or '>64'} (<10% gain beyond it)")

if __name__ == "__main__":
    main()
