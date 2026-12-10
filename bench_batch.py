"""Phase 2 — Batching study for the hybrid timestamp model.

Serving model: all 100 test prompts arrive at t=0 (a burst); each strategy
drains the queue at a different concurrency. For every request we record its
start (when it begins processing) and finish (when its full response is ready),
then report the six serving metrics:

  req/s, tok/s      throughput over the whole run
  P50 / P95 lat     percentiles of end-to-end latency (finish - arrival)
  peak RAM          mx.get_peak_memory() for that strategy
  queue wait        mean time from arrival until a request starts being served

Strategies:
  Sequential      generate() one at a time (concurrency 1)
  Static  B=1..8  batch_generate() on fixed chunks of B; the next chunk can't
                  start until the current one finishes (waits for slowest member)
  Dynamic B=4,8   BatchGenerator continuous batching, completion/prefill cap = B:
                  a finished slot is refilled with the next queued request

Timestamps: Sequential/Static are derived from measured per-call wall times (a
chunk returns together, so its requests share start+finish). Dynamic timestamps
are measured directly per request; its queue-wait is time-to-first-token, so it
includes that request's own prefill (static/seq queue-wait does not — one prefill
of difference, ~0.3s here).

    ./.venv/bin/python bench_batch.py                      # fused FP16 hybrid
    ./.venv/bin/python bench_batch.py ./models/hybrid-int4 # any model path
"""
import json, math, sys, time
import mlx.core as mx
from mlx_lm import load, generate, batch_generate
from mlx_lm.generate import BatchGenerator
from datagen import SYSTEM_INTENT, build_prompt

MODEL = sys.argv[1] if len(sys.argv) > 1 else "./models/hybrid-fp16"
MAXTOK = 120

def prompt_ids(tok, c):
    msgs = [{"role": "system", "content": SYSTEM_INTENT},
            {"role": "user", "content": build_prompt(c)}]
    return tok.encode(tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False))

def pctl(xs, p):
    s = sorted(xs)
    return s[max(0, math.ceil(p * len(s)) - 1)]

def run_sequential(model, tok, P):
    mx.reset_peak_memory()
    starts, fins, toks, acc = [], [], 0, 0.0
    for ids in P:
        t0 = time.perf_counter()
        txt = generate(model, tok, prompt=ids, max_tokens=MAXTOK, verbose=False)
        dt = time.perf_counter() - t0
        starts.append(acc); acc += dt; fins.append(acc)
        toks += len(tok.encode(txt))
    return starts, fins, toks, mx.get_peak_memory() / 1e9

def run_static(model, tok, P, B):
    mx.reset_peak_memory()
    starts, fins, toks, acc = [], [], 0, 0.0
    for i in range(0, len(P), B):
        chunk = P[i:i + B]
        t0 = time.perf_counter()
        r = batch_generate(model, tok, prompts=chunk, max_tokens=MAXTOK, return_token_ids=True)
        w = time.perf_counter() - t0
        toks += sum(len(t) for t in r.token_ids)
        starts += [acc] * len(chunk)        # whole chunk starts together
        acc += w
        fins += [acc] * len(chunk)          # ...and returns together
    return starts, fins, toks, mx.get_peak_memory() / 1e9

def run_dynamic(model, tok, P, B):
    mx.reset_peak_memory()
    gen = BatchGenerator(model, stop_tokens=[[t] for t in tok.eos_token_ids],
                         completion_batch_size=B, prefill_batch_size=B, max_tokens=MAXTOK)
    t0 = time.perf_counter()
    uids = gen.insert(P, [MAXTOK] * len(P))
    first, fin, cnt = {}, {}, {u: 0 for u in uids}
    while resp := gen.next_generated():
        now = time.perf_counter() - t0
        for r in resp:
            first.setdefault(r.uid, now)
            if r.finish_reason is not None:
                fin[r.uid] = now
            if r.finish_reason != "stop":
                cnt[r.uid] += 1
    gen.close()
    starts = [first[u] for u in uids]
    fins = [fin[u] for u in uids]
    return starts, fins, sum(cnt.values()), mx.get_peak_memory() / 1e9

def metrics(name, starts, fins, toks, peak):
    n = len(fins)
    wall = max(fins)
    return (name, n / wall, toks / wall, pctl(fins, .5), pctl(fins, .95),
            sum(starts) / n, peak)

def main():
    print(f"loading {MODEL} ...")
    model, tok = load(MODEL)
    cases = [json.loads(l) for l in open("testcases.jsonl")]
    P = [prompt_ids(tok, c) for c in cases]
    batch_generate(model, tok, prompts=P[:4], max_tokens=16)  # warmup (compile/graph)

    rows = []
    print("sequential ..."); rows.append(metrics("Sequential", *run_sequential(model, tok, P)))
    for B in (1, 2, 4, 8):
        print(f"static B={B} ..."); rows.append(metrics(f"Static B={B}", *run_static(model, tok, P, B)))
    for B in (4, 8):
        print(f"dynamic B={B} ..."); rows.append(metrics(f"Dynamic B={B}", *run_dynamic(model, tok, P, B)))

    print(f"\n=== Phase 2 — Batching ({MODEL}, n={len(P)}, max_tokens={MAXTOK}) ===")
    print("latency model: 100 requests burst at t=0\n")
    print(f"{'strategy':<14}{'req/s':>7}{'tok/s':>8}{'P50 s':>8}{'P95 s':>8}"
          f"{'qwait s':>9}{'RAM GB':>8}")
    print("-" * 62)
    for name, rps, tps, p50, p95, qw, peak in rows:
        print(f"{name:<14}{rps:>7.2f}{tps:>8.1f}{p50:>8.1f}{p95:>8.1f}{qw:>9.1f}{peak:>8.2f}")

if __name__ == "__main__":
    main()
