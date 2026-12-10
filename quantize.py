"""Phase 1 — Quantization study for the hybrid timestamp model.

Fuses the hybrid LoRA adapter into the base, then makes INT8 and INT4 copies
with mlx_lm, and benchmarks all three on testcases.jsonl:
  - model size   (sum of *.safetensors weight bytes)
  - inference    (generated tokens / sec, greedy)
  - accuracy     (end-to-end EXACT timestamp, model intent -> Python resolver)

    ./.venv/bin/python quantize.py            # build if missing, then bench
    ./.venv/bin/python quantize.py --rebuild  # force rebuild of variants

Matches eval_hybrid.py exactly (same prompts, greedy decode, resolver) so the
accuracy numbers line up with the rest of the study.
"""
import json, os, subprocess, sys, time, glob
from mlx_lm import load, generate
from datagen import SYSTEM_INTENT, build_prompt, timestamp_of, resolve_intent
from eval_hybrid import extract_json

BASE = "./models/qwen2.5-0.5b-instruct"
ADAPTER = "./adapters/hybrid"
VARIANTS = {  # label -> (path, build args for convert; None = fuse only)
    "FP16 (bf16)": ("./models/hybrid-fp16", None),
    "INT8":        ("./models/hybrid-int8", ["--q-bits", "8"]),
    "INT4":        ("./models/hybrid-int4", ["--q-bits", "4"]),
}

def run(cmd):
    print("  $", " ".join(cmd))
    subprocess.run(cmd, check=True)

def build(rebuild):
    fp16 = VARIANTS["FP16 (bf16)"][0]
    if rebuild or not os.path.isdir(fp16):
        print(f"[build] fuse adapter -> {fp16}")
        run([sys.executable, "-m", "mlx_lm", "fuse",
             "--model", BASE, "--adapter-path", ADAPTER, "--save-path", fp16])
    for label, (path, qargs) in VARIANTS.items():
        if qargs is None:
            continue
        if rebuild or not os.path.isdir(path):
            print(f"[build] quantize -> {path}")
            run([sys.executable, "-m", "mlx_lm", "convert",
                 "--hf-path", fp16, "--mlx-path", path, "-q", *qargs])

def weight_bytes(path):
    return sum(os.path.getsize(f) for f in glob.glob(os.path.join(path, "*.safetensors")))

def bench(path):
    model, tok = load(path)
    cases = [json.loads(l) for l in open("testcases.jsonl")]
    exact = gen_toks = 0
    gen_time = 0.0
    for i, c in enumerate(cases):
        gold = timestamp_of(c)
        msgs = [{"role": "system", "content": SYSTEM_INTENT},
                {"role": "user", "content": build_prompt(c)}]
        prompt = tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False)
        t0 = time.perf_counter()
        out = generate(model, tok, prompt=prompt, max_tokens=120, verbose=False)
        gen_time += time.perf_counter() - t0
        gen_toks += len(tok.encode(out))
        intent = extract_json(out)
        if intent is not None:
            try:
                if resolve_intent(intent, c["today"]) == gold:
                    exact += 1
            except Exception:
                pass
        print(f"\r  {i+1}/{len(cases)}", end="", flush=True)
    print()
    return len(cases), exact, gen_toks / gen_time

def main():
    rebuild = "--rebuild" in sys.argv
    build(rebuild)
    rows = []
    for label, (path, _) in VARIANTS.items():
        print(f"\n[bench] {label}  ({path})")
        mb = weight_bytes(path) / 2**20
        n, exact, tps = bench(path)
        rows.append((label, mb, tps, exact, n))

    fp16_mb = rows[0][1]
    fp16_acc = rows[0][3]
    print("\n\n=== Phase 1 — Quantization (hybrid model, n={}) ===".format(rows[0][4]))
    print(f"{'precision':<14}{'size(MB)':>10}{'vs FP16':>9}{'tok/s':>9}"
          f"{'exact':>8}{'acc%':>7}{'Δacc':>7}")
    print("-" * 64)
    for label, mb, tps, exact, n in rows:
        acc = 100 * exact / n
        print(f"{label:<14}{mb:>10.1f}{mb/fp16_mb:>8.2f}x{tps:>9.1f}"
              f"{exact:>5}/{n}{acc:>7.0f}{exact-fp16_acc:>+7}")

if __name__ == "__main__":
    main()
