"""Timestamp eval. gold = single ISO-8601 timestamp (IST default).
  ./.venv/bin/python eval_ts.py               # baseline (base model)
  ./.venv/bin/python eval_ts.py ./adapters_ts # fine-tuned
"""
import json, re, sys
from datetime import datetime
from mlx_lm import load, generate
from datagen import SYSTEM_TS, build_prompt, timestamp_of

MODEL = "./models/qwen2.5-0.5b-instruct"
ADAPTER = sys.argv[1] if len(sys.argv) > 1 else None
TS_RE = re.compile(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}[+-]\d{2}:\d{2}")

def extract_ts(text):
    ms = TS_RE.findall(text)
    return ms[-1] if ms else None

def valid_dt(ts):
    try: datetime.fromisoformat(ts); return True
    except Exception: return False

def main():
    cases = [json.loads(l) for l in open("testcases.jsonl")]
    tag = f"TIMESTAMP fine-tuned ({ADAPTER})" if ADAPTER else "TIMESTAMP baseline"
    print(f"loading {MODEL}" + (f" + {ADAPTER}" if ADAPTER else "") + " ...")
    model, tok = load(MODEL, adapter_path=ADAPTER)
    full=datep=timep=offp=valid=produced=0
    fails=[]
    for i,c in enumerate(cases):
        gold = timestamp_of(c)
        msgs=[{"role":"system","content":SYSTEM_TS},
              {"role":"user","content":build_prompt(c)}]
        prompt=tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False)
        out=generate(model, tok, prompt=prompt, max_tokens=320, verbose=False)
        ts=extract_ts(out)
        print(f"\r  {i+1}/{len(cases)}", end="", flush=True)
        if ts is None:
            fails.append((i,c,gold,"<none>")); continue
        produced+=1
        if valid_dt(ts): valid+=1
        if ts==gold: full+=1
        if ts[:10]==gold[:10]: datep+=1
        if ts[11:16]==gold[11:16]: timep+=1
        if ts[-6:]==gold[-6:]: offp+=1
        if ts!=gold: fails.append((i,c,gold,ts))
    n=len(cases)
    print(f"\n\n=== {tag} — n={n} ===")
    print(f"timestamp produced : {produced}/{n}")
    print(f"VALID datetime     : {valid}/{n} ({100*valid//n}%)   <- no Feb 30 etc.")
    print(f"date part correct  : {datep}/{n} ({100*datep//n}%)")
    print(f"time part correct  : {timep}/{n} ({100*timep//n}%)")
    print(f"offset correct     : {offp}/{n} ({100*offp//n}%)")
    print(f"EXACT timestamp    : {full}/{n} ({100*full//n}%)")
    print("\n--- first 12 misses ---")
    for i,c,gold,got in fails[:12]:
        print(f"[{i}] {c['text']!r} today={c['today']}")
        print(f"     gold={gold}  got={got}")

if __name__ == "__main__":
    main()
