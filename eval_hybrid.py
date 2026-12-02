"""Hybrid eval: model extracts intent JSON -> Python resolver builds the
timestamp -> compare to gold.
  ./.venv/bin/python eval_intent.py ./adapters_intent
"""
import json, re, sys
from datetime import datetime
from mlx_lm import load, generate
from datagen import SYSTEM_INTENT, build_prompt, timestamp_of, resolve_intent

MODEL = "./models/qwen2.5-0.5b-instruct"
ADAPTER = sys.argv[1] if len(sys.argv) > 1 else None

def extract_json(text):
    for m in reversed(re.findall(r"\{[^{}]*\}", text)):
        try: return json.loads(m)
        except Exception: continue
    return None

def valid_dt(ts):
    try: datetime.fromisoformat(ts); return True
    except Exception: return False

def main():
    cases = [json.loads(l) for l in open("testcases.jsonl")]
    tag = f"HYBRID ({ADAPTER})" if ADAPTER else "HYBRID baseline"
    print(f"loading {MODEL}" + (f" + {ADAPTER}" if ADAPTER else "") + " ...")
    model, tok = load(MODEL, adapter_path=ADAPTER)
    exact=valid=datep=timep=offp=intent_ok=0
    fails=[]
    for i,c in enumerate(cases):
        gold = timestamp_of(c)
        msgs=[{"role":"system","content":SYSTEM_INTENT},
              {"role":"user","content":build_prompt(c)}]
        prompt=tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False)
        out=generate(model, tok, prompt=prompt, max_tokens=120, verbose=False)
        intent=extract_json(out)
        print(f"\r  {i+1}/{len(cases)}", end="", flush=True)
        if intent is None:
            fails.append((i,c,gold,"<no json>","")); continue
        intent_ok+=1
        try:
            ts=resolve_intent(intent, c["today"])
        except Exception as ex:
            fails.append((i,c,gold,f"resolve-err: {ex}",intent)); continue
        if valid_dt(ts): valid+=1
        if ts==gold: exact+=1
        if ts[:10]==gold[:10]: datep+=1
        if ts[11:16]==gold[11:16]: timep+=1
        if ts[-6:]==gold[-6:]: offp+=1
        if ts!=gold: fails.append((i,c,gold,ts,intent))
    n=len(cases)
    print(f"\n\n=== {tag} — n={n} ===")
    print(f"intent parseable : {intent_ok}/{n}")
    print(f"VALID datetime   : {valid}/{n} ({100*valid//n}%)")
    print(f"date part correct: {datep}/{n} ({100*datep//n}%)")
    print(f"time part correct: {timep}/{n} ({100*timep//n}%)")
    print(f"offset correct   : {offp}/{n} ({100*offp//n}%)")
    print(f"EXACT timestamp  : {exact}/{n} ({100*exact//n}%)")
    print("\n--- first 12 misses ---")
    for i,c,gold,got,intent in fails[:12]:
        print(f"[{i}] {c['text']!r} today={c['today']}")
        print(f"     gold={gold}  got={got}")
        print(f"     intent={intent}")

if __name__ == "__main__":
    main()
