"""Eval harness. No arg = baseline. With an adapter path = fine-tuned.
  ./.venv/bin/python eval.py              # baseline
  ./.venv/bin/python eval.py ./adapters   # fine-tuned
"""
import json, re, sys
from mlx_lm import load, generate
from datagen import SYSTEM, SYSTEM_COT, build_prompt

MODEL = "./models/qwen2.5-0.5b-instruct"
ADAPTER = sys.argv[1] if len(sys.argv) > 1 else None
COT = len(sys.argv) > 2 and sys.argv[2] == "cot"
SYS = SYSTEM_COT if COT else SYSTEM
MAXTOK = 300 if COT else 80

def extract_json(text):
    # take the LAST {...} object (CoT puts the answer after the reasoning)
    for m in reversed(re.findall(r"\{[^{}]*\}", text)):
        try: return json.loads(m)
        except Exception: continue
    return None

def norm_time(t):
    if t is None: return None
    t = str(t).strip()
    m = re.match(r"^(\d{1,2}):(\d{2})", t)
    return f"{int(m.group(1)):02d}:{m.group(2)}" if m else t

def norm_tz(z):
    if z is None: return None
    z = str(z).strip()
    return None if z.lower() in ("null","none","") else z.upper()

def main():
    cases = [json.loads(l) for l in open("testcases.jsonl")]
    tag = f"fine-tuned ({ADAPTER})" if ADAPTER else "BASELINE (no fine-tune)"
    print(f"loading {MODEL}" + (f" + adapter {ADAPTER}" if ADAPTER else "") + " ...")
    model, tok = load(MODEL, adapter_path=ADAPTER)
    date_ok=time_ok=tz_ok=full_ok=parse_ok=0
    fails=[]
    for i,c in enumerate(cases):
        msgs=[{"role":"system","content":SYS},
              {"role":"user","content":build_prompt(c)}]
        prompt=tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False)
        out=generate(model, tok, prompt=prompt, max_tokens=MAXTOK, verbose=False)
        pred=extract_json(out)
        if pred is None:
            fails.append((i,c,pred)); print(f"\r  {i+1}/{len(cases)}",end="",flush=True); continue
        parse_ok+=1
        d_ok=(pred.get("date") or None)==c["date"]
        t_ok=norm_time(pred.get("time"))==c["time"]
        z_ok=norm_tz(pred.get("timezone"))==norm_tz(c["timezone"])
        date_ok+=d_ok; time_ok+=t_ok; tz_ok+=z_ok
        if d_ok and t_ok and z_ok: full_ok+=1
        else: fails.append((i,c,pred))
        print(f"\r  {i+1}/{len(cases)}",end="",flush=True)
    n=len(cases)
    print(f"\n\n=== {tag} — n={n} ===")
    print(f"parseable JSON  : {parse_ok}/{n} ({100*parse_ok//n}%)")
    print(f"date correct    : {date_ok}/{n} ({100*date_ok//n}%)")
    print(f"time correct    : {time_ok}/{n} ({100*time_ok//n}%)")
    print(f"timezone correct: {tz_ok}/{n} ({100*tz_ok//n}%)")
    print(f"ALL THREE right : {full_ok}/{n} ({100*full_ok//n}%)")
    for i,c,pred in fails[:10]:
        print(f"[{i}] {c['text']!r} today={c['today']}")
        print(f"     gold: {c['date']} {c['time']} {c['timezone']} | pred: {pred}")

if __name__=="__main__":
    main()
