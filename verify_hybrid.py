"""Verify the INTENT dataset: resolve each intent with the Python resolver,
then run the same independent text-based checks used for the timestamp data
(day deltas, weekdays, explicit dates, offset rule, real-date validity).
If resolve(intent) matches the text, the intent label is correct."""
import json, re, sys
from datagen import resolve_intent
from verify_timestamp import check   # reused independent invariant checker

def parse(rec):
    user = rec["messages"][1]["content"]; content = rec["messages"][2]["content"]
    today = re.search(r"\((\d{4}-\d{2}-\d{2})\)", user).group(1)
    text = user.split("Customer:", 1)[1].strip()
    intent = json.loads(content)
    return today, text, intent

def main():
    files = sys.argv[1:] or ["data/hybrid/train.jsonl", "data/hybrid/valid.jsonl"]
    total = bad = 0
    for fn in files:
        n = b = 0
        for line in open(fn):
            today, text, intent = parse(json.loads(line))
            n += 1; total += 1
            try:
                ts = resolve_intent(intent, today)
                errs = check(today, text, ts, "")
            except Exception as ex:
                errs = [f"resolve failed: {ex}"]
            if errs:
                b += 1; bad += 1
                if b <= 6:
                    print(f"  [{fn}] {text!r} today={today} intent={intent}\n     -> {errs}")
        print(f"{fn:24s}: {n-b:4d}/{n} OK" + ("" if not b else f"  ❌ {b} BAD"))
    print("-"*50)
    print(f"✅ ALL {total} intents resolve correctly — safe to train" if not bad
          else f"❌ {bad}/{total} WRONG — fix before training")
    sys.exit(1 if bad else 0)

if __name__ == "__main__":
    main()
