"""Independent label checker. Re-derives each answer FROM THE TEXT using
separate code (not the generator), so a generator bug can't slip through.
Checks convention-independent invariants:
  - weekday words  -> gold date's weekday must match, and be in the future
  - 'in N days/weeks', tomorrow, etc. -> exact day delta
  - explicit 'on <Month> <day>' -> month/day match
  - timezone token present/absent in text <-> gold timezone
Gate: must report 0 bad before training."""
import json, re
from datetime import date

WD = {w.lower(): i for i, w in enumerate(
    ["Monday","Tuesday","Wednesday","Thursday","Friday","Saturday","Sunday"])}
MO = {m.lower(): i+1 for i, m in enumerate(
    ["January","February","March","April","May","June","July","August",
     "September","October","November","December"])}
TZSET = {"EST","PST","IST","GMT","UTC","CET"}

def parse_record(rec):
    reasoning = ""
    if "messages" in rec:
        user = rec["messages"][1]["content"]
        content = rec["messages"][2]["content"]
        gold = json.loads(re.findall(r"\{[^{}]*\}", content)[-1])  # last JSON (after CoT)
        today = re.search(r"\((\d{4}-\d{2}-\d{2})\)", user).group(1)
        text = user.split("Customer:", 1)[1].strip()
        reasoning = content.split("Answer:")[0] if "Answer:" in content else ""
    else:  # testcases.jsonl flat format
        today, text = rec["today"], rec["text"]
        gold = {"date": rec["date"], "time": rec["time"], "timezone": rec["timezone"]}
    return today, text, gold, reasoning

def check(today_iso, text, gold):
    e = []
    today = date.fromisoformat(today_iso)
    try:
        gd = date.fromisoformat(gold["date"])
    except Exception:
        return [f"unparseable date {gold['date']!r}"]
    if not re.fullmatch(r"([01]\d|2[0-3]):[0-5]\d", str(gold["time"])):
        e.append(f"bad time format {gold['time']!r}")
    tz = gold["timezone"]
    if tz is not None and tz not in TZSET:
        e.append(f"unknown tz {tz!r}")
    delta = (gd - today).days
    t = text.lower()

    # timezone consistency
    present = [z for z in TZSET if re.search(rf"\b{z}\b", text)]
    if present and tz != present[0]:
        e.append(f"tz mismatch: text={present} gold={tz}")
    if not present and tz is not None:
        e.append(f"tz hallucinated: text has none, gold={tz}")

    wd = re.search(r"(next|this coming|on)\s+(" + "|".join(WD) + r")", t)
    ex = (re.search(r"on (\d{1,2}) (" + "|".join(MO) + r")", t)
          or re.search(r"on (" + "|".join(MO) + r") (\d{1,2})", t))

    # day-delta invariants (order matters: 'day after tomorrow' before 'tomorrow')
    if "day after tomorrow" in t:
        if delta != 2: e.append(f"day-after-tomorrow: delta={delta}")
    elif "tomorrow" in t:
        if delta != 1: e.append(f"tomorrow: delta={delta}")
    elif "in a week" in t:
        if delta != 7: e.append(f"in-a-week: delta={delta}")
    elif m := re.search(r"in (\d+) days", t):
        if delta != int(m.group(1)): e.append(f"in {m.group(1)} days: delta={delta}")
    elif m := re.search(r"in (\d+) week", t):
        if delta != 7*int(m.group(1)): e.append(f"in {m.group(1)} weeks: delta={delta}")
    elif re.search(r"\btoday\b", t) and not wd and not ex:
        if delta != 0: e.append(f"today: delta={delta}")

    # weekday invariant (convention-independent: name + must be future)
    if wd:
        if gd.weekday() != WD[wd.group(2)]:
            e.append(f"weekday: want {wd.group(2)}, got {gd.strftime('%A')}")
        if delta <= 0:
            e.append(f"weekday in past/today: delta={delta}")

    # explicit calendar date
    if ex and not wd:
        g = ex.groups()
        if g[0] in MO: mo, day = MO[g[0]], int(g[1])
        else:          day, mo = int(g[0]), MO[g[1]]
        if (gd.month, gd.day) != (mo, day):
            e.append(f"explicit: want {mo:02d}-{day:02d}, got {gd.month:02d}-{gd.day:02d}")
    return e

def main():
    import sys
    files = sys.argv[1:] or ["data/plain/train.jsonl", "data/plain/valid.jsonl", "testcases.jsonl"]
    total = bad = 0
    for fn in files:
        n = b = 0
        for line in open(fn):
            today, text, gold, reasoning = parse_record(json.loads(line))
            n += 1; total += 1
            errs = check(today, text, gold)
            if reasoning and gold["date"] not in reasoning:
                errs.append("reasoning omits the gold date (CoT inconsistent)")
            if errs:
                b += 1; bad += 1
                if b <= 5:
                    print(f"  [{fn}] today={today} {text!r}\n     gold={gold} -> {errs}")
        print(f"{fn:24s}: {n-b:4d}/{n} OK" + (f"  ❌ {b} BAD" if b else "  ✅"))
    print("-"*50)
    if bad == 0:
        print(f"✅ ALL {total} labels verified correct — safe to train")
    else:
        print(f"❌ {bad}/{total} labels WRONG — fix generator before training")
    import sys; sys.exit(1 if bad else 0)

if __name__ == "__main__":
    main()
