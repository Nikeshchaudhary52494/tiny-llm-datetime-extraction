"""Independent verifier for the TIMESTAMP dataset. Re-derives each label from
the text with separate code. Checks:
  - the timestamp is a REAL datetime (catches Feb 30, Nov 31, etc.)
  - date matches the relative/explicit expression (day deltas, weekdays)
  - offset obeys the rule: named tz -> its offset; none -> IST (+05:30)
  - the reasoning contains the final date (CoT self-consistency)
Gate: 0 bad before training."""
import json, re, sys
from datetime import date, datetime, timedelta

WD = {w.lower(): i for i, w in enumerate(
    ["Monday","Tuesday","Wednesday","Thursday","Friday","Saturday","Sunday"])}
MO = {m.lower(): i+1 for i, m in enumerate(
    ["January","February","March","April","May","June","July","August",
     "September","October","November","December"])}
OFFSET = {"IST":"+05:30","GMT":"+00:00","UTC":"+00:00",
          "EST":"-05:00","PST":"-08:00","CET":"+01:00"}
TS_RE = re.compile(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}[+-]\d{2}:\d{2}")

def parse(rec):
    user = rec["messages"][1]["content"]; content = rec["messages"][2]["content"]
    today = re.search(r"\((\d{4}-\d{2}-\d{2})\)", user).group(1)
    text = user.split("Customer:", 1)[1].strip()
    ts = TS_RE.findall(content)[-1]
    reasoning = content.split("Answer:")[0]
    return today, text, ts, reasoning

def check(today_iso, text, ts, reasoning):
    e = []
    try:
        dt = datetime.fromisoformat(ts)            # catches impossible dates
    except Exception:
        return [f"INVALID timestamp {ts!r}"]
    today = date.fromisoformat(today_iso); gd = dt.date()
    delta = (gd - today).days; t = text.lower()

    if "day after tomorrow" in t:
        if delta != 2: e.append(f"day-after-tomorrow delta={delta}")
    elif "tomorrow" in t:
        if delta != 1: e.append(f"tomorrow delta={delta}")
    elif "in a week" in t:
        if delta != 7: e.append(f"in-a-week delta={delta}")
    elif (m := re.search(r"in (\d+) days", t)):
        if delta != int(m.group(1)): e.append(f"in {m.group(1)}d delta={delta}")
    elif (m := re.search(r"in (\d+) week", t)):
        if delta != 7*int(m.group(1)): e.append(f"in {m.group(1)}w delta={delta}")

    wd = re.search(r"(next|this coming|on)\s+(" + "|".join(WD) + r")", t)
    ex = (re.search(r"on (\d{1,2}) (" + "|".join(MO) + r")", t)
          or re.search(r"on (" + "|".join(MO) + r") (\d{1,2})", t))
    if re.search(r"\btoday\b", t) and not wd and not ex and delta != 0:
        e.append(f"today delta={delta}")
    if wd:
        if gd.weekday() != WD[wd.group(2)]:
            e.append(f"weekday want {wd.group(2)} got {gd.strftime('%A')}")
        if delta <= 0: e.append(f"weekday past delta={delta}")
    if ex and not wd:
        g = ex.groups()
        if g[0] in MO: mo, day = MO[g[0]], int(g[1])
        else:          day, mo = int(g[0]), MO[g[1]]
        if (gd.month, gd.day) != (mo, day):
            e.append(f"explicit want {mo:02d}-{day:02d} got {gd.month:02d}-{gd.day:02d}")

    present = [z for z in OFFSET if re.search(rf"\b{z}\b", text)]
    want = OFFSET[present[0]] if present else OFFSET["IST"]
    if ts[-6:] != want:
        e.append(f"offset want {want} ({present or 'default IST'}) got {ts[-6:]}")
    if reasoning and ts[:10] not in reasoning:
        e.append("reasoning omits date")
    return e

def main():
    files = sys.argv[1:] or ["data/timestamp/train.jsonl", "data/timestamp/valid.jsonl"]
    total = bad = 0
    for fn in files:
        n = b = 0
        for line in open(fn):
            today, text, ts, reasoning = parse(json.loads(line))
            n += 1; total += 1
            errs = check(today, text, ts, reasoning)
            if errs:
                b += 1; bad += 1
                if b <= 6:
                    print(f"  [{fn}] {text!r} today={today} ts={ts}\n     -> {errs}")
        print(f"{fn:22s}: {n-b:4d}/{n} OK" + ("" if not b else f"  ❌ {b} BAD"))
    print("-"*50)
    print(f"✅ ALL {total} timestamps verified correct — safe to train" if not bad
          else f"❌ {bad}/{total} WRONG — fix before training")
    sys.exit(1 if bad else 0)

if __name__ == "__main__":
    main()
