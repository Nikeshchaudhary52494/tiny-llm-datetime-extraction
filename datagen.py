"""Shared generator + prompt format. Train AND test import from here so the
date convention can never drift between them."""
import json, random
from datetime import date, timedelta

WEEKDAYS = ["Monday","Tuesday","Wednesday","Thursday","Friday","Saturday","Sunday"]
MONTHS = ["January","February","March","April","May","June","July","August",
          "September","October","November","December"]

TIMES = [
    ("4 PM","16:00"),("9 AM","09:00"),("11 AM","11:00"),("2 PM","14:00"),
    ("9:30 AM","09:30"),("3:45 PM","15:45"),("7:15 PM","19:15"),
    ("noon","12:00"),("midnight","00:00"),
    ("8 in the morning","08:00"),("6 in the evening","18:00"),("1 in the afternoon","13:00"),
    ("10:00","10:00"),("14:30","14:30"),("5 PM","17:00"),("8:00 AM","08:00"),
    ("12:30 PM","12:30"),("7 AM","07:00"),("10 PM","22:00"),("3 PM","15:00"),
]
TZS = [None]*8 + ["EST","PST","IST","GMT","UTC","CET"]
TEMPLATES = [
    "Call me {rel} at {time}.",
    "Can you ring me {rel} around {time}?",
    "Let's schedule the meeting for {rel} at {time}.",
    "Please follow up {rel} at {time}.",
    "I'll be available {rel} at {time}.",
    "Reschedule our call to {rel}, {time}.",
    "Book the appointment {rel} for {time}.",
    "Give me a call {rel} at {time}.",
]

# MUST stay byte-identical to the prompt used for the baseline eval.
SYSTEM = (
    "You extract scheduling info from the customer's message. "
    "You are given today's date. Output ONLY a JSON object with keys "
    '"date" (YYYY-MM-DD), "time" (24-hour HH:MM), and "timezone" '
    "(timezone abbreviation like EST/PST/UTC, or null). "
    "Rules: 'next <weekday>' means that weekday in the FOLLOWING calendar "
    "week (weeks start Monday). 'noon'=12:00, 'midnight'=00:00. "
    "No prose, no code fences, JSON only."
)

# Chain-of-thought variant: reason first, then emit the JSON on an 'Answer:' line.
SYSTEM_COT = (
    "You extract scheduling info from the customer's message. You are given today's date. "
    "First reason step by step to work out the date — count the days, handle month "
    "boundaries, and check weekdays carefully. Then on a final line write 'Answer: ' "
    'followed by a JSON object with keys "date" (YYYY-MM-DD), "time" (24-hour HH:MM), '
    'and "timezone" (abbreviation like EST/PST/UTC, or null). '
    "Rules: 'next <weekday>' means that weekday in the FOLLOWING calendar week "
    "(weeks start Monday). 'noon'=12:00, 'midnight'=00:00."
)

def human_date(d):
    return f"{d.day} {MONTHS[d.month-1]} {d.year}"

def coming_weekday(today, wd):
    days = (wd - today.weekday()) % 7
    if days == 0: days = 7
    return today + timedelta(days=days)

def next_week_weekday(today, wd):
    monday = today - timedelta(days=today.weekday())
    return monday + timedelta(days=7+wd)

def make_rel(today):
    kind = random.choice([
        "today","tomorrow","dat","in_days","in_weeks",
        "next_wd","coming_wd","explicit","in_a_week",
    ])
    if kind == "today":       return "today", today, {"kind":"today"}
    if kind == "tomorrow":    return "tomorrow", today + timedelta(days=1), {"kind":"offset","off":1,"unit":"days","raw_n":1}
    if kind == "dat":         return "the day after tomorrow", today + timedelta(days=2), {"kind":"offset","off":2,"unit":"days","raw_n":2}
    if kind == "in_a_week":   return "in a week", today + timedelta(days=7), {"kind":"offset","off":7,"unit":"weeks","raw_n":1}
    if kind == "in_days":
        n = random.randint(2,20)
        return f"in {n} days", today + timedelta(days=n), {"kind":"offset","off":n,"unit":"days","raw_n":n}
    if kind == "in_weeks":
        n = random.randint(1,4)
        return f"in {n} week{'s' if n>1 else ''}", today + timedelta(days=7*n), {"kind":"offset","off":7*n,"unit":"weeks","raw_n":n}
    if kind == "next_wd":
        wd = random.randint(0,6)
        return f"next {WEEKDAYS[wd]}", next_week_weekday(today, wd), {"kind":"next_wd","wd":wd}
    if kind == "coming_wd":
        wd = random.randint(0,6)
        phrase = random.choice([f"this coming {WEEKDAYS[wd]}", f"on {WEEKDAYS[wd]}"])
        return phrase, coming_weekday(today, wd), {"kind":"coming_wd","wd":wd}
    d = today + timedelta(days=random.randint(3,120))
    phrase = random.choice([
        f"on {MONTHS[d.month-1]} {d.day}",
        f"on {d.day} {MONTHS[d.month-1]}",
        f"on {MONTHS[d.month-1]} {d.day}, {d.year}",
    ])
    return phrase, d, {"kind":"explicit"}

def make_case(today):
    rel_phrase, target, meta = make_rel(today)
    time_phrase, time_val = random.choice(TIMES)
    tz = random.choice(TZS)
    text = random.choice(TEMPLATES).format(
        rel=rel_phrase, time=time_phrase + (f" {tz}" if tz else ""))
    return {"today": today.isoformat(), "today_human": human_date(today),
            "text": text, "date": target.isoformat(), "time": time_val,
            "timezone": tz, "meta": meta}

def month_len(d):
    nxt = date(d.year + (1 if d.month == 12 else 0),
               1 if d.month == 12 else d.month + 1, 1)
    return (nxt - timedelta(days=1)).day

def cot_reasoning(c):
    """Deterministic step-by-step derivation of the date (built from the known
    correct target, so the reasoning is always arithmetically right)."""
    today = date.fromisoformat(c["today"]); target = date.fromisoformat(c["date"])
    m = c["meta"]; k = m["kind"]
    tw, gw = today.strftime("%A"), target.strftime("%A")
    if k == "today":
        r = f"Today is {tw}, {c['today']}. The message refers to today, so the date is {c['today']} ({gw})."
    elif k == "offset":
        off = m["off"]
        if today.month == target.month:
            r = (f"Today is {tw}, {c['today']}. Add {off} day(s): {today.day}+{off}={target.day}, "
                 f"same month, giving {c['date']} ({gw}).")
        else:
            dim = month_len(today); to_end = dim - today.day; into = off - to_end
            r = (f"Today is {tw}, {c['today']}. Add {off} days. {today.strftime('%B')} has {dim} days, "
                 f"so {to_end} day(s) reach {today.year}-{today.month:02d}-{dim:02d} (month end), then "
                 f"{into} more into {target.strftime('%B')}, giving {c['date']} ({gw}).")
    elif k == "next_wd":
        wd = m["wd"]
        this_occ = today - timedelta(days=today.weekday()) + timedelta(days=wd)
        r = (f"Today is {tw}, {c['today']}. In the current week {WEEKDAYS[wd]} falls on {this_occ.isoformat()}; "
             f"'next {WEEKDAYS[wd]}' means the following week, so +7 days gives {c['date']} ({gw}).")
    elif k == "coming_wd":
        delta = (target - today).days
        r = (f"Today is {tw}, {c['today']}. The next {WEEKDAYS[m['wd']]} after today is {delta} day(s) "
             f"later, giving {c['date']} ({gw}).")
    else:
        r = (f"Today is {tw}, {c['today']}. The message states an explicit calendar date, "
             f"which is {c['date']} ({gw}).")
    tz = c["timezone"]
    r += f" Time is {c['time']}. Timezone is {tz if tz else 'null'}."
    return r

def format_answer_cot(c):
    return cot_reasoning(c) + "\nAnswer: " + format_answer(c)

def chat_example_cot(c):
    return {"messages": [
        {"role": "system", "content": SYSTEM_COT},
        {"role": "user", "content": build_prompt(c)},
        {"role": "assistant", "content": format_answer_cot(c)},
    ]}

# ------------------------------------------------------------------
# TIMESTAMP task: output ONE ISO-8601 timestamp (date, time, tz in one).
# Timezone rule: use the tz named in the message; if none -> default IST.
# ------------------------------------------------------------------
TZ_OFFSET = {"IST":"+05:30", "GMT":"+00:00", "UTC":"+00:00",
             "EST":"-05:00", "PST":"-08:00", "CET":"+01:00"}
DEFAULT_TZ = "IST"

def resolve_tz(tz):
    return tz if tz else DEFAULT_TZ

def timestamp_of(c):
    return f"{c['date']}T{c['time']}:00{TZ_OFFSET[resolve_tz(c['timezone'])]}"

SYSTEM_TS = (
    "You convert the customer's message into a single ISO-8601 timestamp. You are given today's "
    "date. First reason step by step: work out the date (count the days, check the month's length "
    "so the day is valid, check weekdays), the time (24-hour), and the timezone. Timezone: use the "
    "one named in the message (IST=+05:30, GMT/UTC=+00:00, EST=-05:00, PST=-08:00, CET=+01:00); if "
    "none is named, default to IST (+05:30). Then on a final line write 'Answer: ' followed by the "
    "timestamp as YYYY-MM-DDTHH:MM:SS±HH:MM. 'next <weekday>' means that weekday in the FOLLOWING "
    "calendar week (weeks start Monday). 'noon'=12:00, 'midnight'=00:00."
)

def cot_reasoning_ts(c):
    today = date.fromisoformat(c["today"]); target = date.fromisoformat(c["date"])
    m = c["meta"]; k = m["kind"]
    tw, gw = today.strftime("%A"), target.strftime("%A")
    dim = month_len(today); mon = today.strftime("%B")
    delta = (target - today).days
    if k == "today":
        r = f"Today is {tw}, {c['today']}. The message refers to today, so the date is {c['date']} ({gw})."
    elif k == "explicit":
        r = f"Today is {tw}, {c['today']}. The message names an explicit date, {c['date']} ({gw})."
    else:
        if k == "offset":
            off = m["off"]; src = f"That is +{off} day(s)"
        elif k == "next_wd":
            wd = m["wd"]; off = delta
            this_occ = today - timedelta(days=today.weekday()) + timedelta(days=wd)
            src = (f"This week's {WEEKDAYS[wd]} is {this_occ.isoformat()}; 'next {WEEKDAYS[wd]}' is the "
                   f"following week, so +{off} days")
        else:  # coming_wd
            wd = m["wd"]; off = delta
            src = f"The next {WEEKDAYS[wd]} after today is +{off} days"
        s = today.day + off
        if s <= dim:
            arith = f"day {today.day}+{off}={s}, and {mon} has {dim} days, so {s} is valid: {c['date']} ({gw})"
        else:
            arith = (f"day {today.day}+{off}={s}, but {mon} has only {dim} days, so {s}-{dim}={target.day} "
                     f"into {target.strftime('%B')}: {c['date']} ({gw})")
        r = f"Today is {tw}, {c['today']}. {src}. {arith}."
    res = resolve_tz(c["timezone"]); off_str = TZ_OFFSET[res]
    tzl = (f"Timezone {c['timezone']} = {off_str}." if c["timezone"]
           else f"No timezone given, so default IST = {off_str}.")
    return r + f" Time is {c['time']}. {tzl}"

def format_answer_ts(c):
    return cot_reasoning_ts(c) + "\nAnswer: " + timestamp_of(c)

def chat_example_ts(c):
    return {"messages": [
        {"role": "system", "content": SYSTEM_TS},
        {"role": "user", "content": build_prompt(c)},
        {"role": "assistant", "content": format_answer_ts(c)},
    ]}

# ------------------------------------------------------------------
# HYBRID task: model extracts INTENT (no arithmetic), Python resolves it.
# ------------------------------------------------------------------
SYSTEM_INTENT = (
    "You extract scheduling intent from the customer's message as JSON. You are given today's "
    "date but DO NOT compute the final date yourself — only identify the expression. Output ONLY "
    'a JSON object with these keys:\n'
    '"rel": one of "today", "offset_days", "offset_weeks", "next_weekday", "coming_weekday", "explicit".\n'
    '"n": the number — for offset_days (tomorrow=1, the day after tomorrow=2, "in N days"=N) and '
    'offset_weeks ("in a week"=1, "in N weeks"=N).\n'
    '"weekday": the weekday name — for next_weekday ("next <weekday>") and coming_weekday '
    '("this coming <weekday>" or "on <weekday>").\n'
    '"month","day","year": for explicit calendar dates ("on October 31"); include "year" only if '
    "the message states it.\n"
    '"time": 24-hour "HH:MM" (noon=12:00, midnight=00:00).\n'
    '"tz": timezone abbreviation if stated, else null.\n'
    "Include only the keys relevant to the chosen rel, plus time and tz. JSON only, no prose."
)

def intent_of(c):
    m = c["meta"]; k = m["kind"]
    if k == "today":
        it = {"rel": "today"}
    elif k == "offset":
        it = {"rel": "offset_days" if m["unit"] == "days" else "offset_weeks", "n": m["raw_n"]}
    elif k == "next_wd":
        it = {"rel": "next_weekday", "weekday": WEEKDAYS[m["wd"]]}
    elif k == "coming_wd":
        it = {"rel": "coming_weekday", "weekday": WEEKDAYS[m["wd"]]}
    else:
        tgt = date.fromisoformat(c["date"])
        it = {"rel": "explicit", "month": tgt.month, "day": tgt.day}
        if str(tgt.year) in c["text"]:
            it["year"] = tgt.year
    it["time"] = c["time"]
    it["tz"] = c["timezone"]
    return it

def chat_example_intent(c):
    return {"messages": [
        {"role": "system", "content": SYSTEM_INTENT},
        {"role": "user", "content": build_prompt(c)},
        {"role": "assistant", "content": json.dumps(intent_of(c), ensure_ascii=False)},
    ]}

def resolve_intent(intent, today_iso):
    """Deterministic: turn extracted intent + today into an ISO-8601 timestamp.
    All arithmetic lives here, so it is always correct."""
    today = date.fromisoformat(today_iso)
    k = intent.get("rel")
    if k == "today":
        d = today
    elif k == "offset_days":
        d = today + timedelta(days=int(intent["n"]))
    elif k == "offset_weeks":
        d = today + timedelta(days=7 * int(intent["n"]))
    elif k == "next_weekday":
        d = next_week_weekday(today, WEEKDAYS.index(intent["weekday"]))
    elif k == "coming_weekday":
        d = coming_weekday(today, WEEKDAYS.index(intent["weekday"]))
    elif k == "explicit":
        mo, day = int(intent["month"]), int(intent["day"])
        if intent.get("year"):
            d = date(int(intent["year"]), mo, day)
        else:
            d = date(today.year, mo, day)
            if d < today:
                d = date(today.year + 1, mo, day)
    else:
        raise ValueError(f"unknown rel {k!r}")
    tz = intent.get("tz") or "IST"
    return f"{d.isoformat()}T{intent['time']}:00{TZ_OFFSET[tz]}"

def build_prompt(c):
    return f"Today is {c['today_human']} ({c['today']}).\n\nCustomer: {c['text']}"

def format_answer(c):
    return json.dumps({"date": c["date"], "time": c["time"], "timezone": c["timezone"]},
                      ensure_ascii=False)

def chat_example(c):
    return {"messages": [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": build_prompt(c)},
        {"role": "assistant", "content": format_answer(c)},
    ]}
