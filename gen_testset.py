import json, random
from datetime import date, timedelta

random.seed(42)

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
    if kind == "today":       return "today", today
    if kind == "tomorrow":    return "tomorrow", today + timedelta(days=1)
    if kind == "dat":         return "the day after tomorrow", today + timedelta(days=2)
    if kind == "in_a_week":   return "in a week", today + timedelta(days=7)
    if kind == "in_days":
        n = random.randint(2,20)
        return f"in {n} days", today + timedelta(days=n)
    if kind == "in_weeks":
        n = random.randint(1,4)
        return f"in {n} week{'s' if n>1 else ''}", today + timedelta(days=7*n)
    if kind == "next_wd":
        wd = random.randint(0,6)
        return f"next {WEEKDAYS[wd]}", next_week_weekday(today, wd)
    if kind == "coming_wd":
        wd = random.randint(0,6)
        phrase = random.choice([f"this coming {WEEKDAYS[wd]}", f"on {WEEKDAYS[wd]}"])
        return phrase, coming_weekday(today, wd)
    # explicit calendar date
    d = today + timedelta(days=random.randint(3,120))
    phrase = random.choice([
        f"on {MONTHS[d.month-1]} {d.day}",
        f"on {d.day} {MONTHS[d.month-1]}",
        f"on {MONTHS[d.month-1]} {d.day}, {d.year}",
    ])
    return phrase, d

def make_case(today):
    rel_phrase, target = make_rel(today)
    time_phrase, time_val = random.choice(TIMES)
    tz = random.choice(TZS)
    text = random.choice(TEMPLATES).format(
        rel=rel_phrase, time=time_phrase + (f" {tz}" if tz else ""))
    return {
        "today": today.isoformat(),
        "today_human": human_date(today),
        "text": text,
        "date": target.isoformat(),
        "time": time_val,
        "timezone": tz,
    }

# --- self-checks: ground-truth date math must be consistent ---
assert next_week_weekday(date(2026,12,2), 4).isoformat() == "2026-12-11", "next-week rule"
assert coming_weekday(date(2026,12,2), 3).isoformat() == "2026-12-03", "coming rule"

cases = [{  # case 0 = user's canonical example, fixed
    "today": "2026-12-02", "today_human": "2 December 2026",
    "text": "Call me next Friday at 4 PM.",
    "date": "2026-12-11", "time": "16:00", "timezone": None,
}]
start = date(2026,1,1)
for _ in range(99):
    today = start + timedelta(days=random.randint(0,700))
    cases.append(make_case(today))

with open("testcases.jsonl","w") as f:
    for c in cases:
        f.write(json.dumps(c)+"\n")
print(f"wrote {len(cases)} cases to testcases.jsonl")
print("sample:", json.dumps(cases[1]))
