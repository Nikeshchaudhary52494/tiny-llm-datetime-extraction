import json, os, random
from datetime import date, timedelta
import datagen

random.seed(123)                       # different from test set's seed 42
N_TRAIN, N_VALID = 1000, 200
start = date(2025, 1, 1)

# Load the 100-case test set and forbid any overlap (no train/test leakage).
seen = set()
for l in open("testcases.jsonl"):
    c = json.loads(l); seen.add((c["today"], c["text"]))
n_test = len(seen)

def fresh():
    while True:
        today = start + timedelta(days=random.randint(0, 1000))
        c = datagen.make_case(today)
        key = (c["today"], c["text"])
        if key not in seen:
            seen.add(key); return c

os.makedirs("data/plain", exist_ok=True)
def dump(path, n):
    with open(path, "w") as f:
        for _ in range(n):
            f.write(json.dumps(datagen.chat_example(fresh()), ensure_ascii=False) + "\n")

dump("data/plain/train.jsonl", N_TRAIN)
dump("data/plain/valid.jsonl", N_VALID)
print(f"wrote {N_TRAIN} train + {N_VALID} valid")
print(f"guarded against {n_test} test cases — zero overlap")
ex = json.loads(open("data/plain/train.jsonl").readline())
print("\nsample user :", ex["messages"][1]["content"].replace("\n", " | "))
print("sample gold :", ex["messages"][2]["content"])
