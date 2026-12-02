import json, os, random
from datetime import date, timedelta
import datagen

random.seed(123)                       # same cases as non-CoT run, only targets differ
N_TRAIN, N_VALID = 1000, 200
start = date(2025, 1, 1)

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

os.makedirs("data/cot", exist_ok=True)
def dump(path, n):
    with open(path, "w") as f:
        for _ in range(n):
            f.write(json.dumps(datagen.chat_example_cot(fresh()), ensure_ascii=False) + "\n")

dump("data/cot/train.jsonl", N_TRAIN)
dump("data/cot/valid.jsonl", N_VALID)
print(f"wrote {N_TRAIN} train + {N_VALID} valid (CoT targets)")
print(f"guarded against {n_test} test cases — zero overlap\n")
for i, line in enumerate(open("data/cot/train.jsonl")):
    if i >= 4: break
    ex = json.loads(line)
    print("USER :", ex["messages"][1]["content"].replace("\n", " | "))
    print("ASST :", ex["messages"][2]["content"], "\n")
