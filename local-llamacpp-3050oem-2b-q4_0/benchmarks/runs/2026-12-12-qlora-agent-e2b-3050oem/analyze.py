"""Scores, per-kind breakdown, train/test overlap and exact paired tests for the qlora-agent run.

    python3 analyze.py > analysis.txt
"""

import json
from collections import Counter, defaultdict
from math import comb

R = [json.loads(l) for l in open("tasks.jsonl")]
ARMS = ["e2b", "e4b", "12b", "e2b-lora-qat", "e2b-lora-bf16"]
test = {a: {(x["session"], x["task"]): x for x in R if x["arm"] == a and x["session"] < 1000} for a in ARMS}
train = [x for x in R if x["arm"] == "12b" and x["session"] >= 1000]

print("== scores on the 500 test tasks (seeds 0-49)")
for a in ARMS:
    v = test[a].values()
    print(f"{a:15s} {len(v)} tasks  right {sum(x['right'] for x in v):3d}  "
          f"via {dict(Counter(x.get('via') for x in v))}  "
          f"mean tool calls {sum(x['tool_calls'] for x in v) / len(v):.2f}  "
          f"mean wall {sum(x['wall_s'] for x in v) / len(v):.1f} s")

print("\n== right by task kind")
kinds = sorted({x["kind"] for x in test["e2b"].values()})
print(f"{'kind':10s} {'n':>4s} " + " ".join(f"{a:>14s}" for a in ARMS))
for k in kinds:
    n = sum(x["kind"] == k for x in test["e2b"].values())
    print(f"{k:10s} {n:4d} " + " ".join(f"{sum(x['right'] for x in test[a].values() if x['kind'] == k):14d}" for a in ARMS))

print("\n== train/test overlap")
tq = {(x["question"], str(x["truth"])) for x in train}
te = {(x["question"], str(x["truth"])) for x in test["e2b"].values()}
print(f"test tasks whose (question, answer) pair appears in training: {len(te & tq)} of {len(te)}")
print(f"test tasks whose question text appears in training: {len({q for q, _ in te} & {q for q, _ in tq})} of {len(te)}")
ta = Counter(str(x["truth"]) for x in train)
print(f"test tasks whose answer string appears anywhere as a training answer: "
      f"{sum(str(x['truth']) in ta for x in test['e2b'].values())} of 500")


def mcnemar(a, b):
    keys = test[a].keys() & test[b].keys()
    b10 = sum(test[a][k]["right"] and not test[b][k]["right"] for k in keys)
    b01 = sum(test[b][k]["right"] and not test[a][k]["right"] for k in keys)
    n = b10 + b01
    p = min(1.0, 2 * sum(comb(n, i) for i in range(min(b10, b01) + 1)) / 2**n) if n else 1.0
    return len(keys), b10, b01, p


print("\n== paired exact tests (two-sided McNemar): only-A right, only-B right, p")
for a, b in [("e2b-lora-qat", "e2b"), ("e2b-lora-bf16", "e2b"), ("e2b-lora-qat", "e2b-lora-bf16"),
             ("e2b-lora-qat", "12b"), ("e2b-lora-bf16", "12b"), ("12b", "e2b"), ("e4b", "e2b")]:
    n, x, y, p = mcnemar(a, b)
    print(f"{a:15s} vs {b:15s} n {n}  {x:3d} / {y:3d}  p {p:.3g}")
