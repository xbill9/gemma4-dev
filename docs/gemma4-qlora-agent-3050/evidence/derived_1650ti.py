"""1650 Ti figures for the QLoRA agent article, computed from both runs' committed files.

python3 derived_1650ti.py > derived_1650ti.txt
"""

import json, os, re, statistics
from collections import Counter
from math import comb

HERE = os.path.dirname(os.path.abspath(__file__))
RUN3 = os.path.join(HERE, "../../../local-llamacpp-3050oem-2b-q4_0/benchmarks/runs/2026-12-12-qlora-agent-e2b-3050oem")
RUN1 = os.path.join(HERE, "../../../local-llamacpp-1650ti-2b-q4_0/benchmarks/runs/2026-12-14-qlora-agent-1650ti")


def load(run):
    rows = [json.loads(l) for l in open(os.path.join(run, "tasks.jsonl"))]
    out = {}
    for x in rows:
        if x["session"] < 1000:
            out.setdefault(x["arm"], {})[(x["session"], x["task"])] = x
    return out


T3, T1 = load(RUN3), load(RUN1)
ARMS = [("e2b-lora-qat", "e2b-lora-qat-1650ti"), ("e2b", "e2b-1650ti")]


def summary(name, d):
    v = list(d.values())
    via = Counter(x.get("via") for x in v)
    w = [x["wall_s"] for x in v]
    print(
        f"{name}: right {sum(x['right'] for x in v)} of {len(v)}; submitted {via['tool']}, text {via['prose']}, "
        f"no answer {via[None]}; median s per task {statistics.median(w):.2f}, mean {statistics.mean(w):.2f}; "
        f"all {len(v)} {sum(w) / 3600:.2f} h"
    )
    return statistics.median(w), sum(w)


def mcnemar(a, b):
    ks = a.keys() & b.keys()
    x = sum(a[k]["right"] and not b[k]["right"] for k in ks)
    y = sum(b[k]["right"] and not a[k]["right"] for k in ks)
    n = x + y
    p = min(1.0, 2 * sum(comb(n, i) for i in range(min(x, y) + 1)) / 2**n) if n else 1.0
    return len(ks), x, y, p


print("== 500 test tasks per arm, seeds 0-49, same task design on both cards")
PADF = "/usr/share/doc/NVIDIA_GLX-1.0/README.txt"  # ws.py filler text; differs by driver version
for a3, a1 in ARMS:
    m3, s3 = summary(f"3050 {a3}", T3[a3])
    m1, s1 = summary(f"1650 Ti {a1}", T1[a1])
    print(f"  1650 Ti / 3050 median time per task: {m1 / m3:.2f}x; total task time {s1 / s3:.2f}x")
    same = sum(
        T3[a3][k]["question"] == T1[a1][k]["question"] and str(T3[a3][k]["truth"]) == str(T1[a1][k]["truth"])
        for k in T3[a3].keys() & T1[a1].keys()
    )
    print(f"  tasks with the same question and answer on both cards: {same}")

print("\n== across cards the workspaces differ (filler text comes from each host's NVIDIA driver README),")
print("   so the cards are compared unpaired: Fisher exact, two-sided, right/wrong of 500 each")
from scipy.stats import fisher_exact

for a3, a1 in ARMS:
    r3, r1 = sum(x["right"] for x in T3[a3].values()), sum(x["right"] for x in T1[a1].values())
    print(f"1650 Ti {a1} {r1}/500 vs 3050 {a3} {r3}/500: p {fisher_exact([[r1, 500 - r1], [r3, 500 - r3]])[1]:.2g}")
print("\n== paired exact test on the 1650 Ti (same host, same tasks): only first right / only second right, p")
n, x, y, p = mcnemar(T1["e2b-lora-qat-1650ti"], T1["e2b-1650ti"])
print(f"1650 Ti adapter vs 1650 Ti plain E2B: {n} pairs, {x} / {y}, p {p:.2g}")
