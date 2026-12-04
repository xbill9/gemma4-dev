"""Summarise this run: E4B facts found per setting and length, against E2B on the same documents and questions.

python3 summary.py > summary.txt

E2B rows: retrieval from ../../../../local-llamacpp-3050oem-2b-q4_0/benchmarks/runs/2026-12-01-rag-e2b-3050oem/rag.jsonl,
whole document from .../2026-11-25-longctx-e2b-3050oem/longctx.jsonl (arm f16-draft). Same seeds, so every trial
pairs. Paired tests use the trial as the unit (the 8 facts of one reply are not independent): two-sided exact
sign test on per-trial differences, Holm over every E4B-vs-E2B test printed.
"""

import json, math, os, re, statistics
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
E2 = os.path.join(HERE, "../../../../local-llamacpp-3050oem-2b-q4_0/benchmarks/runs")
DEPTHS = [16384, 32768, 64000, 98304, 126976]
TASKS = ("recall", "link")
RET = ["e768s-8", "e768s-16", "e768s-32", "bm25s-8", "bm25s-16", "bm25s-32"]

e4 = [json.loads(l) for l in open(os.path.join(HERE, "rag.jsonl"))]
ne = [json.loads(l) for l in open(os.path.join(HERE, "rag-noembed.jsonl"))]
e2r = [json.loads(l) for l in open(os.path.join(E2, "2026-12-01-rag-e2b-3050oem/rag.jsonl"))]
e2l = [json.loads(l) for l in open(os.path.join(E2, "2026-11-25-longctx-e2b-3050oem/longctx.jsonl"))]


def key(s):
    return "whole" if s.startswith("full-") else s


A = {(key(r["setting"]), r["task"], r["depth"], r["trial"]): r for r in e4}
B = {(r["setting"], r["task"], r["depth"], r["trial"]): r for r in e2r if r["setting"] in RET}
B.update({("whole", r["task"], r["depth"], r["trial"]): r for r in e2l if r["arm"] == "f16-draft"})


def wilson(k, n, z=1.96):
    p, d = k / n, 1 + z * z / n
    c, h = p + z * z / (2 * n), z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (c - h) / d, (c + h) / d


def sign_p(up, dn):
    n = up + dn
    if n == 0:
        return 1.0
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(min(up, dn) + 1)) / 2**n)


SETS = ["whole"] + RET
print("E4B facts found of 80 per cell (10 trials x 8), Wilson 95% range; E2B on the same trials in [ ]\n")
for t in TASKS:
    print(f"{t}:".ljust(14) + "".join(f"{d:>22}" for d in DEPTHS) + f"{'all lengths, of 400':>26}")
    for s in SETS:
        line, ta, tb = s.ljust(14), 0, 0
        for d in DEPTHS:
            a = sum(A[(s, t, d, i)]["right"] for i in range(10))
            b = sum(B[(s, t, d, i)]["right"] for i in range(10))
            lo, hi = wilson(a, 80)
            line += f"{a:>4} ({lo:.2f}-{hi:.2f}) [{b:>2}]"
            ta, tb = ta + a, tb + b
        print(line + f"{ta:>14} [E2B {tb}]")
    print()

# paired E4B vs E2B, trial as unit, per setting x task (all lengths) and at 127k
tests = []
for t in TASKS:
    for s in SETS:
        for scope, ds in (("all", DEPTHS), ("127k", [126976])):
            diffs = [A[(s, t, d, i)]["right"] - B[(s, t, d, i)]["right"] for d in ds for i in range(10)]
            up, dn = sum(x > 0 for x in diffs), sum(x < 0 for x in diffs)
            tests.append([f"{t} {s} {scope}", sum(diffs), up, dn, sign_p(up, dn)])
m, run = len(tests), 0.0
for i, tst in enumerate(sorted(tests, key=lambda x: x[4])):
    run = max(run, min(1.0, (m - i) * tst[4]))
    tst.append(run)
print(f"E4B minus E2B, facts; trials ahead / behind; sign-test p; Holm over {m}")
for name, diff, up, dn, p, holm in tests:
    print(f"  {name:<24} {diff:+5d}  +{up:<3d} -{dn:<3d} p={p:.3g}  holm={holm:.3g}")

# sharing changes no answer: whole document at 16k, E4B alone vs EmbeddingGemma 2 loaded
same = sum(
    r["reply"] == A[("whole", r["task"], r["depth"], r["trial"])]["reply"] for r in ne
)
print(f"\nWhole-document replies at 16k, E4B alone vs beside EmbeddingGemma 2: {same} of {len(ne)} byte-identical")

# time per question and card memory
print("\nMedian wall seconds per question (E4B) [E2B]")
for s in SETS:
    line = f"  {s:<12}"
    for d in DEPTHS:
        a = statistics.median(A[(s, t, d, i)]["wall_s"] for t in TASKS for i in range(10))
        bs = [B[(s, t, d, i)].get("wall_s") for t in TASKS for i in range(10)]
        b = statistics.median(bs) if all(x is not None for x in bs) else None
        line += f"{a:>9.1f} [{b:.1f}]" if b is not None else f"{a:>9.1f} [-]"
    print(line)
mem = [int(r["gpu"].split(",")[2].strip().split()[0]) for r in e4]
print(f"\nCard memory in use during answers, MiB: min {min(mem)} max {max(mem)} (of 8192)")
idx = [json.loads(l) for l in open(os.path.join(HERE, "index.jsonl"))]
s127 = [x["embed_s"] for x in idx if x["depth"] == 126976]
print(f"EmbeddingGemma 2 index of a 127k-token document (300-char passages), median {statistics.median(s127):.1f} s")
