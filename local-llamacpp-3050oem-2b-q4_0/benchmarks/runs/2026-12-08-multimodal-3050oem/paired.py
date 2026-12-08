"""Exact McNemar tests on ChartQA/AI2D settings, Holm-corrected. python3 paired.py > paired.txt"""
import json
from math import comb
rows = [json.loads(l) for l in open("results.jsonl")]
R = {(r["setting"], r["set"], r["id"]): bool(r.get("right")) for r in rows
     if r["set"] in ("chartqa", "ai2d") and not r.get("error")}
def mc(a, b, s):
    ids = [k[2] for k in R if k[0] == a and k[1] == s]
    x = sum(R[(a, s, i)] and not R[(b, s, i)] for i in ids)
    y = sum(R[(b, s, i)] and not R[(a, s, i)] for i in ids)
    n, k = x + y, min(x, y)
    return x, y, (min(1, 2 * sum(comb(n, j) for j in range(k + 1)) / 2 ** n) if n else 1)
pairs = []
for m in ["E2B", "E4B", "12B"]:
    for s in ["chartqa", "ai2d"]:
        pairs += [(f"{m}-img280", f"{m}-img70", s), (f"{m}-img1120", f"{m}-img280", s), (f"{m}-img70", f"{m}-blind", s)]
for s in ["chartqa", "ai2d"]:
    for t in ["280", "1120"]:
        pairs += [(f"E4B-img{t}", f"E2B-img{t}", s), (f"12B-img{t}", f"E4B-img{t}", s)]
res = [(a, b, s, *mc(a, b, s)) for a, b, s in pairs]
order = sorted(range(len(res)), key=lambda i: res[i][5]); m = len(res); adj = [0] * m; run = 0
for rank, i in enumerate(order):
    run = max(run, min(1, (m - rank) * res[i][5])); adj[i] = run
for (a, b, s, x, y, p), q in zip(res, adj):
    print(f"{s:7} {a:12} vs {b:12} only-first {x:3} only-second {y:3} p={p:.2g} holm={q:.2g} {'*' if q < 0.05 else ''}")
