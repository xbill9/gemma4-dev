#!/usr/bin/env python3
"""Gemini 4 Helium on AIME 2025 I and II, 2026-12-18, beside Hydrogen and Neon started at the same moment,
computed from the saved replies in aime1/ and aime2/. Costs are the token counts each reply reported
(prompt, answer and thinking) times the list price in models.json (pricing-2026-12-18.txt). Exact McNemar
p for paired comparisons; Wilson 95% range for each score. Writes derived.txt beside this file.
"""

import json
import math
import os
import statistics

HERE = os.path.dirname(os.path.abspath(__file__))
MODELS = json.load(open(os.path.join(HERE, "models.json")))


def rows(half, name):
    p = os.path.join(HERE, half, name + ".jsonl")
    return {r["id"]: r for r in map(json.loads, open(p)) if "id" in r} if os.path.exists(p) else {}


def wilson(k, n, z=1.959964):
    if n == 0:
        return 0, 0
    c = (k / n + z * z / (2 * n)) / (1 + z * z / n)
    h = z * math.sqrt(k / n * (1 - k / n) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return max(0, c - h), min(1, c + h)


def mcnemar(b, c):
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2**n)


def cost(r, m):
    return (r.get("prompt_tokens", 0) * m["price_in"] + (r.get("completion_tokens", 0) + r.get("reasoning_tokens", 0)) * m["price_out"]) / 1e6


def line(label, rs, m):
    k, n = sum(bool(r.get("right")) for r in rs), len(rs)
    lo, hi = wilson(k, n)
    th = statistics.mean(r.get("reasoning_tokens", 0) for r in rs)
    sec = statistics.median(r["seconds"] for r in rs if r.get("seconds"))
    c = sum(cost(r, m) for r in rs)
    return (f"   {label:16s} {m['reasoning_effort']:5s} {k:2d}/{n}  [{lo:.2f}, {hi:.2f}]  cut {sum(r.get('finish') == 'length' for r in rs)}"
            f"  err {sum('error' in r for r in rs)}  thinking mean {th:7,.0f}  median s {sec:6.1f}  cost ${c:.3f}"
            f"  per problem ${c / n:.4f}  per right {'$%.4f' % (c / k) if k else '-'}")


def main():
    out = []
    p = out.append
    data = {h: {m["name"]: rows(h, m["name"]) for m in MODELS} for h in ("aime1", "aime2")}
    pooled = {m["name"]: {**data["aime1"][m["name"]], **data["aime2"][m["name"]]} for m in MODELS}
    for title, d in (("AIME 2025 I", data["aime1"]), ("AIME 2025 II", data["aime2"]), ("AIME 2025 I + II pooled", pooled)):
        p(f"== {title}, 2026-12-18, the four settings started together")
        for m in MODELS:
            rs = list(d[m["name"]].values())
            if rs:
                p(line(m["name"], rs, m))
        p("")
    p("== pairs, pooled (right only for first / only for second, exact McNemar p); time: problems faster for first")
    for a, b in (("helium-4-low", "hydrogen-4-low"), ("helium-4-low", "neon-4-low"), ("helium-4-high", "helium-4-low"), ("helium-4-high", "neon-4-low")):
        A, B = pooled[a], pooled[b]
        ids = sorted(set(A) & set(B))
        up = sum(bool(A[i].get("right")) and not B[i].get("right") for i in ids)
        dn = sum(bool(B[i].get("right")) and not A[i].get("right") for i in ids)
        fa = sum(A[i]["seconds"] < B[i]["seconds"] for i in ids)
        ma = {m["name"]: m for m in MODELS}
        ca = sum(cost(A[i], ma[a]) for i in ids)
        cb = sum(cost(B[i], ma[b]) for i in ids)
        cheaper = sum(cost(A[i], ma[a]) < cost(B[i], ma[b]) for i in ids)
        p(f"   {a:14s} vs {b:14s} +{up} / -{dn}  p={mcnemar(up, dn):.3f}  cost {ca / cb:.2f}x (cheaper on {cheaper} of {len(ids)}, sign p={mcnemar(cheaper, len(ids) - cheaper):.4f})"
          f"  median time {statistics.median(A[i]['seconds'] for i in ids) / statistics.median(B[i]['seconds'] for i in ids):.2f}x"
          f" (faster on {fa} of {len(ids)}, sign p={mcnemar(fa, len(ids) - fa):.4f})")
    p("\n== problems missed, pooled")
    for m in MODELS:
        miss = [i.replace("aime2025-", "") for i, r in sorted(pooled[m["name"]].items()) if not r.get("right")]
        p(f"   {m['name']:16s} {', '.join(miss) or 'none'}")
    txt = "\n".join(out) + "\n"
    open(os.path.join(HERE, "derived.txt"), "w").write(txt)
    print(txt, end="")


if __name__ == "__main__":
    main()
