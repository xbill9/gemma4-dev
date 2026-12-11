"""Thinking on images, Gemma 4 E2B / E4B / 12B on an RTX 3050 OEM: every figure in the article.

python3 thinking_stats.py > thinking_stats.txt

Inputs:
  runs/2026-12-10-multimodal-thinking-3050oem/results-full.jsonl  thinking on (-thinkfull) and its control,
      thinking off in free text (-freefull), 500 ChartQA + 500 AI2D per model, 280-token images
  runs/2026-12-08-multimodal-3050oem/results.jsonl                 the published study: thinking off, AI2D held
      to one letter by a grammar (<model>-img280)
  gold-hf.json  answers re-fetched from the Hugging Face test splits (HuggingFaceM4/ChartQA, lmms-lab/ai2d)

Scoring: ChartQA right when a number is within 5% of the answer, otherwise an exact match ignoring case, with
commas kept on both sides. AI2D: the forced letter; free text (thinking on, and the control) is read with the
study's ai2d_pick (a bare letter, "answer is X", "X." at the start, or the one option text quoted).
Tests: exact McNemar per question, Holm within each family of six (three models x two sets).
"""

import json, math, os, re, statistics as st

HERE = os.path.dirname(os.path.abspath(__file__))
RUNS = os.path.abspath(os.path.join(HERE, "../../../local-llamacpp-3050oem-2b-q4_0/benchmarks/runs"))
FULL = [json.loads(l) for l in open(f"{RUNS}/2026-12-10-multimodal-thinking-3050oem/results-full.jsonl")]
OLD = [json.loads(l) for l in open(f"{RUNS}/2026-12-08-multimodal-3050oem/results.jsonl")]
gold = json.load(open(os.path.join(HERE, "gold-hf.json")))
MODELS, SETS = ("E2B", "E4B", "12B"), ("chartqa", "ai2d")


def num(s):
    s = s.strip().replace(",", "").replace("%", "").replace("$", "")
    try:
        return float(s)
    except ValueError:
        return None


def chart_ok(reply, labels):
    p = re.sub(r"[*]", "", reply or "").strip().rstrip(".").strip()
    for g in labels:
        gv, pv = num(g), num(p)
        if gv is not None and pv is not None:
            if (gv == 0 and pv == 0) or (gv != 0 and abs(pv - gv) <= 0.05 * abs(gv)):
                return True
        elif p.lower() == g.strip().lower():
            return True
    return False


def pick(pred, opts):
    s = (pred or "").replace("*", "").strip()
    m = (
        re.fullmatch(r"\(?([A-D])[.):]?", s)
        or re.search(r"[Aa]nswer(?: is)?:?\s*\(?([A-D])\b", s)
        or re.match(r"\(?([A-D])[.):]\s", s)
    )
    if m:
        return m.group(1)
    hits = {
        "ABCD"[i]
        for i, o in enumerate(opts)
        if len(o) > 1 and re.search(r"\b" + re.escape(o.lower()) + r"\b", s.lower())
    }
    return hits.pop() if len(hits) == 1 else None


def ok(r):
    g = gold[r["set"]][str(r["id"])]
    if r["set"] == "chartqa":
        return chart_ok(r["reply"], g["a"])
    if r["setting"].endswith(("thinkfull", "freefull")):
        return pick(r["reply"], g["options"]) == "ABCD"[int(g["answer"])]
    return (r["reply"] or "")[:1] == "ABCD"[int(g["answer"])]


def by(rows, setting, s):
    return {str(r["id"]): r for r in rows if r.get("setting") == setting and r["set"] == s and not r.get("error")}


def mc(b, c):
    n = b + c
    return 1.0 if n == 0 else min(1.0, 2 * sum(math.comb(n, i) for i in range(min(b, c) + 1)) / 2**n)


def holm(ps):
    order = sorted(range(len(ps)), key=lambda i: ps[i])
    adj, run = [0.0] * len(ps), 0.0
    for rank, i in enumerate(order):
        run = max(run, min(1.0, (len(ps) - rank) * ps[i]))
        adj[i] = run
    return adj


def wilson(k, n, z=1.959963984540054):
    p, d = k / n, 1 + z * z / n
    c, h = p + z * z / (2 * n), z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return round(100 * (c - h) / d, 1), round(100 * (c + h) / d, 1)


def pair(a, b):
    ids = [i for i in a if i in b]
    x = sum(ok(a[i]) and not ok(b[i]) for i in ids)
    y = sum(ok(b[i]) and not ok(a[i]) for i in ids)
    return len(ids), sum(ok(a[i]) for i in ids), sum(ok(b[i]) for i in ids), x, y, mc(x, y)


S = {
    (m, s, k): by(
        FULL if k != "letter" else OLD,
        {"think": f"{m}-img280-thinkfull", "free": f"{m}-img280-freefull", "letter": f"{m}-img280"}[k],
        s,
    )
    for m in MODELS
    for s in SETS
    for k in ("think", "free", "letter")
}
print(f"rows: {len(FULL)} in the thinking run, errors {sum(1 for r in FULL if r.get('error'))}")

print("\n== Right of 500 (Wilson 95% in %)")
for s in SETS:
    for k in ("letter", "free", "think"):
        print(
            f"  {s:7} {k:6} "
            + "  ".join(
                f"{m} {sum(map(ok, S[(m, s, k)].values()))} {wilson(sum(map(ok, S[(m, s, k)].values())), 500)}"
                for m in MODELS
            )
        )

for fam, (k1, k2) in {
    "thinking on vs the published thinking off (letter)": ("think", "letter"),
    "thinking on vs thinking off in free text": ("think", "free"),
    "thinking off: free text vs letter": ("free", "letter"),
}.items():
    print(f"\n== {fam}: right on / off, only-on / only-off, exact McNemar, Holm over 6")
    res = [(m, s, *pair(S[(m, s, k1)], S[(m, s, k2)])) for m in MODELS for s in SETS]
    for r, h in zip(res, holm([r[7] for r in res])):
        m, s, n, a, b, x, y, p = r
        print(f"  {m} {s:7} n={n} {a} vs {b} ({a - b:+d}); {x} / {y}; p={p:.2g} Holm={h:.2g}")

print("\n== Between models, both thinking on: exact McNemar, Holm over 6")
res = [
    (f"{a} vs {b}", s, *pair(S[(a, s, "think")], S[(b, s, "think")]))
    for a, b in (("E4B", "E2B"), ("12B", "E4B"), ("12B", "E2B"))
    for s in SETS
]
for r, h in zip(res, holm([r[7] for r in res])):
    print(f"  {r[0]:10} {r[1]:7} {r[3]} vs {r[4]}; {r[5]} / {r[6]}; p={r[7]:.2g} Holm={h:.2g}")
for lab, a, b in (
    ("E2B thinking vs E4B thinking off (letter)", ("E2B", "think"), ("E4B", "letter")),
    ("E2B thinking vs 12B thinking off (letter)", ("E2B", "think"), ("12B", "letter")),
    ("E4B thinking vs 12B thinking off (letter)", ("E4B", "think"), ("12B", "letter")),
):
    n, x1, x2, b_, c_, p = pair(S[(a[0], "ai2d", a[1])], S[(b[0], "ai2d", b[1])])
    print(f"  {lab}, AI2D: {x1} vs {x2}; {b_} / {c_}; p={p:.2g}")

print("\n== Time, tokens, limit, card (thinking on unless marked)")
for m in MODELS:
    for s in SETS:
        t, f, l = S[(m, s, "think")].values(), S[(m, s, "free")].values(), S[(m, s, "letter")].values()
        t = list(t)
        print(
            f"  {m} {s:7} median s on {st.median(r['wall_s'] for r in t):.2f}, free text off {st.median(r['wall_s'] for r in f):.2f}, "
            f"letter off {st.median(r['wall_s'] for r in l):.2f}; median reply tokens on {st.median(r['completion_n'] for r in t):.0f}; "
            f"longest {max(r['completion_n'] for r in t)}; at the 4,096 limit {sum(r['finish'] == 'length' for r in t)}; "
            f"generation tok/s {st.median(r['completion_n'] / (r['predicted_ms'] / 1000) for r in t if r['predicted_ms'] > 0):.0f}; "
            f"total {sum(r['wall_s'] for r in t) / 60:.0f} min"
        )
    tt = [r for r in FULL if r.get("setting") == f"{m}-img280-thinkfull"]
    print(
        f"  {m} thinking on, all 1,000: {sum(r['wall_s'] for r in tt) / 3600:.2f} h, peak card {max(r['mib'] for r in tt)} MiB"
    )

print("\n== The 12B at the limit")
for s in SETS:
    t = S[("12B", s, "think")]
    l = S[("12B", s, "letter")]
    lim = [i for i, r in t.items() if r["finish"] == "length"]
    fin = [i for i in t if i not in lim]
    print(
        f"  {s:7} at limit {len(lim)}, right among them {sum(ok(t[i]) for i in lim)}, empty reply {sum(not t[i]['reply'].strip() for i in lim)}; "
        f"thinking off (letter) on those same questions {sum(ok(l[i]) for i in lim)}; "
        f"finished {len(fin)}, right {sum(ok(t[i]) for i in fin)} vs thinking off (letter) on the same {sum(ok(l[i]) for i in fin)}"
    )
for m in ("E2B", "E4B"):
    print(
        f"  {m} at the limit: chartqa {sum(r['finish'] == 'length' for r in S[(m, 'chartqa', 'think')].values())}, "
        f"ai2d {sum(r['finish'] == 'length' for r in S[(m, 'ai2d', 'think')].values())}"
    )

print("\n== Free text, thinking off, AI2D: replies naming no single option")
for m in MODELS:
    f = S[(m, "ai2d", "free")]
    print(
        f"  {m} unread {sum(pick(r['reply'], gold['ai2d'][i]['options']) is None for i, r in f.items())} of {len(f)}; "
        f"thinking on unread {sum(pick(r['reply'], gold['ai2d'][i]['options']) is None for i, r in S[(m, 'ai2d', 'think')].items() if r['finish'] != 'length')}"
    )

print("\n== What the 12B's limit replies hold")
from collections import Counter
for s in SETS:
    L = [r for r in S[("12B", s, "think")].values() if r["finish"] == "length"]
    rep = sum(Counter(x.strip() for x in r["reasoning"].split("\n") if x.strip()).most_common(1)[0][1] >= 10 for r in L if r["reasoning"].strip())
    print(f"  {s:7} {len(L)} at the limit; {rep} repeat one line of reasoning 10 or more times; no reasoning text {sum(not r['reasoning'].strip() for r in L)}")

print("\n== Right of 500, as quoted")
for s in SETS:
    for k in ("letter", "free", "think"):
        for m in MODELS:
            print(f"  {s} {k} {m}: {sum(map(ok, S[(m, s, k)].values()))} of 500")
