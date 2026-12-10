"""Drafter off and thinking on, against the 2026-12-08 study, question by question and clip by clip.

python3 arms_stats.py > arms_stats.txt

Scoring is audit_stats.py's (gold-hf.json; ChartQA a number within 5% or an exact match with commas kept on
both sides; AI2D the forced letter). Free-text AI2D replies (thinking on, and its control with thinking off) are
read with the study's ai2d_pick. Paired tests: exact McNemar on questions, sign test on per-clip word errors,
Wilcoxon on per-question seconds.
"""

import json, math, os, re, statistics as st

from scipy.stats import binomtest, wilcoxon

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "../../.."))
RUNS = os.path.join(ROOT, "local-llamacpp-3050oem-2b-q4_0/benchmarks/runs")
OLD = [json.loads(l) for l in open(f"{RUNS}/2026-12-08-multimodal-3050oem/results.jsonl")]
ARM = f"{RUNS}/2026-12-10-multimodal-arms-3050oem"
load = lambda f: [json.loads(l) for l in open(f"{ARM}/{f}")] if os.path.exists(f"{ARM}/{f}") else []
DR, TH, FR = load("results-drafter.jsonl"), load("results-think.jsonl"), load("results-freetext.jsonl")
gold = json.load(open(os.path.join(HERE, "gold-hf.json")))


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


def pick(pred, opts):  # the study's ai2d_pick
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
    if r.get("thinking") or r["setting"].endswith("-free"):
        return pick(r["reply"], g["options"]) == "ABCD"[int(g["answer"])]
    return (r["reply"] or "")[:1] == "ABCD"[int(g["answer"])]


def mc(b, c):
    n = b + c
    return 1.0 if n == 0 else min(1.0, 2 * sum(math.comb(n, i) for i in range(min(b, c) + 1)) / 2**n)


def by(rows, setting):
    return {(r["set"], str(r["id"])): r for r in rows if r.get("setting") == setting and not r.get("error")}


def compare(label, new, base):
    for s in ("chartqa", "ai2d"):
        keys = [k for k in new if k[0] == s and k in base]
        if not keys:
            continue
        a, b = [new[k] for k in keys], [base[k] for k in keys]
        x = sum(ok(p) and not ok(q) for p, q in zip(a, b))
        y = sum(ok(q) and not ok(p) for p, q in zip(a, b))
        dt = [p["wall_s"] - q["wall_s"] for p, q in zip(a, b)]
        print(
            f"  {label:34} {s:7} n={len(keys)} right {sum(map(ok, a))} vs {sum(map(ok, b))} (only first {x}, only second {y}, "
            f"McNemar p={mc(x, y):.2g}); same reply {sum(p['reply'] == q['reply'] for p, q in zip(a, b))}; "
            f"median s {st.median(p['wall_s'] for p in a):.3f} vs {st.median(q['wall_s'] for q in b):.3f} "
            f"(Wilcoxon p={wilcoxon(dt).pvalue if any(dt) else 1:.2g}); median reply tokens "
            f"{st.median(p['completion_n'] for p in a):.0f} vs {st.median(q['completion_n'] for q in b):.0f}"
        )


try:
    from transformers import WhisperTokenizer

    _tok = WhisperTokenizer.from_pretrained(
        "openai/whisper-large-v3-turbo", revision="41f01f3fe87f28c78e2fbf8b568835947dd65ed9"
    )
except Exception:
    _tok = None


def lev(a, b):
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i]
        for j, y in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y)))
        prev = cur
    return prev[-1]


def errs(r):
    ref = _tok.normalize(r["ref"]).split()
    return lev(ref, _tok.normalize(r["reply"] or "").split()), len(ref)


def speech(label, new, base):
    keys = [k for k in new if k[0] == "libri" and k in base]
    if not keys or _tok is None:
        return
    a, b = [new[k] for k in keys], [base[k] for k in keys]
    ea, eb = [errs(r) for r in a], [errs(r) for r in b]
    better = sum(p[0] < q[0] for p, q in zip(ea, eb))
    worse = sum(p[0] > q[0] for p, q in zip(ea, eb))
    gen = lambda rs: st.median(r["completion_n"] / (r["predicted_ms"] / 1000) for r in rs if r["predicted_ms"] > 0)
    print(
        f"  {label:34} libri   clips={len(keys)} WER {sum(e for e, _ in ea) / sum(n for _, n in ea):.4f} vs "
        f"{sum(e for e, _ in eb) / sum(n for _, n in eb):.4f} (first fewer errors {better}, more {worse}, sign p="
        f"{binomtest(better, better + worse).pvalue if better + worse else 1:.2g}); same reply "
        f"{sum(p['reply'] == q['reply'] for p, q in zip(a, b))}; median s {st.median(r['wall_s'] for r in a):.3f} vs "
        f"{st.median(r['wall_s'] for r in b):.3f}; total min {sum(r['wall_s'] for r in a) / 60:.1f} vs "
        f"{sum(r['wall_s'] for r in b) / 60:.1f}; generation tok/s {gen(a):.0f} vs {gen(b):.0f}; "
        f"hit token limit {sum(r['finish'] == 'length' for r in a)} vs {sum(r['finish'] == 'length' for r in b)}"
    )


print("== Drafter off (first) against on (second), 280-token images, thinking off")
for m in ("E2B", "E4B", "12B"):
    new, base = by(DR, f"{m}-img280-nodraft"), by(OLD, f"{m}-img280")
    compare(f"{m} drafter off vs on", new, base)
    speech(f"{m} drafter off vs on", new, base)
    if new:
        print(
            f"  {m} peak card MiB: drafter off {max(r['mib'] for r in new.values())}, on {max(r['mib'] for r in base.values())}"
        )
for r in DR:
    if r.get("error"):
        print(f"  {r['setting']}: {r['error']}")

print("\n== Thinking on (first) against the study's thinking off (second), drafter as served, 280-token images")
for m in ("E2B", "E4B", "12B"):
    compare(f"{m} thinking vs letter", by(TH, f"{m}-img280-think"), by(OLD, f"{m}-img280"))
print("\n== Thinking off, free text up to 4,096 tokens (first) against the study's forced letter (second)")
for m in ("E2B", "E4B", "12B"):
    compare(f"{m} free text vs letter", by(FR, f"{m}-img280-free"), by(OLD, f"{m}-img280"))
print("\n== Thinking on (first) against thinking off in the same free-text form (second)")
for m in ("E2B", "E4B", "12B"):
    compare(f"{m} thinking vs free text", by(TH, f"{m}-img280-think"), by(FR, f"{m}-img280-free"))
for m in ("E2B", "E4B", "12B"):
    t = [r for r in TH if r.get("setting") == f"{m}-img280-think" and not r.get("error")]
    if t:
        print(
            f"  {m} thinking: {len(t)} questions in {sum(r['wall_s'] for r in t) / 60:.1f} min, longest reply "
            f"{max(r['completion_n'] for r in t)} tokens, {sum(r['finish'] == 'length' for r in t)} at the 4,096 limit; "
            f"1,000 questions at this rate {sum(r['wall_s'] for r in t) / len(t) * 1000 / 3600:.2f} h; peak card MiB {max(r['mib'] for r in t)}"
        )
    f = [r for r in FR if r.get("setting") == f"{m}-img280-free" and r["set"] == "ai2d" and not r.get("error")]
    if f:
        print(
            f"  {m} free text AI2D: unparsed {sum(pick(r['reply'], gold['ai2d'][str(r['id'])]['options']) is None for r in f)} of {len(f)}"
        )

print("\n== The 12B's 26 looping clips with thinking on (first) against the study (second)")
speech("12B thinking vs off, 26 clips", by(TH, "12B-audio-think"), by(OLD, "12B-audio"))

print("\n== Thinking against free text, Holm over the six (3 models x 2 sets)")
ps = []
for m in ("E2B", "E4B", "12B"):
    new, base = by(TH, f"{m}-img280-think"), by(FR, f"{m}-img280-free")
    for s in ("chartqa", "ai2d"):
        keys = [k for k in new if k[0] == s and k in base]
        x = sum(ok(new[k]) and not ok(base[k]) for k in keys)
        y = sum(ok(base[k]) and not ok(new[k]) for k in keys)
        ps.append((f"{m} {s}", x, y, mc(x, y)))
order = sorted(range(len(ps)), key=lambda i: ps[i][3]); adj = [0.0] * len(ps); run = 0.0
for rank, i in enumerate(order):
    run = max(run, min(1.0, (len(ps) - rank) * ps[i][3])); adj[i] = run
for (name, x, y, p), h in zip(ps, adj):
    print(f"  {name:12} thinking only {x:2}, free text only {y:2}, p={p:.2g}, Holm={h:.2g}")
t = [r for r in TH if r.get("setting") == "12B-audio-think"]
fin = [r for r in t if r["finish"] == "stop"]
if fin and _tok is not None:
    e = [errs(r) for r in fin]
    print(f"\n  12B looping clips with thinking: {len(fin)} of {len(t)} finish, WER on those {sum(a for a, _ in e) / sum(b for _, b in e):.4f}, "
          f"{sum(a == 0 for a, _ in e)} with no error; still at the limit {len(t) - len(fin)}")
