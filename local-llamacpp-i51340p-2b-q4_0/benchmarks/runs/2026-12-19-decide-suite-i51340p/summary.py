"""Scores for suite.jsonl (three answer formats) and the decision adapter's ticket reads."""
import collections, json, math, statistics as st
def mc(a, b):
    n = a + b
    return min(1, 2 * sum(math.comb(n, k) for k in range(min(a, b) + 1)) / 2**n) if n else 1
R = [json.loads(l) for l in open("suite.jsonl")]; F = ("write", "read", "labels"); n = len(R)
print("suite records", n, "unique", len({r["id"] for r in R}), "errors", sum(any(k.endswith("_err") for k in r) for r in R))
for f in F: print(f"suite {f}: right {sum(r[f] == r['gold'] for r in R)} of {n} = {100 * sum(r[f] == r['gold'] for r in R) / n:.1f}%")
print("suite read same answer as write", sum(r["read"] == r["write"] for r in R), "of", n)
for x, y in (("read", "write"), ("labels", "write"), ("labels", "read")):
    a = sum(r[x] == r["gold"] != r[y] for r in R); b = sum(r[y] == r["gold"] != r[x] for r in R)
    print(f"suite only {x} right {a}, only {y} right {b}, McNemar p {mc(a, b):.3g}")
for f in ("read", "labels"):
    c = [(r[f + "_conf"], r[f] == r["gold"]) for r in R]
    for lo, hi in ((0, .7), (.7, .9), (.9, .99), (.99, 1.01)):
        v = [k for p, k in c if lo <= p < hi]; print(f"suite {f} confidence {lo}-{min(hi, 1)}: right {sum(v)} of {len(v)} = {100 * sum(v) / max(1, len(v)):.0f}%")
    ece = sum(abs(sum(p for p, k in b) - sum(k for p, k in b)) for i in range(10) if (b := [(p, k) for p, k in c if min(int(p * 10), 9) == i])) / n
    print(f"suite {f} ECE {ece:.3f}")
for t in ("type", "sub"):
    for g in sorted({r[t] for r in R}):
        v = [r for r in R if r[t] == g]; print(f"suite {t} {g}: n {len(v)} " + " ".join(f"{f} {sum(r[f] == r['gold'] for r in v)}" for f in F))
def right(r):
    return r["keys"][max(range(len(r["keys"])), key=lambda i: r["logp"][i])] == r["gold"]
def sm(r):
    e = [math.exp(x) for x in r["logp"]]; return max(e) / sum(e)
T = {}
for a in ("base", "lora"):
    v = [json.loads(l) for l in open(f"reads-{a}-tickets.jsonl")]; t = collections.defaultdict(list); ms = collections.Counter()
    for r in v: t[r["id"].split("/")[0]].append(right(r)); ms[r["id"].split("/")[0]] += r["ms"]
    T[a] = {r["id"]: right(r) for r in v}
    q = collections.Counter(r["group"] for r in v if right(r))
    hi = [right(r) for r in v if sm(r) >= .7]; lo = [right(r) for r in v if sm(r) < .7]
    print(f"letters {a}: all three {sum(all(x) for x in t.values())}/48, answers {sum(map(sum, t.values()))}/144, {dict(q)}, median s per ticket {st.median(ms.values()) / 1e3:.2f}, conf>=0.7 {sum(hi)}/{len(hi)}, conf<0.7 {sum(lo)}/{len(lo)}")
