#!/usr/bin/env python3
"""derived.py -- every figure the 1650 Ti E2B long-context article quotes, computed from the two runs' replies.
Reads the 1650 Ti run and the 3050 run (same prompts and seeds). Writes derived.txt. Run from anywhere."""
import json, os, random, re, statistics as st
from collections import Counter
from scipy.stats import binomtest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, "../../.."))
RUN = f"{ROOT}/local-llamacpp-1650ti-2b-q4_0/benchmarks/runs/2026-11-27-longctx-e2b-1650ti"
REF = f"{ROOT}/local-llamacpp-3050oem-2b-q4_0/benchmarks/runs/2026-11-25-longctx-e2b-3050oem"
src = open(f"{RUN}/longctx.py").read()
assert src[src.index("PROJECTS ="):src.index("TRIALS, N")] == (lambda s: s[s.index("PROJECTS ="):s.index("TRIALS, N")])(open(f"{REF}/longctx.py").read())
ns = {}
exec(src[src.index("PROJECTS ="):src.index("TRIALS, N")], ns)
PROJECTS, PEOPLE, CITIES, N = ns["PROJECTS"], ns["PEOPLE"], ns["CITIES"], 8
out = []
def p(*a): out.append(" ".join(str(x) for x in a))
def fp(x): return f"{x:.3g}" if x >= 0.001 else f"{x:.2e}"
def sign(b, c): return 1.0 if b + c == 0 else binomtest(min(b, c), b + c, 0.5).pvalue

def replay(task, depth, trial):
    rng = random.Random(f"{task}-{depth}-{trial}")
    names = rng.sample(PROJECTS, N)
    if task == "recall":
        truth = {n: f"{rng.randrange(100000, 1000000)}" for n in names}; sents = [("code", n) for n in names]
    else:
        people, cities = rng.sample(PEOPLE, N), rng.sample(CITIES, N)
        truth = dict(zip(names, cities)); sents = [("lead", n) for n in names] + [("office", n) for n in names]; rng.shuffle(sents)
    k = len(sents); cuts = sorted(rng.sample(range(1, k * 4), k))
    return truth, {s: cuts[i] / (k * 4) for i, s in enumerate(sents)}

def facts(r):
    pat = (r'"?(?:[Pp]roject )?([A-Z][a-z]+)"?\s*:\s*"?(\d{6})' if r["task"] == "recall"
           else r'"(?:[Pp]roject )?([A-Z][a-z]+)"\s*:\s*"(?:the )?([A-Z][a-z]+)')
    got = dict(re.findall(pat, r["reply"])); truth, where = replay(r["task"], r["depth"], r["trial"])
    res = []
    for n, v in truth.items():
        g = got.get(n)
        kind = "right" if g == v else ("missing" if g is None else ("other fact" if g in truth.values() else "invented"))
        pos = where[("code", n)] if r["task"] == "recall" else max(where[("lead", n)], where[("office", n)])
        res.append({"kind": kind, "pos": pos})
    return res

def load(run):
    R = [json.loads(l) for l in open(f"{run}/longctx.jsonl")]
    for r in R:
        r["facts"] = facts(r); assert sum(f["kind"] == "right" for f in r["facts"]) == r["right"]
    return R, {(r["arm"], r["task"], r["depth"], r["trial"]): r for r in R}
R, idx = load(RUN); B, bidx = load(REF)
ARMS = ["f16-draft", "f16-none", "q8-draft", "q4-draft", "f16-sampled-off", "f16-sampled-on"]
DEPTHS = sorted({r["depth"] for r in R})
p(f"1650 Ti run {RUN}: {len(R)} replies; 3050 run {REF}: {len(B)} replies")
p("cells, 1650 Ti: " + "; ".join(f"{a} {d}: {sum(1 for r in R if r['arm']==a and r['depth']==d)}" for a in ARMS for d in DEPTHS if any(r['arm']==a and r['depth']==d for r in R)))
p(f"prompt tokens sent, by depth (min-max): " + "; ".join(f"{d}: {min(r['prompt_n'] for r in R if r['depth']==d)}-{max(r['prompt_n'] for r in R if r['depth']==d)}" for d in DEPTHS))
p("same prompt token counts as the 3050 for every shared request: " + str(all(r["prompt_n"] == bidx[k]["prompt_n"] for k, r in idx.items() if k in bidx)))

p("\n== Facts right of 80 per cell, 1650 Ti / 3050")
for task in ("recall", "link"):
    p(f"-- {task}")
    for a in ARMS:
        row = []
        for d in DEPTHS:
            rs = [r for r in R if r["arm"] == a and r["task"] == task and r["depth"] == d]
            if not rs: continue
            rb = [r for r in B if r["arm"] == a and r["task"] == task and r["depth"] == d]
            row.append(f"{d}: {sum(r['right'] for r in rs)}/{8*len(rs)} vs {sum(r['right'] for r in rb)}/{8*len(rb)}")
        p(f"  {a}: " + "; ".join(row))
    for a in ARMS:
        ks = [k for k in idx if k[0] == a and k[1] == task]
        p(f"  {a} {task} total over its depths: 1650 Ti {sum(idx[k]['right'] for k in ks)} vs 3050 {sum(bidx[k]['right'] for k in ks if k in bidx)} of {8*len(ks)}")

tests = []
def compare(xi, yi, a, b, label, depths=DEPTHS, tasks=("recall", "link")):
    fb = fc = up = dn = n = fx_ = fy_ = 0
    for t in tasks:
        for d in depths:
            for i in range(10):
                x, y = xi.get((a, t, d, i)), yi.get((b, t, d, i))
                if not x or not y: continue
                n += 1; fx_ += x["right"]; fy_ += y["right"]
                for f1, f2 in zip(x["facts"], y["facts"]):
                    fb += f1["kind"] == "right" and f2["kind"] != "right"; fc += f2["kind"] == "right" and f1["kind"] != "right"
                up += x["right"] > y["right"]; dn += x["right"] < y["right"]
    pt = sign(up, dn); tests.append((label, pt))
    p(f"  {label}: {n} trial pairs, facts {fx_} vs {fy_}; facts only-first {fb} / only-second {fc} p={fp(sign(fb, fc))}; trials +{up} / -{dn} p={fp(pt)}")

p("\n== Same setting, 1650 Ti against 3050 (paired by trial; per-trial exact sign test; per-fact exact McNemar)")
for a in ARMS:
    compare(idx, bidx, a, a, f"{a}: 1650 Ti vs 3050, all its depths")
for a in ARMS:
    for t in ("recall", "link"):
        compare(idx, bidx, a, a, f"{a} {t}: 1650 Ti vs 3050", tasks=(t,))
cross = list(tests); tests.clear()
p("\n  per depth, 1650 Ti vs 3050, trial sign test (descriptive, not in Holm):")
for a in ("f16-sampled-on", "f16-sampled-off", "f16-none", "f16-draft"):
    for t in ("recall", "link"):
        cells = []
        for d in DEPTHS:
            ps = [(idx[(a, t, d, i)]["right"], bidx[(a, t, d, i)]["right"]) for i in range(10) if (a, t, d, i) in idx and (a, t, d, i) in bidx]
            if ps:
                u = sum(x > y for x, y in ps); v = sum(x < y for x, y in ps)
                cells.append(f"{d}: {sum(x for x,_ in ps)}/{sum(y for _,y in ps)} +{u}/-{v} p={fp(sign(u, v))}")
        p(f"    {a} {t}: " + "; ".join(cells))

p("\n== Within the 1650 Ti, paired by trial")
compare(idx, idx, "f16-sampled-on", "f16-sampled-off", "thinking on vs off, both sampled, 16k-98k", depths=[d for d in DEPTHS if d <= 98304])
compare(idx, idx, "f16-sampled-on", "f16-draft", "sampled+thinking vs as served, 16k-98k", depths=[d for d in DEPTHS if d <= 98304])
compare(idx, idx, "f16-none", "f16-draft", "no drafter vs as served, all depths")
compare(idx, idx, "f16-sampled-off", "f16-draft", "sampled thinking off vs as served, all depths")
compare(idx, idx, "q8-draft", "f16-draft", "q8_0 cache vs f16, 16k-32k")
compare(idx, idx, "q4-draft", "f16-draft", "q4_0 cache vs f16, 16k-32k")
for t in ("recall", "link"):
    for d in [d for d in DEPTHS if d <= 98304]:
        ps = [(idx[("f16-sampled-on", t, d, i)]["right"], idx[("f16-sampled-off", t, d, i)]["right"]) for i in range(10)]
        u = sum(x > y for x, y in ps); v = sum(x < y for x, y in ps)
        p(f"    thinking on vs off {t} {d}: {sum(x for x,_ in ps)} vs {sum(y for _,y in ps)}, trials +{u}/-{v} p={fp(sign(u, v))}")
within = list(tests)
p("\n  Holm over all trial-level tests above (cross-card 18 + within 6):")
allt = cross + within; m = len(allt); order = sorted(range(m), key=lambda i: allt[i][1]); run = 0.0
for rank, i in enumerate(order):
    adj = min(1.0, max(run, (m - rank) * allt[i][1])); run = adj
    p(f"    {allt[i][0]}: p={fp(allt[i][1])} Holm {fp(adj)} {'holds' if adj < 0.05 else 'does not hold'}")
p(f"  tests corrected for: {m}")

p("\n== Kinds of miss, 1650 Ti, per fact: right / other fact / invented / missing")
for a in ARMS:
    for task in ("recall", "link"):
        fs = [f for r in R if r["arm"] == a and r["task"] == task for f in r["facts"]]
        c = Counter(f["kind"] for f in fs)
        p(f"  {a} {task} ({len(fs)}): right {c['right']}, other fact {c['other fact']}, invented {c['invented']}, missing {c['missing']}")
p("  recall codes given wrong (other fact + invented), all arms: " + str(sum(f["kind"] in ("other fact", "invented") for r in R if r["task"] == "recall" for f in r["facts"])))

p("\n== Recall by third of the document, 16k-98k, facts right / facts")
for a in ("f16-draft", "f16-sampled-on"):
    for name, rr in (("1650 Ti", R), ("3050", B)):
        fs = [f for r in rr if r["arm"] == a and r["task"] == "recall" and r["depth"] <= 98304 for f in r["facts"]]
        th = [f"{sum(f['kind']=='right' for f in fs if lo<=f['pos']<hi)}/{sum(1 for f in fs if lo<=f['pos']<hi)}" for lo, hi in ((0,1/3),(1/3,2/3),(2/3,1.1))]
        p(f"  {a} {name}: first {th[0]}, middle {th[1]}, last {th[2]}")

p("\n== Replies at the limit (256; 16,384 with thinking), 1650 Ti vs 3050, all depths each arm ran here")
for a in ARMS:
    ks = [k for k in idx if k[0] == a]
    p(f"  {a}: {sum(idx[k]['finish']=='length' for k in ks)} of {len(ks)} vs {sum(bidx[k]['finish']=='length' for k in ks if k in bidx)} of {sum(k in bidx for k in ks)}")
rs = [r for r in R if r["arm"] == "f16-sampled-on"]
p(f"  thinking on: reply tokens median {st.median(r['completion_n'] for r in rs):.0f}, max {max(r['completion_n'] for r in rs)}")

p("\n== Time, medians of the 20 requests per depth: 1650 Ti read s / 3050 read s = ratio; generation tok/s both")
for a in ARMS:
    for d in DEPTHS:
        rs = [r for r in R if r["arm"] == a and r["depth"] == d]; rb = [r for r in B if r["arm"] == a and r["depth"] == d]
        if not rs or not rb: continue
        r1, r3 = st.median(r['prompt_ms'] for r in rs) / 1000, st.median(r['prompt_ms'] for r in rb) / 1000
        g1, g3 = st.median(r['decode_tps'] for r in rs), st.median(r['decode_tps'] for r in rb)
        p(f"  {a} {d}: read {r1:.1f} s ({st.median(r['prompt_tps'] for r in rs):.0f} tok/s) vs {r3:.1f} s = {r1/r3:.1f}x; "
          f"generate {g1:.1f} vs {g3:.1f} tok/s = {g1/g3:.2f}; request {st.median(r['wall_s'] for r in rs):.1f} s vs {st.median(r['wall_s'] for r in rb):.1f} s")
for d in [d for d in DEPTHS if d <= 98304]:
    on = st.median(r["wall_s"] for r in R if r["arm"] == "f16-sampled-on" and r["depth"] == d)
    off = st.median(r["wall_s"] for r in R if r["arm"] == "f16-sampled-off" and r["depth"] == d)
    p(f"  thinking adds at {d}: {on-off:.1f} s ({on:.1f} vs {off:.1f})")
p("  drafter, generation tok/s f16-draft / f16-none: " + "; ".join(
    f"{d}: {st.median(r['decode_tps'] for r in R if r['arm']=='f16-draft' and r['depth']==d)/st.median(r['decode_tps'] for r in R if r['arm']=='f16-none' and r['depth']==d):.2f}x" for d in DEPTHS))
for a in ARMS:
    ups = [l.split("server up ")[1].strip() for l in open(f"{RUN}/longctx.out") if f"server up {a}:" in l]
    p(f"  card memory at start {a}: {ups}")
p("  last request nvidia-smi (temp, clock, memory, power): " + "; ".join(f"{a}: {[r for r in R if r['arm']==a][-1]['gpu']}" for a in ARMS))
pw = [float(r["gpu"].split(",")[3].strip().split()[0]) for r in R]
p(f"  power at request end, all 1650 Ti requests: median {st.median(pw):.1f} W, max {max(pw):.1f} W")
hrs = sum(r["wall_s"] for r in R) / 3600
p(f"  sum of request times, 1650 Ti: {hrs:.1f} h over {len(R)} requests")
p("\n== Figures quoted in the article")
p(f"  recall answers (facts asked) across all settings, 1650 Ti: {sum(8 for r in R if r['task']=='recall')}; wrong codes 0 as above")
k = [x for x in idx if x[0] == 'f16-draft']
p(f"  as served, facts where the cards differ: {sum(f1['kind']=='right' and f2['kind']!='right' or f2['kind']=='right' and f1['kind']!='right' for x in k for f1, f2 in zip(idx[x]['facts'], bidx[x]['facts']))} of {8*len(k)}")
for a in ARMS:
    ups = [l.split('server up ')[1].strip() for l in open(f"{REF}/longctx.out") if f'server up {a}:' in l]
    p(f"  3050 card memory at start {a}: {ups}")
for name, rr in (("1650 Ti", R), ("3050", B)):
    p(f"  {name} drafter gain at 16k: " + f"{st.median(r['decode_tps'] for r in rr if r['arm']=='f16-draft' and r['depth']==16384)/st.median(r['decode_tps'] for r in rr if r['arm']=='f16-none' and r['depth']==16384):.2f}x")
rat = [st.median(r['prompt_ms'] for r in R if r['arm']==a and r['depth']==d) / st.median(r['prompt_ms'] for r in B if r['arm']==a and r['depth']==d)
       for a in ARMS for d in DEPTHS if any(r['arm']==a and r['depth']==d for r in R)]
p(f"  read-time ratio 1650 Ti / 3050 over every setting and length: {min(rat):.1f}x to {max(rat):.1f}x")
p("  as served reading time in minutes: " + "; ".join(f"{d}: {st.median(r['prompt_ms'] for r in R if r['arm']=='f16-draft' and r['depth']==d)/60000:.1f} min" for d in DEPTHS))
for a in ARMS:
    for task in ("recall", "link"):
        c = [sum(r['right'] for r in R if r['arm']==a and r['task']==task and r['depth']==d) for d in DEPTHS if d >= 64000 and any(r['arm']==a and r['depth']==d for r in R)]
        if c: p(f"  {a} {task} at 64k and beyond, of 80 each: {c}, share max {max(c)/80:.3f}")
for a in ("f16-draft", "f16-sampled-on"):
    k = [x for x in idx if x[0] == a]
    p(f"  {a} facts found over all its lengths and both tasks: 1650 Ti {sum(idx[x]['right'] for x in k)} of {8*len(k)}, 3050 {sum(bidx[x]['right'] for x in k)} of {8*len(k)}")
mem = [int(l.split(': ')[-1].split()[0]) for l in open(f"{RUN}/longctx.out") if 'server up' in l]
p(f"  1650 Ti card memory at server start, every setting: {min(mem)} to {max(mem)} MiB, under 2,600 MiB: {max(mem) < 2600}")
p(f"  requests: {len(R)}")
open(os.path.join(HERE, "derived.txt"), "w").write("\n".join(out) + "\n")
print("\n".join(out))
