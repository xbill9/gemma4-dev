#!/usr/bin/env python3
"""BFCL simple: Wilson intervals, paired McNemar tests and time split, this run against the Radeon sibling. Run from the monorepo root."""
import json, math, statistics as st, sys
from math import comb
def load(p): return {r["id"]: r for r in map(json.loads, open(p))}
def wilson(k,n,z=1.959964):
    p=k/n; d=1+z*z/n; c=(p+z*z/(2*n))/d; h=z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))/d; return c-h,c+h
def mcnemar(b,c):
    n=b+c
    if n==0: return 1.0
    k=min(b,c); return min(1.0, 2*sum(comb(n,i) for i in range(k+1))/2**n)
I="local-llamacpp-i51235u-2b-q4_0/benchmarks/runs/2026-12-02-accuracy-i51235u/"
R="local-llamacpp-r57530u-2b-q4_0/benchmarks/runs/2026-12-01-accuracy-r57530u/"
arms={"i5-none":I+"bfcl_simple-none.jsonl","i5-q4x-n2":I+"bfcl_simple-q4x-n2.jsonl","r5-none":R+"bfcl_simple-none.jsonl","r5-q4x-n2":R+"bfcl_simple-q4x-n2.jsonl"}
d={k:load(v) for k,v in arms.items()}
for k,v in d.items():
    n=len(v); r=sum(x["right"] for x in v.values()); lo,hi=wilson(r,n)
    tps=[x["timings"]["predicted_per_second"] for x in v.values() if x.get("timings")]
    print(f"{k}: {r}/{n} = {r/n:.4f} [{lo:.4f}, {hi:.4f}] median gen tok/s {st.median(tps):.2f} wall_s {sum(x['seconds'] for x in v.values()):.0f}")
def pair(a,b):
    ids=sorted(set(d[a])&set(d[b])); bb=sum(d[a][i]["right"] and not d[b][i]["right"] for i in ids); cc=sum(d[b][i]["right"] and not d[a][i]["right"] for i in ids)
    same_calls=sum(d[a][i].get("calls")==d[b][i].get("calls") for i in ids)
    print(f"{a} vs {b}: n={len(ids)} only-{a}={bb} only-{b}={cc} mcnemar p={mcnemar(bb,cc):.3f} identical calls {same_calls}/{len(ids)}")
pair("i5-none","i5-q4x-n2"); pair("i5-none","r5-none"); pair("i5-q4x-n2","r5-q4x-n2")
a,b="i5-none","i5-q4x-n2"
print("wall ratio none/q4x:", round(sum(x['seconds'] for x in d[a].values())/sum(x['seconds'] for x in d[b].values()),3))

# Where the time went: server-side prompt and generation time against the client's wall time.
for k, v in d.items():
    rs = list(v.values())
    pm = sum(r["timings"]["prompt_ms"] for r in rs) / 1e3
    gm = sum(r["timings"]["predicted_ms"] for r in rs) / 1e3
    w = sum(r["seconds"] for r in rs)
    pn = sum(r["timings"]["prompt_n"] for r in rs)
    gn = sum(r["timings"]["predicted_n"] for r in rs)
    print(f"{k}: wall {w:.0f}s prompt {pm:.0f}s ({pn/pm:.1f} t/s) gen {gm:.0f}s ({gn/gm:.1f} tok/s) outside both {w-pm-gm:.0f}s")
print("i5 none, first 12 questions, mean wall s:", round(sum(r["seconds"] for r in list(d["i5-none"].values())[:12]) / 12, 2),
      "| questions 12-399:", round(sum(r["seconds"] for r in list(d["i5-none"].values())[12:]) / 388, 2))
print("i5/r5 wall, none:", round(sum(x["seconds"] for x in d["i5-none"].values()) / sum(x["seconds"] for x in d["r5-none"].values()), 2),
      "q4x-n2:", round(sum(x["seconds"] for x in d["i5-q4x-n2"].values()) / sum(x["seconds"] for x in d["r5-q4x-n2"].values()), 2))
