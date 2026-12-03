#!/usr/bin/env python3
"""GSM8K: Wilson interval, McNemar against the Radeon sibling, time split, and the prompt-speed
record against gpu-host.log (GPU clock, package temperature, memory, swap). Run from the monorepo root."""
import json, math, re, statistics as st, datetime as dt
from math import comb
def wilson(k,n,z=1.959964):
    p=k/n; d=1+z*z/n; c=(p+z*z/(2*n))/d; h=z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))/d; return c-h,c+h
def mcnemar(b,c):
    n=b+c
    return 1.0 if n==0 else min(1.0, 2*sum(comb(n,i) for i in range(min(b,c)+1))/2**n)
I="local-llamacpp-i51235u-2b-q4_0/benchmarks/runs/2026-12-02-accuracy-i51235u/"
R="local-llamacpp-r57530u-2b-q4_0/benchmarks/runs/2026-12-01-accuracy-r57530u/"
load=lambda p: {r["id"]: r for r in map(json.loads, open(p))}
d={"i5-none":load(I+"gsm8k-none.jsonl"),"r5-none":load(R+"gsm8k-none.jsonl"),"r5-q4x-n2":load(R+"gsm8k-q4x-n2.jsonl")}
for k,v in d.items():
    rs=list(v.values()); n=len(rs); r=sum(x["right"] for x in rs); lo,hi=wilson(r,n)
    w=sum(x["seconds"] for x in rs); pm=sum(x["timings"]["prompt_ms"] for x in rs)/1e3; gm=sum(x["timings"]["predicted_ms"] for x in rs)/1e3
    pn=sum(x["timings"]["prompt_n"] for x in rs); gn=sum(x["timings"]["predicted_n"] for x in rs)
    print(f"{k}: {r}/{n} = {r/n:.4f} [{lo:.4f}, {hi:.4f}] truncated {sum(x['finish']=='length' for x in rs)} "
          f"wall {w:.0f}s prompt {pm:.0f}s ({pn/pm:.1f} t/s) gen {gm:.0f}s ({gn/gm:.2f} tok/s, {gn} tokens) outside both {w-pm-gm:.0f}s")
for a,b in [("i5-none","r5-none"),("i5-none","r5-q4x-n2")]:
    ids=sorted(set(d[a])&set(d[b])); bb=sum(d[a][i]["right"] and not d[b][i]["right"] for i in ids); cc=sum(d[b][i]["right"] and not d[a][i]["right"] for i in ids)
    same=sum(d[a][i]["text"]==d[b][i]["text"] for i in ids)
    print(f"{a} vs {b}: n={len(ids)} only-{a}={bb} only-{b}={cc} diff={(bb-cc)/len(ids):+.4f} mcnemar p={mcnemar(bb,cc):.3f} identical text {same}/{len(ids)}")
wi=sum(x["seconds"] for x in d["i5-none"].values()); wr=sum(x["seconds"] for x in d["r5-none"].values())
print(f"wall i5/r5 none: {wi/wr:.2f}x  ({wi/3600:.2f} h vs {wr/3600:.2f} h)")

# Per-question prompt speed and generation speed over the run, in quarters.
rs=list(d["i5-none"].values())
q=len(rs)//4
for j in range(4):
    part=rs[j*q:(j+1)*q if j<3 else len(rs)]
    pt=[x["timings"]["prompt_per_second"] for x in part]; gt=[x["timings"]["predicted_per_second"] for x in part]
    print(f"quarter {j+1} (q {j*q}-{j*q+len(part)-1}): mean s/q {st.mean(x['seconds'] for x in part):.1f} "
          f"median prompt t/s {st.median(pt):.1f} median gen tok/s {st.median(gt):.2f} "
          f"mean outside s/q {st.mean(x['seconds']-(x['timings']['prompt_ms']+x['timings']['predicted_ms'])/1e3 for x in part):.2f}")

# Host log during the GSM8K cell (22:30:52 to 12:30:02) in hourly bins.
start=dt.datetime(2026,12,2,22,30,52); end=dt.datetime(2026,12,3,12,30,2)
rows=[]
for l in open(I+"gpu-host.log"):
    m=re.match(r"(\S+) gpu=(\d+) pkg=(\d+) cpu=(\d+) memavail=(\d+) swap=(\d+)",l)
    if not m: continue
    t=dt.datetime.fromisoformat(m.group(1))
    if start<=t<=end: rows.append((t,*map(int,m.groups()[1:])))
print(f"host samples in GSM8K cell: {len(rows)}")
h=0
while start+dt.timedelta(hours=h)<end:
    b=[r for r in rows if start+dt.timedelta(hours=h)<=r[0]<start+dt.timedelta(hours=h+1)]
    if b:
        g=[r[1] for r in b]; p=[r[2] for r in b]; m=[r[4] for r in b]; s=[r[5] for r in b]
        print(f"hour {h:2d}: gpu MHz median {st.median(g):.0f} share<1100 {sum(x<1100 for x in g)/len(g):.2f} pkg C median {st.median(p):.0f} max {max(p)} memavail median {st.median(m):.0f} swap median {st.median(s):.0f}")
    h+=1
