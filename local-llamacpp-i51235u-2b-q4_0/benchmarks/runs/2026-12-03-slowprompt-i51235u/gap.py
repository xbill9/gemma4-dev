#!/usr/bin/env python3
"""Seconds from `slot get_availabl` (request picked up) to `launch_slot_` (slot starts), per request, from a llama-server log."""
import re, sys, statistics as st
def ts(l):
    f=l.split()[0].split('.')  # llama.cpp log time: [hours.]minutes.seconds.ms.us since start
    v=[int(x) for x in f]; us,ms,s,m=v[-1],v[-2],v[-3],v[-4]; h=v[-5] if len(v)>4 else 0
    return h*3600+m*60+s+ms/1e3+us/1e6
for p in sys.argv[1:]:
    g=[]; t0=None
    for l in open(p):
        if 'get_availabl' in l: t0=ts(l)
        elif 'launch_slot_' in l and t0 is not None: g.append(ts(l)-t0); t0=None
    if not g: continue
    print(f"{p}: n={len(g)} first 11: {[round(x,2) for x in g[:11]]}")
    print(f"  from 12th: median {st.median(g[11:]):.2f} s, min {min(g[11:]):.2f}, max {max(g[11:]):.2f}; first 11 median {st.median(g[:11]):.2f}")
