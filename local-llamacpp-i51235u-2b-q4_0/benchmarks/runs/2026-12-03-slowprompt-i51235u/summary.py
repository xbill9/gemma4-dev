#!/usr/bin/env python3
"""Per arm: answers, mean seconds per question, prompt t/s per question, request-to-slot gap, and
llama-server major faults and package temperature from host.log. Run from this directory."""
import json, re, statistics as st, subprocess
for a in ("cache512", "cache0"):
    r = [json.loads(l) for l in open(f"gsm8k-{a}.jsonl")]
    pt = [x["timings"]["prompt_per_second"] for x in r]
    fast = [i for i, v in enumerate(pt) if v > 50]
    print(f"{a}: right {sum(x['right'] for x in r)}/{len(r)}, mean {st.mean(x['seconds'] for x in r):.1f} s/question, "
          f"prompt t/s median {st.median(pt):.1f}, questions above 50 t/s: {fast}, "
          f"median prompt t/s of the rest {st.median(v for v in pt if v <= 50):.1f}")
    print("  prompt t/s:", [round(v) for v in pt])
s512 = [json.loads(l) for l in open("gsm8k-cache512.jsonl")]; s0 = [json.loads(l) for l in open("gsm8k-cache0.jsonl")]
print(f"cache0 / cache512 mean time per question: {st.mean(x['seconds'] for x in s0) / st.mean(x['seconds'] for x in s512):.3f}")
print(f"same right/wrong on {sum(a['right'] == b['right'] for a, b in zip(s512, s0))} of {len(s0)}; identical text {sum(a['text'] == b['text'] for a, b in zip(s512, s0))}")
mf = {}
for l in open("host.log"):
    m = re.search(r"majflt=(\d+)", l)
    if m: mf.setdefault("run", []).append(int(m.group(1)))
print("llama-server major faults seen in host.log (cumulative per process):", sorted(set(mf["run"])))
print(subprocess.run(["python3", "gap.py", "server-cache512.log", "server-cache0.log"], capture_output=True, text=True).stdout, end="")
