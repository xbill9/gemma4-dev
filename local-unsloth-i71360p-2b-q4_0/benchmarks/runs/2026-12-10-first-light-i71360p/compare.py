"""Unsloth (this run) against llama.cpp on the same laptop, same prompts, performance profile."""
import json, statistics as s, os
L = os.path.expanduser("~/gemma4-dev/local-llamacpp-i71360p-2b-q4_0/benchmarks/runs")
lc = [json.loads(l) for l in open(f"{L}/2026-12-10-repeats-i71360p/results.jsonl")]
us = [json.loads(l) for l in open("results.jsonl")]
for p in ("code", "story"):
    u = [r["decode_tok_s"] for r in us if r["prompt"] == p]
    for arm in ("cpu", "igpu"):
        g = [r["gen_tps"] for r in lc if r["kind"] == "gen" and r["profile"] == "performance" and r["arm"] == arm and r["prompt"] == p]
        print(f"{p}: llama.cpp {arm} {g} median {s.median(g)}; unsloth median {s.median(u)}; ratio unsloth/llama.cpp {s.median(u)/s.median(g):.3f}")
# reply text against the llama.cpp serve run (one pass, performance)
sv = [json.loads(l) for l in open(f"{L}/2026-12-10-serve-profiles-i71360p/results.jsonl")]
for p in ("code", "story"):
    ur = next(r["reply"] for r in us if r["prompt"] == p)
    for r in sv:
        if r.get("prompt") == p and r.get("profile") == "performance":
            t = r.get("reply_head")
            if not t: continue
            n = next((i for i, (a, b) in enumerate(zip(ur, t)) if a != b), min(len(ur), len(t)))
            print(f"{p}: unsloth vs llama.cpp {r.get('arm')}: first {n} of {len(t)} characters of llama.cpp reply_head identical")
