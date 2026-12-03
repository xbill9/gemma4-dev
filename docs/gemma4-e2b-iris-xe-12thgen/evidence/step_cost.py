#!/usr/bin/env python3
"""Cost of one drafted step against one plain step, from the drafter sweeps' greedy rows.

tokens per step = generated / (generated - accepted)   (each step emits one target token plus its accepted drafts)
step cost ratio = tokens per step / speedup             (time of a drafted step over a plain step)
Pooled per arm over the six prompts, greedy only. Run from the monorepo root.
"""
import json, statistics as st
SWEEPS = {
    "Iris Xe i5-1235U": "local-llamacpp-i51235u-2b-q4_0/benchmarks/runs/2026-12-02-drafter-i51235u/e2b/results.jsonl",
    "Radeon 7530U": "local-llamacpp-r57530u-2b-q4_0/benchmarks/runs/2026-12-01-drafter-r57530u/e2b/results.jsonl",
}
for host, path in SWEEPS.items():
    rows = [json.loads(l) for l in open(path)]
    g = [r for r in rows if r["mode"] == "greedy"]
    base = {}
    for r in g:
        if r["arm"] == "none":
            base.setdefault(r["prompt"], []).append(r["decode_tps"])
    base = {p: st.median(v) for p, v in base.items()}
    for arm in ("q4x-n1", "q4x-n2", "q4x-n3"):
        rs = [r for r in g if r["arm"] == arm]
        n = sum(r["n"] for r in rs); acc = sum(r["draft_accepted"] for r in rs)
        tps_step = n / (n - acc)
        # speedup pooled as total time: sum(n/tps_none) / sum(n/tps_arm)
        t_none = sum(r["n"] / base[r["prompt"]] for r in rs); t_arm = sum(r["n"] / r["decode_tps"] for r in rs)
        speed = t_none / t_arm
        none_ms = 1000 * t_none / n
        print(f"{host:18s} {arm}: tokens/step {tps_step:.3f} speedup {speed:.3f} step cost {tps_step/speed:.4f}x plain "
              f"(plain step {none_ms:.1f} ms, drafted step {none_ms*tps_step/speed:.1f} ms)")
