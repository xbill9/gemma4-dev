#!/usr/bin/env python3
"""Every figure the report quotes: similarity per arm (from results/*.npy against ref.npy),
time and tokens/s on the 1,818- and 6,898-token texts, the length probe, the memory the
server held (results/mem-*.txt), the i5-1235U and Radeon siblings for comparison."""
import json, re
import numpy as np
R = np.load("ref.npy"); TOK = np.load("ref_tokens.npy").tolist()
ALL = list(range(9)); SHORT = [0, 1, 2, 3, 4, 6, 7, 8]
ARMS = {"f32-vk": ALL, "f32-cpu": ALL, "bf16-vk": ALL, "bf16-cpu": ALL, "f32-vk-kvf32": ALL,
        "f32-vk-short-fa1": SHORT, "f32-vk-short-fa0": SHORT, "f32-vk-fa0": ALL}
def pct(one_m):  # similarity as a percentage with enough digits to show the gap
    s = 100 * (1 - one_m); d = max(0, int(-np.floor(np.log10(max(one_m, 1e-15)))) - 1)
    return f"{s:.{d}f}%"
secs = {}
for arm, idx in ARMS.items():
    V = np.load(f"results/{arm}.npy"); Rr = R[idx]
    one_m = 1 - (V * Rr).sum(1) / np.linalg.norm(V, axis=1) / np.linalg.norm(Rr, axis=1)
    m = re.search(r"per-text seconds: \[(.*)\]", open(f"results/cmp-{arm}.txt").read())
    s = [float(x) for x in m.group(1).split(",")]; secs[arm] = dict(zip(idx, s))
    i1818, i6898 = idx.index(4), (idx.index(5) if 5 in idx else None)
    bad = [TOK[i] for i, e in zip(idx, one_m) if e > 1e-3]
    line = f"{arm:17s} worst {pct(one_m.max()):>14s} (1-cos {one_m.max():.2e}) | 1818: {pct(one_m[i1818])} {s[i1818]:.3f}s {1818/s[i1818]:.0f} tok/s"
    if i6898 is not None:
        line += f" | 6898: {pct(one_m[i6898])} {s[i6898]:.3f}s {6898/s[i6898]:.0f} tok/s"
    print(line + (f" | WRONG (1-cos > 1e-3) on texts of {bad} tokens" if bad else ""))
print("fa0 vs CPU speed, 6898:", round(secs["f32-cpu"][5] / secs["f32-vk-fa0"][5], 3), "1818:", round(secs["f32-cpu"][4] / secs["f32-vk-fa0"][4], 3))
print("fa0 vs fa1 (parity, wrong) 6898:", round(secs["f32-vk"][5] / secs["f32-vk-fa0"][5], 3), "1818:", round(secs["f32-vk"][4] / secs["f32-vk-fa0"][4], 3))
# Length probe
a, b = (json.load(open(f"results/lengths-{x}.json")) for x in ("fa1", "fa0"))
for x, y in zip(a, b):
    if x["rep"] == 0:
        u, v = np.array(x["emb"]), np.array(y["emb"])
        print(f"probe {x['tokens']:>5} tokens: fa1 {x['seconds']:.3f}s fa0 {y['seconds']:.3f}s fa1/fa0 time {x['seconds']/y['seconds']:.2f}x, 1-cos fa1 vs fa0 {1 - u @ v / np.linalg.norm(u) / np.linalg.norm(v):.1e}")
x6, y6 = [r for r in a if r["tokens"] == 6898], [r for r in b if r["tokens"] == 6898]
print("probe 6898 mean: fa1 %.3fs fa0 %.3fs ratio %.2fx; fa0 tok/s %.0f" % (np.mean([r["seconds"] for r in x6]), np.mean([r["seconds"] for r in y6]), np.mean([r["seconds"] for r in x6]) / np.mean([r["seconds"] for r in y6]), 6898 / np.mean([r["seconds"] for r in y6])))
# Memory: MemAvailable while each server ran (run.sh logs it once a second per arm)
idle = [int(l) for l in open("results/mem-idle.txt") if l.strip()]
for arm in sorted(secs):
    m = [int(l.split()[1]) for l in open(f"results/mem-{arm}.txt") if l.strip()]
    print(f"memavail {arm}: min {min(m)} MiB, held ~{int(np.median(idle)) - min(m)} MiB at peak (idle median {int(np.median(idle))})")
# 12th-gen sibling, same scripts and texts (its parity run, 2026-12-02)
r2 = open("../../../../local-llamacpp-i51235u-embed2/benchmarks/runs/2026-12-02-parity-i51235u/results/cmp-f32-vk-fa0.txt").read()
s2 = [float(v) for v in re.search(r"per-text seconds: \[(.*)\]", r2).group(1).split(",")]
print(f"i5-1235U f32-vk-fa0: 1818 {s2[4]:.3f}s, 6898 {s2[5]:.3f}s; i5-1340P / i5-1235U time 6898 {secs['f32-vk-fa0'][5]/s2[5]:.2f}x, 1818 {secs['f32-vk-fa0'][4]/s2[4]:.2f}x")
# Radeon sibling, F32 iGPU, for comparison (its parity run, 2026-12-01)
rr = open("../../../../local-llamacpp-r57530u-embed2/benchmarks/runs/2026-12-01-parity-r57530u/results/cmp-f32-vk.txt").read()
s = [float(v) for v in re.search(r"per-text seconds: \[(.*)\]", rr).group(1).split(",")]
print(f"Radeon f32-vk: 1818 {s[4]:.3f}s, 6898 {s[5]:.3f}s; Iris fa0 / Radeon time 6898 {secs['f32-vk-fa0'][5]/s[5]:.2f}x, 1818 {secs['f32-vk-fa0'][4]/s[4]:.2f}x")
