"""nvidia_rs against stock, per arm: geometric-mean decode tok/s over the six prompts (median of 3
greedy reps per prompt, or the single sampled pass), the nvidia_rs/stock ratio, pooled acceptance,
VRAM as nvidia-smi reported it after warm-up, and how many responses are byte-identical across
drivers (sha of the text, same arm, mode, prompt and rep).
    python3 compare_drivers.py RUN_DIR"""
import collections, json, math, os, statistics, sys

RUN = sys.argv[1]
DRIVERS = ("stock", "nvidia_rs")
R = {d: [json.loads(l) for l in open(os.path.join(RUN, d, "results.jsonl"))] for d in DRIVERS}
arms = list(dict.fromkeys(r["arm"] for r in R["stock"]))
prompts = list(dict.fromkeys(r["prompt"] for r in R["stock"]))


def cells(d):
    g = collections.defaultdict(list)
    for r in R[d]:
        g[(r["arm"], r["mode"], r["prompt"])].append(r)
    return g


G = {d: cells(d) for d in DRIVERS}


def geo_tps(d, arm, mode):
    return math.exp(statistics.mean(
        math.log(statistics.median(x["decode_tps"] for x in G[d][(arm, mode, p)])) for p in prompts))


def acceptance(d, arm, mode):
    rs = [x for p in prompts for x in G[d][(arm, mode, p)]]
    n = sum(x["draft_n"] for x in rs)
    return sum(x["draft_accepted"] for x in rs) / n if n else 0.0


def vram(d, arm):
    return R[d][[r["arm"] for r in R[d]].index(arm)]["gpu"].split(",")[2].strip()


print(f"{'arm':14s} {'mode':8s} {'stock tok/s':>12s} {'nvidia_rs':>10s} {'ratio':>7s} "
      f"{'acc stock':>9s} {'acc rs':>7s}")
for arm in arms:
    for mode in ("greedy", "sampled"):
        s, n = geo_tps("stock", arm, mode), geo_tps("nvidia_rs", arm, mode)
        print(f"{arm:14s} {mode:8s} {s:12.1f} {n:10.1f} {n / s:7.3f} "
              f"{acceptance('stock', arm, mode):9.3f} {acceptance('nvidia_rs', arm, mode):7.3f}")

print("\nper prompt, greedy median tok/s (stock / nvidia_rs / ratio)")
for arm in arms:
    for p in prompts:
        s = statistics.median(x["decode_tps"] for x in G["stock"][(arm, "greedy", p)])
        n = statistics.median(x["decode_tps"] for x in G["nvidia_rs"][(arm, "greedy", p)])
        print(f"  {arm:14s} {p:8s} {s:7.1f} {n:7.1f} {n / s:6.3f}")

print("\nVRAM after warm-up (stock / nvidia_rs):")
for arm in arms:
    print(f"  {arm:14s} {vram('stock', arm):>10s} {vram('nvidia_rs', arm):>10s}")

key = lambda r: (r["arm"], r["mode"], r["prompt"], r["rep"])
S = {key(r): r["sha"] for r in R["stock"]}
same = sum(S.get(key(r)) == r["sha"] for r in R["nvidia_rs"])
print(f"\nresponses byte-identical across drivers: {same} of {len(R['nvidia_rs'])}")
for arm in arms:
    for mode in ("greedy", "sampled"):
        rs = [r for r in R["nvidia_rs"] if r["arm"] == arm and r["mode"] == mode]
        print(f"  {arm:14s} {mode:8s} {sum(S.get(key(r)) == r['sha'] for r in rs)} of {len(rs)}")
