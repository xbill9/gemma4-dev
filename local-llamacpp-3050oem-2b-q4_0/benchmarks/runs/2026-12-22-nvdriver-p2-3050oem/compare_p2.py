"""disable_cuda_p2=1 (p2off) against the default (default), same boot of nvidia_rs: geometric-mean
decode tok/s over six prompts (median of 3 greedy reps, or the one sampled pass), the ratio,
acceptance, byte-identity of responses, and the clocks and power nvidia-smi logged at 1 Hz while
the card was working (samples above 50 W).
    python3 compare_p2.py RUN_DIR"""
import collections, csv, json, math, os, statistics, sys

RUN = sys.argv[1]
ARMS_DIRS = ("default", "p2off")
R = {d: [json.loads(l) for l in open(os.path.join(RUN, d, "results.jsonl"))] for d in ARMS_DIRS}
arms = list(dict.fromkeys(r["arm"] for r in R["default"]))
prompts = list(dict.fromkeys(r["prompt"] for r in R["default"]))
G = {}
for d in ARMS_DIRS:
    g = collections.defaultdict(list)
    for r in R[d]:
        g[(r["arm"], r["mode"], r["prompt"])].append(r)
    G[d] = g


def med(d, arm, mode, p):
    return statistics.median(x["decode_tps"] for x in G[d][(arm, mode, p)])


def geo(d, arm, mode):
    return math.exp(statistics.mean(math.log(med(d, arm, mode, p)) for p in prompts))


def acc(d, arm, mode):
    rs = [x for p in prompts for x in G[d][(arm, mode, p)]]
    n = sum(x["draft_n"] for x in rs)
    return sum(x["draft_accepted"] for x in rs) / n if n else 0.0


print(f"{'arm':14s} {'mode':8s} {'default':>8s} {'p2off':>8s} {'ratio':>7s} {'acc def':>8s} {'acc p2off':>9s}")
for arm in arms:
    for mode in ("greedy", "sampled"):
        a, b = geo("default", arm, mode), geo("p2off", arm, mode)
        print(f"{arm:14s} {mode:8s} {a:8.1f} {b:8.1f} {b / a:7.3f} {acc('default', arm, mode):8.3f} "
              f"{acc('p2off', arm, mode):9.3f}")

print("\nper prompt, greedy median tok/s (default / p2off / ratio)")
for arm in arms:
    for p in prompts:
        a, b = med("default", arm, "greedy", p), med("p2off", arm, "greedy", p)
        print(f"  {arm:14s} {p:8s} {a:7.1f} {b:7.1f} {b / a:6.3f}")

for d in ARMS_DIRS:
    spread = max((max(x["decode_tps"] for x in G[d][(a, "greedy", p)]) /
                  min(x["decode_tps"] for x in G[d][(a, "greedy", p)]) - 1) * 100
                 for a in arms for p in prompts)
    print(f"\n{d}: largest within-cell greedy spread {spread:.1f}%")
    rows = [r for r in csv.reader(open(os.path.join(RUN, d, "clocks.csv")))
            if r and not r[0].startswith("timestamp") and len(r) >= 6]
    busy = [r for r in rows if float(r[4].split()[0]) > 50]
    states = collections.Counter((r[1].strip(), r[2].strip(), r[3].strip()) for r in busy)
    w = [float(r[4].split()[0]) for r in busy]
    print(f"{d}: {len(busy)} busy samples; (pstate, sm, mem): {dict(states)}")
    print(f"{d}: power busy mean {statistics.mean(w):.1f} W (min {min(w):.1f}, max {max(w):.1f}); "
          f"temp max {max(int(r[5]) for r in busy)} C")

key = lambda r: (r["arm"], r["mode"], r["prompt"], r["rep"])
S = {key(r): r["sha"] for r in R["default"]}
same = sum(S.get(key(r)) == r["sha"] for r in R["p2off"])
print(f"\nresponses byte-identical, p2off against default: {same} of {len(R['p2off'])}")
