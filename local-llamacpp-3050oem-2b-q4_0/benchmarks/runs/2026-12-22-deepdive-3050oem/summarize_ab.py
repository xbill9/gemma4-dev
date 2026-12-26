"""Summarize ab/<n>-<driver>/ from ab.sh: latency, llama-bench, verify cost, serving arms, traces.
    python3 summarize_ab.py [RUN_DIR]
Every ratio is computed here; the report quotes these numbers."""
import glob, json, os, sqlite3, statistics as st, subprocess, sys

R = sys.argv[1] if len(sys.argv) > 1 else os.path.dirname(os.path.abspath(__file__))
NSYS = "/usr/local/cuda/bin/nsys"
arms = sorted(glob.glob(os.path.join(R, "ab", "*-*")))
by = {}
for a in arms:
    drv = os.path.basename(a).split("-", 1)[1]
    d = {"lat": [json.loads(l) for l in open(f"{a}/lat2.jsonl") if l.startswith("{")]}
    b = json.load(open(f"{a}/bench.json"))
    d["pp512"] = next(t["avg_ts"] for t in b if t["n_prompt"] == 512)
    d["tg128"] = next(t["avg_ts"] for t in b if t["n_gen"] == 128)
    v = json.load(open(f"{a}/verify.json"))
    d["verify_ms"] = {t["n_prompt"]: 1000 * t["n_prompt"] / t["avg_ts"] for t in v}
    d["serve"] = {j["arm"]: j for j in map(json.loads, open(f"{a}/serve.jsonl"))}
    by.setdefault(drv, []).append((os.path.basename(a), d))

print("## Latency, median of 3 runs (microseconds)")
keys = list(by["stock"][0][1]["lat"][0])
print("| operation | " + " | ".join(n for drv in ("stock", "rs") for n, _ in by[drv]) + " | rs / stock |")
print("|---|" + "---:|" * (sum(len(v) for v in by.values()) + 1))
for k in keys:
    vals = {n: st.median(x[k] for x in d["lat"]) for drv in ("stock", "rs") for n, d in by[drv]}
    s = st.mean(vals[n] for n, _ in by["stock"]); r = st.mean(vals[n] for n, _ in by["rs"])
    print(f"| {k} | " + " | ".join(f"{vals[n]:.2f}" for drv in ("stock", "rs") for n, _ in by[drv]) + f" | {r/s:.3f} |")

print("\n## llama-bench and verify (tok/s, ms)")
for k in ("pp512", "tg128"):
    s = st.mean(d[k] for _, d in by["stock"]); r = st.mean(d[k] for _, d in by["rs"])
    print(f"{k}: stock {[round(d[k],1) for _, d in by['stock']]} rs {[round(d[k],1) for _, d in by['rs']]} rs/stock {r/s:.3f}")
for n in (1, 2, 3, 4, 5, 8):
    s = st.mean(d["verify_ms"][n] for _, d in by["stock"]); r = st.mean(d["verify_ms"][n] for _, d in by["rs"])
    s1 = st.mean(d["verify_ms"][1] for _, d in by["stock"])
    print(f"check {n} tokens: stock {s:.2f} ms ({s/s1:.2f}x one) rs {r:.2f} ms  rs/stock {r/s:.3f}")

print("\n## Serving, greedy geomean tok/s over 6 prompts")
names = list(by["stock"][0][1]["serve"])
for k in names:
    s = [d["serve"][k]["geo"] for _, d in by["stock"]]; r = [d["serve"][k]["geo"] for _, d in by["rs"]]
    same = all(d["serve"][k]["shas"] == by["stock"][0][1]["serve"][k]["shas"] for drv in by for _, d in by[drv])
    print(f"{k:9s} stock {s} rs {r} rs/stock {st.mean(r)/st.mean(s):.3f} identical across all arms: {same}")


def trace(rep, kind):
    db = rep.replace(".nsys-rep", ".sqlite")
    if not os.path.exists(db) or os.path.getsize(db) == 0:
        subprocess.run([NSYS, "export", "-t", "sqlite", "-o", db, "--force-overwrite", "true", rep], capture_output=True)
    c = sqlite3.connect(db)
    K = c.execute("select start,end from CUPTI_ACTIVITY_KIND_KERNEL order by start").fetchall()
    if kind == "tg":
        toks, cur = [], [K[0]]
        for a, b in zip(K, K[1:]):
            if b[0] - a[1] > 150_000: toks.append(cur); cur = []
            cur.append(b)
        toks.append(cur)
        dec = [t for t in toks if 300 < len(t) < 3000][-32:]
        busy = st.median(sum(e - s for s, e in t) / 1e6 for t in dec)
        wall = st.median((b[0][0] - a[0][0]) / 1e6 for a, b in zip(dec, dec[1:]))
        return f"plain decode: {len(dec)} tokens, GPU busy {busy:.2f} ms of {wall:.2f} ms per token, idle {wall-busy:.2f} ms ({100*(1-busy/wall):.0f}%)"
    end = K[-1][1]; K = [k for k in K if k[0] > end - 2.0e9]
    bursts, cur = [], [K[0]]
    for a, b in zip(K, K[1:]):
        if b[0] - a[1] > 50_000: bursts.append(cur); cur = []
        cur.append(b)
    bursts.append(cur)
    steps = sum(1 for b in bursts if len(b) > 900)
    span = (K[-1][1] - K[0][0]) / 1e6; busy = sum(e - s for s, e in K) / 1e6
    return f"drafter request: {steps} steps, {span/steps:.2f} ms per step, GPU busy {busy/steps:.2f}, idle {(span-busy)/steps:.2f} ms ({100*(1-busy/span):.0f}%)"


print("\n## Traces")
for drv in ("stock", "rs"):
    for n, _ in by[drv]:
        for kind in ("tg", "spec"):
            rep = os.path.join(R, "ab", n, f"{kind}.nsys-rep")
            if os.path.exists(rep):
                print(f"{n}: {trace(rep, kind)}")
