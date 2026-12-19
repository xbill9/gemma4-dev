"""Rounded figures and ratios in the article, computed from the raw rows."""
import json, os, re, statistics as st
G = os.path.expanduser("~/gemma4-dev/local-llamacpp-i51340p-2b-q4_0/benchmarks/runs/")
D = os.path.expanduser("~/decisions-api/")
runs = {}
for l in open(G + "2026-12-18-decide-agent-i51340p/tickets-runs.txt"):
    p = l.split()
    if len(p) == 4: runs[p[0], p[1]] = [json.loads(x) for x in open(D + p[3])]
m = {k: st.median(r["latency_s"] for r in v) for k, v in runs.items()}
for k, v in m.items(): print(*k, f"median {v:.2f} s")
g = lambda b, w="igpu": m[w, b]
print(f"write/read questions first, GPU {g('gemma_qf') / g('gemma_jp_qf'):.1f}x; CPU/GPU read {g('gemma_jp_qf', 'cpu') / g('gemma_jp_qf'):.2f}x")
b0 = runs["igpu", "gemma_jp_qf"]
a, b = runs["igpu", "gemma_qf"], runs["igpu", "gemma_jp_qf"]
print("read and write, questions first: same answers", sum(x["pred"][q] == y["pred"][q] for x, y in zip(a, b) for q in x["pred"]), "of 144")
c = [(r["confidence"][q], r["pred"][q] == r["gold"][q]) for r in b for q in r["pred"]]
hi = [k for p, k in c if p >= .7]; print("plain JSON read: below 0.7", len(c) - len(hi), "of", len(c), f"({len(c) - len(hi)} of 144); at 0.7+ right {sum(hi)} of {len(hi)} = {100 * sum(hi) / len(hi):.0f}%")
s = open(G + "2026-12-19-decide-suite-i51340p/summary.txt").read()
print("McNemar, rounded:", ", ".join(f"p = {float(x):.2f}" for x in re.findall(r"McNemar p (\S+)", s)))
for arm, h, hn, l, ln, t in re.findall(r"letters (\w+):.*?per ticket \S+, conf>=0.7 (\d+)/(\d+), conf<0.7 (\d+)/(\d+)()", s):
    print(f"letters {arm}: {h} of {hn} = {100 * int(h) / int(hn):.0f}%; below {l} of {ln} = {100 * int(l) / int(ln):.0f}%")
t = dict(re.findall(r"letters (\w+):.*?per ticket ([\d.]+)", s)); print(f"decision adapter time {float(t['lora']) / float(t['base']):.2f}x")
R = [json.loads(x) for x in open(G + "2026-12-18-decide-agent-i51340p/tasks.jsonl")]
w = lambda a: st.median(r["wall_s"] for r in R if r["arm"] == a)
print(f"agent adapter CPU/GPU {w('e2b-lora-cpu') / w('e2b-lora-igpu'):.2f}x")
x, y = (json.load(open(G + f"2026-12-18-decide-agent-i51340p/check-{k}-cache.json")) for k in ("igpu", "cpu"))
pk = lambda p: p[0] >= .5 if len(p) == 1 else p.index(max(p))
same = [pk(a["p"][q]) == pk(b["p"][q]) for a, b in zip(x, y) for q in a["p"]]
print(f"GPU and CPU label reads: same answer on {sum(same)} of {len(same)}")
z = [json.loads(l) for l in open(D + [l.split()[3] for l in open(G + "2026-12-19-decide-suite-i51340p/tickets-runs.txt") if l.startswith("igpu")][0])]
print(f"repeat 12-19, GPU read, questions first: median {st.median(r['latency_s'] for r in z):.2f} s, same answers", sum(a["pred"][q] == c["pred"][q] for a, c in zip(b0, z) for q in a["pred"]), "of 144")
