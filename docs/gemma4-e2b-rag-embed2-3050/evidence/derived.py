"""Every figure in the article that is not read straight off summary.txt. python3 derived.py > derived.txt"""
import json, os, statistics as st
H = os.path.dirname(os.path.abspath(__file__))
S = [json.loads(l) for l in open(os.path.join(H, "share.jsonl"))]
RUNS = "/home/xbill/gemma4-dev/local-llamacpp-3050oem-2b-q4_0/benchmarks/runs"
rag = [json.loads(l) for l in open(f"{RUNS}/2026-12-01-rag-e2b-3050oem/rag.jsonl")]
lng = [json.loads(l) for l in open(f"{RUNS}/2026-11-25-longctx-e2b-3050oem/longctx.jsonl")]

def a(what, load): return [r for r in S if r["part"] == "A" and r.get("what") == what and r.get("load") == load]
print("== Part A: E2B as served + EmbeddingGemma 2 at -ub 8192, both loaded")
m = [r for r in S if r.get("what") == "memory" and r["part"] == "A"][0]; m2 = [r for r in S if r.get("what") == "memory-after"][0]
print("memory as loaded", m["per_process_mib"], "card", m["card_used_mib"], "| after use", m2["per_process_mib"], "card", m2["card_used_mib"])
print("free of 8192 after use:", 8192 - m2["card_used_mib"])
g0 = [r["median_tps"] for r in a("gen", "alone")]; g1 = [r["median_tps"] for r in a("gen", "embedder indexing")]
print(f"E2B generation tok/s alone {min(g0):.1f}-{max(g0):.1f}, while indexing {min(g1):.1f}-{max(g1):.1f}, ratio of medians {st.median(g1)/st.median(g0):.3f}")
r0 = [r["prompt_ms"]/1000 for r in a("read", "alone")]; r1 = [r["prompt_ms"]/1000 for r in a("read", "embedder indexing")]
print(f"E2B 16,404-token read s alone {min(r0):.2f}-{max(r0):.2f}, while indexing {min(r1):.2f}-{max(r1):.2f}, ratio {st.median(r1)/st.median(r0):.3f}")
i0 = [r["seconds"] for r in a("index", "alone")]; i1 = [r["seconds"] for r in a("index", "E2B generating")]
print(f"index 439 passages s alone {min(i0):.2f}-{max(i0):.2f}, while E2B generates {min(i1):.2f}-{max(i1):.2f}, ratio {st.median(i1)/st.median(i0):.3f}")
print(f"generation if the two took turns instead: per round = gen alone; combined share check gen ratio + index-time ratio^-1 = {st.median(g1)/st.median(g0) + st.median(i0)/st.median(i1):.3f}")
print("\n== Part B: EmbeddingGemma 2 at -ub 2048 beside E2B")
b = [r for r in S if r["part"] == "B"]; bi = [r["seconds"] for r in b if r.get("what") == "index"]
bm = b[0]["per_process_mib"]
print("memory", bm, "sum", sum(bm.values()), f"| index s {min(bi):.2f}-{max(bi):.2f}, ratio to ub 8192 {st.median(bi)/st.median(i0):.3f}")
print("embedder memory ub 8192 -> 2048:", m["per_process_mib"]["embeddinggemma-2-bf16.gguf"], "->", bm["embeddinggemma-2-bf16.gguf"])
print("\n== Part C: what loads beside EmbeddingGemma 2 (generator with its drafter at 2 tokens)")
for r in S:
    if r["part"] != "C": continue
    s = f"{r['generator']:14} ctx {r['ctx']:6} cache {r['kv']:4} embed -ub {r['embed_ub']}: loaded {r['loaded']}"
    if r["loaded"]: s += f"  per process {r['per_process_mib']} card {r['card_used_mib']} free {8192-r['card_used_mib']}  gen {r['gen_tps']:.1f} tok/s (one reply, code prompt)  embedding 768-d {r['embed_ok']}"
    else: s += "  | " + [l for l in r["gen_log_tail"] if "E " in l or "out of memory" in l][0][-70:] if any("E " in l for l in r["gen_log_tail"]) else "  | crash, see server log"
    print(s)

print("\n== RAG headline numbers")
D = [16384, 32768, 64000, 98304, 126976]
def tot(setting, task):
    return [sum(r["right"] for r in rag if r["setting"] == setting and r["task"] == task and r["depth"] == d) for d in D]
base = [r for r in lng if r["arm"] == "f16-draft"]
whole = {t: [sum(r["right"] for r in base if r["task"] == t and r["depth"] == d) for d in D] for t in ("recall", "link")}
print("whole document recall", whole["recall"], "link", whole["link"])
for s in ("e768s-16", "e768s-32", "e768s-32-think", "bm25s-16", "bm25s-32", "e768-32", "bm25-32"):
    print(f"{s:15} recall {tot(s,'recall')} link {tot(s,'link')}")
for s in ("e768s-16", "bm25s-32", "e768s-32-think"):
    t = tot(s, "recall"); print(f"{s:15} recall summed over depths {sum(t)} of 400 vs whole {sum(whole['recall'])}")
wall = st.median(r["wall_s"] for r in base if r["depth"] == 126976)
for s in ("e768s-16", "e768s-32", "e768-32"):
    rr = [r for r in rag if r["setting"] == s and r["depth"] == 126976]
    ix = st.median(r["index_s"] for r in rr if r["index_s"] is not None); w = st.median(r["wall_s"] for r in rr)
    print(f"127k {s}: index {ix:.1f} s once, answer {w:.2f} s, whole-document answer {wall:.1f} s = {wall/w:.0f}x one answer; index+answer {ix+w:.1f} s = {wall/(ix+w):.1f}x")
print("(index time is EmbeddingGemma 2 embedding the passages and the question; the keyword settings rank the same passages\n with stdlib BM25 on the CPU, not timed)")
import math
def mcn(b, c):
    n = b + c; k = min(b, c)
    return 1.0 if n == 0 else min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2**n)
by = {(r["setting"], r["task"], r["depth"], r["trial"]): r for r in rag}
def pair(x, y, task=None):
    b = c = 0
    for (s, t, d, i), r in by.items():
        if s != x or (task and t != task): continue
        o = by[(y, t, d, i)]["per_fact"]
        for n, ok in r["per_fact"].items():
            b += ok and not o[n]; c += o[n] and not ok
    return b, c, mcn(b, c)
print("\n== paired per fact, all depths (only first right / only second right, exact McNemar, Holm over these 6)")
P = [("bm25s-32", "e768s-32", "recall"), ("bm25s-32", "e768s-32", "link"), ("e768s-32-think", "e768s-32", "recall"),
     ("e768s-32-think", "e768s-32", "link"), ("e768s-32", "e768-32", "recall"), ("e768s-32", "e768-32", "link")]
res = [pair(*p) for p in P]
order = sorted(range(len(P)), key=lambda j: res[j][2]); holm = [0] * len(P); run = 0
for rank, j in enumerate(order):
    run = max(run, min(1.0, (len(P) - rank) * res[j][2])); holm[j] = run
for p, (b, c, pv), h in zip(P, res, holm):
    print(f"{p[0]:15} vs {p[1]:9} {p[2]:6}: {b}/{c} p={pv:.3g} Holm={h:.3g}")
print("\n== totals over all five lengths, of 400")
for s in ("e768s-16", "bm25s-32"):
    print(f"{s:10} recall {sum(tot(s,'recall'))} link {sum(tot(s,'link'))}")
print(f"whole      recall {sum(whole['recall'])} link {sum(whole['link'])}")
rr = [r for r in rag if r["setting"] == "bm25s-32" and r["depth"] == 126976]
print(f"127k bm25s-32 answer {st.median(r['wall_s'] for r in rr):.2f} s, whole {wall:.1f} s = {wall/st.median(r['wall_s'] for r in rr):.0f}x")
ix = [json.loads(l) for l in open(f"{RUNS}/2026-12-01-rag-e2b-3050oem/index.jsonl")]
for size in (300, 1100):
    n = [r["passages"] for r in ix if r["depth"] == 126976 and r["size"] == size]
    print(f"127k passages of >= {size} chars: {min(n)}-{max(n)}")
th = [r["wall_s"] for r in rag if r["setting"] == "e768s-32-think"]
print("thinking-on answer s, median per length:", [round(st.median(r["wall_s"] for r in rag if r["setting"] == "e768s-32-think" and r["depth"] == d), 1) for d in D])
print("e768s-32 answer s, median per length:", [round(st.median(r["wall_s"] for r in rag if r["setting"] == "e768s-32" and r["depth"] == d), 1) for d in D])
import re
print("\n== against the whole document, Holm(80) < 0.05, from summary.txt: better / worse per length")
for d in D:
    better, worse = [], []
    for l in open(os.path.join(H, "summary.txt")):
        m_ = re.match(rf"\s+(\S+)\s+{d}: (\d+)/(\d+) p=\S+ Holm\(80\)=(\S+)", l)
        if m_ and float(m_[4]) < 0.05: (better if int(m_[2]) > int(m_[3]) else worse).append(m_[1])
    print(f"{d:6}: better {len(better)} {better}  worse {len(worse)} {worse}")
print("\n== figures as quoted in the article")
print(f"read time ratio {st.median(r1)/st.median(r0):.2f}x; index time ratio {st.median(i1)/st.median(i0):.2f}x; index alone median {st.median(i0):.1f} s")
print(f"recall at 127k: whole {whole['recall'][-1]} of 80, keyword 32 short {tot('bm25s-32','recall')[-1]} of 80, EmbeddingGemma 2 16 short {tot('e768s-16','recall')[-1]} of 80")
print(f"link best cell: {max(max(tot(s,'link')) for s in set(r['setting'] for r in rag))} of 80; EmbeddingGemma 2 16 short link all lengths {sum(tot('e768s-16','link'))} of 400")
worst = max(float(l.split()[2]) for l in open(os.path.join(H, "parity.txt")) if "1-cos" in l)
print(f"parity worst 1-cos {worst:.3e} -> {100*(1-worst):.5f}% similar")

# ── E4B beside EmbeddingGemma 2, 2026-12-04 (share-e4b.jsonl here; answers read from the run directory) ──
E4RUN = "/home/xbill/gemma4-dev/local-llamacpp-3050oem-4b-q4_0/benchmarks/runs/2026-12-04-sharing-rag-e4b-embed2-3050oem"
S4 = [json.loads(l) for l in open(os.path.join(H, "share-e4b.jsonl"))]
r4 = [json.loads(l) for l in open(f"{E4RUN}/rag.jsonl")]
n4 = [json.loads(l) for l in open(f"{E4RUN}/rag-noembed.jsonl")]
def s4(part, what, load=None): return [r for r in S4 if r["part"] == part and r.get("what") == what and (load is None or r.get("load") == load)]
print("\n== E4B as served + EmbeddingGemma 2 at -ub 2048")
m0, mA, mB = s4("0", "memory")[0], s4("A", "memory")[0], s4("A", "memory-after")[0]
mem4 = [int(r["gpu"].split(",")[2].strip().split()[0]) for r in r4]
print(f"memory E4B alone {m0['per_process_mib']} | both as loaded {mA['per_process_mib']} card {mA['card_used_mib']} | after timing {mB['card_used_mib']} | during 700 answers min {min(mem4)} max {max(mem4)}, free {8192-max(mem4)}")
G = lambda p, w, l, f: [f(r) for r in s4(p, w, l)]
tps = lambda r: r["median_tps"]; rd = lambda r: r["prompt_ms"] / 1000; sec = lambda r: r["seconds"]
gn, gi, gb = G("0", "gen", "no embedder", tps), G("A", "gen", "alone", tps), G("A", "gen", "embedder indexing", tps)
rn, ri, rb = G("0", "read", "no embedder", rd), G("A", "read", "alone", rd), G("A", "read", "embedder indexing", rd)
ii, ib = G("A", "index", "alone", sec), G("A", "index", "E4B generating", sec)
rng = lambda v: f"{min(v):.1f}-{max(v):.1f}"
print(f"E4B generation tok/s: no embedder {rng(gn)}, embedder idle {rng(gi)} ({st.median(gi)/st.median(gn):.3f}x), embedder indexing {rng(gb)} ({st.median(gb)/st.median(gi):.2f}x)")
print(f"E4B 16,404-token read s: no embedder {min(rn):.2f}-{max(rn):.2f}, embedder idle {min(ri):.2f}-{max(ri):.2f} ({st.median(ri)/st.median(rn):.3f}x), embedder indexing {min(rb):.2f}-{max(rb):.2f} ({st.median(rb)/st.median(ri):.2f}x the time)")
print(f"index 439 passages s: E4B idle {rng(ii)}, E4B generating {rng(ib)} ({st.median(ib)/st.median(ii):.2f}x the time)")
rv = s4("A", "replies-vs-part0")[0]
by4 = {(r["setting"], r["task"], r["depth"], r["trial"]): r for r in r4}
same = sum(r["reply"] == by4[(r["setting"], r["task"], r["depth"], r["trial"])]["reply"] for r in n4)
print(f"chat replies identical, no embedder vs embedder idle, per round: {rv['identical_by_round']} of {rv['of']}; whole-document replies at 16k identical {same} of {len(n4)}")
def t4(setting, task): return [sum(r["right"] for r in r4 if r["setting"] == setting and r["task"] == task and r["depth"] == d) for d in D]
w4 = {t: [sum(r["right"] for r in r4 if r["setting"] == f"full-{d}" and r["task"] == t and r["depth"] == d) for d in D] for t in ("recall", "link")}
print(f"E4B whole document recall {w4['recall']} = {sum(w4['recall'])} of 400 (E2B {sum(whole['recall'])}); link {w4['link']} = {sum(w4['link'])} of 400 (E2B {sum(whole['link'])})")
for s in ("e768s-16", "e768s-32", "bm25s-16", "bm25s-32"):
    a_, b_ = t4(s, "recall"), t4(s, "link")
    print(f"E4B {s:9} recall {a_} = {sum(a_)} (E2B {sum(tot(s,'recall'))}); link {b_} = {sum(b_)} (E2B {sum(tot(s,'link'))})")
print(f"E4B link best cell {max(max(t4(s,'link')) for s in ('e768s-8','e768s-16','e768s-32','bm25s-8','bm25s-16','bm25s-32'))} of 80; whole-document link at 16k {w4['link'][0]}")
def wall4(s, d): return st.median(r["wall_s"] for r in r4 if r["setting"] == s and r["depth"] == d)
for d in (16384, 64000, 126976):
    print(f"E4B median s at {d}: whole {wall4(f'full-{d}', d):.1f} (E2B {st.median(r['wall_s'] for r in base if r['depth']==d):.1f}); 16 short {wall4('e768s-16', d):.1f}; keyword 32 short {wall4('bm25s-32', d):.1f}")
w127 = wall4("full-126976", 126976); k127 = wall4("bm25s-32", 126976)
print(f"E4B 127k: whole {w127:.1f} s vs keyword 32 short {k127:.1f} s = {w127/k127:.0f}x; E4B keyword 32 short vs E2B 1.29 s = {k127/1.29:.2f}x the time")
print("E4B vs E2B paired by trial (sign test, Holm over 28), from summary-e4b.txt:")
for l in open(os.path.join(H, "summary-e4b.txt")):
    if re.match(r"\s+(recall|link) (whole|e768s-16|bm25s-32) (all|127k)", l): print(" ", l.strip())
print("\n== E4B figures as quoted in the article")
print(f"E2B generation alone median {st.median(g0):.0f} tokens per second; E4B {st.median(gi):.0f}")
print(f"E4B whole document recall at 127k: {w4['recall'][-1]} of 80")
print(f"E4B keyword 32 short recall all lengths: {sum(t4('bm25s-32','recall'))} of 400; link {sum(t4('bm25s-32','link'))} of 400")
up = sum(by4[(f'full-{d}', 'recall', d, i)]['right'] > b_['right'] for d in D for i in range(10)
         for b_ in [next(r for r in base if r['task'] == 'recall' and r['depth'] == d and r['trial'] == i)])
print(f"E4B whole document recall ahead of E2B on {up} of {len(D)*10} documents")
print(f"E4B chat replies identical in each round: {rv['identical_by_round'][0]} of {rv['of']}")
cells127 = [w4['link'][-1], max(whole['link'][-1], 0)] + [t4(s, 'link')[-1] for s in ('e768s-8','e768s-16','e768s-32','bm25s-8','bm25s-16','bm25s-32')] + \
           [tot(s, 'link')[-1] for s in set(r['setting'] for r in rag)]
print(f"link at 127k, best of every E2B and E4B setting: {max(cells127)} of 80")
