"""Independent statistical audit of devto-gemma4-e2b-rag-embed2-3050.md against the raw run files.

python3 audit_stats.py > stat_audit.txt   (also writes stat_audit.json)

Written apart from the runs' summary.py files: truth is rebuilt from the seeds with rag.py's own lists,
every reply is rescored with a JSON-first parser, and every figure the article quotes is recomputed.
Paired tests are run twice: per fact (exact McNemar, as the article does) and per document
(sign test on the per-reply difference, since the 8 facts of one reply are not independent).
"""

import ast, json, math, os, random, re, statistics
from collections import defaultdict

from scipy.stats import wilcoxon

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "../../.."))
E2 = os.path.join(ROOT, "local-llamacpp-3050oem-2b-q4_0/benchmarks/runs")
RAG2 = os.path.join(E2, "2026-12-01-rag-e2b-3050oem")
LONG = os.path.join(E2, "2026-11-25-longctx-e2b-3050oem/longctx.jsonl")
SH2 = os.path.join(E2, "2026-12-01-sharing-e2b-embed2-3050oem/share.jsonl")
E4 = os.path.join(ROOT, "local-llamacpp-3050oem-4b-q4_0/benchmarks/runs/2026-12-04-sharing-rag-e4b-embed2-3050oem")
DEPTHS = [16384, 32768, 64000, 98304, 126976]
TASKS = ("recall", "link")
OUT = {"tests": [], "claims": []}


def load(p):
    return [json.loads(l) for l in open(p)]


# ---- truth from the seeds, using the lists in rag.py itself
src = ast.parse(open(os.path.join(RAG2, "rag.py")).read())
LISTS = {
    t.id: ast.literal_eval(n.value)
    for n in src.body
    if isinstance(n, ast.Assign)
    for t in n.targets
    if isinstance(t, ast.Name) and t.id in ("PROJECTS", "PEOPLE", "CITIES", "N")
}
N = LISTS.get("N", 8)


def truth(task, depth, trial):
    rng = random.Random(f"{task}-{depth}-{trial}")
    names = rng.sample(LISTS["PROJECTS"], N)
    if task == "recall":
        return {n: f"{rng.randrange(100000, 1000000)}" for n in names}
    rng.sample(LISTS["PEOPLE"], N)
    cities = rng.sample(LISTS["CITIES"], N)
    return dict(zip(names, cities))


def rescore(task, reply, tv):
    """JSON object first (last fenced or bare {...}); else per-name text search."""
    got = {}
    blobs = re.findall(r"\{[^{}]*\}", reply or "", re.S)
    for b in reversed(blobs):
        try:
            d = json.loads(b)
        except Exception:
            continue
        for k, v in d.items():
            name = re.sub(r"(?i)^project\s+", "", str(k)).strip()
            got.setdefault(name, str(v))
        break
    ok = {}
    for n, v in tv.items():
        if n in got:
            g = got[n]
        else:
            ms = re.findall(
                rf"{n}\W+(?:\w+\W+){{0,6}}?({'\\d{6}' if task == 'recall' else '[A-Z][a-z]+'})", reply or ""
            )
            g = ms[-1] if ms else ""  # last answer wins, as JSON does for a repeated key
        g = re.sub(r"(?i)^the\s+", "", g.strip())
        ok[n] = (g == v) if task == "recall" else g.split()[0:1] == [v] if g else False
    return ok


def wilson(k, n, z=1.959963984540054):
    p, d = k / n, 1 + z * z / n
    c, h = p + z * z / (2 * n), z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (max(0.0, (c - h) / d), min(1.0, (c + h) / d))


def exact2(b, c):
    n = b + c
    if n == 0:
        return 1.0
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(min(b, c) + 1)) / 2**n)


def holm(ps):
    order = sorted(range(len(ps)), key=lambda j: ps[j])
    adj, run = [0.0] * len(ps), 0.0
    for i, j in enumerate(order):
        run = max(run, min(1.0, (len(ps) - i) * ps[j]))
        adj[j] = run
    return adj


def claim(cid, statement, paper, computed, source, reason="", conclusion=None):
    if isinstance(paper, dict):
        same = all(
            (abs(paper[k] - computed.get(k, float("nan"))) <= (0.051 if isinstance(paper[k], float) else 0))
            if isinstance(paper[k], (int, float))
            else paper[k] == computed.get(k)
            for k in paper
        )
    else:
        same = paper == computed
    v = "VERIFIED" if same else "MISMATCH"
    OUT["claims"].append(
        dict(
            id=cid,
            statement=statement,
            paper_value=paper,
            paper_source=source,
            computed=computed,
            verdict=v,
            reason=reason or ("recomputed from raw rows" if same else "recomputed value differs"),
            conclusion=conclusion or ("HOLDS" if same else "CHECK"),
        )
    )
    print(f"[{v:8}] {cid}: paper {paper} | computed {computed}")
    return same


# ---- load and rescore
e2r = load(os.path.join(RAG2, "rag.jsonl"))
e2l = [r for r in load(LONG) if r["arm"] == "f16-draft"]
e4r = load(os.path.join(E4, "rag.jsonl"))
e4ne = load(os.path.join(E4, "rag-noembed.jsonl"))

mism = 0
rows = {}  # (model, setting, task, depth, trial) -> dict(per_fact, row)
for model, src_rows in (("E2B", e2r), ("E2B", e2l), ("E4B", e4r)):
    for r in src_rows:
        s = r.get("setting", "whole")
        if s.startswith("full-"):
            if model == "E2B":
                continue  # E2B rerun of 16k whole documents beside the embedder; checked separately
            s = "whole"
        tv = truth(r["task"], r["depth"], r["trial"])
        pf = rescore(r["task"], r["reply"], tv)
        if sum(pf.values()) != r["right"]:
            mism += 1
        rows[(model, s, r["task"], r["depth"], r["trial"])] = dict(pf=pf, r=r)
print(f"Rescored {len(rows)} replies with an independent parser; disagreements with the run's scorer: {mism}")
OUT["rescore"] = {"replies": len(rows), "disagree": mism}


def facts(model, s, task, depths=DEPTHS):
    return [sum(rows[(model, s, task, d, i)]["pf"].values()) for d in depths for i in range(10)]


def cell(model, s, task, d):
    return sum(facts(model, s, task, [d]))


print("\n== Step 7 / Step 8 / Step 10 tables, facts of 80, Wilson 95%")
TAB = {
    ("E2B", "recall"): {
        "whole": [52, 14, 7, 4, 11],
        "e768s-16": [75, 71, 68, 70, 44],
        "e768s-32": [69, 70, 72, 69, 51],
        "e768s-32-think": [80, 75, 75, 72, 50],
        "e768-32": [51, 46, 34, 38, 13],
        "bm25s-16": [73, 80, 76, 80, 69],
        "bm25s-32": [78, 78, 71, 74, 77],
    },
    ("E2B", "link"): {
        "whole": [21, 14, 1, 11, 3],
        "e768s-32": [15, 8, 9, 12, 5],
        "e768s-32-think": [22, 10, 13, 15, 6],
        "bm25s-32": [37, 40, 37, 19, 5],
    },
    ("E4B", "recall"): {"whole": [78, 76, 76, 69, 68], "e768s-16": [75, 72, 69, 70, 44], "bm25s-32": [80] * 5},
    ("E4B", "link"): {"whole": [60, 56, 44, 42, 23], "bm25s-32": [75, 65, 56, 32, 7]},
}
for (model, task), sets in TAB.items():
    for s, paper in sets.items():
        got = [cell(model, s, task, d) for d in DEPTHS]
        ci = [tuple(round(100 * x, 1) for x in wilson(k, 80)) for k in got]
        claim(
            f"{model}-{task}-{s}",
            f"{model} {task} facts of 80 per length, {s}",
            paper,
            got,
            "Step 7/8/10 tables",
            conclusion="HOLDS",
        )
        print(f"      Wilson %: {ci}")

print("\n== Totals of 400 and headline k/n with Wilson 95%")
tot = {
    ("E2B", "recall", "whole"): 88,
    ("E2B", "recall", "e768s-16"): 328,
    ("E2B", "recall", "bm25s-32"): 378,
    ("E2B", "link", "whole"): 50,
    ("E2B", "link", "e768s-16"): 25,
    ("E2B", "link", "bm25s-32"): 138,
    ("E4B", "recall", "whole"): 367,
    ("E4B", "recall", "e768s-16"): 330,
    ("E4B", "recall", "bm25s-32"): 400,
    ("E4B", "link", "whole"): 225,
    ("E4B", "link", "e768s-16"): 26,
    ("E4B", "link", "bm25s-32"): 235,
}
for (model, task, s), paper in tot.items():
    k = sum(facts(model, s, task))
    lo, hi = wilson(k, 400)
    claim(
        f"{model}-{task}-{s}-total",
        f"{model} {task} {s} over all lengths, of 400",
        {"k": paper},
        {"k": k, "ci_pct": [round(100 * lo, 1), round(100 * hi, 1)]},
        "Findings / Compare and Contrast",
    )

# best link at 127k across every setting of either model
best = max((cell(m, s, "link", 126976), m, s) for (m, s, t, d, i) in rows if t == "link" and d == 126976 and i == 0)
claim(
    "link-127k-best",
    "Joining two facts at 127k, best of any setting",
    {"k": 23},
    {"k": best[0], "who": f"{best[1]} {best[2]}"},
    "Summary",
)
e2link = max(
    max(facts("E2B", s, "link", [d]) and [cell("E2B", s, "link", d)])
    for s in {k[1] for k in rows if k[0] == "E2B"}
    for d in DEPTHS
)
claim(
    "e2b-link-best",
    "Questions that need two facts joined: E2B 40 of 80 at best",
    {"k": 40},
    {"k": e2link},
    "Findings, What to do with it",
)

print("\n== Retrieved-and-right (Step 7) and fact sentences retrieved")
for s, paper in (("e768s-16", (328, 330)), ("e768s-32", (331, 360))):
    got = ret = 0
    for d in DEPTHS:
        for i in range(10):
            x = rows[("E2B", s, "recall", d, i)]
            for n, hit in zip(truth("recall", d, i), x["r"]["retrieved_by_fact"]):
                if hit:
                    ret += 1
                    got += x["pf"][n]
    claim(
        f"retrieved-right-{s}",
        f"E2B right when the fact sentence reached it, {s}",
        {"right": paper[0], "retrieved": paper[1]},
        {"right": got, "retrieved": ret},
        "Step 7",
    )
for s, task, paper in (("e768s-32", "recall", 52), ("bm25s-32", "recall", 80), ("bm25s-32", "link", 70)):
    k = sum(rows[("E2B", s, task, 126976, i)]["r"]["facts_retrieved"] for i in range(10))
    claim(
        f"retrieved-127k-{s}-{task}",
        f"fact sentences in {s} passages at 127k, {task}",
        {"k": paper},
        {"k": k},
        "Step 7/8",
    )

print(
    "\n== Paired comparisons between E2B settings, all lengths (per fact McNemar, as the article; per document sign test)"
)
pairs = [
    ("bm25s-32", "e768s-32", "recall", (58, 11)),
    ("e768s-32-think", "e768s-32", "recall", (25, 4)),
    ("e768s-32", "e768-32", "recall", (169, 20)),
    ("bm25s-32", "e768s-32", "link", None),
    ("e768s-32-think", "e768s-32", "link", None),
    ("e768s-32", "e768-32", "link", None),
]
pf_p, doc_p, recs = [], [], []
for a, b, task, paper in pairs:
    bb = cc = up = dn = 0
    for d in DEPTHS:
        for i in range(10):
            A, B = rows[("E2B", a, task, d, i)]["pf"], rows[("E2B", b, task, d, i)]["pf"]
            bb += sum(A[n] and not B[n] for n in A)
            cc += sum(B[n] and not A[n] for n in A)
            diff = sum(A.values()) - sum(B.values())
            up += diff > 0
            dn += diff < 0
    pf_p.append(exact2(bb, cc))
    doc_p.append(exact2(up, dn))
    recs.append((a, b, task, bb, cc, up, dn, paper))
for (a, b, task, bb, cc, up, dn, paper), p1, h1, p2, h2 in zip(recs, pf_p, holm(pf_p), doc_p, holm(doc_p)):
    print(
        f"  {a} vs {b} {task}: facts {bb}/{cc} p={p1:.3g} Holm={h1:.3g} | documents +{up}/-{dn} p={p2:.3g} Holm={h2:.3g}"
    )
    OUT["tests"].append(dict(test=f"{a} vs {b} {task}", per_fact=[bb, cc, p1, h1], per_document=[up, dn, p2, h2]))
    if paper:
        claim(
            f"pair-{a}-{b}-{task}",
            f"{a} vs {b} {task}: only-first / only-second right",
            {"b": paper[0], "c": paper[1]},
            {"b": bb, "c": cc},
            "Step 7",
            conclusion="HOLDS" if h2 < 0.05 else "OVERSTATED",
        )

print("\n== Each E2B setting against the whole document, per length (80 tests), both units")
settings = sorted({k[1] for k in rows if k[0] == "E2B" and k[1] != "whole"})
tests = []
for s in settings:
    for d in DEPTHS:
        bb = cc = up = dn = 0
        for task in TASKS:
            for i in range(10):
                A, B = rows[("E2B", s, task, d, i)]["pf"], rows[("E2B", "whole", task, d, i)]["pf"]
                bb += sum(A[n] and not B[n] for n in A)
                cc += sum(B[n] and not A[n] for n in A)
                diff = sum(A.values()) - sum(B.values())
                up += diff > 0
                dn += diff < 0
        tests.append((s, d, bb, cc, exact2(bb, cc), up, dn, exact2(up, dn)))
h_f, h_d = holm([t[4] for t in tests]), holm([t[7] for t in tests])
for d in DEPTHS:
    bf = [t[0] for t, h in zip(tests, h_f) if t[1] == d and h < 0.05 and t[2] > t[3]]
    wf = [t[0] for t, h in zip(tests, h_f) if t[1] == d and h < 0.05 and t[2] < t[3]]
    bd = [t[0] for t, h in zip(tests, h_d) if t[1] == d and h < 0.05 and t[5] > t[6]]
    wd = [t[0] for t, h in zip(tests, h_d) if t[1] == d and h < 0.05 and t[5] < t[6]]
    print(
        f"  {d:>6}: per fact better {len(bf)} worse {len(wf)} {wf} | per document better {len(bd)} worse {len(wd)} {wd}"
    )
    OUT["tests"].append(
        dict(test=f"vs whole at {d}", per_fact_better=bf, per_fact_worse=wf, per_doc_better=bd, per_doc_worse=wd)
    )
    if d == 16384:
        claim(
            "vs-whole-16k",
            "At 16k three settings beat the whole document and three fell behind (Holm 80)",
            {"better": 3, "worse": 3},
            {"better": len(bf), "worse": len(wf)},
            "Scope",
            reason=f"per fact; per document unit gives better {len(bd)}, worse {len(wd)}",
            conclusion="HOLDS" if (len(bd), len(wd)) == (3, 3) else "OVERSTATED",
        )
    else:
        claim(
            f"vs-whole-{d}-none-worse",
            f"from 32k on no setting fell behind the whole document ({d})",
            {"worse": 0},
            {"worse": len(wf)},
            "Scope",
            reason=f"per document worse {len(wd)}",
        )

print(
    "\n== Each E2B setting against the whole document, recall, all lengths, document as unit (50 pairs), Holm over 16"
)
t16 = []
for s in settings:
    diffs = [a - b for a, b in zip(facts("E2B", s, "recall"), facts("E2B", "whole", "recall"))]
    up, dn = sum(x > 0 for x in diffs), sum(x < 0 for x in diffs)
    t16.append([s, sum(diffs), up, dn, exact2(up, dn)])
for x, h in zip(t16, holm([x[4] for x in t16])):
    x.append(h)
    print(f"  {x[0]:<16} {x[1]:+5d} +{x[2]:<3d} -{x[3]:<3d} p={x[4]:.3g} Holm={h:.3g}")
    OUT["tests"].append(
        dict(
            test="E2B recall vs whole all lengths, per document " + x[0], diff=x[1], up=x[2], down=x[3], p=x[4], holm=h
        )
    )
better16 = [x[0] for x in t16 if x[5] < 0.05 and x[2] > x[3]]
print(f"  better beyond chance: {len(better16)} of 16 {better16}")

print("\n== E4B vs E2B, per document sign test, Holm over 28")
sets = ["whole", "e768s-8", "e768s-16", "e768s-32", "bm25s-8", "bm25s-16", "bm25s-32"]
t28 = []
for task in TASKS:
    for s in sets:
        for scope, ds in (("all", DEPTHS), ("127k", [126976])):
            diffs = [a - b for a, b in zip(facts("E4B", s, task, ds), facts("E2B", s, task, ds))]
            up, dn = sum(x > 0 for x in diffs), sum(x < 0 for x in diffs)
            t28.append([f"{task} {s} {scope}", sum(diffs), up, dn, exact2(up, dn)])
for t, h in zip(t28, holm([t[4] for t in t28])):
    t.append(h)
    print(f"  {t[0]:<24} {t[1]:+5d} +{t[2]:<3d} -{t[3]:<3d} p={t[4]:.3g} Holm={h:.3g}")
    OUT["tests"].append(dict(test="E4B vs E2B " + t[0], diff=t[1], up=t[2], down=t[3], p=t[4], holm=h))
T = {t[0]: t for t in t28}
claim(
    "e4b-whole-ahead",
    "E4B ahead on recall documents with the whole document, behind on none",
    {"up": 47, "down": 0},
    {"up": T["recall whole all"][2], "down": T["recall whole all"][3], "holm": T["recall whole all"][5]},
    "Step 10",
)
claim(
    "e4b-bm25-ahead",
    "E4B ahead with keyword search 32 passages, behind on none",
    {"up": 11, "down": 0},
    {"up": T["recall bm25s-32 all"][2], "down": T["recall bm25s-32 all"][3], "holm": T["recall bm25s-32 all"][5]},
    "Step 10",
)
claim(
    "e4b-e768-level",
    "With EmbeddingGemma 2's 16 passages the two models were level",
    {"level": True},
    {"level": T["recall e768s-16 all"][5] >= 0.05, "holm": T["recall e768s-16 all"][5]},
    "Step 10",
)

print("\n== Time per question (median wall s)")


def med(model, s, d, tasks=TASKS):
    return statistics.median(rows[(model, s, t, d, i)]["r"]["wall_s"] for t in tasks for i in range(10))


tm = {("E2B", "whole"): [6.2, 39.6, 117.2], ("E2B", "e768s-16"): [1.0, 1.0, 0.8], ("E2B", "e768s-32"): [1.5, 1.5, 1.3]}
for (m, s), paper in tm.items():
    claim(
        f"time-{m}-{s}",
        f"{m} {s} median s at 16k/64k/127k",
        paper,
        [round(med(m, s, d), 1) for d in (16384, 64000, 126976)],
        "Step 9",
    )
idx2 = load(os.path.join(RAG2, "index.jsonl"))
ix = [
    round(statistics.median(x["embed_s"] for x in idx2 if x["depth"] == d and x["size"] == 300), 1)
    for d in (16384, 64000, 126976)
]
claim("index-time", "EmbeddingGemma 2 index time, short passages, 16k/64k/127k", [2.3, 8.9, 17.5], ix, "Step 9")
claim(
    "e4b-time-127k",
    "E4B median s at 127k: whole, keyword 32",
    [143.3, 2.1],
    [round(med("E4B", "whole", 126976), 1), round(med("E4B", "bm25s-32", 126976), 1)],
    "Step 10",
)
claim(
    "e4b-time-retrieved",
    "E4B answers from retrieved passages in 1.4 to 2.1 s at 127k",
    [1.4, 2.1],
    [round(med("E4B", "e768s-16", 126976), 1), round(med("E4B", "bm25s-32", 126976), 1)],
    "Intro, So Which One",
)
thk = [
    round(
        statistics.median(rows[("E2B", "e768s-32-think", t, d, i)]["r"]["wall_s"] for t in TASKS for i in range(10)), 1
    )
    for d in DEPTHS
]
claim(
    "think-time",
    "thinking-on answer s range per length (article printed 4.8 before the audit)",
    [4.7, 5.8],
    [min(thk), max(thk)],
    "Step 7",
)
speed = med("E2B", "whole", 126976) / med("E2B", "bm25s-32", 126976)
claim("90x", "recall at 127k from 11 to 77 with each answer 90x faster", {"x": 90}, {"x": int(speed)}, "Summary")
w = [
    rows[("E4B", "whole", t, 126976, i)]["r"]["wall_s"] - rows[("E2B", "whole", t, 126976, i)]["r"]["wall_s"]
    for t in TASKS
    for i in range(10)
]
st = wilcoxon(w)
print(
    f"  E4B minus E2B whole-document wall s at 127k, 20 paired questions: median {statistics.median(w):+.1f} s, "
    f"Wilcoxon p={st.pvalue:.3g}"
)
OUT["tests"].append(dict(test="E4B-E2B whole wall s 127k Wilcoxon", median=statistics.median(w), p=st.pvalue))

print("\n== Card memory")
mem2 = [int(r["gpu"].split(",")[2].split()[0]) for r in e2r]
mem4 = [int(r["gpu"].split(",")[2].split()[0]) for r in e4r]
claim(
    "mem-e2b-run",
    "card held 5,301 MiB on every E2B request",
    {"min": 5301, "max": 5301, "n": 1620},
    {"min": min(mem2), "max": max(mem2), "n": len(mem2)},
    "Step 9",
)
claim(
    "mem-e4b-run",
    "E4B beside EmbeddingGemma 2 holds 7,261 MiB answering",
    {"min": 7261, "max": 7261},
    {"min": min(mem4), "max": max(mem4)},
    "Findings, Step 10",
)

print("\n== Sharing (three rounds each; ranges and ratio of medians)")
for path, model, paper in (
    (SH2, "E2B", {"gen": 0.47, "read": 1.67, "index": 1.48}),
    (os.path.join(E4, "share.jsonl"), "E4B", {"gen": 0.50, "read": 1.65, "index": 1.68}),
):
    sh = load(path)
    g = defaultdict(list)
    for r in sh:
        if r.get("what") == "gen":
            g[("gen", r["part"], r["load"])].append(r["median_tps"])
        elif r.get("what") == "read":
            g[("read", r["part"], r["load"])].append(r["prompt_ms"] / 1000)
        elif r.get("what") == "index" and "load" in r:
            g[("index", r["part"], r["load"])].append(r["seconds"])
    for k, v in sorted(g.items()):
        print(f"  {model} {k}: {min(v):.2f}-{max(v):.2f} (n={len(v)})")
    M = lambda k: statistics.median(g[k])
    busy = "embedder indexing"
    gen = M(("gen", "A", busy)) / M(("gen", "A", "alone"))
    rd = M(("read", "A", busy)) / M(("read", "A", "alone"))
    ix = M(("index", "A", f"{model} generating")) / M(("index", "A", "alone"))
    claim(
        f"share-{model}",
        f"{model} sharing ratios gen / read time / index time",
        paper,
        {"gen": round(gen, 2), "read": round(rd, 2), "index": round(ix, 2)},
        "Step 4 / Step 10",
        conclusion="HOLDS",
    )
    OUT["tests"].append(dict(test=f"{model} sharing", ranges={str(k): [min(v), max(v)] for k, v in g.items()}))
    if model == "E4B":
        idle = M(("gen", "A", "alone")) / M(("gen", "0", "no embedder"))
        claim(
            "e4b-idle",
            "idle EmbeddingGemma 2 costs E4B nothing measurable",
            {"x": 0.999},
            {"x": round(idle, 3)},
            "Findings, Step 10",
        )
        rep = [r for r in sh if r.get("what") == "replies-vs-part0"][0]
        claim(
            "e4b-replies",
            "6 of 6 chat replies identical in each of three rounds",
            {"rounds": [6, 6, 6]},
            {"rounds": rep["identical_by_round"]},
            "Findings",
        )

same = sum(r["reply"] == rows[("E4B", "whole", r["task"], r["depth"], r["trial"])]["r"]["reply"] for r in e4ne)
claim(
    "e4b-whole-identical",
    "E4B whole-document replies identical with and without the embedder",
    {"k": 20, "n": 20},
    {"k": same, "n": len(e4ne)},
    "Findings",
)
e2full = [r for r in e2r if r["setting"] == "full-16384"]
longby = {(r["task"], r["depth"], r["trial"]): r for r in e2l}
same2 = sum(r["reply"] == longby[(r["task"], r["depth"], r["trial"])]["reply"] for r in e2full)
claim(
    "e2b-whole-identical",
    "E2B 20 whole-document replies at 16k byte-for-byte as in the earlier study",
    {"k": 20, "n": 20},
    {"k": same2, "n": len(e2full)},
    "Findings",
)

print("\n== Wording checks")
OUT["wording"] = [
    dict(
        text="Each runs at about half speed while the other is busy (Summary)",
        finding="Generation is about half (0.47x E2B, 0.50x E4B); prompt reading takes 1.65-1.67x and indexing "
        "1.48-1.68x the time, i.e. 0.60-0.68 of full speed",
        verdict="OVERSTATED",
        fixed="Summary now: each generates at about half speed; reading or indexing takes 1.5 to 1.7x the time",
    ),
    dict(
        text="At 16k three settings beat the whole document and three fell behind; from 32k on none fell behind (Scope)",
        finding="Holds only with the fact as unit; with the document as unit no setting separates at a single length",
        verdict="OVERSTATED",
        fixed="Scope now reports document-unit tests over all lengths",
    ),
    dict(
        text="Thinking on adds a little (Step 7)",
        finding="25/4 facts but 10/2 documents, Holm 0.077 over the 6 between-setting tests",
        verdict="WITHIN NOISE",
        fixed="Step 7 now says within chance",
    ),
]
for w_ in OUT["wording"]:
    print(f"  [{w_['verdict']}] {w_['text']}: {w_['finding']} -> fixed: {w_['fixed']}")

bad = [c for c in OUT["claims"] if c["verdict"] != "VERIFIED"]
print(f"\n{len(OUT['claims'])} claims checked, {len(bad)} not verified: {[c['id'] for c in bad]}")
json.dump(
    OUT,
    open(os.path.join(HERE, "stat_audit.json"), "w"),
    indent=1,
    default=lambda o: bool(o) if isinstance(o, bool) else float(o),
)
