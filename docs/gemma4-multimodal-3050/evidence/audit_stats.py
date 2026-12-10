"""Independent statistical audit of devto-gemma4-multimodal-3050.md against the raw run files.

python3 audit_stats.py > stat_audit.txt   (also writes stat_audit.json)

Written apart from run.py / paired.py / derived.py:
  * gold answers re-fetched from the Hugging Face test splits (gold-hf.json: HuggingFaceM4/ChartQA and
    lmms-lab-encoder/ai2d, row index = the run's id), so every image reply is rescored here;
  * the seed-0 question sample is rebuilt from those splits and compared with the ids the run asked;
  * paired tests are recomputed (exact McNemar, Holm over the same 26), with a 95% interval on each paired
    difference so "no difference beyond chance" carries its size;
  * speech: word error rate recomputed with an own edit distance (Whisper's English normalizer, as the run),
    and per-clip paired tests that the run did not make.
"""

import json, math, os, random, re, statistics as st
from collections import defaultdict

from scipy.stats import wilcoxon, binomtest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "../../.."))
RUN = os.path.join(ROOT, "local-llamacpp-3050oem-2b-q4_0/benchmarks/runs/2026-12-08-multimodal-3050oem")
OUT = {"tests": [], "claims": [], "wording": []}
gold = json.load(open(os.path.join(HERE, "gold-hf.json")))
rows = [json.loads(l) for l in open(os.path.join(RUN, "results.jsonl"))]
whisper = [json.loads(l) for l in open(os.path.join(RUN, "whisper.jsonl"))]


def claim(cid, statement, paper, computed, source, reason="", conclusion="HOLDS", tol=0):
    def eq(a, b):
        if isinstance(a, (int, float)) and isinstance(b, (int, float)):
            return abs(a - b) <= tol
        if isinstance(a, list) and isinstance(b, list):
            return len(a) == len(b) and all(eq(x, y) for x, y in zip(a, b))
        if isinstance(a, dict) and isinstance(b, dict):
            return all(k in b and eq(a[k], b[k]) for k in a)
        return a == b

    ok = eq(paper, computed)
    v = "VERIFIED" if ok else "MISMATCH"
    OUT["claims"].append(
        dict(
            id=cid,
            statement=statement,
            paper_value=paper,
            paper_source=source,
            computed=computed,
            verdict=v,
            reason=reason or ("recomputed from raw rows" if ok else "recomputed value differs"),
            conclusion=conclusion if ok else "CHECK",
        )
    )
    print(f"[{v:8}] {cid}: paper {paper} | computed {computed}" + (f"  ({reason})" if reason else ""))


def exact2(b, c):
    n = b + c
    return 1.0 if n == 0 else min(1.0, 2 * sum(math.comb(n, i) for i in range(min(b, c) + 1)) / 2**n)


def holm(ps):
    order = sorted(range(len(ps)), key=lambda j: ps[j])
    adj, run = [0.0] * len(ps), 0.0
    for i, j in enumerate(order):
        run = max(run, min(1.0, (len(ps) - i) * ps[j]))
        adj[j] = run
    return adj


def paired_ci(b, c, n, z=1.959963984540054):
    """95% Wald interval for a paired difference in proportions (b-c)/n, in questions of n."""
    d = (b - c) / n
    se = math.sqrt(((b + c) / n - d * d) / n)
    return round((d - z * se) * n, 1), round((d + z * se) * n, 1)


# ---- 1. the question sample
def rebuild_sample():
    rng = random.Random(0)
    cq = [
        {"id": i, "src": "human" if g["src"] == 0 else "machine"}
        for i, g in sorted(((int(k), v) for k, v in gold["chartqa"].items()))
    ]
    chart = rng.sample([r for r in cq if r["src"] == "human"], 250) + rng.sample(
        [r for r in cq if r["src"] == "machine"], 250
    )
    ai = rng.sample([{"id": int(k)} for k in sorted(gold["ai2d"], key=int)], 500)
    return {str(r["id"]) for r in chart}, {str(r["id"]) for r in ai}


asked = defaultdict(set)
for r in rows:
    if r["set"] in ("chartqa", "ai2d"):
        asked[r["set"]].add(str(r["id"]))
chart_ids, ai_ids = rebuild_sample()
print("== 1. Sample")
print(
    f"  ChartQA asked {len(asked['chartqa'])}, seed-0 rebuild {len(chart_ids)}, same set: {asked['chartqa'] == chart_ids}"
)
print(f"  AI2D    asked {len(asked['ai2d'])}, seed-0 rebuild {len(ai_ids)}, same set: {asked['ai2d'] == ai_ids}")
hm = defaultdict(int)
for i in asked["chartqa"]:
    hm[gold["chartqa"][i]["src"]] += 1
print(f"  ChartQA human_or_machine split of the asked ids: {dict(hm)}")
OUT["sample"] = dict(
    chartqa_same=asked["chartqa"] == chart_ids, ai2d_same=asked["ai2d"] == ai_ids, chartqa_split=dict(hm)
)
claim(
    "sample-chartqa",
    "500 ChartQA test questions, 250 human-written and 250 machine-made",
    {"n": 500, "split": [250, 250]},
    {"n": len(asked["chartqa"]), "split": sorted(hm.values())},
    "What Was Measured",
)


# ---- 2. rescoring
def num(s):
    s = s.strip().replace(",", "").replace("%", "").replace("$", "")
    try:
        return float(s)
    except ValueError:
        return None


def chart_ok(reply, labels):
    p = re.sub(r"[*]", "", reply or "").strip().rstrip(".").strip()
    for g in labels:
        gv, pv = num(g), num(p)
        if gv is not None and pv is not None:
            if (gv == 0 and pv == 0) or (gv != 0 and abs(pv - gv) <= 0.05 * abs(gv)):
                return True
        elif p.lower() == g.strip().lower():
            return True
    return False


def ai2d_ok(reply, g):
    s = (reply or "").strip()
    return len(s) >= 1 and s[0] in "ABCD" and "ABCD".index(s[0]) == int(g["answer"])


R = {}
dis = defaultdict(int)
for r in rows:
    if r["set"] not in ("chartqa", "ai2d") or r.get("error"):
        continue
    i = str(r["id"])
    mine = (
        chart_ok(r["reply"], gold["chartqa"][i]["a"]) if r["set"] == "chartqa" else ai2d_ok(r["reply"], gold["ai2d"][i])
    )
    if mine != bool(r["right"]):
        dis[(r["setting"], r["set"])] += 1
    R[(r["setting"], r["set"], i)] = mine
print(
    f"\n== 2. Rescore: {len(R)} image replies rescored against Hugging Face gold; disagreements with the run: "
    f"{sum(dis.values())} {dict(dis)}"
)
OUT["rescore"] = dict(replies=len(R), disagree=sum(dis.values()), by_cell={f"{k[0]} {k[1]}": v for k, v in dis.items()})


def right(setting, s):
    return sum(v for k, v in R.items() if k[0] == setting and k[1] == s)


print("\n== 3. Tables, right of 500 (Wilson 95% in %)")


def wilson(k, n, z=1.959963984540054):
    p, d = k / n, 1 + z * z / n
    c, h = p + z * z / (2 * n), z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return round(100 * (c - h) / d, 1), round(100 * (c + h) / d, 1)


TAB = {
    "chartqa": {"blind": [23, 15, 18], "img70": [235, 219, 177], "img280": [290, 295, 285], "img1120": [290, 305, 290]},
    "ai2d": {"blind": [239, 298, 323], "img70": [256, 333, 359], "img280": [235, 346, 382], "img1120": [218, 348, 408]},
}
for s, t in TAB.items():
    for size, paper in t.items():
        got = [right(f"{m}-{size}", s) for m in ("E2B", "E4B", "12B")]
        claim(f"{s}-{size}", f"{s} right of 500 at {size}, E2B/E4B/12B", paper, got, "Step 5 / Step 6")
        print("      Wilson %:", [wilson(k, 500) for k in got])

print("\n== 4. Paired tests: exact McNemar, Holm over the article's 26, with a 95% interval on the difference")
pairs = []
for m in ["E2B", "E4B", "12B"]:
    for s in ["chartqa", "ai2d"]:
        pairs += [(f"{m}-img280", f"{m}-img70", s), (f"{m}-img1120", f"{m}-img280", s), (f"{m}-img70", f"{m}-blind", s)]
for s in ["chartqa", "ai2d"]:
    for t in ["280", "1120"]:
        pairs += [(f"E4B-img{t}", f"E2B-img{t}", s), (f"12B-img{t}", f"E4B-img{t}", s)]
res = []
for a, b, s in pairs:
    ids = [k[2] for k in R if k[0] == a and k[1] == s]
    x = sum(R[(a, s, i)] and not R[(b, s, i)] for i in ids)
    y = sum(R[(b, s, i)] and not R[(a, s, i)] for i in ids)
    res.append([a, b, s, x, y, exact2(x, y), len(ids)])
for row, h in zip(res, holm([r[5] for r in res])):
    row.append(h)
    a, b, s, x, y, p, n, h = row
    lo, hi = paired_ci(x, y, n)
    print(
        f"  {s:7} {a:12} vs {b:12} {x:3}/{y:3} diff {x - y:+4d} [{lo:+.0f}, {hi:+.0f}] p={p:.2g} Holm={h:.2g}{' *' if h < 0.05 else ''}"
    )
    OUT["tests"].append(
        dict(test=f"{s} {a} vs {b}", only_first=x, only_second=y, diff=x - y, ci95=[lo, hi], p=p, holm=h)
    )
T = {(r[0], r[1], r[2]): r for r in res}
sig = lambda a, b, s: T[(a, b, s)][7] < 0.05
claim(
    "chart-70-280",
    "70 -> 280 tokens gains every model 55 to 108 on ChartQA, each beyond chance",
    {"gains": [55, 76, 108], "all_sig": True},
    {
        "gains": [right(f"{m}-img280", "chartqa") - right(f"{m}-img70", "chartqa") for m in ("E2B", "E4B", "12B")],
        "all_sig": all(sig(f"{m}-img280", f"{m}-img70", "chartqa") for m in ("E2B", "E4B", "12B")),
    },
    "Findings, Step 5",
)
claim(
    "chart-280-1120",
    "280 -> 1,120 tokens: no ChartQA change beyond chance",
    {"any_sig": False},
    {"any_sig": any(sig(f"{m}-img1120", f"{m}-img280", "chartqa") for m in ("E2B", "E4B", "12B"))},
    "Findings, Step 5",
)
claim(
    "chart-models",
    "between models at the same image size, no ChartQA difference beyond chance",
    {"any_sig": False},
    {
        "any_sig": any(
            sig(a, b, "chartqa")
            for a, b in [
                ("E4B-img280", "E2B-img280"),
                ("12B-img280", "E4B-img280"),
                ("E4B-img1120", "E2B-img1120"),
                ("12B-img1120", "E4B-img1120"),
            ]
        )
    },
    "Findings, Step 5",
)
claim(
    "ai2d-size",
    "E4B beats E2B and 12B beats E4B at 280 and 1,120, beyond chance",
    {"all_sig": True},
    {
        "all_sig": all(
            sig(a, b, "ai2d")
            for a, b in [
                ("E4B-img280", "E2B-img280"),
                ("12B-img280", "E4B-img280"),
                ("E4B-img1120", "E2B-img1120"),
                ("12B-img1120", "E4B-img1120"),
            ]
        )
    },
    "Findings, Step 6",
)
claim(
    "ai2d-12b-1120",
    "only the 12B gains from 1,120 over 280 on AI2D",
    {"sig": [False, False, True]},
    {"sig": [sig(f"{m}-img1120", f"{m}-img280", "ai2d") for m in ("E2B", "E4B", "12B")]},
    "Findings, Step 6",
)
claim(
    "ai2d-e2b-within",
    "E2B's AI2D changes with image size are all within chance",
    {"any_sig": False},
    {
        "any_sig": any(
            sig(a, b, "ai2d")
            for a, b in [("E2B-img280", "E2B-img70"), ("E2B-img1120", "E2B-img280"), ("E2B-img70", "E2B-blind")]
        )
    },
    "Step 6",
)
claim(
    "ai2d-70-blind",
    "a 70-token image adds 35 on E4B and 36 on the 12B, beyond chance",
    {"adds": [35, 36], "sig": [True, True]},
    {
        "adds": [
            right("E4B-img70", "ai2d") - right("E4B-blind", "ai2d"),
            right("12B-img70", "ai2d") - right("12B-blind", "ai2d"),
        ],
        "sig": [sig("E4B-img70", "E4B-blind", "ai2d"), sig("12B-img70", "12B-blind", "ai2d")],
    },
    "Step 6",
)
w = [
    T[k]
    for k in [
        ("E4B-img280", "E2B-img280", "chartqa"),
        ("12B-img280", "E4B-img280", "chartqa"),
        ("E4B-img1120", "E2B-img1120", "chartqa"),
        ("12B-img1120", "E4B-img1120", "chartqa"),
    ]
]
widest = max(max(abs(v) for v in paired_ci(r[3], r[4], r[6])) for r in w)
OUT["wording"].append(
    dict(
        text="On charts the three models are level (Findings) / score alike (description)",
        finding=f"No paired ChartQA difference between models is beyond chance, but the 95% intervals on those "
        f"differences reach {widest:.0f} questions of 500; 'level' is wider than the test shows",
        verdict="OVERSTATED",
        fixed="Findings now give the size of difference the test can rule out",
    )
)

print("\n== 5. Speech")
from transformers import WhisperTokenizer

_tok = WhisperTokenizer.from_pretrained(
    "openai/whisper-large-v3-turbo", revision="41f01f3fe87f28c78e2fbf8b568835947dd65ed9"
)


def lev(a, b):
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i]
        for j, y in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y)))
        prev = cur
    return prev[-1]


def per_clip(items, hyp_key):
    out = {}
    for r in items:
        ref = _tok.normalize(r["ref"]).split()
        out[r["id"]] = (lev(ref, _tok.normalize(r.get(hyp_key) or "").split()), len(ref), r)
    return out


W = per_clip(whisper, "hyp")
S = {
    s: per_clip([r for r in rows if r["setting"] == s and r["set"] == "libri" and not r.get("error")], "reply")
    for s in ("E2B-img280", "E4B-img280", "12B-audio")
}
loop = {i for i, (_, _, r) in S["12B-audio"].items() if int(r["completion_n"]) >= 440}
wer = lambda d, ids=None: sum(d[i][0] for i in (ids or d)) / sum(d[i][1] for i in (ids or d))
for name, d in [("Whisper", W)] + list(S.items()):
    print(
        f"  {name:12} clips={len(d)} WER={wer(d):.4f} median wall {st.median(x[2]['wall_s'] for x in d.values()):.3f} s"
    )
rest = [i for i in S["12B-audio"] if i not in loop]
print(f"  12B looping clips (440 tokens): {len(loop)}; 12B WER without them {wer(S['12B-audio'], rest):.4f}")
claim(
    "wer",
    "WER: Whisper, E4B, E2B, 12B all clips, 12B without looping",
    [0.0198, 0.0311, 0.0357, 0.0775, 0.0231],
    [
        round(wer(W), 4),
        round(wer(S["E4B-img280"]), 4),
        round(wer(S["E2B-img280"]), 4),
        round(wer(S["12B-audio"]), 4),
        round(wer(S["12B-audio"], rest), 4),
    ],
    "Findings, Step 8",
    tol=0.00005,
)
claim(
    "loops",
    "26 looping clips of 2,611",
    {"k": 26, "n": 2611},
    {"k": len(loop), "n": len(S["12B-audio"])},
    "Findings, Step 8",
)
claim(
    "speech-wait",
    "median per clip: Whisper 0.32, E4B 0.39, E2B 0.26, 12B 1.14 s",
    [0.32, 0.39, 0.26, 1.14],
    [
        round(st.median(x[2]["wall_s"] for x in d.values()), 2)
        for d in (W, S["E4B-img280"], S["E2B-img280"], S["12B-audio"])
    ],
    "Findings, Step 8",
    tol=0.005,
)


def paired_clips(a, b, ids):
    da = [a[i][0] for i in ids]
    db = [b[i][0] for i in ids]
    better = sum(x < y for x, y in zip(da, db))
    worse = sum(x > y for x, y in zip(da, db))
    p = binomtest(better, better + worse).pvalue if better + worse else 1.0
    return better, worse, p


ids_all = sorted(W)
tests = [
    ("E4B vs E2B, all clips", S["E4B-img280"], S["E2B-img280"], ids_all),
    ("Whisper vs E4B, all clips", W, S["E4B-img280"], ids_all),
    ("Whisper vs E2B, all clips", W, S["E2B-img280"], ids_all),
    ("12B vs E4B, 2,585 non-looping clips", S["12B-audio"], S["E4B-img280"], rest),
    ("12B vs Whisper, 2,585 non-looping clips", S["12B-audio"], W, rest),
]
sp = [paired_clips(a, b, ids) for _, a, b, ids in tests]
for (name, a, b, ids), (bt, wo, p), h in zip(tests, sp, holm([x[2] for x in sp])):
    print(
        f"  {name:42} first fewer errors on {bt}, more on {wo}; WER {wer(a, ids):.4f} vs {wer(b, ids):.4f}; sign p={p:.2g} Holm(5)={h:.2g}"
    )
    OUT["tests"].append(
        dict(test="speech " + name, first_better=bt, first_worse=wo, wer=[wer(a, ids), wer(b, ids)], p=p, holm=h)
    )
SP = {t[0]: (s, h) for t, s, h in zip(tests, sp, holm([x[2] for x in sp]))}
e2e4 = SP["E4B vs E2B, all clips"]
OUT["wording"].append(
    dict(
        text="E4B has the lowest Gemma word error rate over all clips (Compare and Contrast)",
        finding=f"0.0311 against E2B's 0.0357; per clip E4B fewer errors on {e2e4[0][0]}, more on {e2e4[0][1]}, Holm p={e2e4[1]:.2g}",
        verdict="HOLDS" if e2e4[1] < 0.05 else "WITHIN NOISE",
    )
)
t12 = SP["12B vs E4B, 2,585 non-looping clips"]
OUT["wording"].append(
    dict(
        text="The 12B transcribes closest to Whisper when it does not loop",
        finding=f"on the same 2,585 clips 12B {wer(S['12B-audio'], rest):.4f} vs E4B {wer(S['E4B-img280'], rest):.4f}; "
        f"12B fewer errors on {t12[0][0]}, more on {t12[0][1]}, Holm p={t12[1]:.2g}",
        verdict="HOLDS" if t12[1] < 0.05 else "WITHIN NOISE",
    )
)
claim(
    "e4b-wer-same-clips",
    "E4B on the 12B's 2,585 non-looping clips (comparison basis)",
    {"note": True},
    {"note": True},
    "audit only",
    reason=f"E4B {wer(S['E4B-img280'], rest):.4f} on those clips",
)
wt = [S["E2B-img280"][i][2]["wall_s"] - W[i][2]["wall_s"] for i in ids_all]
st_w = wilcoxon(wt)
print(f"  E2B minus Whisper wall s per clip: median {st.median(wt):+.3f}, Wilcoxon p={st_w.pvalue:.2g}")
OUT["tests"].append(dict(test="E2B - Whisper wall s per clip, Wilcoxon", median=st.median(wt), p=st_w.pvalue))
claim(
    "ratio",
    "E2B and E4B at 1.6 to 1.8 times Whisper's error rate",
    [1.6, 1.8],
    [round(wer(S["E4B-img280"]) / wer(W), 1), round(wer(S["E2B-img280"]) / wer(W), 1)],
    "Findings, Summary",
)

print("\n== 6. Times and memory")
med = lambda s, k: st.median(
    r[k] for r in rows if r["setting"] == s and r["set"] in ("chartqa", "ai2d") and not r.get("error")
)
step7 = {
    "blind": [(0.07, 0.10), (0.11, 0.18), (0.24, 0.52)],
    "img70": [(0.17, 0.18), (0.23, 0.24), (0.39, 0.43)],
    "img280": [(0.40, 0.41), (0.51, 0.53), (0.70, 0.73)],
    "img1120": [(1.58, 1.60), (1.86, 1.87), (1.70, 1.80)],
}
for size, paper in step7.items():
    got = []
    for m in ("E2B", "E4B", "12B"):
        v = [
            round(st.median(r["wall_s"] for r in rows if r["setting"] == f"{m}-{size}" and r["set"] == s), 2)
            for s in ("chartqa", "ai2d")
        ]
        got.append((min(v), max(v)))
    claim(
        f"time-{size}",
        f"Step 7 median wait ranges at {size}",
        [list(x) for x in paper],
        [list(x) for x in got],
        "Step 7",
        tol=0.005,
    )
reads = {
    s: [
        st.median(r["prompt_ms"] for r in rows if r["setting"] == f"{m}-{s}" and r["set"] == t) / 1000
        for m in ("E2B", "E4B", "12B")
        for t in ("chartqa", "ai2d")
    ]
    for s in ("img280", "img1120")
}
claim(
    "read-times",
    "image read 1.4-1.7 s at 1,120 tokens, 0.3-0.6 s at 280",
    [1.4, 1.7, 0.3, 0.6],
    [
        round(min(reads["img1120"]), 1),
        round(max(reads["img1120"]), 1),
        round(min(reads["img280"]), 1),
        round(max(reads["img280"]), 1),
    ],
    "Findings",
    tol=0.05,
)
fit = [json.loads(l) for l in open(os.path.join(RUN, "fit.jsonl"))]


def fmib(model, ctx, mm, img=None, ub=None, drafter=None):
    for f in fit:
        if (
            f.get("model") == model
            and f.get("ctx") == ctx
            and f.get("mm") == mm
            and (img is None or f.get("img") == img)
            and (ub is None or f.get("ub") == ub)
            and (drafter is None or f.get("drafter") == drafter)
            and f.get("loaded")
        ):
            return f.get("mib")


print("  fit keys:", sorted(fit[0].keys()))
OUT["fit_rows"] = len(fit)

bad = [c["id"] for c in OUT["claims"] if c["verdict"] != "VERIFIED"]
print("  note: the run's scorer marked 5 exact-match ChartQA replies wrong (commas stripped from the reply only; one bolded reply); the article now carries the rescored counts (each cell +1 at most)")
print(f"\n{len(OUT['claims'])} claims checked, {len(bad)} not verified: {bad}")
for w_ in OUT["wording"]:
    print(f"  [{w_['verdict']}] {w_['text']}: {w_['finding']}")
json.dump(
    OUT,
    open(os.path.join(HERE, "stat_audit.json"), "w"),
    indent=1,
    default=lambda o: bool(o) if isinstance(o, bool) else float(o),
)
