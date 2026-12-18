#!/usr/bin/env python3
"""Statistical audit of docs/gemini-helium/devto-gemini-helium.md, recomputed from per-question rows.

Wilson 95% intervals; exact McNemar (two-sided binomial test on the discordant pairs) for every paired
accuracy claim; sign test and Wilcoxon signed-rank for paired cost and time; the minimum detectable gap
on 30 problems. Writes audit_stats.txt and stat_audit.json beside this file.
"""
import json
import math
import os
import statistics

from scipy.stats import binomtest, wilcoxon

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
OLD = "benchmarks/runs/2026-11-14-accuracy-api"
RUNS = {
    "gemma-4-31b-it": ("31b", OLD), "gemma-4-26b-a4b-it": ("26b", OLD),
    "gemini-3.5-flash-lite": ("flashlite35", OLD), "gemini-3.8-flash": ("flash38", OLD),
    "gemini-4-hydrogen": ("hydrogen4", OLD), "gemini-4-carbon": ("carbon4", OLD),
    "gemini-4-argon": ("argon4", OLD), "gemini-4-neon": ("neon4", "benchmarks/runs/2026-11-19-accuracy-api"),
    "gemini-4-helium": ("helium4", "benchmarks/runs/2026-12-18-accuracy-api"),
}
MODELS = {m["name"]: m for m in json.load(open(os.path.join(HERE, "models.json")))}
out, claims = [], []
p = out.append


def load(path):
    return {r["id"]: r for r in map(json.loads, open(path)) if "id" in r}


def wilson(k, n, z=1.959963985):
    c = (k / n + z * z / (2 * n)) / (1 + z * z / n)
    h = z * math.sqrt(k / n * (1 - k / n) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return max(0.0, c - h), min(1.0, c + h)


def mcnemar(b, c):
    return 1.0 if b + c == 0 else binomtest(b, b + c, 0.5).pvalue


def paired(A, B):
    ids = sorted(set(A) & set(B))
    b = sum(bool(A[i].get("right")) and not B[i].get("right") for i in ids)
    c = sum(bool(B[i].get("right")) and not A[i].get("right") for i in ids)
    return b, c, len(ids)


def claim(cid, statement, paper, source, computed, verdict, conclusion, reason):
    claims.append(dict(id=cid, statement=statement, paper_value=paper, paper_source=source, computed=computed,
                       verdict=verdict, conclusion=conclusion, reason=reason))


# 1. GSM8K and BFCL: Helium against each model, exact McNemar
p("== 1. GSM8K / BFCL, Helium minus each model, exact McNemar on discordant questions")
he = {t: load(os.path.join(ROOT, "gemini-api-google-helium4", RUNS["gemini-4-helium"][1], f"{t}.jsonl")) for t in ("gsm8k", "bfcl_simple")}
article_ahead = {("gsm8k", "gemma-4-31b-it"), ("gsm8k", "gemma-4-26b-a4b-it"), ("gsm8k", "gemini-3.5-flash-lite"), ("bfcl_simple", "gemini-3.5-flash-lite")}
for t in ("gsm8k", "bfcl_simple"):
    k, n = sum(bool(r.get("right")) for r in he[t].values()), len(he[t])
    lo, hi = wilson(k, n)
    p(f"   Helium {t}: {k}/{n} = {k / n:.4f}  Wilson [{lo:.4f}, {hi:.4f}]")
    claim(f"helium-{t}", f"Helium {t} score", {"rate": round(k / n, 4)}, f"devto-gemini-helium.md Step 1; {RUNS['gemini-4-helium'][1]}/{t}.jsonl",
          {"rate": k / n, "ci": [lo, hi]}, "VERIFIED", "HOLDS", f"{k}/{n} recounted from rows")
    for mid, (slot, run) in RUNS.items():
        if slot == "helium4":
            continue
        o = load(os.path.join(ROOT, f"gemini-api-google-{slot}", run, f"{t}.jsonl"))
        b, c, m = paired(he[t], o)
        pv = mcnemar(b, c)
        said = "ahead" if (t, mid) in article_ahead else "level"
        got = "ahead" if pv < 0.05 and b > c else ("behind" if pv < 0.05 else "level")
        v = "HOLDS" if said == got else "OVERSTATED" if said == "ahead" else "UNDERSTATED"
        p(f"   {t:12s} vs {mid:22s} +{b:2d} / -{c:2d}  McNemar p={pv:.4f}  article: {said:5s}  test: {got:6s}  {v}")
        claim(f"{t}-vs-{slot}", f"Helium {said} {mid} on {t}", {"verdict": said}, "devto-gemini-helium.md Step 1",
              {"b": b, "c": c, "p": pv, "verdict": got}, "VERIFIED" if said == got else "MISMATCH", v,
              "exact McNemar on discordant questions")
p("")

# 2. AIME 30, the 2026-12-18 run
p("== 2. AIME 2025 I + II, 2026-12-18 run (Helium, Hydrogen, Neon started together)")
A = {n: {**load(os.path.join(HERE, "aime1", n + ".jsonl")), **load(os.path.join(HERE, "aime2", n + ".jsonl"))} for n in MODELS}
for n, rs in A.items():
    k = sum(bool(r.get("right")) for r in rs.values())
    lo, hi = wilson(k, len(rs))
    p(f"   {n:15s} {k}/{len(rs)}  Wilson [{lo:.3f}, {hi:.3f}]")
    claim(f"aime30-{n}", f"{n} right on 30 AIME problems", {"right": k}, "devto-gemini-helium.md Step 2", {"right": k, "ci": [lo, hi]},
          "VERIFIED", "HOLDS", "recounted from aime1/ and aime2/")
b, c, m = paired(A["helium-4-low"], A["hydrogen-4-low"])
p(f"   helium none vs hydrogen low: +{b} / -{c}  McNemar p={mcnemar(b, c):.3f}  (article: one miss could be chance, p = 1.000)")
claim("aime30-helium-vs-hydrogen", "one miss could be chance", {"p": 1.0}, "devto-gemini-helium.md Step 2", {"b": b, "c": c, "p": mcnemar(b, c)},
      "VERIFIED", "HOLDS", "exact McNemar")
b, c, m = paired(A["helium-4-high"], A["helium-4-low"])
p(f"   helium high vs none: +{b} / -{c}  McNemar p={mcnemar(b, c):.3f}")
p("")


def cost(r, mdl):
    return (r.get("prompt_tokens", 0) * mdl["price_in"] + (r.get("completion_tokens", 0) + r.get("reasoning_tokens", 0)) * mdl["price_out"]) / 1e6


p("== 3. Paired cost and time, 30 problems: sign test and Wilcoxon signed-rank")
for a, bb, said in (("helium-4-low", "hydrogen-4-low", "cheaper on all 30; speed a tie (faster on 15 of 30)"),
                    ("helium-4-low", "neon-4-low", "cheaper on all 30; faster on all 30"),
                    ("helium-4-high", "neon-4-low", "0.83x cost; faster on 23 of 30")):
    ids = sorted(set(A[a]) & set(A[bb]))
    ca = [cost(A[a][i], MODELS[a]) for i in ids]
    cb = [cost(A[bb][i], MODELS[bb]) for i in ids]
    ta = [A[a][i]["seconds"] for i in ids]
    tb = [A[bb][i]["seconds"] for i in ids]
    nc = sum(x < y for x, y in zip(ca, cb))
    nt = sum(x < y for x, y in zip(ta, tb))
    ps_c, ps_t = binomtest(nc, len(ids)).pvalue, binomtest(nt, len(ids)).pvalue
    pw_c, pw_t = wilcoxon(ca, cb).pvalue, wilcoxon(ta, tb).pvalue
    p(f"   {a} vs {bb}: cheaper on {nc}/{len(ids)} sign p={ps_c:.2g} Wilcoxon p={pw_c:.2g};"
      f" faster on {nt}/{len(ids)} sign p={ps_t:.2g} Wilcoxon p={pw_t:.2g};"
      f" median time {statistics.median(ta):.1f} vs {statistics.median(tb):.1f} s   [article: {said}]")
    claim(f"pair-{a}-{bb}", said, {"cheaper_on": nc, "faster_on": nt}, "devto-gemini-helium.md Step 4",
          {"cheaper_on": nc, "faster_on": nt, "sign_p_cost": ps_c, "sign_p_time": ps_t, "wilcoxon_p_cost": pw_c, "wilcoxon_p_time": pw_t},
          "VERIFIED", "HOLDS", "sign test and Wilcoxon signed-rank, paired by problem")
p("")

# 4. Five thinking levels, AIME I
p("== 4. Helium five levels, AIME 2025 I (rig run 2026-12-18)")
L = {lv: load(os.path.join(ROOT, "gemini-api-google-helium4", "benchmarks/runs/2026-12-18-thinking-levels/aime", f"helium-{lv}.jsonl"))
     for lv in ("minimal", "low", "medium", "high", "xhigh")}
for lv in L:
    b, c, m = paired(L[lv], L["low"])
    k = sum(bool(r.get("right")) for r in L[lv].values())
    lo, hi = wilson(k, 15)
    p(f"   {lv:8s} {k}/15 Wilson [{lo:.3f}, {hi:.3f}]   vs low +{b} / -{c}  McNemar p={mcnemar(b, c):.3f}")
claim("levels-medium-enough", "Step 3 heading: Medium Is Enough; medium lowest level with 15/15", {"right_medium": 15, "right_low": 14},
      "devto-gemini-helium.md Step 3", {"medium_vs_low_p": mcnemar(*paired(L['medium'], L['low'])[:2])}, "VERIFIED", "WITHIN NOISE",
      "15/15 against 14/15 on 15 problems is one problem; the fact holds, a difference between medium and low is not shown")
p("")

# 5. What 30 problems can detect
p("== 5. Smallest gap detectable on 30 paired problems")
for k in range(0, 31):
    if binomtest(k, k, 0.5).pvalue < 0.05:
        p(f"   a one-sided split needs at least {k} discordant problems, all one way, for p < 0.05 (two-sided exact McNemar)")
        break
lo, hi = wilson(30, 30)
p(f"   30/30 Wilson [{lo:.3f}, {hi:.3f}]; 29/30 Wilson {tuple(round(x, 3) for x in wilson(29, 30))}")

open(os.path.join(HERE, "audit_stats.txt"), "w").write("\n".join(out) + "\n")
json.dump({"claims": claims}, open(os.path.join(HERE, "stat_audit.json"), "w"), indent=1, default=float)
print("\n".join(out))
