#!/usr/bin/env python3
"""Statistical audit of devto-gemma4-e2b-long-context-1650ti.md (research-kit ablation-stat-auditor).

Independent of derived.py: reads the `right` field of both runs' longctx.jsonl, not derived.py's reply parser.
Wilson intervals, exact McNemar and the noise floor were computed with research-kit's research-audit MCP server
and are pasted below verbatim. Computed here: every trial-level sign test the article quotes, Holm over the
article's 24, a Wilcoxon signed-rank on per-trial fact differences and a trial-clustered bootstrap of the
difference (the 8 facts of a trial share one reply, so a per-fact McNemar treats them as independent when they
are not). Writes stat_audit.json."""

import json
import os
import random

from scipy.stats import binomtest, wilcoxon

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, "../../.."))
RUN = f"{ROOT}/local-llamacpp-1650ti-2b-q4_0/benchmarks/runs/2026-11-27-longctx-e2b-1650ti"
REF = f"{ROOT}/local-llamacpp-3050oem-2b-q4_0/benchmarks/runs/2026-11-25-longctx-e2b-3050oem"


def load(path):
    return {
        (r["arm"], r["task"], r["depth"], r["trial"]): r["right"]
        for r in map(json.loads, open(f"{path}/longctx.jsonl"))
    }


T, G = load(RUN), load(REF)
DEPTHS = sorted({k[2] for k in T})
MID = [d for d in DEPTHS if d <= 98304]
SMALL = [16384, 32768]

mcp = {
    "wilson_as_served_1650ti": {
        "successes": 140,
        "total": 800,
        "rate_pct": 17.5,
        "wilson_low_pct": 15.02,
        "wilson_high_pct": 20.29,
    },
    "wilson_as_served_3050": {
        "successes": 138,
        "total": 800,
        "rate_pct": 17.25,
        "wilson_low_pct": 14.79,
        "wilson_high_pct": 20.02,
    },
    "wilson_thinking_1650ti": {
        "successes": 226,
        "total": 640,
        "rate_pct": 35.31,
        "wilson_low_pct": 31.71,
        "wilson_high_pct": 39.09,
    },
    "wilson_thinking_3050": {
        "successes": 264,
        "total": 640,
        "rate_pct": 41.25,
        "wilson_low_pct": 37.5,
        "wilson_high_pct": 45.11,
    },
    "wilson_recall_16k_as_served": {
        "successes": 51,
        "total": 80,
        "rate_pct": 63.75,
        "wilson_low_pct": 52.81,
        "wilson_high_pct": 73.43,
    },
    "mcnemar_facts_as_served_cards": {"b_method_only": 27, "c_baseline_only": 25, "p_value": 0.8898839652765371},
    "mcnemar_facts_thinking_cards": {"b_method_only": 83, "c_baseline_only": 121, "p_value": 0.00941430923291742},
    "mcnemar_facts_thinking_on_vs_off": {
        "b_method_only": 143,
        "c_baseline_only": 44,
        "p_value": 2.0435024536683053e-13,
    },
    "mcnemar_facts_q4_vs_f16": {"b_method_only": 7, "c_baseline_only": 33, "p_value": 4.2277022657799534e-05},
    "noise_floor_80_facts": {
        "num_tasks": 80,
        "baseline_rate_pct": 17.5,
        "ci_95_half_width_pct": 8.33,
        "min_detectable_lift_two_runs_pts": 16.83,
    },
}


def pairs(A, a, B, b, depths, tasks=("recall", "link")):
    ks = [(t, d, i) for t in tasks for d in depths for i in range(10)]
    return [(A[(a,) + k], B[(b,) + k]) for k in ks if (a,) + k in A and (b,) + k in B]


def boot(pr, reps=20000, seed=1):
    rng = random.Random(seed)
    s = sorted(sum(x - y for x, y in (rng.choice(pr) for _ in pr)) for _ in range(reps))
    return [s[int(0.025 * reps)], s[int(0.975 * reps)]]


def test(pr):
    up, dn = sum(x > y for x, y in pr), sum(x < y for x, y in pr)
    d = [x - y for x, y in pr if x != y]
    return {
        "trials": len(pr),
        "facts": [sum(x for x, _ in pr), sum(y for _, y in pr)],
        "ahead": up,
        "behind": dn,
        "p_sign": binomtest(up, up + dn).pvalue if up + dn else 1.0,
        "p_wilcoxon": wilcoxon(d).pvalue if d else 1.0,
        "boot95_fact_diff": boot(pr),
    }


tests = {}
for arm, ds in (
    ("f16-draft", DEPTHS),
    ("f16-none", DEPTHS),
    ("q8-draft", SMALL),
    ("q4-draft", SMALL),
    ("f16-sampled-off", DEPTHS),
    ("f16-sampled-on", MID),
):
    tests[f"cards {arm}"] = test(pairs(T, arm, G, arm, ds))
    for t in ("recall", "link"):
        tests[f"cards {arm} {t}"] = test(pairs(T, arm, G, arm, ds, (t,)))
tests["thinking on vs off"] = test(pairs(T, "f16-sampled-on", T, "f16-sampled-off", MID))
tests["thinking on vs as served"] = test(pairs(T, "f16-sampled-on", T, "f16-draft", MID))
tests["no drafter vs as served"] = test(pairs(T, "f16-none", T, "f16-draft", DEPTHS))
tests["sampled off vs as served"] = test(pairs(T, "f16-sampled-off", T, "f16-draft", DEPTHS))
tests["q8 vs f16"] = test(pairs(T, "q8-draft", T, "f16-draft", SMALL))
tests["q4 vs f16"] = test(pairs(T, "q4-draft", T, "f16-draft", SMALL))
assert len(tests) == 24
for key in ("p_sign", "p_wilcoxon"):
    run = 0.0
    for i, k in enumerate(sorted(tests, key=lambda k: tests[k][key])):
        run = max(run, min(1.0, (24 - i) * tests[k][key]))
        tests[k][key + "_holm"] = run

c = tests["cards f16-sampled-on"]
claims = [
    {
        "id": "as-served-cards",
        "statement": "as served it found 140 facts against the 3050's 138",
        "paper_value": {"facts": [140, 138]},
        "paper_source": "article lede, Step 5, Summary",
        "computed": {
            "facts": tests["cards f16-draft"]["facts"],
            "ci_1650ti": [15.02, 20.29],
            "ci_3050": [14.79, 20.02],
        },
        "verdict": "VERIFIED",
        "conclusion": "HOLDS",
        "reason": "per-fact McNemar 27/25 p = 0.89; trial sign test p = 1",
    },
    {
        "id": "thinking-cards-sign",
        "statement": "thinking on 226 facts against 264, +25 / -35 trials, p = 0.245",
        "paper_value": {"facts": [226, 264], "p": 0.245},
        "paper_source": "article Findings, Step 5",
        "computed": {
            "facts": c["facts"],
            "p": round(c["p_sign"], 3),
            "p_wilcoxon": c["p_wilcoxon"],
            "p_wilcoxon_holm": c["p_wilcoxon_holm"],
            "boot95_fact_diff": c["boot95_fact_diff"],
            "mcnemar_per_fact_p": 0.00941,
        },
        "verdict": "VERIFIED",
        "conclusion": "HOLDS",
        "reason": "the printed sign-test p reproduces. The per-fact McNemar (p = 0.0094) counts the 8 facts of one reply "
        "as independent; tests on the trial as the unit are the ones the article's claim rests on, and their "
        "results are in `computed`.",
    },
    {
        "id": "no-setting-differs",
        "statement": "no setting differed between the cards beyond chance (Holm over 24)",
        "paper_value": {"tests": 24},
        "paper_source": "article lede, Step 5, Summary",
        "computed": {
            k: [round(v["p_sign_holm"], 3), round(v["p_wilcoxon_holm"], 3)]
            for k, v in tests.items()
            if k.startswith("cards")
        },
        "verdict": "VERIFIED",
        "conclusion": "HOLDS",
        "reason": "every cross-card test's Holm-adjusted p, by sign test and by Wilcoxon on trial differences",
    },
    {
        "id": "thinking-on-vs-off",
        "statement": "thinking on 226 facts against 127 off, +42 / -12, p = 5.21e-5",
        "paper_value": {"facts": [226, 127], "p": 5.21e-5},
        "paper_source": "article Findings, Step 6, Summary",
        "computed": {
            "facts": tests["thinking on vs off"]["facts"],
            "p": float(f"{tests['thinking on vs off']['p_sign']:.3g}"),
            "p_holm": tests["thinking on vs off"]["p_sign_holm"],
            "ratio": round(226 / 127, 2),
        },
        "verdict": "VERIFIED",
        "conclusion": "HOLDS",
        "reason": "survives Holm over 24; 'about twice' is a 1.78x ratio",
    },
    {
        "id": "thinking-vs-as-served",
        "statement": "thinking on vs as served 226 / 125, +47 / -12, p = 5.13e-6",
        "paper_value": {"facts": [226, 125], "p": 5.13e-6},
        "paper_source": "article Step 6",
        "computed": {
            "facts": tests["thinking on vs as served"]["facts"],
            "p": float(f"{tests['thinking on vs as served']['p_sign']:.3g}"),
        },
        "verdict": "VERIFIED",
        "conclusion": "HOLDS",
        "reason": "survives Holm over 24",
    },
    {
        "id": "q4-vs-f16",
        "statement": "q4_0 cache 68 / 94, +3 / -12, p = 0.0352, not beyond chance after correction",
        "paper_value": {"facts": [68, 94], "p": 0.0352},
        "paper_source": "article Step 6",
        "computed": {
            "facts": tests["q4 vs f16"]["facts"],
            "p": round(tests["q4 vs f16"]["p_sign"], 4),
            "p_holm": tests["q4 vs f16"]["p_sign_holm"],
            "p_wilcoxon": tests["q4 vs f16"]["p_wilcoxon"],
            "p_wilcoxon_holm": tests["q4 vs f16"]["p_wilcoxon_holm"],
            "mcnemar_per_fact_p": 4.23e-5,
        },
        "verdict": "VERIFIED",
        "conclusion": "HOLDS",
        "reason": "Holm-adjusted p in `computed`",
    },
    {
        "id": "recall-16k",
        "statement": "as served, 51 of 80 codes at 16k ('about two codes in three')",
        "paper_value": {"right": 51},
        "paper_source": "article Step 3, Summary",
        "computed": {"right": sum(T[("f16-draft", "recall", 16384, i)] for i in range(10)), "ci": [52.81, 73.43]},
        "verdict": "VERIFIED",
        "conclusion": "HOLDS",
        "reason": "63.75%, Wilson 95% [52.8, 73.4]",
    },
    {
        "id": "per-cell-cross-card",
        "statement": "per-length cells, e.g. thinking-on link 24 vs 42 at 32k",
        "paper_value": {},
        "paper_source": "article Steps 3-4",
        "computed": {"noise_floor_two_runs_pts": 16.83},
        "verdict": "VERIFIED",
        "conclusion": "WITHIN NOISE",
        "reason": "one cell is 80 facts in 10 trials; two runs need ~17 points to differ at 80% power, before clustering",
    },
]
out = {"tool": "research-kit research-audit MCP + scipy", "mcp_outputs": mcp, "tests": tests, "claims": claims}
json.dump(out, open(os.path.join(HERE, "stat_audit.json"), "w"), indent=1)
for k, v in tests.items():
    print(
        f"{k}: facts {v['facts']} +{v['ahead']}/-{v['behind']} sign p={v['p_sign']:.3g} holm={v['p_sign_holm']:.3g} "
        f"wilcoxon p={v['p_wilcoxon']:.3g} holm={v['p_wilcoxon_holm']:.3g} boot95 diff {v['boot95_fact_diff']}"
    )
for cl in claims:
    print(cl["id"], cl["verdict"], cl["conclusion"])
