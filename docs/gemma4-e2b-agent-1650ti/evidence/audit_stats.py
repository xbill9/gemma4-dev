#!/usr/bin/env python3
"""Statistical audit of devto-gemma4-e2b-agent-1650ti.md (research-kit ablation-stat-auditor).

Independent of derived.py: rescoring every task from `truth` and `answer` with its own parser (the stored `right`
flag is only compared against), then every paired test the article quotes: exact sign test over sessions that
differ, Holm over the article's 11, plus a Wilcoxon signed-rank on per-session differences, a session-clustered
bootstrap of the difference and, for the six between-card tests, a per-task exact McNemar (which treats the ten
tasks of a session as independent, so it is shown as a cross-check, not the test of record). Wilson intervals,
two McNemar values and the noise floor came from research-kit's research-audit MCP server and are pasted below
verbatim. Writes stat_audit.json; prints stat_audit.txt."""

import json
import os
import random
import re

from scipy.stats import binomtest, wilcoxon

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, "../../.."))
RUNS = {
    "1650": f"{ROOT}/local-llamacpp-1650ti-2b-q4_0/benchmarks/runs/2026-12-01-agent-e2b-1650ti",
    "3050": f"{ROOT}/local-llamacpp-3050oem-2b-q4_0/benchmarks/runs/2026-11-26-agent-e2b-3050oem",
}
ARMS = ["served", "nodraft", "sampled-off", "sampled-on", "served-fresh", "sampled-on-fresh"]

MCP = {
    "wilson_best_1650": {"successes": 322, "total": 500, "wilson_low_pct": 60.11, "wilson_high_pct": 68.47},
    "wilson_best_3050": {"successes": 323, "total": 500, "wilson_low_pct": 60.31, "wilson_high_pct": 68.67},
    "wilson_served_1650": {"successes": 89, "total": 500, "wilson_low_pct": 14.7, "wilson_high_pct": 21.39},
    "wilson_served_3050": {"successes": 83, "total": 500, "wilson_low_pct": 13.6, "wilson_high_pct": 20.11},
    "mcnemar_served_cards": {"b": 49, "c": 43, "p_value": 0.6024122776961509},
    "mcnemar_best_cards": {"b": 64, "c": 65, "p_value": 1.0},
    "noise_floor_500_at_0.644": {"min_detectable_lift_two_runs_pts": 8.48, "ci_95_half_width_pct": 4.2},
}


def num(s):
    return "".join(ch for ch in str(s) if ch.isdigit())


def rescore(r):
    if r["answer"] is None:
        return False
    if r["via"] == "tool":
        return num(r["answer"]) != "" and num(r["answer"]) == num(r["truth"])
    found = re.findall(r"E?\d{3,6}", r["answer"])  # 3-6 digits: line numbers and file ids are shorter
    return bool(found) and num(found[-1]) == num(r["truth"])


T, mismatch = {}, 0
for card, d in RUNS.items():
    for line in open(f"{d}/tasks.jsonl"):
        r = json.loads(line)
        ok = rescore(r)
        mismatch += ok != r["right"]
        T[(card, r["arm"], r["session"], r["task"])] = ok


def per_session(card, arm):
    return [sum(T[(card, arm, s, t)] for t in range(10)) for s in range(50)]


def total(card, arm):
    return sum(per_session(card, arm))


TESTS = [(f"1650 vs 3050, {a}", ("1650", a), ("3050", a)) for a in ARMS] + [
    ("1650: drafter off vs on", ("1650", "nodraft"), ("1650", "served")),
    ("1650: Google's sampling vs temperature 0", ("1650", "sampled-off"), ("1650", "nodraft")),
    ("1650: thinking on vs off", ("1650", "sampled-on"), ("1650", "sampled-off")),
    ("1650: new conversation vs one, as served", ("1650", "served-fresh"), ("1650", "served")),
    ("1650: new conversation vs one, thinking on", ("1650", "sampled-on-fresh"), ("1650", "sampled-on")),
]

rng = random.Random(20261207)
rows = []
for name, x, y in TESTS:
    a, b = per_session(*x), per_session(*y)
    ahead = sum(p > q for p, q in zip(a, b))
    behind = sum(p < q for p, q in zip(a, b))
    sign = binomtest(ahead, ahead + behind, 0.5).pvalue if ahead + behind else 1.0
    diffs = [p - q for p, q in zip(a, b)]
    wil = wilcoxon(diffs).pvalue if any(diffs) else 1.0
    boots = sorted(sum(diffs[rng.randrange(50)] for _ in range(50)) for _ in range(10000))
    row = {
        "test": name,
        "right": [sum(a), sum(b)],
        "ahead": ahead,
        "behind": behind,
        "sign_p": float(sign),
        "wilcoxon_p": float(wil),
        "boot95_diff": [boots[249], boots[9749]],
    }
    if x[1] == y[1]:
        keys = [(s, t) for s in range(50) for t in range(10)]
        bb = sum(T[(x[0], x[1], *k)] and not T[(y[0], y[1], *k)] for k in keys)
        cc = sum(T[(y[0], y[1], *k)] and not T[(x[0], x[1], *k)] for k in keys)
        row["mcnemar"] = {"b": bb, "c": cc, "p": float(binomtest(bb, bb + cc, 0.5).pvalue) if bb + cc else 1.0}
    rows.append(row)


def holm(ps):
    order = sorted(range(len(ps)), key=ps.__getitem__)
    out, run = [0.0] * len(ps), 0.0
    for i, j in enumerate(order):
        run = max(run, min(1.0, (len(ps) - i) * ps[j]))
        out[j] = run
    return out


for key in ("sign_p", "wilcoxon_p"):
    for row, h in zip(rows, holm([r[key] for r in rows])):
        row[key.replace("_p", "_holm")] = h

# Article values, as printed (Steps 3, 5, 6).
ARTICLE = {
    "1650 vs 3050, served": (89, 83, 19, 20, "1"),
    "1650 vs 3050, nodraft": (64, 107, 11, 22, "0.0801"),
    "1650 vs 3050, sampled-off": (91, 77, 15, 14, "1"),
    "1650 vs 3050, sampled-on": (189, 204, 15, 27, "0.0884"),
    "1650 vs 3050, served-fresh": (173, 186, 9, 19, "0.0872"),
    "1650 vs 3050, sampled-on-fresh": (322, 323, 21, 21, "1"),
    "1650: drafter off vs on": (64, 89, 15, 20, "0.5"),
    "1650: Google's sampling vs temperature 0": (91, 64, 24, 15, "0.2"),
    "1650: thinking on vs off": (189, 91, 37, 10, "9.85e-5"),
    "1650: new conversation vs one, as served": (173, 89, 38, 6, "9.43e-7"),
    "1650: new conversation vs one, thinking on": (322, 189, 41, 4, "9.33e-9"),
}
claims = []
for r in rows:
    k1, k2, up, down, p = ARTICLE[r["test"]]
    same = (
        r["right"] == [k1, k2]
        and (r["ahead"], r["behind"]) == (up, down)
        and f"{r['sign_p']:.3g}".replace("e-0", "e-") == p
    )
    holds = r["sign_holm"] < 0.05
    claims.append(
        {
            "claim": r["test"],
            "article": {"right": [k1, k2], "ahead": up, "behind": down, "p": p},
            "verdict": "VERIFIED" if same else "MISMATCH",
            "conclusion": "HOLDS" if holds else "LEVEL (WITHIN NOISE)",
            "wilcoxon_agrees": bool((r["wilcoxon_holm"] < 0.05) == holds),
        }
    )

print(f"rescored 6000 tasks, {mismatch} differ from the stored right flag")
for r in rows:
    m = r.get("mcnemar")
    mc = f" mcnemar b={m['b']} c={m['c']} p={m['p']:.3g}" if m else ""
    print(
        f"{r['test']}: right {r['right']} +{r['ahead']}/-{r['behind']} sign p={r['sign_p']:.3g} "
        f"holm={r['sign_holm']:.3g} wilcoxon p={r['wilcoxon_p']:.3g} holm={r['wilcoxon_holm']:.3g} "
        f"boot95 diff {r['boot95_diff']}{mc}"
    )
for c in claims:
    print(c["claim"], c["verdict"], c["conclusion"], "wilcoxon agrees" if c["wilcoxon_agrees"] else "WILCOXON DIFFERS")

json.dump(
    {"rescore_mismatches": mismatch, "mcp": MCP, "tests": rows, "claims": claims},
    open(f"{HERE}/stat_audit.json", "w"),
    indent=1,
)
