"""Statistical audit of the article's accuracy and drafter-length claims (research-kit ablation-stat-auditor).

Wilson intervals, exact McNemar and the noise floor were computed with research-kit's research-audit MCP
server (d81edad) and are pasted below verbatim; the 1-vs-2-token comparison is computed here from
drafter-summary.txt. Writes stat_audit.json.
"""
import json
import pathlib

HERE = pathlib.Path(__file__).resolve().parent
mcp = {
    "wilson_gsm8k_none": {"successes": 1189, "total": 1319, "rate_pct": 90.14, "wilson_low_pct": 88.42, "wilson_high_pct": 91.64},
    "wilson_gsm8k_drafter": {"successes": 1191, "total": 1319, "rate_pct": 90.3, "wilson_low_pct": 88.58, "wilson_high_pct": 91.78},
    "wilson_bfcl": {"successes": 369, "total": 400, "rate_pct": 92.25, "wilson_low_pct": 89.21, "wilson_high_pct": 94.49},
    "mcnemar_gsm8k_drafter_vs_none": {"b_method_only": 2, "c_baseline_only": 0, "p_value": 0.5, "significant_at_0_05": False},
    "noise_floor_gsm8k": {"num_tasks": 1319, "baseline_rate_pct": 90.14, "ci_95_half_width_pct": 1.61,
                          "min_detectable_lift_two_runs_pts": 3.25},
}
n1 = {"code": 47.6, "chat": 39.7, "story": 36.9, "explain": 37.4, "facts": 40.1, "summary": 37.4}
n2 = {"code": 56.9, "chat": 39.9, "story": 36.2, "explain": 37.1, "facts": 41.1, "summary": 35.6}
faster2 = sorted(k for k in n1 if n2[k] > n1[k])
gap = 40.6 / 39.7 - 1
claims = [
    {"id": "gsm8k-none", "statement": "GSM8K 1,189 of 1,319 = 0.9014 without the drafter",
     "paper_value": {"rate_pct": 90.14}, "paper_source": "article Step 8", "computed": {"rate_pct": 90.14, "ci": [88.42, 91.64]},
     "verdict": "VERIFIED", "conclusion": "HOLDS", "reason": "Wilson 95% [88.42, 91.64]"},
    {"id": "gsm8k-drafter", "statement": "GSM8K 1,191 of 1,319 = 0.9030 with the drafter",
     "paper_value": {"rate_pct": 90.3}, "paper_source": "article Step 8", "computed": {"rate_pct": 90.3, "ci": [88.58, 91.78]},
     "verdict": "VERIFIED", "conclusion": "HOLDS", "reason": "Wilson 95% [88.58, 91.78]"},
    {"id": "bfcl", "statement": "BFCL simple 369 of 400 = 0.9225 both ways",
     "paper_value": {"rate_pct": 92.25}, "paper_source": "article Step 8", "computed": {"rate_pct": 92.25, "ci": [89.21, 94.49]},
     "verdict": "VERIFIED", "conclusion": "HOLDS", "reason": "Wilson 95% [89.21, 94.49]; 0 discordant questions"},
    {"id": "gsm8k-diff", "statement": "drafter minus none on GSM8K, 2 questions apart",
     "paper_value": {"discordant": [2, 0]}, "paper_source": "gen_compare.py", "computed": {"discordant": [2, 0], "mcnemar_p": 0.5},
     "verdict": "VERIFIED", "conclusion": "WITHIN NOISE",
     "reason": "exact McNemar p = 0.5; two-run minimum detectable lift 3.25 points. A bootstrap range of +0.000 to +0.004 "
               "over 2 one-sided discordant pairs reads as a gain and should not be quoted as one; say 'no change'."},
    {"id": "gsm8k-bootstrap-range", "statement": "difference in GSM8K is +0.002 with a 95% range of +0.000 to +0.004",
     "paper_value": {"range": [0.000, 0.004]}, "paper_source": "gen_compare.py bootstrap, quoted in the article until 2026-12-02",
     "computed": {"mcnemar_p": 0.5}, "verdict": "NOT CHECKABLE", "conclusion": "OVERSTATED",
     "reason": "a bootstrap over 2 discordant pairs, both one way, cannot go below zero; the paired test gives p = 0.5"},
    {"id": "draft-len", "statement": "2 drafted tokens fastest: 40.6 against 39.7 tok/s for 1 token",
     "paper_value": {"tok_s": [40.6, 39.7]}, "paper_source": "drafter-summary.txt", "computed": {"gap_pct": round(gap * 100, 1),
     "prompts_faster_at_2": faster2, "max_within_cell_spread_pct": 4.5},
     "verdict": "VERIFIED", "conclusion": "OVERSTATED",
     "reason": f"2 tokens beats 1 on {len(faster2)} of 6 prompts ({', '.join(faster2)}); the {gap * 100:.1f}% gap is inside the "
               "4.5% within-cell spread, and the mean lead comes from the code prompt."},
]
out = {"tool": "research-kit research-audit MCP (d81edad)", "mcp_outputs": mcp, "claims": claims}
(HERE / "stat_audit.json").write_text(json.dumps(out, indent=1) + "\n")
for c in claims:
    print(f"{c['id']:<14} {c['verdict']:<9} {c['conclusion']:<13} {c['reason']}")
