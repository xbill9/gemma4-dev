#!/usr/bin/env python3
"""Every ratio quoted in the article that is not printed verbatim by a run's own output. Run from the monorepo root."""
import json, statistics as st
I = "local-llamacpp-i51235u-2b-q4_0/benchmarks/runs/"
# Added time per guessed token at 1 drafted token (step_cost.txt)
print("added ms per drafted step at n1: Iris", round(99.9 - 58.5, 1), "Radeon", round(40.5 - 32.5, 1))
# Radeon / Iris generation without drafter (greedy geomean tok/s, summaries)
print("Radeon/Iris no-drafter generation:", round(30.8 / 17.1, 3))
# Loss range at 2 drafted tokens on chat, story, summary, explain, facts (drafter-summary.txt)
n2 = {"chat": 0.85, "story": 0.73, "explain": 0.85, "facts": 0.91, "summary": 0.70}
print("loss at n2 for non-code prompts: %d%%-%d%%" % (round((1 - max(n2.values())) * 100), round((1 - min(n2.values())) * 100)))
# Prompt speed before and after the slowdown, BFCL no-drafter arm
rs = [json.loads(l) for l in open(I + "2026-12-02-accuracy-i51235u/bfcl_simple-none.jsonl")]
pre = [r["timings"]["prompt_per_second"] for r in rs[:12]]; post = [r["timings"]["prompt_per_second"] for r in rs[12:]]
print("prompt t/s first 12: min %.0f max %.0f median %.1f | after: median %.1f | ratio after/before %.3f" % (min(pre), max(pre), st.median(pre), st.median(post), st.median(post) / st.median(pre)))
print("generation speed-up drafter vs none in BFCL (generating time): %.3f" % (724.0 / 624.0))
# Rounded forms quoted in the text
print("step cost at n2: Iris %.2fx, Radeon %.2fx" % (2.2749, 1.4822))
print("Radeon/Iris rounded: %.2fx" % (30.8 / 17.1))
print("kept share, Iris: %.1f%% %.1f%% %.1f%% | Radeon: %.1f%% %.1f%% %.1f%%" % tuple(x * 100 for x in (0.609, 0.482, 0.390, 0.613, 0.480, 0.388)))

# GSM8K wall time in hours (gsm8k-compare.txt): Iris Xe none, Radeon none, Radeon drafter at 2.
for name, s in (("Iris Xe none", 50348), ("Radeon none", 19018), ("Radeon q4x-n2", 12767)):
    print(f"GSM8K {name}: {s/3600:.2f} h")
# llama-bench pp100 (llama-bench-pp.txt), rounded as the text quotes it.
print(f"llama-bench pp100: {round(264.86)} tokens a second")
