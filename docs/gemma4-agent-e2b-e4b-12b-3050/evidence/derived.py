"""Every figure in the article, computed from the three agent runs. python3 derived.py > derived.txt"""
import json, collections, statistics as st, math, re
R = "/home/xbill/gemma4-dev/local-llamacpp-3050oem-{}-q4_0/benchmarks/runs/{}"
RUNS = {"E2B": R.format("2b", "2026-11-26-agent-e2b-3050oem"), "E4B": R.format("4b", "2026-11-27-agent-4b-3050oem"),
        "12B": R.format("12b", "2026-11-27-agent-12b-3050oem")}
ARMS = ["served", "nodraft", "sampled-off", "sampled-on", "served-fresh", "sampled-on-fresh"]
T = {m: [json.loads(l) for l in open(d + "/tasks.jsonl")] for m, d in RUNS.items()}
Q = {m: [json.loads(l) for l in open(d + "/requests.jsonl")] for m, d in RUNS.items()}
def rows(m, a, **kw): return [r for r in T[m] if r["arm"] == a and all(r[k] == v for k, v in kw.items())]
def reqs(m, a): return [r for r in Q[m] if r["arm"] == a]
def med(x): return st.median(x) if x else float("nan")

print("== right of 500, per model and setting")
for m in RUNS:
    for a in ARMS:
        R_ = rows(m, a); print(f"{m:4} {a:17} {sum(r['right'] for r in R_):4} / {len(R_)}  sessions {len({r['session'] for r in R_})}  stopped {sum(r['stopped'] for r in R_)}")

print("\n== how each task ended: right / wrong answer submitted / prose with no number / gave up (12 calls)")
for m in RUNS:
    for a in ARMS:
        c = collections.Counter()
        for r in rows(m, a):
            if r["right"]: c["right"] += 1
            elif r["answer"] is None: c["out of calls"] += 1
            elif r["via"] == "prose" and not re.search(r"E?\d{3,6}", r["answer"]): c["prose, no answer"] += 1
            else: c["wrong answer"] += 1
        print(f"{m:4} {a:17} " + "  ".join(f"{k} {c[k]}" for k in ["right", "wrong answer", "prose, no answer", "out of calls"]))

print("\n== right by task kind (each session asks 3 port, 3 pager, 2 error, 2 owner: 150/150/100/100)")
for m in RUNS:
    for a in ARMS:
        print(f"{m:4} {a:17} " + "  ".join(f"{k} {sum(r['right'] for r in rows(m, a, kind=k))}/{len(rows(m, a, kind=k))}" for k in ["port", "pager", "error", "owner"]))

print("\n== early vs late in the session: tasks 0-4 / tasks 5-9 right (of 250)")
for m in RUNS:
    for a in ARMS:
        R_ = rows(m, a); e = sum(r["right"] for r in R_ if r["task"] < 5); l = sum(r["right"] for r in R_ if r["task"] >= 5)
        print(f"{m:4} {a:17} first-half {e:3}/250  second-half {l:3}/250  first task {sum(r['right'] for r in R_ if r['task']==0):2}/50  last task {sum(r['right'] for r in R_ if r['task']==9):2}/50")

print("\n== context held at the end of the session (prompt tokens, last task): median / max")
for m in RUNS:
    for a in ARMS:
        x = [r["prompt_n_end"] for r in rows(m, a) if r["task"] == 9]; y = [r["prompt_n_end"] for r in rows(m, a)]
        print(f"{m:4} {a:17} last-task median {med(x):8.0f}  max over all tasks {max(y):6}")

print("\n== tool calls per task (median, mean), bad calls total, answers submitted by tool vs prose")
for m in RUNS:
    for a in ARMS:
        R_ = rows(m, a); tc = [r["tool_calls"] for r in R_]
        print(f"{m:4} {a:17} median {med(tc):4}  mean {sum(tc)/len(tc):5.2f}  bad {sum(r['bad_calls'] for r in R_):4}  via tool {sum(r['via']=='tool' for r in R_):3}  prose {sum(r['via']=='prose' for r in R_):3}")

print("\n== time: arm wall clock (sum of task wall_s, minutes), median seconds per task, median s per right answer")
for m in RUNS:
    for a in ARMS:
        R_ = rows(m, a); w = sum(r["wall_s"] for r in R_); ok = sum(r["right"] for r in R_)
        print(f"{m:4} {a:17} total {w/60:6.1f} min  per task median {med([r['wall_s'] for r in R_]):6.2f} s  per right answer {w/ok:6.1f} s")

print("\n== requests: count, median generation tok/s, drafter acceptance, median completion tokens, thinking chars median")
for m in RUNS:
    for a in ARMS:
        q = reqs(m, a); dn = sum(r["draft_n"] or 0 for r in q); da = sum(r["draft_accepted"] or 0 for r in q)
        print(f"{m:4} {a:17} requests {len(q):5}  gen {med([r['decode_tps'] for r in q if r['decode_tps']]):6.1f} tok/s  acceptance {da/dn if dn else float('nan'):.3f}  completion median {med([r['completion_n'] for r in q]):5}  thinking chars median {med([r['thinking_chars'] for r in q]):6}")

print("\n== card memory when each server came up (agent.out)")
for m, d in RUNS.items():
    for l in open(d + "/agent.out"):
        if "server up" in l: print(m, l.strip())
    for l in open(d + "/driver.log"):
        if "BEGIN" in l: print(m, l.strip()); break

print("\n== paired tests, by session: total right per session (0-10) in two settings, exact two-sided sign test over sessions that differ")
def sign(a, b):
    w = sum(x > y for x, y in zip(a, b)); l = sum(x < y for x, y in zip(a, b)); n = w + l
    p = min(1.0, 2 * sum(math.comb(n, k) for k in range(0, min(w, l) + 1)) / 2 ** n) if n else 1.0
    return w, l, p
def per_sess(m, a):
    s = collections.Counter(); [s.__setitem__(r["session"], s[r["session"]] + r["right"]) for r in rows(m, a)]; return [s[i] for i in range(50)]
tests = []
for m in RUNS:
    for (a, b, what) in [("nodraft", "served", "drafter on vs off"), ("sampled-off", "nodraft", "Google's sampling vs temperature 0, thinking off"),
                         ("sampled-on", "sampled-off", "thinking on vs off, Google's sampling"), ("served-fresh", "served", "new conversation per task vs one conversation, as served"),
                         ("sampled-on-fresh", "sampled-on", "new conversation per task vs one, thinking on")]:
        tests.append((f"{m}: {what}", per_sess(m, a), per_sess(m, b)))
for (m1, a1, m2, a2) in [("E4B", "served", "E2B", "served"), ("12B", "served", "E4B", "served"), ("12B", "served", "E4B", "sampled-on"),
                         ("E4B", "sampled-on", "E2B", "sampled-on"), ("12B", "sampled-on", "E4B", "sampled-on")]:
    tests.append((f"{m1} {a1} vs {m2} {a2}", per_sess(m1, a1), per_sess(m2, a2)))
res = [(name, *sign(a, b), sum(a), sum(b)) for name, a, b in tests]
order = sorted(range(len(res)), key=lambda i: res[i][3]); k = len(res); holm = {}; run = 0
for rank, i in enumerate(order): run = max(run, min(1.0, (k - rank) * res[i][3])); holm[i] = run
print(f"{k} tests, Holm-corrected")
for i, (name, w, l, p, sa, sb) in enumerate(res):
    print(f"{name:72} {sa:3} vs {sb:3}  sessions ahead {w:2} behind {l:2}  p {p:.3g}  holm {holm[i]:.3g}  {'holds' if holm[i] < 0.05 else 'level'}")

print("\n== requests that carried any thinking, thinking-on settings")
for m in RUNS:
    for a in ["sampled-on", "sampled-on-fresh"]:
        q = reqs(m, a); print(f"{m:4} {a:17} {sum(r['thinking_chars'] > 0 for r in q)} of {len(q)}")

print("\n== most common opening of replies that gave no answer, as served")
for m in ["E2B", "E4B"]:
    c = collections.Counter(r["answer"][:60] for r in rows(m, "served") if not r["right"] and r["answer"] is not None and r["via"] == "prose" and not re.search(r"E?\d{3,6}", r["answer"]))
    for s, n in c.most_common(3): print(f"{m} {n} {s!r}")

print("\n== one task in all three models, as served: session 0, task 1")
for m in RUNS:
    r = rows(m, "served", session=0, task=1)[0]
    print(m, r["question"], "truth", r["truth"], "answer", repr((r["answer"] or "")[:160]), "right", r["right"])
    for name, args in r["tools"]: print("   ", name, json.dumps(args))

print("\n== tool calls before giving up in prose (no number in reply), as served: median")
for m in ["E2B", "E4B"]:
    x = [r["tool_calls"] for r in rows(m, "served") if not r["right"] and r["answer"] is not None and r["via"] == "prose" and not re.search(r"E?\d{3,6}", r["answer"])]
    print(m, "median", med(x), "n", len(x))

print("\n== two-file questions (port + pager) right, of 300")
for m in RUNS:
    for a in ["served", "sampled-on"]:
        print(m, a, sum(r["right"] for r in rows(m, a) if r["kind"] in ("port", "pager")))

print("\n== ratios")
def mins(m, a): return sum(r["wall_s"] for r in rows(m, a)) / 60
print("E4B thinking on / 12B as served, minutes for 500 tasks:", round(mins("E4B", "sampled-on") / mins("12B", "served"), 2))
g = lambda m, a: med([r["decode_tps"] for r in reqs(m, a) if r["decode_tps"]])
print("12B generation, drafter / no drafter:", round(g("12B", "served") / g("12B", "nodraft"), 2))
print("misses as served:", {m: 500 - sum(r["right"] for r in rows(m, "served")) for m in RUNS})

print("\n== quoted as 'N of M'")
print(f"E2B two-file questions right as served: {sum(r['right'] for r in rows('E2B', 'served') if r['kind'] in ('port', 'pager'))} of 300")
print(f"E2B misses as served: {500 - sum(r['right'] for r in rows('E2B', 'served'))} of 500")
print(f"12B as served, answers via submit_answer: {sum(r['via'] == 'tool' for r in rows('12B', 'served'))} of 500")
