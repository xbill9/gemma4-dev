"""Every figure in the article: the 1650 Ti E2B agent run against the 3050 E2B agent run. python3 derived.py > derived.txt"""
import json, collections, statistics as st, math, re
G = "/home/xbill/gemma4-dev/"
RUNS = {"1650": G + "local-llamacpp-1650ti-2b-q4_0/benchmarks/runs/2026-12-01-agent-e2b-1650ti",
        "3050": G + "local-llamacpp-3050oem-2b-q4_0/benchmarks/runs/2026-11-26-agent-e2b-3050oem"}
ARMS = ["served", "nodraft", "sampled-off", "sampled-on", "served-fresh", "sampled-on-fresh"]
T = {c: [json.loads(l) for l in open(d + "/tasks.jsonl")] for c, d in RUNS.items()}
Q = {c: [json.loads(l) for l in open(d + "/requests.jsonl")] for c, d in RUNS.items()}
def rows(c, a, **kw): return [r for r in T[c] if r["arm"] == a and all(r[k] == v for k, v in kw.items())]
def reqs(c, a): return [r for r in Q[c] if r["arm"] == a]
def med(x): return st.median(x) if x else float("nan")
def right(c, a, **kw): return sum(r["right"] for r in rows(c, a, **kw))
def mins(c, a): return sum(r["wall_s"] for r in rows(c, a)) / 60

print("== right of 500, per card and setting (sessions, tasks)")
for a in ARMS:
    print(f"{a:17} " + "  ".join(f"{c} {right(c, a):3} / {len(rows(c, a))} ({len(set(r['session'] for r in rows(c, a)))} sessions)" for c in RUNS))

print("\n== how each task ended: right / wrong number / prose with no number / out of tool calls")
def ends(c, a):
    k = collections.Counter()
    for r in rows(c, a):
        if r["right"]: k["right"] += 1
        elif r["answer"] is None: k["out of calls"] += 1
        elif r["via"] == "prose" and not re.search(r"E?\d{3,6}", r["answer"]): k["gave up"] += 1
        else: k["wrong"] += 1
    return k
for a in ARMS:
    for c in RUNS:
        k = ends(c, a); print(f"{a:17} {c} " + "  ".join(f"{x} {k[x]}" for x in ["right", "wrong", "gave up", "out of calls"]))

print("\n== right by kind (port 150, pager 150, error 100, owner 100)")
for a in ARMS:
    for c in RUNS:
        print(f"{a:17} {c} " + "  ".join(f"{k} {right(c, a, kind=k)}" for k in ["port", "pager", "error", "owner"]))

print("\n== first and last task of the session, right of 50")
for a in ARMS:
    print(f"{a:17} " + "  ".join(f"{c} first {right(c, a, task=0)} last {right(c, a, task=9)}" for c in RUNS))

print("\n== context at the last task: median, and max over all tasks")
for a in ARMS:
    print(f"{a:17} " + "  ".join(f"{c} median {med([r['prompt_n_end'] for r in rows(c, a, task=9)]):7.0f} max {max(r['prompt_n_end'] for r in rows(c, a)):6}" for c in RUNS))

print("\n== tool calls per task median, answers via submit_answer")
for a in ARMS:
    print(f"{a:17} " + "  ".join(f"{c} median {med([r['tool_calls'] for r in rows(c, a)])} via tool {sum(r['via']=='tool' for r in rows(c, a))}" for c in RUNS))

print("\n== time for the setting's tasks (minutes), seconds per right answer, ratio 1650/3050")
for a in ARMS:
    m = {c: mins(c, a) for c in RUNS}
    print(f"{a:17} " + "  ".join(f"{c} {m[c]:6.1f} min  {m[c]*60/right(c, a):5.1f} s/right" for c in RUNS) + f"  ratio {m['1650']/m['3050']:.2f}")
print(f"all six settings, hours: " + "  ".join(f"{c} {sum(mins(c, a) for a in ARMS)/60:.1f}" for c in RUNS))

print("\n== requests: generation tok/s median, reading tok/s median (new prompt tokens / prompt time, >= 500 new), acceptance, completion median")
for a in ARMS:
    for c in RUNS:
        q = reqs(c, a); dn = sum(r["draft_n"] or 0 for r in q); da = sum(r["draft_accepted"] or 0 for r in q)
        rd = [r["new_prompt_n"] / r["prompt_ms"] * 1000 for r in q if r["new_prompt_n"] >= 500 and r["prompt_ms"]]
        print(f"{a:17} {c} requests {len(q):5}  gen {med([r['decode_tps'] for r in q if r['decode_tps']]):6.1f}  read {med(rd):7.0f} tok/s  acceptance {da/dn if dn else float('nan'):.3f}  completion median {med([r['completion_n'] for r in q])}")
g = lambda c, a: med([r["decode_tps"] for r in reqs(c, a) if r["decode_tps"]])
for c in RUNS: print(f"{c} generation drafter / no drafter: {g(c, 'served') / g(c, 'nodraft'):.2f}")
print(f"generation 1650/3050 as served: {g('1650', 'served') / g('3050', 'served'):.2f}, no drafter: {g('1650', 'nodraft') / g('3050', 'nodraft'):.2f}")

print("\n== card memory at server start, and power while serving (median W, 1650 run)")
for c, d in RUNS.items():
    for l in open(d + "/agent.out"):
        if "server up" in l: print(c, l.strip())
for c in RUNS:
    pw = [float(r["gpu"].split(",")[3].split()[0]) for r in Q[c] if r["gpu"].count(",") == 3 and "W" in r["gpu"]]
    print(f"{c} power median {med(pw):.1f} W over {len(pw)} requests")

print("\n== requests that carried any thinking, thinking-on settings")
for c in RUNS:
    for a in ["sampled-on", "sampled-on-fresh"]:
        q = reqs(c, a); print(f"{c} {a:17} {sum(r['thinking_chars'] > 0 for r in q)} of {len(q)}")

print("\n== paired tests by session: total right per session (0-10), exact two-sided sign test over sessions that differ")
def sign(x, y):
    w = sum(i > j for i, j in zip(x, y)); l = sum(i < j for i, j in zip(x, y)); n = w + l
    return w, l, (min(1.0, 2 * sum(math.comb(n, k) for k in range(min(w, l) + 1)) / 2 ** n) if n else 1.0)
def per(c, a):
    s = collections.Counter()
    for r in rows(c, a): s[r["session"]] += r["right"]
    return [s[i] for i in range(50)]
tests = [(f"1650 vs 3050, {a}", per("1650", a), per("3050", a)) for a in ARMS]
for (a, b, what) in [("nodraft", "served", "drafter off vs on"), ("sampled-off", "nodraft", "Google's sampling vs temperature 0"),
                     ("sampled-on", "sampled-off", "thinking on vs off"), ("served-fresh", "served", "new conversation per task vs one, as served"),
                     ("sampled-on-fresh", "sampled-on", "new conversation per task vs one, thinking on")]:
    tests.append((f"1650: {what}", per("1650", a), per("1650", b)))
res = [(n, *sign(x, y), sum(x), sum(y)) for n, x, y in tests]
order = sorted(range(len(res)), key=lambda i: res[i][3]); k = len(res); holm = {}; run = 0
for rank, i in enumerate(order): run = max(run, min(1.0, (k - rank) * res[i][3])); holm[i] = run
print(f"{k} tests, Holm-corrected")
for i, (n, w, l, p, sa, sb) in enumerate(res):
    print(f"{n:58} {sa:3} vs {sb:3}  ahead {w:2} behind {l:2}  p {p:.3g}  holm {holm[i]:.3g}  {'holds' if holm[i] < 0.05 else 'level'}")

print("\n== tasks with the same outcome on both cards (right/not right), per setting")
for a in ARMS:
    x = {(r["session"], r["task"]): r["right"] for r in rows("1650", a)}; y = {(r["session"], r["task"]): r["right"] for r in rows("3050", a)}
    same = sum(x[k] == y[k] for k in x); both = sum(x[k] and y[k] for k in x)
    print(f"{a:17} same outcome {same} of {len(x)}  right on both {both}  only 1650 {sum(x[k] and not y[k] for k in x)}  only 3050 {sum(y[k] and not x[k] for k in x)}")

print("\n== identical first request per task (prompt_n equal), as served: share of tasks whose first request matched")
for a in ["served", "nodraft"]:
    f = {c: {} for c in RUNS}
    for c in RUNS:
        for r in reqs(c, a): f[c].setdefault((r["session"], r["task"]), r["prompt_n"])
    print(a, sum(f["1650"][k] == f["3050"].get(k) for k in f["1650"]), "of", len(f["1650"]))

print("\n== most common opening of replies that gave no answer, 1650 as served")
cc = collections.Counter(r["answer"][:60] for r in rows("1650", "served") if not r["right"] and r["answer"] is not None and r["via"] == "prose" and not re.search(r"E?\d{3,6}", r["answer"]))
for s, n in cc.most_common(3): print(n, repr(s))

print("\n== quoted as 'N of M'")
print(f"1650 two-file questions (port+pager) right, as served: {sum(r['right'] for r in rows('1650','served') if r['kind'] in ('port','pager'))} of 300; thinking on {sum(r['right'] for r in rows('1650','sampled-on') if r['kind'] in ('port','pager'))} of 300")
print(f"3050 two-file questions right, as served: {sum(r['right'] for r in rows('3050','served') if r['kind'] in ('port','pager'))} of 300; thinking on {sum(r['right'] for r in rows('3050','sampled-on') if r['kind'] in ('port','pager'))} of 300")

print("\n== ratios quoted in the article")
h = {c: sum(mins(c, a) for a in ARMS) / 60 for c in RUNS}
print(f"whole study hours 1650/3050: {h['1650']/h['3050']:.2f}")
def rd(c, a): return med([r["new_prompt_n"] / r["prompt_ms"] * 1000 for r in reqs(c, a) if r["new_prompt_n"] >= 500 and r["prompt_ms"]])
for a in ARMS: print(f"{a:17} reading 3050/1650 {rd('3050', a)/rd('1650', a):.1f}x  minutes 1650/3050 {mins('1650', a)/mins('3050', a):.2f}  s per right 1650/3050 {(mins('1650',a)/right('1650',a))/(mins('3050',a)/right('3050',a)):.2f}")
print(f"1650 best setting misses: {500 - right('1650', 'sampled-on-fresh')} of 500; hours for it {mins('1650', 'sampled-on-fresh')/60:.2f}")
print(f"memory 3050 - 1650, as served: {3802 - 2518} MiB (server-up lines above)")
print(f"1650 sampled-on thinking share: {sum(r['thinking_chars'] > 0 for r in reqs('1650','sampled-on')) / len(reqs('1650','sampled-on')):.3f}")
print(f"tasks in all, 1650 run: {len(T['1650'])}")
print(f"as served, tasks right on one card only: {sum(1 for r in rows('1650','served') if r['right'] != {(x['session'],x['task']): x['right'] for x in rows('3050','served')}[(r['session'], r['task'])])} of 500")
print("3050 study, 12B as served (docs/gemma4-agent-e2b-e4b-12b-3050/evidence/derived.txt): " + [l.strip() for l in open('/home/xbill/gemma4-dev/docs/gemma4-agent-e2b-e4b-12b-3050/evidence/derived.txt') if l.startswith('12B  served ')][0])
print(f"1650 thinking on, new conversation, answers via submit_answer: {sum(r['via'] == 'tool' for r in rows('1650', 'sampled-on-fresh'))} of 500")
