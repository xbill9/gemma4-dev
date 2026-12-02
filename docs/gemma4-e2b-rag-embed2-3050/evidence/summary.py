"""Summarise rag.jsonl against the whole-document rows of ../2026-11-25-longctx-e2b-3050oem (same seeds).

python3 summary.py > summary.txt
"""

import json, math, os, random, re, statistics
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
LONG = os.path.join(HERE, "..", "2026-11-25-longctx-e2b-3050oem", "longctx.jsonl")
DEPTHS = [16384, 32768, 64000, 98304, 126976]
rows = [json.loads(l) for l in open(os.path.join(HERE, "rag.jsonl"))]
index = [json.loads(l) for l in open(os.path.join(HERE, "index.jsonl"))]
long_rows = [json.loads(l) for l in open(LONG)]
SETTINGS = list(dict.fromkeys(r["setting"] for r in rows))


def parse(task, reply):  # the scorer of longctx.py / rag.py
    pat = (
        r'"?(?:[Pp]roject )?([A-Z][a-z]+)"?\s*:\s*"?(\d{6})'
        if task == "recall"
        else r'"(?:[Pp]roject )?([A-Z][a-z]+)"\s*:\s*"(?:the )?([A-Z][a-z]+)'
    )
    return dict(re.findall(pat, reply))


def wilson(k, n, z=1.96):
    if n == 0:
        return (0, 0)
    p = k / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return ((c - h) / d, (c + h) / d)


def mcnemar(b, c):  # exact two-sided
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2**n)


by = {(r["setting"], r["task"], r["depth"], r["trial"]): r for r in rows}
keys = {(r["task"], r["depth"], r["trial"]) for r in rows}
base = {(r["task"], r["depth"], r["trial"]): r for r in long_rows
        if r["arm"] == "f16-draft" and (r["task"], r["depth"], r["trial"]) in keys}


# recover the true values by rebuilding the trial the way rag.py does (no server needed: only the seeded draws)

PROJECTS = [
    "Alder",
    "Basalt",
    "Cobalt",
    "Dune",
    "Ember",
    "Fjord",
    "Garnet",
    "Heron",
    "Indigo",
    "Juniper",
    "Kestrel",
    "Lumen",
    "Marlin",
    "Nimbus",
    "Onyx",
    "Pebble",
    "Quartz",
    "Raven",
    "Sorrel",
    "Tundra",
]
PEOPLE = [
    "Abena Osei",
    "Bruno Keller",
    "Chiara Moretti",
    "Dmitri Volkov",
    "Elif Yilmaz",
    "Farah Haddad",
    "Goran Petrovic",
    "Hana Sato",
    "Ines Duarte",
    "Jonas Lindqvist",
    "Kavya Rao",
    "Liam Byrne",
    "Mei Chen",
    "Nils Andersen",
    "Olga Nowak",
    "Pablo Ruiz",
]
CITIES = [
    "Lisbon",
    "Oslo",
    "Nairobi",
    "Osaka",
    "Quito",
    "Tallinn",
    "Hanoi",
    "Perth",
    "Tunis",
    "Calgary",
    "Seville",
    "Gdansk",
    "Cusco",
    "Bergen",
    "Dakar",
    "Adelaide",
]


def true_values(task, depth, trial):
    rng = random.Random(f"{task}-{depth}-{trial}")
    names = rng.sample(PROJECTS, 8)
    if task == "recall":
        return {n: f"{rng.randrange(100000, 1000000)}" for n in names}
    people, cities = rng.sample(PEOPLE, 8), rng.sample(CITIES, 8)
    return dict(zip(names, cities))


BASEFACTS = {}
for key, r in base.items():
    tv = true_values(*key)
    got = parse(key[0], r["reply"])
    BASEFACTS[key] = {n: got.get(n) == v for n, v in tv.items()}
    assert sum(BASEFACTS[key].values()) == r["right"], key
for r in rows:  # the rag rows must agree with the rebuilt truth too
    assert set(r["per_fact"]) == set(true_values(r["task"], r["depth"], r["trial"])), r["setting"]

print("Facts right of 80 per cell (10 trials x 8), Wilson 95% range; 'whole' = 11-25 f16-draft, same documents")
for task in ("recall", "link"):
    print(f"\n{task}:".ljust(22) + "".join(f"{d:>18}" for d in DEPTHS))
    line = "  whole document".ljust(21)
    for d in DEPTHS:
        rr = [base[(task, d, i)] for i in range(10) if (task, d, i) in base]
        k = sum(r["right"] for r in rr)
        lo, hi = wilson(k, 8 * len(rr))
        line += f"{k:>5} ({lo:.2f}-{hi:.2f}) "
    print(line)
    for s in SETTINGS:
        line = f"  {s}".ljust(21)
        for d in DEPTHS:
            rr = [by[(s, task, d, i)] for i in range(10) if (s, task, d, i) in by]
            if not rr:
                line += f"{'-':>18}"
                continue
            k = sum(r["right"] for r in rr)
            lo, hi = wilson(k, 8 * len(rr))
            line += f"{k:>5} ({lo:.2f}-{hi:.2f}) "
        print(line)

print("\nFact sentences inside the passages given to E2B (of 80 recall / 160 link per cell)")
for task in ("recall", "link"):
    print(f"\n{task}:".ljust(22) + "".join(f"{d:>10}" for d in DEPTHS))
    for s in SETTINGS:
        if s.startswith("full"):
            continue
        line = f"  {s}".ljust(21)
        for d in DEPTHS:
            rr = [by[(s, task, d, i)] for i in range(10) if (s, task, d, i) in by]
            line += f"{sum(r['facts_retrieved'] for r in rr) if rr else '-':>10}"
        print(line)

print("\nRecall task, facts whose sentence was retrieved: answered right / retrieved (E2B's share, all depths)")
for s in SETTINGS:
    if s.startswith("full"):
        continue
    got = ret = 0
    for r in rows:
        if r["setting"] != s or r["task"] != "recall":
            continue
        tv = true_values(r["task"], r["depth"], r["trial"])
        # retrieved_by_fact follows the sentence order of build(), which for recall is the order of names
        for n, hit in zip(tv, r["retrieved_by_fact"]):
            if hit:
                ret += 1
                got += r["per_fact"][n]
    print(f"  {s:<18} {got} / {ret}" + (f" = {got / ret:.3f}" if ret else ""))

print("\nPaired per fact against the whole document (only this setting right / only whole right, exact McNemar p)")
tests = []
for s in SETTINGS:
    if s.startswith("full"):
        continue
    for d in DEPTHS:
        b = c = 0
        for task in ("recall", "link"):
            for i in range(10):
                key = (task, d, i)
                if (s, task, d, i) not in by or key not in BASEFACTS:
                    continue
                pf = by[(s, task, d, i)]["per_fact"]
                for n, ok in pf.items():
                    w = BASEFACTS[key][n]
                    b += ok and not w
                    c += w and not ok
        tests.append((s, d, b, c, mcnemar(b, c)))
m = len(tests)
order = sorted(range(m), key=lambda j: tests[j][4])
holm = [None] * m
run = 0
for rank, j in enumerate(order):
    run = max(run, min(1.0, (m - rank) * tests[j][4]))
    holm[j] = run
for (s, d, b, c, p), h in zip(tests, holm):
    print(f"  {s:<18} {d:>7}: {b}/{c} p={p:.3g} Holm({m})={h:.3g}")

print("\nRepeat check: full-16384 (both models on the card) against 11-25 f16-draft, same trials")
for task in ("recall", "link"):
    same = diff = 0
    for i in range(10):
        a, w = by.get(("full-16384", task, 16384, i)), base.get((task, 16384, i))
        if a and w:
            same += a["reply"] == w["reply"]
            diff += a["reply"] != w["reply"]
    k = sum(by[("full-16384", task, 16384, i)]["right"] for i in range(10) if ("full-16384", task, 16384, i) in by)
    print(f"  {task}: {k} right; replies byte-identical {same}, different {diff}")

print("\nTime per question (median s): index = embed passages + query; answer = E2B request wall time")
for s in SETTINGS:
    line = f"  {s}".ljust(21)
    for d in DEPTHS:
        rr = [r for r in rows if r["setting"] == s and r["depth"] == d]
        if not rr:
            line += f"{'-':>22}"
            continue
        ix = [r["index_s"] for r in rr if r["index_s"] is not None]
        line += (
            f"  {statistics.median(ix) if ix else 0:6.1f}+{statistics.median(r['wall_s'] for r in rr):5.1f}"
            f" {statistics.median(r['prompt_n'] for r in rr):>6}t"
        )
    print(line)
line = "  whole document".ljust(21)
for d in DEPTHS:
    rr = [r for k, r in base.items() if k[1] == d]
    if not rr:
        line += f"{'-':>22}"
        continue
    line += f"  {0:6.1f}+{statistics.median(r['wall_s'] for r in rr):5.1f} {statistics.median(r['prompt_n'] for r in rr):>6}t"
print(line)
print(
    "\nCard memory with both servers up (nvidia-smi memory.used, MiB): min %s max %s over %d E2B requests"
    % (
        min(int(r["gpu"].split(",")[2].split()[0]) for r in rows),
        max(int(r["gpu"].split(",")[2].split()[0]) for r in rows),
        len(rows),
    )
)
th = [r for r in rows if r["setting"].endswith("think")]
if th:
    print(
        f"Thinking on: {sum(r['reasoning_chars'] > 0 for r in th)} of {len(th)} requests carried thinking; "
        f"cut off at max_tokens {sum(r['finish'] == 'length' for r in th)}"
    )
print(f"Rows: {len(rows)}; index builds: {len(index)}")
