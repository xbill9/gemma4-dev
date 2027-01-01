"""Suite accuracy of the second run's checkpoints, split by whether the dataset's training split was trained on.
Argmax accuracy needs no temperature. Prints a table and, last, the chosen step: most unseen-dataset answers right
(ties go to the later step). Final step 1930 = the second adapter's own suite reads."""
import json, sys
SEEN = ("boolq", "squad2", "paws", "multinli", "vitaminc-dev", "civil_comments", "aegis2", "helpsteer2", "massive-en-US", "massive-de-DE")
V2 = "../2026-12-19-decision-lora-v2-e2b-3050oem/"
right = lambda r: r["keys"][max(range(len(r["logp"])), key=r["logp"].__getitem__)] == r["gold"]
arms = [("base (driver 620)", "reads-base-suite.jsonl")] + [(str(s), f"reads-ck{s}-suite.jsonl") for s in (500, 1000, 1500)] + [("1930", V2 + "reads-lora-suite.jsonl")]
best = None
print(f"{'step':18s} {'all':>10s} {'seen':>10s} {'unseen':>10s}  pubmedqa  summeval-rel  summeval-con")
for name, p in arms:
    rows = [json.loads(l) for l in open(p)]
    assert len(rows) == 3880, (p, len(rows))
    c = lambda f: sum(right(r) for r in rows if f(r["group"]))
    al, se, un = c(lambda g: True), c(lambda g: g in SEEN), c(lambda g: g not in SEEN)
    print(f"{name:18s} {al:5d}/3880 {se:5d}/3246 {un:5d}/634   {c(lambda g: g == 'pubmedqa'):4d}/250   {c(lambda g: g == 'summeval-relevance'):4d}/240     {c(lambda g: g == 'summeval-consistency'):4d}/144")
    if name[0].isdigit() and (best is None or un >= best[1]):
        best = (int(name), un)
print("chosen", best[0])
