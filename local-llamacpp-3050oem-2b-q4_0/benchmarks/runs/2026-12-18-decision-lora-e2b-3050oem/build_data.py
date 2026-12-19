"""Training and calibration rows from DecisionBank-260k (jgeuter/DecisionBank @ fbeee677).

Keeps rows whose source states an open licence (below); drops every source the test suite draws from, and
any row sharing a 13-word run with a test input (suite, OpenDecisions, the 48 support tickets). Calibration rows come
from source families that are never trained on. Writes train.jsonl, calib.jsonl and data-manifest.json."""
import collections, glob, hashlib, json, os, random, re, sys
from transformers import AutoTokenizer
from dprompt import render

W = os.path.expanduser("~/decision-lora")
OK = {"apache-2.0", "mit", "cc-by-4.0", "cc-by-3.0", "cc0-1.0", "cdla-sharing-1.0", "cc-by-sa-3.0", "cc-by-sa-4.0",
      "cc-by-sa-4.0 (ours)", "cc-by-sa-4.0 (ours; written with Qwen3.8-27B)",
      "cc-by-sa-4.0 (ours; written with Qwen3.6-27B)"}
SUITE_SOURCES = re.compile(r"boolq|squad|paws|civil_comments|aegis|helpsteer|summeval|pubmed|vitaminc|fever|massive|multi_nli|snli", re.I)
N_TRAIN = {"choice": 4500, "noul": 3000, "score": 2500}
N_CAL = 300  # per type
MAX_TOK = 1536
rnd = random.Random(0)


def text(x):
    return x if isinstance(x, str) else json.dumps(x, ensure_ascii=False)


def grams(s, n=13):
    w = re.findall(r"\w+", s.lower())
    return {hash(tuple(w[i : i + n])) for i in range(len(w) - n + 1)}


test = set()
for p in glob.glob(os.path.expanduser("~/data/nimble-suite/public/*/all.jsonl")):
    for l in open(p):
        for v in (json.loads(l)["input"]["state"],):
            for s in v.values() if isinstance(v, dict) else [v]:
                test |= grams(text(s))
for l in open(f"{W}/open/opendecisions.jsonl"):
    test |= grams(text(json.loads(l)["state"]))
sys.path.insert(0, os.path.expanduser("~/decisions-api"))
import tickets
for t in tickets.TICKETS:
    test |= grams(" ".join(str(x) for x in (t.values() if isinstance(t, dict) else t)))

stat = collections.Counter()
pool = collections.defaultdict(list)
for f in sorted(glob.glob(f"{W}/bank/data/DecisionBank-260k/*.jsonl")):
    for l in open(f):
        r = json.loads(l)
        stat["all"] += 1
        if r["source_license"] not in OK:
            stat["drop licence"] += 1
        elif SUITE_SOURCES.search(r["source_dataset"]):
            stat["drop suite source"] += 1
        elif len(r["state"]) > 6000:
            stat["drop long"] += 1
        elif grams(r["state"]) & test:
            stat["drop 13-word overlap"] += 1
        else:
            pool[r["qtype"]].append(r)
            stat["kept"] += 1

tok = AutoTokenizer.from_pretrained("/android/qlora/models/e2b-qat-unquantized")


def prep(r):
    """state stays text as DecisionBank ships it; JSON states are parsed, as its card shows."""
    st = json.loads(r["state"]) if r["state_is_json"] else r["state"]
    d = [o["description"] or o["id"] if o["id"] == o["description"] or not o["description"] else f"{o['id']}: {o['description']}" for o in r["options"]]
    n = len(tok(render(st, r["question"], d), add_special_tokens=False)["input_ids"])
    return {"id": r["id"], "type": r["qtype"], "family": r["family"], "source": r["source_dataset"],
            "licence": r["source_license"], "state": st, "question": r["question"], "options": d,
            "target": r["target_distribution"] or [float(i == r["label"]) for i in range(len(d))], "label": r["label"], "tokens": n}


man = {"seed": 0, "max_tokens": MAX_TOK, "filter": dict(stat), "licences": sorted(OK)}
cal_fams, train, cal = {}, [], []
for t, rows in sorted(pool.items()):
    fam = collections.defaultdict(list)
    for r in rows:
        fam[(r["source_dataset"], r["family"])].append(r)
    keys = sorted(fam)
    rnd.shuffle(keys)
    held, got = [], 0  # whole families until a fifth of N_CAL*? rows are available, at most 60 per family
    for k in keys:
        if len(held) >= 5 and got >= N_CAL or len(keys) - len(held) <= 5:
            break
        held.append(k); got += min(len(fam[k]), 60)
    c = [r for k in held for r in rnd.sample(fam[k], min(len(fam[k]), 60))]
    rnd.shuffle(c)
    cal_fams[t] = [list(k) for k in held]
    cal += [x for x in map(prep, c[: N_CAL * 2]) if x["tokens"] <= MAX_TOK][:N_CAL]
    rest = [r for k in keys if k not in held for r in fam[k]]
    pool[t] = rest
heldset = {tuple(k) for v in cal_fams.values() for k in v}
for t, rows in sorted(pool.items()):
    rows = [r for r in rows if (r["source_dataset"], r["family"]) not in heldset]
    rnd.shuffle(rows)
    got = []
    for r in rows:
        x = prep(r)
        if x["tokens"] <= MAX_TOK:
            got.append(x)
        if len(got) == N_TRAIN[t]:
            break
    train += got
rnd.shuffle(train)
for name, rows in (("train", train), ("calib", cal)):
    p = f"{W}/{name}.jsonl"
    open(p, "w").writelines(json.dumps(x, ensure_ascii=False) + "\n" for x in rows)
    man[name] = {"rows": len(rows), "tokens": sum(x["tokens"] for x in rows), "types": collections.Counter(x["type"] for x in rows),
                 "sources": collections.Counter(x["source"] for x in rows).most_common(), "licences": collections.Counter(x["licence"] for x in rows).most_common(),
                 "sha256": hashlib.sha256(open(p, "rb").read()).hexdigest()}
man["calib_families"] = cal_fams
assert not {x["id"] for x in train} & {x["id"] for x in cal}
json.dump(man, open("data-manifest.json", "w"), indent=1, ensure_ascii=False)
print(json.dumps({k: man[k] for k in ("filter",)}, indent=1))
for n in ("train", "calib"):
    print(n, {k: v for k, v in man[n].items() if k != "sha256"})
print(cal_fams)
