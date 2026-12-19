"""Training, calibration and prompt-check rows for the second decision LoRA.

Half DecisionBank-260k (open licences, suite sources dropped, at most CAP rows per family and type), half the training
splits of nine datasets the test suite draws on, converted with the suite's own converters. No training split is used
for PubMedQA or SummEval, so those three subsets and OpenDecisions stay unseen tasks. A row goes if its evidence shares
a 13-word run with any test input or if any of its text fields equals one. Calibration = the first run's DecisionBank
calibration rows (families never trained on; ten-level scores left out) + 100 rows per dataset from families kept out of training.
Writes ~/decision-lora/v2/{train,calib}.jsonl and data-manifest.json."""
import collections, glob, hashlib, json, os, random, re, sys
from transformers import AutoTokenizer
from dprompt import render

H = os.path.expanduser
W, R = H("~/decision-lora"), H("~/data/nimble-suite/raw")
sys.path.insert(0, H("~/data/nimble-suite/nimble"))
from nimble.datasets.public_benchmarks import load_sources

src = load_sources()
src["massive"].PARTITION = "train"
OK = set(json.load(open("../2026-12-18-decision-lora-e2b-3050oem/data-manifest.json"))["licences"])
SUITE = re.compile(r"boolq|squad|paws|civil_comments|aegis|helpsteer|summeval|pubmed|vitaminc|fever|massive|multi_nli|snli|chaosnli", re.I)
N = {"multinli": 2000, "vitaminc": 2200, "paws": 2000, "boolq": 2000, "squad2": 2200, "civil_comments": 1500,
     "aegis2": 1500, "helpsteer2": 1600, "massive": 1000}  # 16,000; massive is half en-US, half de-DE
N_BANK = {"choice": 7000, "noul": 4500, "score": 4500}
CAP, MAX_TOK, N_DEV = 700, 1536, 100
rnd = random.Random(0)
norm = lambda s: " ".join(re.findall(r"\w+", s.lower()))


def fields(x):
    if isinstance(x, dict):
        return [y for v in x.values() for y in fields(v)]
    if isinstance(x, list):
        return [y for v in x for y in fields(v)]
    return [x] if isinstance(x, str) else []


def grams(s, n=13):
    w = norm(s).split()
    return {hash(tuple(w[i : i + n])) for i in range(len(w) - n + 1)}


test, exact = set(), set()
def add(x):
    for s in fields(x):
        test.update(grams(s))
        if len(norm(s)) > 5:  # locale codes and the like
            exact.add(norm(s))


for p in glob.glob(H("~/data/nimble-suite/public/*/all.jsonl")):
    for l in open(p):
        add(json.loads(l)["input"]["state"])
for l in open(f"{W}/open/opendecisions.jsonl"):
    add(json.loads(l)["state"])
sys.path.insert(0, H("~/decisions-api"))
import tickets
add([list(t.values()) if isinstance(t, dict) else list(t) for t in tickets.TICKETS])
clash = lambda x: any(norm(s) in exact or grams(s) & test for s in fields(x))
tok = AutoTokenizer.from_pretrained("/android/qlora/models/e2b-qat-unquantized")


def row(i, kind, family, source, licence, state, question, options, target):
    n = len(tok(render(kind, state, question, options), add_special_tokens=False)["input_ids"])
    return {"id": i, "type": kind, "family": family, "source": source, "licence": licence, "state": state,
            "question": question, "options": options, "target": target, "tokens": n}


def bare(d, names):
    """Option text without the repeated "id: " prefixes DecisionBank adds."""
    d, go = (d or "").strip(), True
    while go:
        go = False
        for k in names:
            if d.lower().startswith(k.lower() + ":"):
                d, go = d[len(k) + 1 :].strip(), True
        if d.lower() in {k.lower() for k in names}:
            return None
    return d or None


def bank(r):
    st = json.loads(r["state"]) if r["state_is_json"] else r["state"]
    o, k = r["options"], r["qtype"]
    t = r["target_distribution"] or [float(i == r["label"]) for i in range(len(o))]
    if k == "noul":
        ix = [next(i for i, x in enumerate(o) if x["id"] in want) for want in (("true", "yes"), ("false", "no"))]
        opt = [(nm, bare(o[i]["description"], [w, nm])) for nm, w, i in zip(("yes", "no"), ("true", "false"), ix)]
        t = [t[i] for i in ix]
    elif k == "choice":
        opt = [(x["id"], bare(x["description"], [x["id"]])) for x in o]
    else:
        opt = [(x["id"], bare(x["description"], [x["id"]])) for x in o]
    return row(r["id"], k, r["family"], r["source_dataset"], r["source_license"], st, r["question"], opt, t)


def suite(name, rec):
    (q,) = rec["input"]["questions"].values()
    c, g, d = q["criteria"], rec["reference"]["target"], rec["reference"].get("distribution")
    if q["type"] == "noul":
        keys, opt, g = ["true", "false"], [("yes", c["true"]), ("no", c["false"])], str(g).lower()
    elif q["type"] == "choice":
        keys, opt = list(c), list(c.items())
    else:
        keys, opt, g = [str(i) for i in range(len(c))], [(str(i), x) for i, x in enumerate(c)], str(g)
    t = [d[k] for k in keys] if d else [float(k == g) for k in keys]
    return row(rec["id"], q["type"], name, name, src[name].LICENSE, rec["input"]["state"], q["instructions"], opt, t)


train, cal, stat = [], [], collections.defaultdict(collections.Counter)
# 1. DecisionBank
calids = {json.loads(l)["id"] for l in open(f"{W}/calib.jsonl")}
held = {tuple(k) for v in json.load(open("../2026-12-18-decision-lora-e2b-3050oem/data-manifest.json"))["calib_families"].values() for k in v}
pool = collections.defaultdict(list)
for f in sorted(glob.glob(f"{W}/bank/data/DecisionBank-260k/*.jsonl")):
    for l in open(f):
        r = json.loads(l)
        s = stat["DecisionBank"]
        s["read"] += 1
        if r["id"] in calids:
            if r["qtype"] == "score" and len(r["options"]) > 9: s["calibration, too many levels"] += 1
            else: cal.append(bank(r))
        elif r["source_license"] not in OK: s["licence"] += 1
        elif SUITE.search(r["source_dataset"]): s["suite source"] += 1
        elif (r["source_dataset"], r["family"]) in held: s["calibration family"] += 1
        elif len(r["state"]) > 6000: s["long"] += 1
        elif r["qtype"] == "score" and len(r["options"]) > 9 or len(r["options"]) > 26: s["too many options"] += 1
        elif clash(json.loads(r["state"]) if r["state_is_json"] else r["state"]) or grams(r["state"]) & test: s["test overlap"] += 1
        else:
            pool[r["qtype"]].append(r); s["kept"] += 1
assert len(cal) + stat["DecisionBank"]["calibration, too many levels"] == len(calids)
ids = {x["id"] for x in cal}
for t, rows in sorted(pool.items()):
    rnd.shuffle(rows)
    n, got = collections.Counter(), 0
    for r in rows:
        if got == N_BANK[t]:
            break
        if r["id"] not in ids and n[r["family"]] < CAP and (x := bank(r))["tokens"] <= MAX_TOK:
            train.append(x); ids.add(x["id"]); n[r["family"]] += 1; got += 1
    print(t, "pool", len(rows), "took", got, dict(n.most_common(8)))
# 2. training splits
for name, want in N.items():
    s, mod = stat[name], src[name]
    if name == "massive":
        rows = [(x, l) for l in ("en-US", "de-DE") for x in mod.rows(f"{R}/massive/amazon-massive-dataset-1.1.tar.gz", l)]
    elif name == "multinli":  # the training split has one label per pair
        rows = [({**x, "annotator_labels": [x["gold_label"]]}, "") for x in mod.rows(f"{W}/rawtrain/multinli.jsonl") if x["gold_label"] in mod.OPTIONS]
    else:
        rows = [(x, "") for x in mod.rows(f"{W}/rawtrain/{name}.jsonl")]
    rnd.shuffle(rows)
    per, fams, devfam, got = collections.Counter(), collections.Counter(), {}, 0
    for raw, sub in rows:
        rec = mod.record(raw, sub)
        s["read"] += 1
        if rec is None: s["converter skipped"] += 1; continue
        fam = rec["family"]
        dev = len(devfam) < N_DEV or fam in devfam
        if not dev and (fams[fam] >= 3 or (name == "massive" and (fams[fam] or per[sub] >= want // 2))): continue
        if dev and fam in devfam: continue  # one calibration row per family, the rest of the family unused
        if clash(rec["input"]["state"]): s["test overlap"] += 1; continue
        x = suite(name, rec)
        if x["tokens"] > MAX_TOK: s["long"] += 1; continue
        x["id"] = f"train/{sub}/{x['id']}"
        if x["id"] in ids: s["repeat"] += 1; continue
        ids.add(x["id"])
        if dev:
            devfam[fam] = 1; cal.append(x)
        else:
            train.append(x); fams[fam] += 1; per[sub] += 1; got += 1
            if got == want: break
    print(name, dict(s), "took", got, "of", want)
rnd.shuffle(train)
assert not {x["id"] for x in train} & {x["id"] for x in cal} and len({x["id"] for x in train}) == len(train)
os.makedirs(f"{W}/v2", exist_ok=True)
man = {"seed": 0, "cap": CAP, "max_tokens": MAX_TOK, "filter": stat}
for name, rows in (("train", train), ("calib", cal)):
    p = f"{W}/v2/{name}.jsonl"
    open(p, "w").writelines(json.dumps(x, ensure_ascii=False) + "\n" for x in rows)
    C = lambda k: dict(collections.Counter(x[k] for x in rows).most_common())
    man[name] = {"rows": len(rows), "tokens": sum(x["tokens"] for x in rows), "longest": max(x["tokens"] for x in rows), "types": C("type"),
                 "sources": C("source"), "families": C("family"), "licences": C("licence"), "sha256": hashlib.sha256(open(p, "rb").read()).hexdigest()}
    print(name, {k: v for k, v in man[name].items() if k not in ("families", "licences")})
json.dump(man, open("data-manifest.json", "w"), indent=1, ensure_ascii=False)
