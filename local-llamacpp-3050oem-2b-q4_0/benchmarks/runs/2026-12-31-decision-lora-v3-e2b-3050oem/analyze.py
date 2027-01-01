"""Scores the letter readouts. Fixed before training: accuracy, 10-bin ECE on the top option, multiclass Brier, NLL.

Arms: base, lora; each raw (T=1) and with one temperature per question type fitted by NLL on v2/calib.jsonl only.
Paired accuracy tests are exact McNemar. Jev and Nimble suite numbers are Bespoke Labs' published ones on the same
records. OpenDecisions Capability comes from its own score.py. Writes analysis.json and prints analysis.txt."""
import collections, json, math, os, subprocess, sys

SETS = ("suite", "open", "tickets")
load = lambda arm, s: [json.loads(l) for l in open(f"reads-{arm}-{s}.jsonl")]


def probs(r, T=1.0):
    m = max(r["logp"])
    e = [math.exp((x - m) / T) for x in r["logp"]]
    return [x / sum(e) for x in e]


def nll(r, T):  # calibration targets are distributions
    return -sum(t * math.log(max(p, 1e-12)) for t, p in zip(r["gold"], probs(r, T)))


def fit(rows):
    g = [0.5 * 1.03**i for i in range(100)]
    return min(g, key=lambda T: sum(nll(r, T) for r in rows))


def score(rows, T):
    n = len(rows); bins = collections.defaultdict(list); acc = br = nl = 0
    for r in rows:
        p = probs(r, T[r["type"]]); k = p.index(max(p)); g = r["keys"].index(r["gold"])
        acc += k == g
        br += sum((x - (i == g)) ** 2 for i, x in enumerate(p)); nl -= math.log(max(p[g], 1e-12))
        bins[min(9, int(p[k] * 10))].append((p[k], k == g))
    ece = sum(abs(sum(c - h for c, h in b)) for b in bins.values()) / n
    return {"n": n, "right": acc, "acc": acc / n, "ece": ece, "brier": br / n, "nll": nl / n}


def mcnemar(b, c):
    n, k = b + c, min(b, c)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2**n) if n else 1.0


right = lambda r: r["keys"][max(range(len(r["logp"])), key=r["logp"].__getitem__)] == r["gold"]
ONE = dict.fromkeys(("choice", "noul", "score"), 1.0)
out = {"temperatures": {}, "calib": {}}
fmt = lambda s: f"{s['right']:5d}/{s['n']:<5d} acc {s['acc']:.4f}  ECE {s['ece']:.4f}  Brier {s['brier']:.4f}  NLL {s['nll']:.4f}"
R = {}
for arm in ("base", "lora"):
    cal = load(arm, "calib")
    T = {t: fit([r for r in cal if r["type"] == t]) for t in ONE}
    out["temperatures"][arm] = T
    print(arm, "temperatures", {k: round(v, 3) for k, v in T.items()})
    for s in SETS:
        R[arm, s] = load(arm, s)
        for name, t in (("raw", ONE), ("fitted", T)):
            groups = {"all": R[arm, s]}
            for r in R[arm, s]:
                groups.setdefault(r["group"], []).append(r); groups.setdefault("type:" + r["type"], []).append(r)
            out[f"{arm}/{s}/{name}"] = {g: score(v, t) for g, v in groups.items()}
            print(f"{arm:5s}{s:8s}{name:7s}", fmt(out[f"{arm}/{s}/{name}"]["all"]))
            if s == "open":
                p = f"pred-{arm}-{name}.jsonl"
                with open(p, "w") as f:
                    for r in R[arm, s]:
                        d = dict(zip(r["keys"], probs(r, t[r["type"]])))
                        if r["type"] == "noul":
                            d = {"yes": d["true"], "no": d["false"]}
                        f.write(json.dumps({"id": r["id"], "probs": d}) + "\n")
                txt = subprocess.run([sys.executable, os.path.expanduser("~/decision-lora/open/score.py"), p], capture_output=True, text=True, cwd=".")
                out[f"capability/{arm}/{name}"] = txt.stdout or txt.stderr
                print(txt.stdout or txt.stderr)
SEEN = ("boolq", "squad2", "paws", "multinli", "vitaminc-dev", "civil_comments", "aegis2", "helpsteer2", "massive-en-US", "massive-de-DE")
print("\nsuite by whether the dataset's training split was trained on (fitted temperatures)")
for nm, f in (("seen datasets", lambda g: g in SEEN), ("unseen datasets", lambda g: g not in SEEN)):
    for arm in ("base", "lora"):
        s = score([r for r in R[arm, "suite"] if f(r["group"])], out["temperatures"][arm])
        out[f"{arm}/suite/{nm}"] = s; print(f"{nm:16s}{arm:5s}", fmt(s))
V1 = "../2026-12-19-decision-lora-v2-e2b-3050oem/"
first = {}
for s in SETS:
    first[s] = {(r["group"], r["id"].split("/")[-1] if s == "suite" else r["id"]): right(r) for r in map(json.loads, open(f"{V1}reads-lora-{s}.jsonl"))}
    now = {(r["group"], r["id"].split("/")[-1] if s == "suite" else r["id"]): right(r) for r in R["lora", s]}
    assert first[s].keys() == now.keys()
    b, c = sum(now[k] and not first[s][k] for k in now), sum(first[s][k] and not now[k] for k in now)
    out[f"mcnemar_vs_second_adapter/{s}"] = {"new_only": b, "first_only": c, "p": mcnemar(b, c)}
    print(f"{s:8s}third adapter {sum(now.values())} second {sum(first[s].values())} of {len(now)}  {b}/{c}  p {mcnemar(b, c):.3g}")
print("\npaired accuracy, adapter vs plain E2B")
for s in SETS:
    B = {(r["group"], r["id"]): r for r in R["base", s]}  # MASSIVE de and en share ids
    assert len(B) == len(R["base", s])
    for g in ["all"] + sorted({r["group"] for r in R["lora", s]}):
        v = [(right(r), right(B[r["group"], r["id"]])) for r in R["lora", s] if g in ("all", r["group"])]
        b, c = sum(x and not y for x, y in v), sum(y and not x for x, y in v)
        out[f"mcnemar/{s}/{g}"] = {"lora_only": b, "base_only": c, "p": mcnemar(b, c)}
        print(f"{s:8s}{g:22s} lora {sum(x for x, _ in v):4d} base {sum(y for _, y in v):4d} of {len(v):4d}  {b}/{c}  p {mcnemar(b, c):.3g}")
pub = json.load(open(os.path.expanduser("~/gemma4-dev/jev-tpu-v5e1/nimble_suite/published_jev_nimble.json")))["subsets"]
print("\nsuite subset            n  base   lora  | Jev    Nimble | ECE base-fit lora-fit Jev")
tot = collections.Counter()
for g, j in sorted(pub.items()):
    b, l = out["base/suite/fitted"].get(g), out["lora/suite/fitted"].get(g)
    if not b:
        print(g, "not in reads"); continue
    assert b["n"] == j["n"], g
    for k, v in (("n", j["n"]), ("jev", j["jev_acc"] * j["n"]), ("nimble", j["nimble_acc"] * j["n"]), ("base", b["right"]), ("lora", l["right"])):
        tot[k] += v
    print(f"{g:21s}{b['n']:4d}  {b['acc']:.3f}  {l['acc']:.3f} | {j['jev_acc']:.3f}  {j['nimble_acc']:.3f}  | {b['ece']:.3f}    {l['ece']:.3f}    {j['jev_ece']:.3f}")
print("all", tot["n"], {k: round(v / tot["n"], 4) for k, v in tot.items() if k != "n"})
out["suite_pooled"] = dict(tot)
t = {arm: collections.defaultdict(list) for arm in ("base", "lora")}
for arm in t:
    for r in R[arm, "tickets"]:
        t[arm][r["id"].split("/")[0]].append(right(r))
    print(arm, "tickets with all three right", sum(all(v) for v in t[arm].values()), "of", len(t[arm]))
json.dump(out, open("analysis.json", "w"), indent=1)
