"""Letter readout from llama-server: one prompt, one token, the option labels' log-probabilities.

    python3 read_letters.py URL ARM [--set calib|suite|open|tickets ...] [--limit N]

Writes reads-ARM-SET.jsonl; reruns skip ids already there. A label outside the returned top N gets the lowest
returned log-probability (counted in "missing")."""
import argparse, glob, json, os, sys, time, urllib.request
from dprompt import labels, render, typed_options

H = os.path.expanduser
ap = argparse.ArgumentParser()
ap.add_argument("url"); ap.add_argument("arm")
ap.add_argument("--set", nargs="+", default=["calib", "suite", "open", "tickets"])
ap.add_argument("--limit", type=int, default=0)
ap.add_argument("--top", type=int, default=256)
ap.add_argument("--out", default=".")
a = ap.parse_args()


def items(s):
    """(id, group, type, option ids, prompt, gold)"""
    if s == "calib":
        for l in open(H("~/decision-lora/v2/calib.jsonl")):
            r = json.loads(l)
            yield r["id"], r["family"], r["type"], [str(i) for i in range(len(r["options"]))], render(r["type"], r["state"], r["question"], r["options"]), r["target"]
    elif s == "suite":
        for p in sorted(glob.glob(H("~/data/nimble-suite/public/*/all.jsonl"))):
            sub = p.split("/")[-2]
            if sub == "hs2full":
                continue
            for l in open(p):
                r = json.loads(l)
                (q,) = r["input"]["questions"].values()
                ids, d = typed_options(q)
                g = r["reference"]["target"]
                yield f"{sub}/{r['id']}", sub, q["type"], ids, render(q["type"], r["input"]["state"], q["instructions"], d), ("true" if g else "false") if q["type"] == "noul" else str(g)
    elif s == "open":
        for l in open(H("~/decision-lora/open/opendecisions.jsonl")):
            r = json.loads(l)
            q = r["question"]
            ids, d = typed_options(q)
            yield r["id"], r["tier"], q["type"], ids, render(q["type"], r["state"], q["instructions"], d), {"yes": "true", "no": "false"}.get(str(r["expected"]), str(r["expected"])) if q["type"] == "noul" else str(r["expected"])
    else:
        sys.path.insert(0, H("~/decisions-api"))
        import tickets
        for i, t in enumerate(tickets.TICKETS):
            t = t if isinstance(t, dict) else dict(zip(("text", "dept", "wants_refund", "urgency"), t))
            txt = t.get("text") or t.get("input") or t.get("ticket")
            lab = t.get("labels", t)
            for k, q in tickets.QUESTIONS.items():
                ids, d = typed_options(q)
                g = lab[k]
                yield f"{i}/{k}", k, q["type"], ids, render(q["type"], txt, q["instructions"], d), str(g).lower() if q["type"] == "noul" else str(g)


def read(prompt, lab):
    body = {"prompt": prompt, "n_predict": 1, "temperature": 0, "n_probs": a.top, "cache_prompt": True}
    req = urllib.request.Request(a.url + "/completion", json.dumps(body).encode(), {"Content-Type": "application/json"})
    t = time.perf_counter()
    d = json.load(urllib.request.urlopen(req, timeout=300))
    ms = (time.perf_counter() - t) * 1e3
    top = {x["token"]: x["logprob"] for x in reversed(d["completion_probabilities"][0]["top_logprobs"])}
    lo = min(top.values())
    return [top.get(c, lo) for c in lab], sum(c not in top for c in lab), ms, d["timings"]["prompt_n"], d["tokens_evaluated"]


for s in a.set:
    path = f"{a.out}/reads-{a.arm}-{s}.jsonl"
    done = {json.loads(l)["id"] for l in open(path)} if os.path.exists(path) else set()
    t0, n, miss = time.time(), 0, 0
    with open(path, "a") as f:
        for j, (i, grp, ty, ids, pr, gold) in enumerate(items(s)):
            if a.limit and j >= a.limit:
                break
            if i in done:
                continue
            lp, m, ms, pn, te = read(pr, labels(ty, len(ids)))
            f.write(json.dumps({"id": i, "group": grp, "type": ty, "keys": ids, "logp": lp, "gold": gold, "missing": m, "ms": round(ms, 1), "prompt_n": pn, "tokens": te}) + "\n")
            n += 1; miss += m > 0
            if n % 500 == 0:
                f.flush(); print(f"{a.arm} {s} {n} {time.time() - t0:.0f}s", flush=True)
    print(f"{a.arm} {s}: {n} read, {miss} with a missing letter, {time.time() - t0:.0f}s", flush=True)
