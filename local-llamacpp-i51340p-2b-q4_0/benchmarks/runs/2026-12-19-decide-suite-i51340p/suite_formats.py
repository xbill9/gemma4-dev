"""Three readouts of plain E2B on a random sample of the public Nimble suite: writing the JSON answer, reading the
value inside that JSON, and reading an A/B/C label. Accuracy only: the first two share a prompt, so latency is not
comparable here. usage: python3 suite_formats.py OUT.jsonl N SEED MAX_CHARS"""
import glob, json, os, random, sys
sys.path.insert(0, os.path.expanduser("~/decisions-api"))
import decide
out, n, seed, maxc = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
R = []
for p in sorted(glob.glob(os.path.expanduser("~/data/nimble-suite/public/*/all.jsonl"))):
    sub = p.split("/")[-2]
    if sub == "hs2full": continue
    R += [(sub, json.loads(l)) for l in open(p)]
total = len(R)
R = [(s, r) for s, r in R if len(json.dumps(r["input"])) <= maxc]
print("records", total, "within the length limit", len(R), flush=True)
random.Random(seed).shuffle(R)
done = {json.loads(l)["id"] for l in open(out)} if os.path.exists(out) else set()
with open(out, "a") as f:
    for sub, r in R[:n]:
        if r["id"] in done: continue
        st = r["input"]["state"]; st = st if isinstance(st, str) else json.dumps(st, ensure_ascii=False)
        qs = {k: dict(q) for k, q in r["input"]["questions"].items()}
        for q in qs.values():
            c = q.get("criteria")
            if q["type"] == "noul" and c: q["criteria"] = {"true_description": c.get("true") or c.get("true_description"), "false_description": c.get("false") or c.get("false_description")}
            if q["type"] == "choice" and not isinstance(c, dict): q["criteria"] = {str(k): None for k in c}
        (k,) = qs; t = r["reference"]["target"]
        row = {"id": r["id"], "sub": sub, "type": qs[k]["type"], "gold": bool(t) if qs[k]["type"] == "noul" else str(t)}
        for name, fn in (("write", decide.gemma), ("read", decide.gemma_jp), ("labels", decide.gemma_probs)):
            try:
                a = fn(st, qs)["answers"][k]; v = decide.pick(a)
                row[name] = v if isinstance(v, bool) else str(v); row[name + "_conf"] = a["confidence"]
            except Exception as e: row[name] = None; row[name + "_err"] = repr(e)[:160]
        f.write(json.dumps(row) + "\n"); f.flush()
