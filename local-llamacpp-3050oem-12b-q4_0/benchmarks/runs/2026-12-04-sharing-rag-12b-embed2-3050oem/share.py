"""The 12B and EmbeddingGemma 2 on one 8 GB RTX 3050 OEM: what fits, whether it holds, what each costs the other.

    python3 share.py OUT_DIR > share.out          (writes share.jsonl, pick.json, gen-replies.json)

Sibling of ../../../../local-llamacpp-3050oem-4b-q4_0/benchmarks/runs/2026-12-04-sharing-rag-e4b-embed2-3050oem/share.py.
The 12B (exact Q4_0, q4_0 cache as its rig serves) is started after EmbeddingGemma 2 in each case.

Part F, fit. Two embedding servers: "ub2048" (-c 8192 -b/-ub 2048, as beside E4B) and "small" (-c 2048 -b/-ub 512;
retrieval passages are under 400 tokens). 12B contexts with the drafter (2 tokens) 16384, 24576, 32768 and without
it 32768, 65536, 131072, each group stopping at its first failure. For each that loads: memory, then a prompt filling
the context (README prefix to ctx - 600 tokens, 32-token reply), memory after, then one embedding batch of 32
passages. A case passes only when the filled prompt and the embeddings both answer.
Pick (pick.json): the largest passing context with the drafter, ub2048 on a tie; if none passes with the drafter,
the largest without it.
Part 0, 12B alone on the card at the pick: memory, gen (6 prompts, greedy, thinking off, 256 tokens, prompt cache off)
and read (8,192-token README prefix), 3 rounds each.
Part A, both at the pick: gen, read and index (440-odd passages of >= 1,100 characters) with the other idle, then gen
and read while the embedder indexes without pause and index while the 12B generates without pause, 3 rounds; chat
replies compared with part 0's.
Part S, stress: 10 minutes of the embedder indexing without pause while the 12B answers retrieval-sized prompts
(about 3,400 tokens of README plus a question, 256 tokens) without pause; requests, errors, card memory per request.
Same llama.cpp build as both rigs (7182ef71e). Card at <= 45 C before each server start.
"""

import json, os, signal, statistics, subprocess, sys, threading, time, urllib.request

OUT = sys.argv[1]
BIN = "/home/xbill/llama.cpp/build/bin/llama-server"
G = "/home/xbill/gemma4-dev"


def readenv(path):
    env = {}
    for line in open(path):
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, v = line.split("=", 1)
            env[k] = v.strip('"')
    return env


B12 = readenv(f"{G}/local-llamacpp-3050oem-12b-q4_0/tpu.env")
EMB = readenv(f"{G}/local-llamacpp-3050oem-embed2/tpu.env")
URL, EURL = "http://127.0.0.1:8080", "http://127.0.0.1:8081"
DOC = open("/usr/share/doc/NVIDIA_GLX-1.0/README.txt").read()
PROMPTS = [
    "Write a Python function that merges two sorted lists into one sorted list.",
    "Explain how a refrigerator keeps food cold, for a ten-year-old.",
    "Write a short story about a lighthouse keeper who finds a message in a bottle.",
    "Summarise the causes of the French Revolution in five bullet points.",
    "Write a SQL query that returns the ten customers with the highest total order value.",
    "Give me a three-day itinerary for a first visit to Kyoto.",
]
EMBEDS = {"ub2048": (8192, 2048), "small": (2048, 512)}
res = open(os.path.join(OUT, "share.jsonl"), "a")


def log(rec):
    rec["t"] = time.strftime("%F %T")
    res.write(json.dumps(rec) + "\n")
    res.flush()
    print(json.dumps(rec), flush=True)


def post(url, body, timeout=3600):
    req = urllib.request.Request(url, json.dumps(body).encode(), {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(req, timeout=timeout))


def smi(q):
    return subprocess.run(
        ["nvidia-smi", f"--query-{q}", "--format=csv,noheader,nounits"], capture_output=True, text=True
    ).stdout.strip()


def card():
    return int(smi("gpu=memory.used"))


PROCS = []


def stop_all():
    for p in PROCS:
        if p.poll() is None:
            p.send_signal(signal.SIGTERM)
        p.wait()
    PROCS.clear()
    subprocess.run(["pkill", "-x", "llama-server"])
    while subprocess.run(["pgrep", "-r", "R,S,D", "-x", "llama-server"], capture_output=True).returncode == 0:
        time.sleep(1)
    while int(smi("gpu=temperature.gpu")) > 45:
        time.sleep(5)


def launch(cmd, url, name):
    lg = open(os.path.join(OUT, f"server-{name}.log"), "w")
    p = subprocess.Popen(cmd, stdout=lg, stderr=subprocess.STDOUT, start_new_session=True)
    PROCS.append(p)
    for _ in range(900):
        if p.poll() is not None:
            return None
        try:
            urllib.request.urlopen(url + "/health", timeout=2)
            return p
        except Exception:
            time.sleep(1)
    p.kill()
    return None


def embed_cmd(name):
    ctx, ub = EMBEDS[name]
    return [
        BIN,
        "-m",
        EMB["MODEL_PATH"],
        "--host",
        "127.0.0.1",
        "--port",
        "8081",
        "--embeddings",
        "--pooling",
        "mean",
        "-ngl",
        "99",
        "-c",
        str(ctx),
        "-b",
        str(ub),
        "-ub",
        str(ub),
        "--parallel",
        "1",
        "-t",
        "6",
    ]


def gen_cmd(ctx, draft):
    cmd = [
        BIN,
        "-m",
        B12["MODEL_PATH"],
        "--host",
        "127.0.0.1",
        "--port",
        "8080",
        "-ngl",
        "99",
        "-c",
        str(ctx),
        "-ctk",
        B12["KV_CACHE_TYPE"],
        "-ctv",
        B12["KV_CACHE_TYPE"],
        "-fa",
        "1",
        "-t",
        "6",
        "-tb",
        "12",
        "--parallel",
        "1",
        "--reasoning",
        "off",
        "--metrics",
    ]
    if draft:
        cmd += ["-md", B12["SPEC_DRAFT_MODEL"], "--spec-type", "draft-mtp", "-ngld", "all", "--spec-draft-n-max", "2"]
    return cmd


def per_process():
    names = {}
    for p in subprocess.run(["pgrep", "-x", "llama-server"], capture_output=True, text=True).stdout.split():
        a = open(f"/proc/{p}/cmdline").read().split("\0")
        names[p] = os.path.basename(a[a.index("-m") + 1])
    out = {}
    for line in smi("compute-apps=pid,used_memory").splitlines():
        pid, mem = [x.strip() for x in line.split(",")]
        out[names.get(pid, pid)] = int(mem)
    return out


def chat(prompt, max_tokens=256):
    return post(
        URL + "/v1/chat/completions",
        {
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0,
            "max_tokens": max_tokens,
            "cache_prompt": False,
            "chat_template_kwargs": {"enable_thinking": False},
        },
    )


def prefix(ids, n):
    return post(URL + "/detokenize", {"tokens": ids[:n]})["content"]


def passages(ids):
    text, out, cur = prefix(ids, 126976), [], ""
    for line in text.splitlines(keepends=True):
        cur += line
        if len(cur) >= 1100:
            out.append("title: none | text: " + cur)
            cur = ""
    return out + (["title: none | text: " + cur] if cur else [])


def index(ps):
    t0 = time.time()
    for i in range(0, len(ps), 32):
        post(EURL + "/v1/embeddings", {"input": ps[i : i + 32]})
    return time.time() - t0


REPLIES = []


def gen_round():
    tps, toks, texts = [], 0, []
    for p in PROMPTS:
        d = chat(p)
        tps.append(d["timings"]["predicted_per_second"])
        toks += d["usage"]["completion_tokens"]
        texts.append(d["choices"][0]["message"].get("content") or "")
    REPLIES.append(texts)
    return statistics.median(tps), toks


def with_load(load_fn, measure_fn):
    stop = threading.Event()

    def run():
        while not stop.is_set():
            load_fn()

    th = threading.Thread(target=run, daemon=True)
    th.start()
    time.sleep(3)
    try:
        return measure_fn()
    finally:
        stop.set()
        th.join()


QUESTION = "\n\nIn one sentence, what is this document about?"

# ── Part F: fit ──
cases = []
for ename in ("ub2048", "small"):
    for draft, ctxs in ((True, (16384, 24576, 32768)), (False, (32768, 65536, 131072))):
        for ctx in ctxs:
            stop_all()
            e = launch(embed_cmd(ename), EURL, "F-embed2")
            g = launch(gen_cmd(ctx, draft), URL, "F-gen") if e else None
            rec = {"part": "F", "embed": ename, "ctx": ctx, "draft": draft, "loaded": bool(e and g)}
            if e and g:
                rec["per_process_mib"], rec["card_loaded_mib"] = per_process(), card()
                try:
                    ids = post(URL + "/tokenize", {"content": DOC})["tokens"]
                    t0 = time.time()
                    d = chat(prefix(ids, ctx - 600) + QUESTION, 32)
                    rec.update(
                        fill_prompt_n=d["usage"]["prompt_tokens"],
                        fill_s=round(time.time() - t0, 1),
                        card_filled_mib=card(),
                    )
                    ps = passages(ids)[:32]
                    rec["embed_ok"] = len(post(EURL + "/v1/embeddings", {"input": ps})["data"]) == 32
                    rec["card_after_embed_mib"] = card()
                except Exception as x:
                    rec["error"] = repr(x)[:300]
                rec["passed"] = "error" not in rec and rec.get("embed_ok") is True
            else:
                tail = open(os.path.join(OUT, "server-F-gen.log" if e else "server-F-embed2.log")).read().splitlines()
                rec["log_tail"] = [l for l in tail[-8:] if l.strip()]
                rec["passed"] = False
            log(rec)
            cases.append(rec)
            for n in ("F-embed2", "F-gen"):
                f = os.path.join(OUT, f"server-{n}.log")
                if os.path.exists(f):
                    os.replace(f, os.path.join(OUT, f"server-{n}-{ename}-{ctx}-{'draft' if draft else 'nodraft'}.log"))
            if not rec["passed"]:
                break
stop_all()
ok = [c for c in cases if c["passed"]]
best = sorted([c for c in ok if c["draft"]] or ok, key=lambda c: (c["ctx"], c["embed"] == "ub2048"))
if not best:
    log({"part": "F", "pick": None, "note": "nothing passed"})
    sys.exit(1)
b = best[-1]
pick = {
    "ctx": b["ctx"],
    "draft": b["draft"],
    "embed": b["embed"],
    "embed_ctx": EMBEDS[b["embed"]][0],
    "embed_ub": EMBEDS[b["embed"]][1],
}
json.dump(pick, open(os.path.join(OUT, "pick.json"), "w"))
log({"part": "F", "pick": pick})

# ── Part 0: the 12B alone ──
g = launch(gen_cmd(pick["ctx"], pick["draft"]), URL, "0-12b")
assert g, "part 0 server"
log({"part": "0", "what": "memory", "per_process_mib": per_process(), "card_used_mib": card()})
ids = post(URL + "/tokenize", {"content": DOC})["tokens"]
long8 = prefix(ids, 8192)
chat(PROMPTS[0])
alone = []
for r in range(3):
    tps, toks = gen_round()
    alone.append(REPLIES[-1])
    log({"part": "0", "what": "gen", "load": "no embedder", "round": r, "median_tps": tps, "tokens": toks})
    d = chat(long8 + QUESTION, 64)
    log(
        {
            "part": "0",
            "what": "read",
            "load": "no embedder",
            "round": r,
            "prompt_n": d["usage"]["prompt_tokens"],
            "prompt_ms": d["timings"]["prompt_ms"],
        }
    )
stop_all()

# ── Part A: both ──
e = launch(embed_cmd(pick["embed"]), EURL, "A-embed2")
g = launch(gen_cmd(pick["ctx"], pick["draft"]), URL, "A-12b")
assert e and g, "part A servers"
log({"part": "A", "what": "memory", "per_process_mib": per_process(), "card_used_mib": card()})
ps = passages(ids)
log({"part": "A", "what": "passages", "n": len(ps)})
index(ps)
chat(PROMPTS[0])
idle = []
for r in range(3):
    tps, toks = gen_round()
    idle.append(REPLIES[-1])
    log({"part": "A", "what": "gen", "load": "alone", "round": r, "median_tps": tps, "tokens": toks})
    d = chat(long8 + QUESTION, 64)
    log(
        {
            "part": "A",
            "what": "read",
            "load": "alone",
            "round": r,
            "prompt_n": d["usage"]["prompt_tokens"],
            "prompt_ms": d["timings"]["prompt_ms"],
        }
    )
    log({"part": "A", "what": "index", "load": "alone", "round": r, "seconds": index(ps)})
for r in range(3):
    tps, toks = with_load(lambda: index(ps), gen_round)
    log({"part": "A", "what": "gen", "load": "embedder indexing", "round": r, "median_tps": tps, "tokens": toks})
    d = with_load(lambda: index(ps), lambda: chat(long8 + QUESTION, 64))
    log(
        {
            "part": "A",
            "what": "read",
            "load": "embedder indexing",
            "round": r,
            "prompt_n": d["usage"]["prompt_tokens"],
            "prompt_ms": d["timings"]["prompt_ms"],
        }
    )
    log(
        {
            "part": "A",
            "what": "index",
            "load": "12B generating",
            "round": r,
            "seconds": with_load(lambda: chat(PROMPTS[r % 6]), lambda: index(ps)),
        }
    )
log({"part": "A", "what": "memory-after", "per_process_mib": per_process(), "card_used_mib": card()})
log(
    {
        "part": "A",
        "what": "replies-vs-part0",
        "identical_by_round": [sum(a == b for a, b in zip(x, y)) for x, y in zip(alone, idle)],
        "of": len(PROMPTS),
        "repeat_within_part0": [sum(a == b for a, b in zip(alone[0], x)) for x in alone[1:]],
        "repeat_within_partA": [sum(a == b for a, b in zip(idle[0], x)) for x in idle[1:]],
    }
)
json.dump({"no_embedder": alone, "embedder_idle": idle}, open(os.path.join(OUT, "gen-replies.json"), "w"), indent=1)

# ── Part S: stress ──
stop, errs, n_idx = threading.Event(), {"embed": 0}, [0]


def indexer():
    while not stop.is_set():
        try:
            index(ps)
            n_idx[0] += 1
        except Exception:
            errs["embed"] += 1
            time.sleep(1)


th = threading.Thread(target=indexer, daemon=True)
th.start()
n, gen_err, mems, t_end, k = 0, 0, [], time.time() + 600, 0
while time.time() < t_end:
    start = (k * 997) % (len(ids) - 3400)
    k += 1
    try:
        chat(prefix(ids[start:], 3400) + "\n\nList three settings this excerpt describes.", 256)
        n += 1
    except Exception:
        gen_err += 1
        time.sleep(1)
    mems.append(card())
stop.set()
th.join()
alive = [p.poll() is None for p in PROCS]
log(
    {
        "part": "S",
        "seconds": 600,
        "gen_requests": n,
        "gen_errors": gen_err,
        "index_passes": n_idx[0],
        "embed_errors": errs["embed"],
        "card_mib_min": min(mems),
        "card_mib_max": max(mems),
        "servers_alive": alive,
    }
)
stop_all()
log({"part": "end"})
