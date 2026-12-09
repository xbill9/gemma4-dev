"""E4B and EmbeddingGemma 2 on one 8 GB RTX 3050 OEM: what each costs the other.

    python3 share.py OUT_DIR > share.out

E4B copy of ../../../../local-llamacpp-3050oem-2b-q4_0/benchmarks/runs/2026-12-01-sharing-e2b-embed2-3050oem/
share.py, part A, with E4B as its rig serves it (-c 131072, f16 cache, per-layer table on the card, exact
Q4_0 drafter at 2 tokens) and EmbeddingGemma 2 at -b/-ub 2048 (E4B does not load beside it at 8192).

Part 0, E4B with no embedder loaded: memory, gen and read, 3 rounds each; gen replies kept.
Part A, both loaded throughout:
  gen     E4B generation: 6 short prompts, greedy, thinking off, 256 tokens, prompt cache off, 3 rounds
  read    E4B reading a 16,384-token prompt (first 16,384 tokens of the NVIDIA README), 3 rounds
  index   EmbeddingGemma 2 embedding the 126,976-token README prefix as 440-odd passages of >= 1,100
          characters, 32 per request, 3 rounds
  Each with the other model idle, then gen and read while the embedder indexes without pause, and index
  while E4B generates without pause. Gen replies with the embedder idle are compared with part 0's.
Same llama.cpp build as the E2B run (7182ef71e). Card at <= 45 C before each server start.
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


E2, E4, B12, EMB = (
    readenv(f"{G}/{r}/tpu.env")
    for r in (
        "local-llamacpp-3050oem-2b-q4_0",
        "local-llamacpp-3050oem-4b-q4_0",
        "local-llamacpp-3050oem-12b-q4_0",
        "local-llamacpp-3050oem-embed2",
    )
)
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


PROCS = []


def stop_all():
    # stop and reap every server this script started (an unreaped one stays in the process table as a zombie)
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
    for _ in range(600):
        if p.poll() is not None:
            return None
        try:
            urllib.request.urlopen(url + "/health", timeout=2)
            return p
        except Exception:
            time.sleep(1)
    p.kill()
    return None


def embed_cmd(ub):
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
        EMB["CONTEXT_SIZE"],
        "-b",
        str(ub),
        "-ub",
        str(ub),
        "--parallel",
        "1",
        "-t",
        "6",
    ]


def gen_cmd(env, ctx=None, kv=None):
    cmd = [
        BIN,
        "-m",
        env["MODEL_PATH"],
        "--host",
        "127.0.0.1",
        "--port",
        "8080",
        "-ngl",
        "99",
        "-c",
        str(ctx or env["CONTEXT_SIZE"]),
        "-ctk",
        kv or env["KV_CACHE_TYPE"],
        "-ctv",
        kv or env["KV_CACHE_TYPE"],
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
    if env.get("OVERRIDE_TENSORS"):
        cmd += ["-ot", env["OVERRIDE_TENSORS"]]
    return cmd + ["-md", env["SPEC_DRAFT_MODEL"], "--spec-type", "draft-mtp", "-ngld", "all", "--spec-draft-n-max", "2"]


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
    d = post(
        URL + "/v1/chat/completions",
        {
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0,
            "max_tokens": max_tokens,
            "cache_prompt": False,
            "chat_template_kwargs": {"enable_thinking": False},
        },
    )
    return d


def passages():
    ids = post(URL + "/tokenize", {"content": DOC})["tokens"]
    text = post(URL + "/detokenize", {"tokens": ids[:126976]})["content"]
    out, cur = [], ""
    for line in text.splitlines(keepends=True):
        cur += line
        if len(cur) >= 1100:
            out.append("title: none | text: " + cur)
            cur = ""
    return out + (["title: none | text: " + cur] if cur else []), post(URL + "/detokenize", {"tokens": ids[:16384]})[
        "content"
    ]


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


def background(fn, stop):
    n = 0
    while not stop.is_set():
        fn()
        n += 1
    return n


def with_load(load_fn, measure_fn):
    stop, count = threading.Event(), [0]

    def run():
        while not stop.is_set():
            load_fn()
            count[0] += 1

    th = threading.Thread(target=run, daemon=True)
    th.start()
    time.sleep(3)
    try:
        return measure_fn()
    finally:
        stop.set()
        th.join()


GEN = E4
LONGQ = "\n\nIn one sentence, what is this document about?"

# ── Part 0: E4B alone ──
stop_all()
g = launch(gen_cmd(GEN), URL, "0-e4b")
assert g, "part 0 server"
log({"part": "0", "what": "memory", "per_process_mib": per_process(), "card_used_mib": int(smi("gpu=memory.used"))})
ids = post(URL + "/tokenize", {"content": DOC})["tokens"]
long16 = post(URL + "/detokenize", {"tokens": ids[:16384]})["content"]
chat(PROMPTS[0])  # warm
alone = []
for r in range(3):
    tps, toks = gen_round()
    alone.append(REPLIES[-1])
    log({"part": "0", "what": "gen", "load": "no embedder", "round": r, "median_tps": tps, "tokens": toks})
    d = chat(long16 + LONGQ, 64)
    log({"part": "0", "what": "read", "load": "no embedder", "round": r,
         "prompt_n": d["usage"]["prompt_tokens"], "prompt_ms": d["timings"]["prompt_ms"]})
stop_all()

# ── Part A ──
e = launch(embed_cmd(2048), EURL, "A-embed2")
g = launch(gen_cmd(GEN), URL, "A-e4b")
assert e and g, "part A servers"
log({"part": "A", "what": "memory", "per_process_mib": per_process(), "card_used_mib": int(smi("gpu=memory.used"))})
ps, long16 = passages()
log({"part": "A", "what": "passages", "n": len(ps)})
index(ps)
chat(PROMPTS[0])  # warm both
idle = []
for r in range(3):
    tps, toks = gen_round()
    idle.append(REPLIES[-1])
    log({"part": "A", "what": "gen", "load": "alone", "round": r, "median_tps": tps, "tokens": toks})
    d = chat(long16 + "\n\nIn one sentence, what is this document about?", 64)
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
    d = with_load(lambda: index(ps), lambda: chat(long16 + "\n\nIn one sentence, what is this document about?", 64))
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
            "load": "E4B generating",
            "round": r,
            "seconds": with_load(lambda: chat(PROMPTS[r % 6]), lambda: index(ps)),
        }
    )
log(
    {
        "part": "A",
        "what": "memory-after",
        "per_process_mib": per_process(),
        "card_used_mib": int(smi("gpu=memory.used")),
    }
)

log({"part": "A", "what": "replies-vs-part0",
     "identical_by_round": [sum(a == b for a, b in zip(x, y)) for x, y in zip(alone, idle)], "of": len(PROMPTS),
     "repeat_within_part0": [sum(a == b for a, b in zip(alone[0], x)) for x in alone[1:]],
     "repeat_within_partA": [sum(a == b for a, b in zip(idle[0], x)) for x in idle[1:]]})
json.dump({"no_embedder": alone, "embedder_idle": idle}, open(os.path.join(OUT, "gen-replies.json"), "w"), indent=1)
stop_all()
log({"part": "end"})
