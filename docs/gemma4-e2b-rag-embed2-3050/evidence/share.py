"""Two models on one 8 GB RTX 3050 OEM: EmbeddingGemma 2 beside a Gemma 4 generator.

    python3 share.py OUT_DIR > share.out

Part A, E2B as served + EmbeddingGemma 2 (-ub 8192), both loaded throughout:
  gen     E2B generation: 6 short prompts, greedy, thinking off, 256 tokens, prompt cache off, 3 rounds
  read    E2B reading a 16,384-token prompt (first 16,384 tokens of the NVIDIA README), 3 rounds
  index   EmbeddingGemma 2 embedding the 126,976-token README prefix as 440-odd passages of >= 1,100
          characters, 32 per request, 3 rounds
  Each alone, then gen and read while the embedder indexes without pause, and index while E2B generates
  without pause.
Part B, EmbeddingGemma 2 at -ub 2048 (passages here are under 400 tokens): memory and index time alone.
Part C, what fits beside EmbeddingGemma 2 (loaded first): E4B as served, the 12B as served, and the 12B at
  smaller contexts. Each: did it load, memory per process, one chat reply, one embedding.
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


def gen_round():
    tps, toks = [], 0
    for p in PROMPTS:
        d = chat(p)
        tps.append(d["timings"]["predicted_per_second"])
        toks += d["usage"]["completion_tokens"]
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


# ── Part A ──
stop_all()
e = launch(embed_cmd(8192), EURL, "A-embed2")
g = launch(gen_cmd(E2), URL, "A-e2b")
assert e and g, "part A servers"
log({"part": "A", "what": "memory", "per_process_mib": per_process(), "card_used_mib": int(smi("gpu=memory.used"))})
ps, long16 = passages()
log({"part": "A", "what": "passages", "n": len(ps)})
index(ps)
chat(PROMPTS[0])  # warm both
for r in range(3):
    tps, toks = gen_round()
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
            "load": "E2B generating",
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

# ── Part B ──
e.send_signal(signal.SIGTERM)
e.wait()
e = launch(embed_cmd(2048), EURL, "B-embed2-ub2048")
assert e
index(ps)
log({"part": "B", "what": "memory", "ub": 2048, "per_process_mib": per_process()})
for r in range(3):
    log({"part": "B", "what": "index", "ub": 2048, "round": r, "seconds": index(ps)})
stop_all()

# ── Part C ──
fits = [
    ("E4B as served", E4, None, None, 8192),
    ("E4B as served", E4, None, None, 2048),
    ("12B as served", B12, None, None, 2048),
    ("12B", B12, 32768, None, 2048),
    ("12B", B12, 16384, None, 2048),
    ("12B", B12, 16384, None, 8192),
]
for label, env, ctx, kv, ub in fits:
    stop_all()
    e = launch(embed_cmd(ub), EURL, "C-embed2")
    g = launch(gen_cmd(env, ctx, kv), URL, "C-gen")
    rec = {
        "part": "C",
        "generator": label,
        "model": os.path.basename(env["MODEL_PATH"]),
        "ctx": ctx or int(env["CONTEXT_SIZE"]),
        "kv": kv or env["KV_CACHE_TYPE"],
        "embed_ub": ub,
        "loaded": bool(e and g),
    }
    if e and g:
        rec["per_process_mib"] = per_process()
        rec["card_used_mib"] = int(smi("gpu=memory.used"))
        try:
            d = chat(PROMPTS[0])
            rec["gen_tps"] = d["timings"]["predicted_per_second"]
            rec["embed_ok"] = len(post(EURL + "/v1/embeddings", {"input": [ps[0]]})["data"][0]["embedding"]) == 768
        except Exception as x:
            rec["error"] = repr(x)
    else:
        tail = open(os.path.join(OUT, "server-C-gen.log")).read().splitlines()[-6:]
        rec["gen_log_tail"] = [l for l in tail if l.strip()]
    log(rec)
    # keep the failing server logs per case
    for n in ("C-embed2", "C-gen"):
        os.replace(
            os.path.join(OUT, f"server-{n}.log"),
            os.path.join(OUT, f"server-{n}-{label.replace(' ', '_')}-{ctx or 'served'}-ub{ub}.log"),
        )
stop_all()
log({"part": "end"})
