"""Gemma 4 12B answering from retrieved passages, EmbeddingGemma 2 on the same RTX 3050 OEM.

    python3 rag.py OUT_DIR SETTING [SETTING ...]      (resumable: skips rows already in $RAG_OUT, default rag.jsonl)

12B copy of ../../../../local-llamacpp-3050oem-4b-q4_0/benchmarks/runs/2026-12-04-sharing-rag-e4b-embed2-3050oem/rag.py.
Changes, nothing else: the generator is the 12B (rig tpu.env: q4_0 cache) at the context, drafter setting and
embedding-server size that fit.py chose and wrote to pick.json; whole-document settings are not run (the
12B context beside the embedder is too small for them). Formerly: E4B does not load beside it at 8192 (../../../../local-llamacpp-3050oem-2b-q4_0/benchmarks/runs/
2026-12-01-sharing-e2b-embed2-3050oem, part C); passages here are under 400 tokens. RAG_NO_EMBED=1 starts
E4B alone, for whole-document (full-*) settings only, so its replies can be compared with the same
questions asked while EmbeddingGemma 2 is loaded. RAG_OUT names the results file.

The long-context study (../2026-11-25-longctx-e2b-3050oem) put the first DEPTH tokens of the NVIDIA driver
README in the prompt with facts spliced in, and asked for all of them. This run builds the very same
documents and facts (same seeds, same splice, same questions, same scorer, copied below) and gives the generator
only the passages a retriever picks. No E4B run of that study exists, so this run asks E4B the whole-document
questions too (full-DEPTH at every depth), and every retrieval trial pairs fact by fact with them.

Passages: the spliced document cut at line breaks into pieces of at least 1,100 characters, or 300 for a\nretriever name ending in s (e768s, bm25s).
Retrievers, one query per trial (the question itself):
  e768   EmbeddingGemma 2, 768-d, cosine; prefixes "task: search result | query: " / "title: none | text: "
  e128   the same vectors cut to their first 128 values and renormalised (Matryoshka)
  bm25   stdlib BM25 (k1 1.2, b 0.75, lowercase word tokens, no stemming or stopwords)
The top K passages go to the generator in document order. Settings are RETRIEVER-K[-think]:
  -think  Google's generation_config sampling (temperature 1.0, top_k 64, top_p 0.95, seed = trial),
          thinking on, max_tokens 16,384; otherwise greedy, thinking off, max_tokens 256 (as served)
  full-DEPTH  whole-document prompt at DEPTH tokens, as the 11-25 f16-draft arm
Both servers run at once on the card: the generator with the rig's serving flags (-c 131072, f16 cache, per-layer
table on the card, drafter at 2 tokens) on :8080, EmbeddingGemma 2 bf16 GGUF on :8081.
"""

import json, math, os, random, re, signal, subprocess, sys, time, urllib.request
from collections import Counter

OUT, SETTINGS = sys.argv[1], sys.argv[2:]
RIG = "/home/xbill/gemma4-dev/local-llamacpp-3050oem-12b-q4_0"
ERIG = "/home/xbill/gemma4-dev/local-llamacpp-3050oem-embed2"
URL, EURL = "http://127.0.0.1:8080", "http://127.0.0.1:8081"


def readenv(path):
    env = {}
    for line in open(path):
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, v = line.split("=", 1)
            env[k] = v.strip('"')
    return env


env, eenv = readenv(os.path.join(RIG, "tpu.env")), readenv(os.path.join(ERIG, "tpu.env"))
PICK = json.load(open(os.path.join(OUT, "pick.json")))
EMBED_UB, EMBED_CTX = str(PICK["embed_ub"]), str(PICK["embed_ctx"])
NO_EMBED = os.environ.get("RAG_NO_EMBED") == "1"
OUTNAME = os.environ.get("RAG_OUT", "rag.jsonl")
DOC = open("/usr/share/doc/NVIDIA_GLX-1.0/README.txt").read()
DEPTHS = json.loads(os.environ.get("RAG_DEPTHS", "null")) or [16384, 32768, 64000, 98304, 126976]
TRIALS, N = int(os.environ.get("RAG_TRIALS", 10)), 8
CHUNK_CHARS = {"": 1100, "s": 300}  # setting suffix -> passage size
QPRE, DPRE = "task: search result | query: ", "title: none | text: "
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


def post(url, body, timeout=7200):
    req = urllib.request.Request(url, json.dumps(body).encode(), {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(req, timeout=timeout))


def gpu():
    return subprocess.run(
        ["nvidia-smi", "--query-gpu=temperature.gpu,clocks.sm,memory.used,power.draw", "--format=csv,noheader"],
        capture_output=True,
        text=True,
    ).stdout.strip()


def launch(cmd, url, name):
    log = open(os.path.join(OUT, f"server-{name}.log"), "w")
    srv = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    for _ in range(600):
        if srv.poll() is not None:
            raise RuntimeError(f"server exited, see server-{name}.log")
        try:
            urllib.request.urlopen(url + "/health", timeout=2)
            return srv, log
        except Exception:
            time.sleep(1)
    raise RuntimeError(f"{name} server timeout")


def start():
    subprocess.run(["pkill", "-x", "llama-server"])
    while subprocess.run(["pgrep", "-x", "llama-server"], capture_output=True).returncode == 0:
        time.sleep(1)
    while int(gpu().split(",")[0]) > 45:
        time.sleep(5)
    e = None if NO_EMBED else launch(
        [
            eenv["LLAMA_SERVER_BIN"],
            "-m",
            eenv["MODEL_PATH"],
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
            EMBED_CTX,
            "-b",
            EMBED_UB,
            "-ub",
            EMBED_UB,
            "--parallel",
            "1",
            "-t",
            "6",
        ],
        EURL,
        "embed2",
    )
    g = launch(
        [
            env["LLAMA_SERVER_BIN"],
            "-m",
            env["MODEL_PATH"],
            "--host",
            "127.0.0.1",
            "--port",
            "8080",
            "-ngl",
            "99",
            "-c",
            str(PICK["ctx"]),
            "-ctk",
            env["KV_CACHE_TYPE"],
            "-ctv",
            env["KV_CACHE_TYPE"],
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
        + (["-md", env["SPEC_DRAFT_MODEL"], "--spec-type", "draft-mtp", "-ngld", "all", "--spec-draft-n-max", "2"]
           if PICK["draft"] else []),
        URL,
        "gen-noembed" if NO_EMBED else "gen",
    )
    mem = (
        subprocess.run(
            ["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader"],
            capture_output=True,
            text=True,
        )
        .stdout.strip()
        .replace("\n", "; ")
    )
    print(f"{time.strftime('%F %T')} servers up: {mem} | card {gpu()}", flush=True)
    return [x for x in (e, g) if x]


# ── copied from ../2026-11-25-longctx-e2b-3050oem/longctx.py (splice, build, score) ──
def splice(text, sentences, rng):
    k = len(sentences)
    cuts = sorted(rng.sample(range(1, k * 4), k))
    parts, prev = [], 0
    for i, s in enumerate(sentences):
        pos = len(text) * cuts[i] // (k * 4)
        nl = text.rfind("\n", prev, pos)
        pos = nl + 1 if nl > prev else pos
        parts += [text[prev:pos], s + "\n"]
        prev = pos
    return "".join(parts) + text[prev:]


def build(task, text, depth, trial):
    rng = random.Random(f"{task}-{depth}-{trial}")
    names = rng.sample(PROJECTS, N)
    if task == "recall":
        truth = {n: f"{rng.randrange(100000, 1000000)}" for n in names}
        sents = [f"The access code for project {n} is {truth[n]}." for n in names]
        q = (
            "List the access code of every project mentioned in the document above, as a JSON object "
            "mapping project name to code. Output only the JSON."
        )
    else:
        people, cities = rng.sample(PEOPLE, N), rng.sample(CITIES, N)
        truth = dict(zip(names, cities))
        sents = [f"Project {n} is led by {p}." for n, p in zip(names, people)] + [
            f"{p} works from the {c} office." for p, c in zip(people, cities)
        ]
        rng.shuffle(sents)
        q = (
            "Every project mentioned in the document above has a lead, and every lead works from one office. "
            "For each project, give the city of its lead's office, as a JSON object mapping project name to "
            "city. Output only the JSON."
        )
    return splice(text, sents, rng), sents, q, truth


def parse(task, reply):
    pat = (
        r'"?(?:[Pp]roject )?([A-Z][a-z]+)"?\s*:\s*"?(\d{6})'
        if task == "recall"
        else r'"(?:[Pp]roject )?([A-Z][a-z]+)"\s*:\s*"(?:the )?([A-Z][a-z]+)'
    )
    return dict(re.findall(pat, reply))


# ── end of copy ──


def chunks(text, size):
    out, cur = [], ""
    for line in text.splitlines(keepends=True):
        cur += line
        if len(cur) >= size:
            out.append(cur)
            cur = ""
    if cur:
        out.append(cur)
    return out


def embed(texts):
    vecs = []
    for i in range(0, len(texts), 32):
        d = post(EURL + "/v1/embeddings", {"input": texts[i : i + 32]})["data"]
        vecs += [x["embedding"] for x in sorted(d, key=lambda x: x["index"])]
    return vecs


def cos_rank(qv, dvs, dim):
    def unit(v):
        v = v[:dim]
        n = math.sqrt(sum(x * x for x in v))
        return [x / n for x in v]

    q = unit(qv)
    s = [sum(a * b for a, b in zip(q, unit(d))) for d in dvs]
    return sorted(range(len(s)), key=lambda i: -s[i])


WORD = re.compile(r"[a-z0-9]+")


def bm25_rank(q, docs, k1=1.2, b=0.75):
    toks = [WORD.findall(d.lower()) for d in docs]
    avg = sum(map(len, toks)) / len(toks)
    df = Counter(w for t in toks for w in set(t))
    qt = WORD.findall(q.lower())
    s = []
    for t in toks:
        tf, sc = Counter(t), 0.0
        for w in qt:
            if tf[w]:
                idf = math.log(1 + (len(docs) - df[w] + 0.5) / (df[w] + 0.5))
                sc += idf * tf[w] * (k1 + 1) / (tf[w] + k1 * (1 - b + b * len(t) / avg))
        s.append(sc)
    return sorted(range(len(s)), key=lambda i: -s[i])


def parse_setting(s):
    if s.startswith("full-"):
        return "full", int(s.split("-")[1]), False
    p = s.split("-")
    return p[0], int(p[1]), len(p) > 2 and p[2] == "think"


if NO_EMBED:
    assert all(s.startswith("full-") for s in SETTINGS), "RAG_NO_EMBED=1 is for whole-document settings only"
path = os.path.join(OUT, OUTNAME)
done = set()
if os.path.exists(path):
    for line in open(path):
        r = json.loads(line)
        done.add((r["setting"], r["task"], r["depth"], r["trial"]))
out, dlog = open(path, "a"), open(os.path.join(OUT, "index.jsonl" if not NO_EMBED else "index-noembed.jsonl"), "a")
todo = [
    (t, d, i)
    for d in DEPTHS
    for t in ("recall", "link")
    for i in range(TRIALS)
    if any((s, t, d, i) not in done for s in SETTINGS if not s.startswith("full-") or parse_setting(s)[1] == d)
]
if not todo:
    print("all done", flush=True)
    sys.exit(0)
srvs = start()
ids = post(URL + "/tokenize", {"content": DOC})["tokens"]
texts = {}
for task, depth, trial in todo:
    if depth not in texts:
        texts[depth] = post(URL + "/detokenize", {"tokens": ids[:depth]})["content"]
    doc, sents, q, truth = build(task, texts[depth], depth, trial)
    need = {parse_setting(x)[0][-1] == "s" and "s" or "" for x in SETTINGS if not x.startswith("full-")}
    idx = {}  # size key -> (passages, vectors, holds, seconds)
    for key in sorted(need):
        ch = chunks(doc, CHUNK_CHARS[key])
        t0 = time.time()
        dv = embed([DPRE + c for c in ch])
        qv = embed([QPRE + q])[0]
        sec = time.time() - t0
        holds = [[j for j, c in enumerate(ch) if x in c] for x in sents]  # passage holding each fact sentence
        idx[key] = (ch, dv, qv, holds, sec)
        dlog.write(json.dumps({"task": task, "depth": depth, "trial": trial, "size": CHUNK_CHARS[key],
                               "passages": len(ch), "chars": len(doc), "embed_s": round(sec, 3),
                               "gpu": gpu()}) + "\n")
        dlog.flush()
    ranks = {}
    for s in SETTINGS:
        if (s, task, depth, trial) in done:
            continue
        kind, k, think = parse_setting(s)
        if kind == "full" and k != depth:
            continue
        key = "s" if kind.endswith("s") else ""
        base = kind.rstrip("s")
        if kind == "full":
            picked, content = None, "Here is a document:\n\n" + doc + "\n\n" + q
            ch, holds, t_index = [], [[]] * len(sents), None
        else:
            ch, dv, qv, holds, t_index = idx[key]
            if kind not in ranks:
                ranks[kind] = (
                    cos_rank(qv, dv, 768)
                    if base == "e768"
                    else cos_rank(qv, dv, 128)
                    if base == "e128"
                    else bm25_rank(q, ch)
                )
            picked = sorted(ranks[kind][:k])
            content = "Here are excerpts from a document:\n\n" + "\n...\n".join(ch[j] for j in picked) + "\n\n" + q
        body = {
            "messages": [{"role": "user", "content": content}],
            "cache_prompt": False,
            "max_tokens": 16384 if think else 256,
            "chat_template_kwargs": {"enable_thinking": think},
        }
        body.update({"temperature": 1.0, "top_k": 64, "top_p": 0.95, "seed": trial} if think else {"temperature": 0})
        t1 = time.time()
        d = post(URL + "/v1/chat/completions", body)
        msg = d["choices"][0]["message"]
        reply = msg.get("content") or ""
        got = parse(task, reply)
        hit = [None if picked is None else any(j in picked for j in h) for h in holds]
        tm = d["timings"]
        rec = {
            "setting": s,
            "task": task,
            "depth": depth,
            "trial": trial,
            "right": sum(got.get(n) == v for n, v in truth.items()),
            "of": N,
            "per_fact": {n: got.get(n) == v for n, v in truth.items()},
            "facts_retrieved": None if picked is None else sum(hit),
            "fact_sentences": len(sents),
            "retrieved_by_fact": hit,
            "picked": picked,
            "passages": len(ch),
            "index_s": None if t_index is None else round(t_index, 3),
            "prompt_n": d["usage"]["prompt_tokens"],
            "completion_n": d["usage"]["completion_tokens"],
            "finish": d["choices"][0]["finish_reason"],
            "prompt_ms": tm["prompt_ms"],
            "decode_tps": tm["predicted_per_second"],
            "wall_s": round(time.time() - t1, 2),
            "reply": reply,
            "reasoning_chars": len(msg.get("reasoning_content") or ""),
            "gpu": gpu(),
        }
        out.write(json.dumps(rec) + "\n")
        out.flush()
        print(
            f"{time.strftime('%T')} {s} {task} {depth} t{trial}: {rec['right']}/8 "
            f"retrieved {rec['facts_retrieved']}/{len(sents)} prompt {rec['prompt_n']} tok "
            f"{rec['wall_s']}s",
            flush=True,
        )
for p, lg in srvs:
    p.send_signal(signal.SIGTERM)
    p.wait()
    lg.close()
