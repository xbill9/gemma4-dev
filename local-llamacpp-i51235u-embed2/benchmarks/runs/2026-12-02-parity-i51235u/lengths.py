"""Find the input length where flash attention breaks EmbeddingGemma 2 on the Iris Xe (Vulkan).

usage: lengths.py <label> <port>   (llama-server --embeddings already running)
Embeds prefixes of the 6,898-token text (texts.TEXTS[5]) at growing token counts, twice each,
and after each one the 19-token query (texts.TEXTS[0]), to see whether a long input corrupts the
next request. Writes lengths-<label>.json. Compare two labels with lengths_cmp.py.
"""
import json, sys, time, urllib.request
import numpy as np
from texts import TEXTS

label, port = sys.argv[1], sys.argv[2]
URL = f"http://127.0.0.1:{port}"
LENGTHS = [512, 1024, 1536, 2048, 2560, 3072, 4096, 5120, 6144, 6898]


def post(path, body):
    req = urllib.request.Request(URL + path, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(req, timeout=600))


def memavail():
    for line in open("/proc/meminfo"):
        if line.startswith("MemAvailable"):
            return int(line.split()[1]) // 1024


toks = post("/tokenize", {"content": TEXTS[5], "add_special": False})["tokens"]
R0 = np.load("ref.npy")[0]
post("/v1/embeddings", {"input": "warm up"})
out = []
for L in LENGTHS:
    text = post("/detokenize", {"tokens": toks[: L - 1]})["content"]   # -1 leaves room for BOS
    n = len(post("/tokenize", {"content": text, "add_special": True})["tokens"])
    for rep in range(2):
        t = time.perf_counter()
        v = post("/v1/embeddings", {"input": text})["data"][0]["embedding"]
        s = time.perf_counter() - t
        q = np.array(post("/v1/embeddings", {"input": TEXTS[0]})["data"][0]["embedding"])
        q_err = 1 - float(q @ R0 / np.linalg.norm(q) / np.linalg.norm(R0))
        out.append({"L": L, "tokens": n, "rep": rep, "seconds": round(s, 3), "emb": v, "next_query_1mcos": q_err, "memavail_mib": memavail()})
        print(f"{label} L={L} tokens={n} rep={rep} {s:.3f}s next-query 1-cos {q_err:.1e} memavail {out[-1]['memavail_mib']}", flush=True)
json.dump(out, open(f"results/lengths-{label}.json", "w"))
