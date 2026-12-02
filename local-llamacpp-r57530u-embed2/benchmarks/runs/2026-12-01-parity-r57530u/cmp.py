"""Compare llama-server /v1/embeddings against the sentence-transformers fp32 reference.

usage: IDX=0,1,... cmp.py <label> <port>   (server already running with --embeddings)
IDX picks a subset of texts.TEXTS by index; unset means all of them.
"""
import json
import os
import sys
import time
import urllib.request

import numpy as np
from texts import TEXTS

IDX = [int(i) for i in os.environ["IDX"].split(",")] if os.environ.get("IDX") else list(range(len(TEXTS)))
TEXTS = [TEXTS[i] for i in IDX]

label, port = sys.argv[1], sys.argv[2]
URL = f"http://127.0.0.1:{port}"


def post(path, body):
    req = urllib.request.Request(URL + path, data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(req, timeout=600))


R = np.load("ref.npy")[IDX]
ref_toks = np.load("ref_tokens.npy")[IDX].tolist()
toks = [len(post("/tokenize", {"content": x, "add_special": True})["tokens"]) for x in TEXTS]

post("/v1/embeddings", {"input": "warm up"})
V, secs = [], []
for x in TEXTS:
    t = time.perf_counter()
    d = post("/v1/embeddings", {"input": x})["data"][0]["embedding"]
    secs.append(time.perf_counter() - t)
    V.append(d)
V = np.array(V, dtype=np.float64)
np.save(f"{label}.npy", V)

cos = (V * R).sum(1) / np.linalg.norm(V, axis=1) / np.linalg.norm(R, axis=1)
one_m = 1 - cos
print(f"== {label}")
print("tokens llama.cpp:", toks)
print("tokens ST       :", ref_toks, "MATCH" if toks == ref_toks else "MISMATCH")
print("norms           :", np.round(np.linalg.norm(V, axis=1), 5).tolist())
print("1-cos vs ST     :", ["%.1e" % v for v in one_m])
print("max 1-cos       : %.2e   max|elem diff|: %.2e" % (one_m.max(), np.abs(V - R).max()))
# Retrieval sanity: same ranking as the reference for the queries?
print("q0.T4doc %.4f (ref %.4f)  q0.bread %.4f (ref %.4f)" % (V[0] @ V[1], R[0] @ R[1], V[0] @ V[2], R[0] @ R[2]))
sim, rsim = V @ V.T, R @ R.T
print("max |sim - ref sim| over all pairs: %.2e" % np.abs(sim - rsim).max())
print("per-text seconds:", [round(s, 3) for s in secs])
