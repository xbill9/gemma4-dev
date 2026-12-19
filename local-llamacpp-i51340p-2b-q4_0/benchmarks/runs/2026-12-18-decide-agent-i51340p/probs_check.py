"""Label probabilities per ticket with the prompt cache on and off, to compare devices and cache paths.
usage: python3 probs_check.py OUT.json [cache|nocache]"""
import json, sys
sys.path.insert(0, "/home/xbill/decisions-api")
import decide
from tickets import QUESTIONS, TICKETS
cache = sys.argv[2] == "cache"
post = decide._http.post
def patched(url, json=None, **k):
    if url.endswith("/completion"): json = {**json, "cache_prompt": cache}
    return post(url, json=json, **k)
decide._http.post = patched
rows = []
for i in range(0, 48, 2):  # every second ticket
    r = decide.gemma_probs(TICKETS[i + 1][0], QUESTIONS)
    rows.append({"ticket": i + 1, "s": r["latency_s"], "evaluated": r["usage"]["evaluated_input_tokens"],
                 "p": {k: ([a["noul"]] if a["type"] == "noul" else list(a["probabilities"].values())) for k, a in r["answers"].items()}})
json.dump(rows, open(sys.argv[1], "w"))
