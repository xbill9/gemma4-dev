import json, sys, urllib.request, hashlib, statistics, math
P = ["Write a Python function that checks whether a number is prime, with a docstring and two doctests.",
     "I just moved to a new city and feel a bit lonely. Any advice?",
     "Write a short story about a lighthouse keeper who finds a message in a bottle.",
     "Explain how a refrigerator works to a ten-year-old.",
     "List the planets of the solar system with one fact about each.",
     "Summarize the causes of the French Revolution in one paragraph."]
def post(b):
    r = urllib.request.Request("http://127.0.0.1:8099/v1/chat/completions", json.dumps(b).encode(), {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(r, timeout=300))
post({"messages": [{"role": "user", "content": "Hello"}], "max_tokens": 16})
tps, shas = [], []
for p in P:
    v = []
    for _ in range(3):
        d = post({"messages": [{"role": "user", "content": p}], "max_tokens": 256, "temperature": 0, "cache_prompt": False})
        v.append(d["timings"]["predicted_per_second"])
    tps.append(statistics.median(v)); shas.append(hashlib.sha256(d["choices"][0]["message"]["content"].encode()).hexdigest()[:12])
print(json.dumps({"arm": sys.argv[1], "geo": round(math.exp(statistics.mean(map(math.log, tps))), 1), "shas": shas}))
