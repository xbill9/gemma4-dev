import json, statistics as st
L = {k: json.load(open(f"check-{k}.json")) for k in ("igpu-cache","igpu-nocache","cpu-cache","cpu-nocache")}
for k, r in L.items(): print(k, "median s", round(st.median(x["s"] for x in r), 2), "median tokens evaluated", st.median(x["evaluated"] for x in r))
def cmp(a, b):
    for q in ("dept", "wants_refund", "urgency"):
        d = [max(abs(u - v) for u, v in zip(x["p"][q], y["p"][q])) for x, y in zip(L[a], L[b])]
        pk = lambda p: p[0] >= .5 if len(p) == 1 else p.index(max(p))
        print(f"{a} vs {b} {q}: max |dp| {max(d):.3f} median {st.median(d):.3f} answers differ {sum(pk(x['p'][q]) != pk(y['p'][q]) for x, y in zip(L[a], L[b]))}/{len(d)}")
cmp("igpu-cache","igpu-nocache"); cmp("cpu-cache","cpu-nocache"); cmp("igpu-nocache","cpu-nocache"); cmp("igpu-cache","cpu-cache")
print("ticket 1 refund", {k: round(r[0]["p"]["wants_refund"][0], 3) for k, r in L.items()})
