import json,statistics as S
def g(n,p,t=None): return [x for r in json.load(open(n+".json")) if bool(r["n_prompt"])==p and (t is None or r["n_threads"]==t) for x in r["samples_ts"]]
for nm,p in(("prompt",True),("reply",False)):
    o=S.mean(g("igpu-old-1",p)+g("igpu-old-2",p)); n=S.mean(g("igpu-new-1",p)+g("igpu-new-2",p))
    co,cn=S.mean(g("cpu-old",p,8)),S.mean(g("cpu-new",p,8))
    print(f"{nm}: igpu old {o:.1f} new {n:.1f} ({n/o:.2f}x); cpu t8 old {co:.1f} new {cn:.1f} ({cn/co:.2f}x); new igpu/cpu {n/cn:.2f}x")
