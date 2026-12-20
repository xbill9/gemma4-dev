"""E2B exact Q4_0 on the i5-1340P Iris Xe (Vulkan, 18e1bd7), no drafter vs exact Q4_0 drafter at 1-3 tokens.
Six prompts of 2026-12-01-drafter-r57530u, greedy, 96 tokens, cache off; arms in mirrored order so drift cancels."""
import json,os,subprocess,sys,time,hashlib,math,statistics as S,urllib.request
H=os.path.expanduser("~"); T=H+"/models/gemma-4-E2B-it-qat-q4_0-exact-v2/gemma-4-E2B-it-q4_0-exact.gguf"
D=H+"/models/gemma-4-E2B-it-qat-assistant-q4_0-exact/gemma-4-E2B-it-qat-assistant-q4_0-exact.gguf"; P=18092
PROMPTS={"code":"Write a Python function that checks whether a number is prime, with a docstring and two doctests.",
"chat":"I just moved to a new city and feel a bit lonely. Any advice?",
"story":"Write a short story about a lighthouse keeper who finds a message in a bottle.",
"explain":"Explain how a refrigerator works to a ten-year-old.",
"facts":"List the planets of the solar system with one fact about each.",
"summary":"Summarize the causes of the French Revolution in one paragraph."}
def post(q,n):
    b={"messages":[{"role":"user","content":q}],"max_tokens":n,"temperature":0,"cache_prompt":False,"chat_template_kwargs":{"enable_thinking":False}}
    return json.load(urllib.request.urlopen(urllib.request.Request(f"http://127.0.0.1:{P}/v1/chat/completions",json.dumps(b).encode(),{"Content-Type":"application/json"}),timeout=200))
rows=[]
for k,n in enumerate([0,1,2,3,3,2,1,0]):
    c=[H+"/llama.cpp-18e1bd7/build-vulkan/bin/llama-server","-m",T,"-ngl","99","-fa","off","-c","4096","-np","1","-t","4","--host","127.0.0.1","--port",str(P),"--jinja"]
    if n: c+=["-md",D,"--spec-type","draft-mtp","-ngld","all","--spec-draft-n-max",str(n)]
    p=subprocess.Popen(c,stdout=open(f"server-{k}-n{n}.log","w"),stderr=subprocess.STDOUT)
    try:
        t=time.time()
        while True:
            if p.poll() is not None: sys.exit(f"n{n} server exited, see server-{k}-n{n}.log")
            try: urllib.request.urlopen(f"http://127.0.0.1:{P}/health",timeout=2); break
            except Exception:
                if time.time()-t>120: sys.exit("timeout")
                time.sleep(.5)
        post("Hello",16)
        for name,q in PROMPTS.items():
            r=post(q,96); g=r["timings"]; x=r["choices"][0]["message"]["content"]
            rows.append(dict(pas=k,n=n,prompt=name,tps=g["predicted_per_second"],tokens=g["predicted_n"],drafted=g.get("draft_n",0),accepted=g.get("draft_n_accepted",0),sha=hashlib.sha256(x.encode()).hexdigest()[:12],text=x))
    finally: p.terminate(); p.wait()
    print(f"pass {k} n{n}",[round(r["tps"],1) for r in rows if r["pas"]==k],flush=True)
open("results.jsonl","w").write("".join(json.dumps(r)+"\n" for r in rows))
gm=lambda v: math.exp(S.mean(map(math.log,v)))
m=lambda n,q:S.mean(r["tps"] for r in rows if r["n"]==n and r["prompt"]==q)
print("pass geomeans",[(r0,round(gm([r["tps"] for r in rows if r["pas"]==k]),2)) for k,r0 in enumerate([0,1,2,3,3,2,1,0])])
for n in range(4):
    d=sum(r["drafted"] for r in rows if r["n"]==n); a=sum(r["accepted"] for r in rows if r["n"]==n)
    same=sum(r["sha"]==next(b["sha"] for b in rows if b["n"]==0 and b["prompt"]==r["prompt"]) for r in rows if r["n"]==n)
    print(f"n{n}: {gm([m(n,q) for q in PROMPTS]):.2f} tok/s, {gm([m(n,q)/m(0,q) for q in PROMPTS]):.2f}x, accepted {a}/{d}"+(f" ({a/d:.2f})" if d else "")+f", same text as no drafter {same}/12 |",{q:round(m(n,q)/m(0,q),2) for q in PROMPTS})
