# Same three ~2k-token real-text prompts, each with a planted code, through both builds' servers (no prompt cache)
import json,time,urllib.request,subprocess,os,sys,statistics as S
H=os.path.expanduser("~"); M=H+"/models/gemma-4-E2B-it-qat-q4_0-exact-v2/gemma-4-E2B-it-q4_0-exact.gguf"; P=18091
txt=open(H+"/gemma4-dev/NAMING.md").read()
codes=["QX-4471","LM-9052","TR-3386"]; prompts=[]
for i,c in enumerate(codes):
    s=txt[i*7000:(i+1)*7000]; k=[1500,3500,5500][i]
    prompts.append(s[:k]+f"\nThe maintenance code is {c}.\n"+s[k:]+"\n\nWhat is the maintenance code? Reply with the code only.")
res={}
for tag,d in (("old","7182ef7"),("new","18e1bd7")):
    p=subprocess.Popen([f"{H}/llama.cpp-{d}/build-vulkan/bin/llama-server","-m",M,"-ngl","99","-fa","off","-c","4096","-np","1","--host","127.0.0.1","--port",str(P),"--jinja"],stdout=open(f"server-long-{tag}.log","w"),stderr=subprocess.STDOUT)
    try:
        t=time.time()
        while True:
            if p.poll() is not None: sys.exit(tag+" server exited")
            try: urllib.request.urlopen(f"http://127.0.0.1:{P}/health",timeout=2); break
            except Exception:
                if time.time()-t>120: sys.exit("timeout")
                time.sleep(.5)
        rows=[]
        for i,q in enumerate(["Say hello."]+prompts):
            b={"messages":[{"role":"user","content":q}],"temperature":0,"max_tokens":20,"cache_prompt":False,"chat_template_kwargs":{"enable_thinking":False}}
            r=json.load(urllib.request.urlopen(urllib.request.Request(f"http://127.0.0.1:{P}/v1/chat/completions",json.dumps(b).encode(),{"Content-Type":"application/json"}),timeout=200))
            if i==0: continue
            g=r["timings"]; a=r["choices"][0]["message"]["content"].strip()
            rows.append(dict(answer=a,right=a==codes[i-1],tokens=g["prompt_n"],seconds=g["prompt_ms"]/1000,tps=g["prompt_per_second"])); print(tag,rows[-1],flush=True)
        res[tag]=rows
    finally: p.terminate(); p.wait()
json.dump(res,open("longprompt.json","w"),indent=1)
print("median tok/s",{k:round(S.median(r["tps"] for r in v),1) for k,v in res.items()},"speedup",round(S.median(n["tps"]/o["tps"] for n,o in zip(res["new"],res["old"])),2))
