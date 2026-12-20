"""Three ~2k-token prompts with a planted code, through llama-server, cache off.
Arms in mirrored order: GPU new, CPU new (8 threads), GPU old, GPU old, CPU new, GPU new."""
import json,time,urllib.request,subprocess,os,sys,statistics as S
H=os.path.expanduser("~"); M=H+"/models/gemma-4-E2B-it-qat-q4_0-exact-v2/gemma-4-E2B-it-q4_0-exact.gguf"; P=18093
txt=open(H+"/gemma4-dev/NAMING.md").read(); codes=["QX-4471","LM-9052","TR-3386"]; prompts=[]
for i,c in enumerate(codes):
    s=txt[i*7000:(i+1)*7000]; k=[1500,3500,5500][i]
    prompts.append(s[:k]+f"\nThe maintenance code is {c}.\n"+s[k:]+"\n\nWhat is the maintenance code? Reply with the code only.")
ARM={"gpu-new":("18e1bd7","vulkan",["-ngl","99","-fa","off"]),"gpu-old":("7182ef7","vulkan",["-ngl","99","-fa","off"]),"cpu-new":("18e1bd7","cpu",["-t","8","-fa","on"])}
rows=[]
def post(q):
    b={"messages":[{"role":"user","content":q}],"temperature":0,"max_tokens":20,"cache_prompt":False,"chat_template_kwargs":{"enable_thinking":False}}
    return json.load(urllib.request.urlopen(urllib.request.Request(f"http://127.0.0.1:{P}/v1/chat/completions",json.dumps(b).encode(),{"Content-Type":"application/json"}),timeout=200))
for k,a in enumerate(["gpu-new","cpu-new","gpu-old","gpu-old","cpu-new","gpu-new"]):
    d,b,x=ARM[a]
    p=subprocess.Popen([f"{H}/llama.cpp-{d}/build-{b}/bin/llama-server","-m",M,*x,"-c","4096","-np","1","--host","127.0.0.1","--port",str(P),"--jinja"],stdout=open(f"server-abc-{k}-{a}.log","w"),stderr=subprocess.STDOUT)
    try:
        t=time.time()
        while True:
            if p.poll() is not None: sys.exit(a+" server exited")
            try: urllib.request.urlopen(f"http://127.0.0.1:{P}/health",timeout=2); break
            except Exception:
                if time.time()-t>120: sys.exit("timeout")
                time.sleep(.5)
        post("Say hello.")
        for i,q in enumerate(prompts):
            r=post(q); g=r["timings"]; ans=r["choices"][0]["message"]["content"].strip()
            rows.append(dict(order=k,arm=a,prompt=i,right=ans==codes[i],tokens=g["prompt_n"],seconds=g["prompt_ms"]/1000,tps=g["prompt_per_second"]))
            print(a,i,rows[-1]["right"],g["prompt_n"],f'{g["prompt_ms"]/1000:.2f} s {g["prompt_per_second"]:.1f} tok/s',flush=True)
    finally: p.terminate(); p.wait()
json.dump(rows,open("longprompt_abc.json","w"),indent=1)
med={a:S.median(r["tps"] for r in rows if r["arm"]==a) for a in ARM}
for a in ARM:
    v=[r for r in rows if r["arm"]==a]; print(f'{a}: median {med[a]:.1f} tok/s (min {min(r["tps"] for r in v):.1f}, max {max(r["tps"] for r in v):.1f}), median {S.median(r["seconds"] for r in v):.2f} s, right {sum(r["right"] for r in v)}/{len(v)}')
print(f'gpu new/old {med["gpu-new"]/med["gpu-old"]:.2f}x, gpu new/cpu new {med["gpu-new"]/med["cpu-new"]:.2f}x')
