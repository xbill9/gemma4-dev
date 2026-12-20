"""llama-bench on the Iris Xe at the parent of llama.cpp 6cb3e672e ("before") and at the commit ("after"), mirrored order."""
import json,os,subprocess,time,statistics as S
H=os.path.expanduser("~"); M=H+"/models/gemma-4-E2B-it-qat-q4_0-exact-v2/gemma-4-E2B-it-q4_0-exact.gguf"
res=[]
for k,a in enumerate(["before","after","after","before"]):
    time.sleep(10); d=f"{H}/llama.cpp-gemma4graph/bin-{a}"
    o=subprocess.run([d+"/llama-bench","-m",M,"-ngl","99","-t","4","-fa","0","-p","512","-n","64","-r","3","-o","json"],capture_output=True,text=True,env={**os.environ,"LD_LIBRARY_PATH":d},check=True)
    for r in json.loads(o.stdout):
        t="prompt" if r["n_prompt"] else "reply"; res.append(dict(order=k,arm=a,test=t,commit=r["build_commit"],samples=r["samples_ts"])); print(a,r["build_commit"],t,f'{r["avg_ts"]:.2f} ± {r["stddev_ts"]:.2f}',flush=True)
json.dump(res,open("results.json","w"),indent=1)
for t in ("prompt","reply"):
    m={a:S.mean(x for r in res if r["arm"]==a and r["test"]==t for x in r["samples"]) for a in ("before","after")}
    print(f'{t}: before {m["before"]:.2f}, after {m["after"]:.2f}, {m["after"]/m["before"]:.2f}x')
