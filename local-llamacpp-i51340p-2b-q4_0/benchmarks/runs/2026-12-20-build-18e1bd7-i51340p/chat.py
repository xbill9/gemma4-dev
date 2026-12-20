import json,time,urllib.request,subprocess,os,sys
H=os.path.expanduser("~"); M=H+"/models/gemma-4-E2B-it-qat-q4_0-exact-v2/gemma-4-E2B-it-q4_0-exact.gguf"
P=18090
p=subprocess.Popen([H+"/llama.cpp-18e1bd7/build-vulkan/bin/llama-server","-m",M,"-ngl","99","-fa","off","-c","4096","-np","1","--host","127.0.0.1","--port",str(P),"--jinja"],stdout=open("server.log","w"),stderr=subprocess.STDOUT)
def post(b):
    r=urllib.request.Request(f"http://127.0.0.1:{P}/v1/chat/completions",json.dumps(b).encode(),{"Content-Type":"application/json"})
    return json.load(urllib.request.urlopen(r,timeout=300))
try:
    t=time.time()
    while True:
        if p.poll() is not None: sys.exit("server exited")
        try: urllib.request.urlopen(f"http://127.0.0.1:{P}/health",timeout=2); break
        except Exception:
            if time.time()-t>240: sys.exit("timeout")
            time.sleep(1)
    print(f"ready in {time.time()-t:.1f}s")
    tool=[{"type":"function","function":{"name":"get_weather","description":"Current weather for a city","parameters":{"type":"object","properties":{"city":{"type":"string"}},"required":["city"]}}}]
    cases=[("fact","What is the capital of Australia? Answer with the city name only.",{}),
     ("json","Extract name and age as JSON: 'Maria is 34 years old.'",{"response_format":{"type":"json_schema","json_schema":{"name":"p","schema":{"type":"object","properties":{"name":{"type":"string"},"age":{"type":"integer"}},"required":["name","age"]}}}}),
     ("tool","What's the weather in Paris right now?",{"tools":tool}),
     ("prose","Explain in one paragraph why laptops share memory between the CPU and an integrated GPU.",{})]
    out=[]
    for n,q,x in cases:
        r=post({"messages":[{"role":"user","content":q}],"temperature":0,"max_tokens":300,"chat_template_kwargs":{"enable_thinking":False},**x}); out.append({"case":n,"response":r})
        m=r["choices"][0]["message"]; t=r["timings"]
        print(f"[{n}] {m.get('content')!r} tools={[c['function'] for c in m.get('tool_calls') or []]} finish={r['choices'][0]['finish_reason']} gen={t['predicted_n']} tok @ {t['predicted_per_second']:.2f}/s")
    json.dump(out,open("chat.json","w"),indent=1)
finally:
    p.terminate(); p.wait()
