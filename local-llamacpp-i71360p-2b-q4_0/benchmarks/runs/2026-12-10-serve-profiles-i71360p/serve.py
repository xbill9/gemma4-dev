"""llama-server on the i7-1360P: iGPU (Vulkan, -ngl 99 -fa 0 -t 4) against CPU (-ngl 0 -fa 1 -t 4)
under each ACPI platform profile. Two prompts (the code and story prompts of the 2026-12-02 i5-1335U
server runs), greedy, 256 tokens, prompt cache off, thinking off, -c 8192, --parallel 1, one request
at a time. The iGPU binary is a Vulkan llama-server built at 7182ef71e in ~/llama.cpp-7182ef7; the CPU
binary is ~/llama.cpp/build-cpu at the same commit. Timings are llama-server's own (`timings` field).

    python3 serve.py OUT_DIR    (needs passwordless sudo to set the profile; restores the original)
"""
import json, os, subprocess, sys, time, urllib.request

OUT = sys.argv[1]
M = "/home/xbill/models/gemma-4-E2B-it-qat-q4_0-exact-v2/gemma-4-E2B-it-q4_0-exact.gguf"
ARMS = {
    "igpu": ["/home/xbill/llama.cpp-7182ef7/build-vulkan/bin/llama-server", "-ngl", "99", "-fa", "0", "-t", "4"],
    "cpu": ["/home/xbill/llama.cpp/build-cpu/bin/llama-server", "-ngl", "0", "-fa", "1", "-t", "4"],
}
PROMPTS = {
    "code": "Write a Python function that checks whether a number is prime, with a docstring and two doctests.",
    "story": "Write a short story about a lighthouse keeper who finds a message in a bottle.",
}
PP = "/sys/firmware/acpi/platform_profile"

def setp(p):
    subprocess.run(["sudo", "-n", "tee", PP], input=p.encode(), stdout=subprocess.DEVNULL, check=True)

def post(body):
    req = urllib.request.Request("http://127.0.0.1:8099/v1/chat/completions",
                                 json.dumps(body).encode(), {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(req, timeout=600))

os.makedirs(OUT, exist_ok=True)
orig = open(PP).read().strip()
open(os.path.join(OUT, "original-profile.txt"), "w").write(orig + "\n")
res = open(os.path.join(OUT, "results.jsonl"), "w")
try:
    for prof in open("/sys/firmware/acpi/platform_profile_choices").read().split():
        setp(prof); time.sleep(60)
        for arm, flags in ARMS.items():
            log = open(os.path.join(OUT, f"server-{prof}-{arm}.log"), "w")
            srv = subprocess.Popen(flags[:1] + ["-m", M, "--host", "127.0.0.1", "--port", "8099", "-c", "8192",
                                   "--parallel", "1"] + flags[1:], stdout=log, stderr=subprocess.STDOUT)
            try:
                for _ in range(180):
                    try:
                        urllib.request.urlopen("http://127.0.0.1:8099/health", timeout=2); break
                    except Exception:
                        time.sleep(1)
                for name, text in PROMPTS.items():
                    r = post({"messages": [{"role": "user", "content": text}], "max_tokens": 256,
                              "temperature": 0, "cache_prompt": False,
                              "chat_template_kwargs": {"enable_thinking": False}})
                    t = r["timings"]
                    row = {"profile": open(PP).read().strip(), "arm": arm, "prompt": name,
                           "gen_tps": round(t["predicted_per_second"], 2), "gen_n": t["predicted_n"],
                           "prompt_n": t["prompt_n"], "prompt_tps": round(t["prompt_per_second"], 2),
                           "finish": r["choices"][0]["finish_reason"],
                           "reply_head": r["choices"][0]["message"]["content"][:160]}
                    res.write(json.dumps(row) + "\n"); res.flush(); print(json.dumps(row)[:200], flush=True)
            finally:
                srv.terminate(); srv.wait()
finally:
    setp(orig)
