"""llama-server on the i7-1360P, iGPU (Vulkan, -ngl 99 -fa 0 -t 4) against CPU (-ngl 0 -fa 1 -t 4), under each
ACPI platform profile, with repeats and temperature. Per profile (60 s settle), three passes; the arm that goes
first alternates by pass. Per arm per pass, one fresh server:
  * generation: the code and story prompts of ../2026-12-10-serve-profiles-i71360p/serve.py, greedy, 256 tokens,
    prompt cache off, thinking off (chat endpoint);
  * prompt reading: /completion with a raw token prompt of 16, 32, 64, 128, 256, 512, 1024 and 2048 tokens cut from
    one fixed text, n_predict 1, prompt cache off.
x86_pkg_temp (thermal_zone8, millidegrees) is read before and after every request. Writes results.jsonl.

    python3 serve2.py OUT_DIR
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
LENGTHS = [16, 32, 64, 128, 256, 512, 1024, 2048]
PASSES = 3
PP = "/sys/firmware/acpi/platform_profile"
TZ = "/sys/class/thermal/thermal_zone8"
assert open(f"{TZ}/type").read().strip() == "x86_pkg_temp"
TEXT = " ".join(
    f"Section {i}. The keeper of station {i} logged the wind at {i % 37} knots, the tide at {i % 11} feet, and "
    f"wrote that the lamp on tower {i * 7 % 101} had been trimmed, the lens cleaned, and the oil store counted."
    for i in range(1, 400))

def temp():
    return int(open(f"{TZ}/temp").read()) / 1000

def setp(p):
    subprocess.run(["sudo", "-n", "tee", PP], input=p.encode(), stdout=subprocess.DEVNULL, check=True)

def post(path, body):
    req = urllib.request.Request("http://127.0.0.1:8099" + path, json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(req, timeout=600))

os.makedirs(OUT, exist_ok=True)
orig = open(PP).read().strip()
open(os.path.join(OUT, "serve2-original-profile.txt"), "w").write(orig + "\n")
res = open(os.path.join(OUT, "results.jsonl"), "w")

def emit(row):
    res.write(json.dumps(row) + "\n"); res.flush(); print(json.dumps(row)[:220], flush=True)

try:
    for prof in ["low-power", "balanced", "performance"]:
        setp(prof); time.sleep(60)
        for k in range(PASSES):
            order = ["igpu", "cpu"] if k % 2 == 0 else ["cpu", "igpu"]
            for arm in order:
                flags = ARMS[arm]
                log = open(os.path.join(OUT, f"server-{prof}-p{k+1}-{arm}.log"), "w")
                srv = subprocess.Popen(flags[:1] + ["-m", M, "--host", "127.0.0.1", "--port", "8099", "-c", "8192",
                                       "--parallel", "1"] + flags[1:], stdout=log, stderr=subprocess.STDOUT)
                try:
                    for _ in range(180):
                        try:
                            urllib.request.urlopen("http://127.0.0.1:8099/health", timeout=2); break
                        except Exception:
                            time.sleep(1)
                    toks = post("/tokenize", {"content": TEXT})["tokens"]
                    assert len(toks) >= max(LENGTHS), len(toks)
                    base = {"profile": open(PP).read().strip(), "pass": k + 1, "arm": arm, "first": order[0]}
                    for name, text in PROMPTS.items():
                        t0 = temp()
                        r = post("/v1/chat/completions", {"messages": [{"role": "user", "content": text}],
                                 "max_tokens": 256, "temperature": 0, "cache_prompt": False,
                                 "chat_template_kwargs": {"enable_thinking": False}})
                        t = r["timings"]
                        emit({**base, "kind": "gen", "prompt": name, "gen_tps": round(t["predicted_per_second"], 2),
                              "gen_n": t["predicted_n"], "prompt_n": t["prompt_n"],
                              "prompt_tps": round(t["prompt_per_second"], 2),
                              "finish": r["choices"][0]["finish_reason"], "temp_before": t0, "temp_after": temp()})
                    for n in LENGTHS:
                        t0 = temp()
                        r = post("/completion", {"prompt": toks[:n], "n_predict": 1, "cache_prompt": False,
                                 "temperature": 0})
                        t = r["timings"]
                        emit({**base, "kind": "prompt", "len": n, "prompt_n": t["prompt_n"],
                              "prompt_ms": round(t["prompt_ms"], 2), "prompt_tps": round(t["prompt_per_second"], 2),
                              "temp_before": t0, "temp_after": temp()})
                finally:
                    srv.terminate(); srv.wait()
finally:
    setp(orig)
