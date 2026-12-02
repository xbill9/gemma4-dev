"""Speculative decoding on the Iris Xe iGPU of the Core i5-1235U (Vulkan): no drafter vs Google's QAT assistant drafter
as the exact Q4_0 GGUF (xbill9/gemma-4-E{2,4}B-it-qat-assistant-q4_0-exact-gguf), at 1, 2 and 3
drafted tokens. Adapted from local-llamacpp-3050oem-2b-q4_0/benchmarks/runs/
2026-10-14-drafter-q4exact-3050oem/spec_ab.py: same six prompts, greedy x3 plus one sampled pass
(temperature 0.8, seed 1234), 256 tokens, prompt cache off.

    python3 spec_ab.py RIG_DIR DRAFT_GGUF OUT_DIR

One llama-server per arm on port 8099 at -c 8192 --parallel 1 with the rig's serving flags
(binary and model from its tpu.env). The package is cooled to coretemp <= COOL_C (default 50 °C;
this host idles near 30 °C) before each arm. Adapted from local-llamacpp-r57530u-2b-q4_0/benchmarks/runs/
2026-12-01-drafter-r57530u/spec_ab.py with the sensors changed (k10temp/amdgpu -> coretemp/i915). Copied from local-llamacpp-1650ti-2b-q4_0/benchmarks/runs/
2026-10-14-drafter-1650ti/spec_ab.py with only the sensor reads changed (nvidia-smi -> hwmon). The no-drafter arm runs first and last to expose drift. Writes results.jsonl.
"""
import hashlib
import json
import os
import signal
import subprocess
import sys
import time
import urllib.request

RIG, DRAFT, OUT = sys.argv[1:4]
COOL_C = int(os.environ.get("COOL_C", "50"))
env = {}
for line in open(os.path.join(RIG, "tpu.env")):
    line = line.strip()
    if line and not line.startswith("#") and "=" in line:
        k, v = line.split("=", 1)
        env[k] = v.strip('"')
PROMPTS = {
    "code": "Write a Python function that checks whether a number is prime, with a docstring and two doctests.",
    "chat": "I just moved to a new city and feel a bit lonely. Any advice?",
    "story": "Write a short story about a lighthouse keeper who finds a message in a bottle.",
    "explain": "Explain how a refrigerator works to a ten-year-old.",
    "facts": "List the planets of the solar system with one fact about each.",
    "summary": "Summarize the causes of the French Revolution in one paragraph.",
}
ARMS = [("none", None), ("q4x-n1", "1"), ("q4x-n2", "2"), ("q4x-n3", "3"), ("none-again", None)]
REPEATS = 3

def post(body):
    req = urllib.request.Request("http://127.0.0.1:8099/v1/chat/completions",
                                 json.dumps(body).encode(), {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(req, timeout=600))

def _hwmon(name):
    for h in sorted(os.listdir("/sys/class/hwmon")):
        p = os.path.join("/sys/class/hwmon", h)
        if open(os.path.join(p, "name")).read().strip() == name:
            return p
    sys.exit(f"no hwmon named {name}")

CORE = _hwmon("coretemp")
DRM = "/sys/class/drm/card0"


def _read(path):
    return int(open(path).read())


def tctl():
    """Package temperature, coretemp temp1 (Package id 0)."""
    return _read(os.path.join(CORE, "temp1_input")) // 1000


def gpu():
    """Package temperature, i915 clock and host memory available, in the nvidia-smi line's place."""
    avail = [ln for ln in open("/proc/meminfo") if ln.startswith("MemAvailable:")][0].split()[1]
    return (f"{tctl()}, gpu {_read(os.path.join(DRM, 'gt_act_freq_mhz'))} MHz, "
            f"memavail {int(avail) >> 10} MiB")


def cool():
    while tctl() > COOL_C:
        time.sleep(5)

os.makedirs(OUT, exist_ok=True)
out = open(os.path.join(OUT, "results.jsonl"), "w")
for arm, n in ARMS:
    cmd = [env["LLAMA_SERVER_BIN"], "-m", env["MODEL_PATH"], "--host", "127.0.0.1", "--port", "8099",
           "-ngl", env["N_GPU_LAYERS"], "-c", "8192", "-ctk", env["KV_CACHE_TYPE"], "-ctv", env["KV_CACHE_TYPE"],
           "-fa", env["FLASH_ATTENTION"], "-t", env["THREADS"], "-tb", env["THREADS_BATCH"],
           "--parallel", "1", "--reasoning", env["REASONING"]]
    if env.get("OVERRIDE_TENSORS"):
        cmd += ["-ot", env["OVERRIDE_TENSORS"]]
    if n:
        cmd += ["-md", DRAFT, "--spec-type", "draft-mtp", "-ngld", "all", "--spec-draft-n-max", n]
    cool()
    log = open(os.path.join(OUT, f"server-{arm}.log"), "w")
    srv = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT)
    for _ in range(180):
        try:
            urllib.request.urlopen("http://127.0.0.1:8099/health", timeout=2); break
        except Exception:
            if srv.poll() is not None:
                sys.exit(f"{arm}: llama-server exited, see server-{arm}.log")
            time.sleep(1)
    post({"messages": [{"role": "user", "content": "Hello"}], "max_tokens": 16})  # warm-up
    vram = gpu()
    for mode in ("greedy", "sampled"):
        reps = REPEATS if mode == "greedy" else 1
        for name, prompt in PROMPTS.items():
            for r in range(reps):
                body = {"messages": [{"role": "user", "content": prompt}], "max_tokens": 256,
                        "cache_prompt": False}
                body.update({"temperature": 0} if mode == "greedy" else {"temperature": 0.8, "seed": 1234})
                d = post(body)
                t = d["timings"]
                text = d["choices"][0]["message"]["content"]
                rec = {"arm": arm, "mode": mode, "prompt": name, "rep": r,
                       "decode_tps": t["predicted_per_second"], "n": t["predicted_n"],
                       "draft_n": t.get("draft_n", 0), "draft_accepted": t.get("draft_n_accepted", 0),
                       "sha": hashlib.sha256(text.encode()).hexdigest()[:16], "gpu": vram,
                       "gpu_after": gpu()}
                out.write(json.dumps(rec) + "\n"); out.flush()
                print(arm, mode, name, r, round(rec["decode_tps"], 1), rec["n"],
                      rec["draft_accepted"], "/", rec["draft_n"], rec["gpu_after"], flush=True)
    srv.send_signal(signal.SIGTERM); srv.wait(); log.close()
