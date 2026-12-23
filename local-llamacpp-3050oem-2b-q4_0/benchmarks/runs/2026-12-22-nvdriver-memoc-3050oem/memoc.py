"""Memory clock offset steps on nvidia_rs (disable_cuda_p2=1), RTX 3050 OEM, no drafter.
    python3 memoc.py RIG_DIR OUT_DIR OFFSET [OFFSET ...]
Per offset: write /sys/module/nvidia_rs/parameters/mem_clk_offset_mhz, start one llama-server
(the rig's serving flags at -c 8192 --parallel 1, no drafter), run six prompts greedy x3 plus
one sampled pass, 256 tokens, prompt cache off, while nvidia-smi logs clocks at 1 Hz. The first
offset is the reference: every later response must be byte-identical to it, and the kernel log
must gain no Xid or fault line. The first step that breaks either rule stops the run, and the
offset is put back to 0. A step whose maximum memory clock equals the previous step's has hit
the firmware's clamp and also stops the run. Writes results.jsonl, clocks-<offset>.csv, server-<offset>.log, steps.jsonl."""
import hashlib, json, os, re, signal, subprocess, sys, time, urllib.request

RIG, OUT, OFFSETS = sys.argv[1], sys.argv[2], [int(x) for x in sys.argv[3:]]
PARAM = "/sys/module/nvidia_rs/parameters/mem_clk_offset_mhz"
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


def set_offset(mhz):
    subprocess.run(["sudo", "tee", PARAM], input=f"{mhz}\n", text=True, check=True, capture_output=True)
    time.sleep(2)


def smi(q):
    return subprocess.run(["nvidia-smi", f"--query-gpu={q}", "--format=csv,noheader"],
                          capture_output=True, text=True).stdout.strip()


def kernel_errors():
    log = subprocess.run(["sudo", "dmesg"], capture_output=True, text=True).stdout
    return [l for l in log.splitlines() if re.search(r"\b(xid|fault)\b", l, re.I)]


def post(body):
    req = urllib.request.Request("http://127.0.0.1:8099/v1/chat/completions",
                                 json.dumps(body).encode(), {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(req, timeout=300))


prev_max = None
ref, results, steps = {}, open(os.path.join(OUT, "results.jsonl"), "a"), open(os.path.join(OUT, "steps.jsonl"), "a")
errors_before = len(kernel_errors())
for i, off in enumerate(OFFSETS):
    set_offset(off)
    while int(smi("temperature.gpu")) > 40:
        time.sleep(5)
    mon = subprocess.Popen(["nvidia-smi", "--query-gpu=timestamp,pstate,clocks.sm,clocks.mem,power.draw,temperature.gpu",
                            "--format=csv", "-l", "1"], stdout=open(os.path.join(OUT, f"clocks-{off}.csv"), "w"))
    cmd = [env["LLAMA_SERVER_BIN"], "-m", env["MODEL_PATH"], "--host", "127.0.0.1", "--port", "8099",
           "-ngl", "99", "-c", "8192", "-ctk", "f16", "-ctv", "f16", "-fa", "1", "-t", "6", "-tb", "12",
           "--parallel", "1", "--reasoning", "off", "-ot", env["OVERRIDE_TENSORS"]]
    srv = subprocess.Popen(cmd, stdout=open(os.path.join(OUT, f"server-{off}.log"), "w"), stderr=subprocess.STDOUT)
    verdict, mismatches = "ok", 0
    try:
        for _ in range(120):
            try:
                urllib.request.urlopen("http://127.0.0.1:8099/health", timeout=2); break
            except Exception:
                time.sleep(1)
        post({"messages": [{"role": "user", "content": "Hello"}], "max_tokens": 16})
        for mode in ("greedy", "sampled"):
            for name, prompt in PROMPTS.items():
                for r in range(3 if mode == "greedy" else 1):
                    body = {"messages": [{"role": "user", "content": prompt}], "max_tokens": 256, "cache_prompt": False}
                    body.update({"temperature": 0} if mode == "greedy" else {"temperature": 0.8, "seed": 1234})
                    d = post(body)
                    sha = hashlib.sha256(d["choices"][0]["message"]["content"].encode()).hexdigest()[:16]
                    k = (mode, name, r)
                    if i == 0:
                        ref[k] = sha
                    same = ref[k] == sha
                    mismatches += not same
                    rec = {"offset": off, "mode": mode, "prompt": name, "rep": r,
                           "decode_tps": d["timings"]["predicted_per_second"], "n": d["timings"]["predicted_n"],
                           "sha": sha, "same_as_ref": same}
                    results.write(json.dumps(rec) + "\n"); results.flush()
                    print(off, mode, name, r, round(rec["decode_tps"], 1), "same" if same else "DIFFERS", flush=True)
    except Exception as e:  # server died or request failed: treat as instability
        verdict = f"error: {e!r}"
    finally:
        srv.send_signal(signal.SIGTERM)
        try:
            srv.wait(timeout=30)
        except subprocess.TimeoutExpired:
            srv.kill()
        mon.terminate(); mon.wait()
    new_errors = kernel_errors()[errors_before:]
    if verdict == "ok" and mismatches:
        verdict = f"{mismatches} responses differ from offset {OFFSETS[0]}"
    if verdict == "ok" and new_errors:
        verdict = f"kernel log: {new_errors[:3]}"
    max_mem = smi("clocks.max.mem")
    if verdict == "ok" and i > 0 and max_mem == prev_max and off != OFFSETS[i - 1]:
        verdict = f"clamped: max memory clock stayed at {max_mem}"
    prev_max = max_mem
    steps.write(json.dumps({"offset": off, "verdict": verdict, "max_mem": max_mem}) + "\n"); steps.flush()
    print("STEP", off, verdict, flush=True)
    if verdict != "ok":
        break
set_offset(0)
print("offset back to", open(PARAM).read().strip())
