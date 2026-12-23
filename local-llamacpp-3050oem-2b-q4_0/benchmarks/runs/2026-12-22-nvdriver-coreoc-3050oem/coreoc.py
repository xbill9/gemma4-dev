"""GPU core clock offset steps on nvidia_rs (disable_cuda_p2=1, mem_clk_offset_mhz=0), RTX 3050 OEM.
    python3 coreoc.py RIG_DIR OUT_DIR OFFSET [OFFSET ...]
Per offset: write /sys/module/nvidia_rs/parameters/gpc_clk_offset_mhz, then
  1. llama-bench pp512, pp2048 and tg128, 3 repetitions, the rig's serving flags (-fa on, f16 KV, -ot),
     JSON to bench-<i>-<offset>.json: prompt processing is where a core offset should show;
  2. one llama-server (no drafter, -c 8192 --parallel 1) answering six prompts greedy x3 plus one
     sampled pass, 256 tokens, prompt cache off; every response must equal the first step's;
while nvidia-smi logs clocks at 1 Hz to clocks-<i>-<offset>.csv. A changed response, a new kernel Xid
or fault line, a failed benchmark or a failed request stops the run; a step whose maximum SM clock
equals the previous step's has hit the firmware's clamp and stops it too. The offset goes back to 0.
Writes results.jsonl, steps.jsonl."""
import hashlib, json, os, re, signal, subprocess, sys, time, urllib.request

RIG, OUT, OFFSETS = sys.argv[1], sys.argv[2], [int(x) for x in sys.argv[3:]]
PARAM = "/sys/module/nvidia_rs/parameters/gpc_clk_offset_mhz"
env = {}
for line in open(os.path.join(RIG, "tpu.env")):
    line = line.strip()
    if line and not line.startswith("#") and "=" in line:
        k, v = line.split("=", 1)
        env[k] = v.strip('"')
BENCH = os.path.join(os.path.dirname(env["LLAMA_SERVER_BIN"]), "llama-bench")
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


def cool():
    while int(smi("temperature.gpu")) > 40:
        time.sleep(5)


def post(body):
    req = urllib.request.Request("http://127.0.0.1:8099/v1/chat/completions",
                                 json.dumps(body).encode(), {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(req, timeout=300))


ref, prev_max = {}, None
results = open(os.path.join(OUT, "results.jsonl"), "a")
steps = open(os.path.join(OUT, "steps.jsonl"), "a")
errors_before = len(kernel_errors())
for i, off in enumerate(OFFSETS):
    set_offset(off)
    tag = f"{i}-{off}"
    mon = subprocess.Popen(["nvidia-smi", "--query-gpu=timestamp,pstate,clocks.sm,clocks.mem,power.draw,temperature.gpu",
                            "--format=csv", "-l", "1"], stdout=open(os.path.join(OUT, f"clocks-{tag}.csv"), "w"))
    verdict, mismatches, bench = "ok", 0, {}
    try:
        cool()
        b = subprocess.run([BENCH, "-m", env["MODEL_PATH"], "-ngl", "99", "-fa", "on", "-ctk", "f16", "-ctv", "f16",
                            "-ot", env["OVERRIDE_TENSORS"], "-p", "512,2048", "-n", "128", "-r", "3", "-o", "json"],
                           capture_output=True, text=True, timeout=1200)
        open(os.path.join(OUT, f"bench-{tag}.json"), "w").write(b.stdout)
        open(os.path.join(OUT, f"bench-{tag}.log"), "w").write(b.stderr)
        if b.returncode != 0:
            raise RuntimeError(f"llama-bench exit {b.returncode}")
        for t in json.loads(b.stdout):
            name = f"pp{t['n_prompt']}" if t["n_prompt"] else f"tg{t['n_gen']}"
            bench[name] = round(t["avg_ts"], 2)
        print(off, "bench", bench, flush=True)
        cool()
        cmd = [env["LLAMA_SERVER_BIN"], "-m", env["MODEL_PATH"], "--host", "127.0.0.1", "--port", "8099",
               "-ngl", "99", "-c", "8192", "-ctk", "f16", "-ctv", "f16", "-fa", "1", "-t", "6", "-tb", "12",
               "--parallel", "1", "--reasoning", "off", "-ot", env["OVERRIDE_TENSORS"]]
        srv = subprocess.Popen(cmd, stdout=open(os.path.join(OUT, f"server-{tag}.log"), "w"), stderr=subprocess.STDOUT)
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
                        body = {"messages": [{"role": "user", "content": prompt}], "max_tokens": 256,
                                "cache_prompt": False}
                        body.update({"temperature": 0} if mode == "greedy" else {"temperature": 0.8, "seed": 1234})
                        d = post(body)
                        sha = hashlib.sha256(d["choices"][0]["message"]["content"].encode()).hexdigest()[:16]
                        k = (mode, name, r)
                        if i == 0:
                            ref[k] = sha
                        same = ref[k] == sha
                        mismatches += not same
                        rec = {"step": i, "offset": off, "mode": mode, "prompt": name, "rep": r,
                               "decode_tps": d["timings"]["predicted_per_second"], "sha": sha, "same_as_ref": same}
                        results.write(json.dumps(rec) + "\n"); results.flush()
        finally:
            srv.send_signal(signal.SIGTERM)
            try:
                srv.wait(timeout=30)
            except subprocess.TimeoutExpired:
                srv.kill()
    except Exception as e:
        verdict = f"error: {e!r}"
    finally:
        mon.terminate(); mon.wait()
    new_errors = kernel_errors()[errors_before:]
    if verdict == "ok" and mismatches:
        verdict = f"{mismatches} responses differ from step 0"
    if verdict == "ok" and new_errors:
        verdict = f"kernel log: {new_errors[:3]}"
    max_sm = smi("clocks.max.sm")
    if verdict == "ok" and i > 0 and max_sm == prev_max and off != OFFSETS[i - 1]:
        verdict = f"clamped: max SM clock stayed at {max_sm}"
    prev_max = max_sm
    steps.write(json.dumps({"step": i, "offset": off, "verdict": verdict, "max_sm": max_sm, "bench": bench}) + "\n")
    steps.flush()
    print("STEP", i, off, verdict, max_sm, flush=True)
    if verdict != "ok":
        break
set_offset(0)
print("offset back to", open(PARAM).read().strip())
