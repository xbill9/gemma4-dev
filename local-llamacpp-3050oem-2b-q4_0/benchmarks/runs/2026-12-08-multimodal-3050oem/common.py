"""Shared pieces of the 2026-12-08 multimodal study: servers, requests, the card."""
import base64, json, os, signal, subprocess, time, urllib.request

G = "/home/xbill/gemma4-dev"
BIN = "/home/xbill/llama.cpp/build/bin/llama-server"
URL = "http://127.0.0.1:8080"
DATA = os.environ.get("MM_DATA", "/tmp/claude-1000/s/895422695577/scratchpad/data")
MMPROJ = {
    "E2B": "/home/xbill/models/gemma-4-E2B-it-mmproj/gemma-4-E2B-it-mmproj.gguf",  # google/gemma-4-E2B-it-qat-q4_0-gguf
    "E4B": "/home/xbill/models/gemma-4-E4B-it-mmproj/gemma-4-E4B-it-mmproj.gguf",  # google/gemma-4-E4B-it-qat-q4_0-gguf @4b4a2c1d58
    "12B": "/home/xbill/models/gemma-4-12B-it-mmproj/mmproj-gemma-4-12b-it-qat-q4_0.gguf",  # google/gemma-4-12B-it-qat-q4_0-gguf @29d0977734
}
RIG = {"E2B": "local-llamacpp-3050oem-2b-q4_0", "E4B": "local-llamacpp-3050oem-4b-q4_0", "12B": "local-llamacpp-3050oem-12b-q4_0"}
ASR = ("Transcribe the following speech segment in English into English text.\n\nFollow these specific instructions for "
       "formatting the answer:\n* Only output the transcription, with no newlines.\n* When transcribing numbers, write the "
       "digits, i.e. write 1.7 and not one point seven, and write 3 instead of three.")  # Google's model card, section 6


def readenv(path):
    env = {}
    for line in open(path):
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, v = line.split("=", 1)
            env[k] = v.strip('"')
    return env


def smi(q):
    return subprocess.run(["nvidia-smi", f"--query-{q}", "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout.strip()


def gpu_mib():
    return int(smi("gpu=memory.used"))


PROCS = []


def stop_all(cool=45):
    for p in PROCS:
        if p.poll() is None:
            p.send_signal(signal.SIGTERM)
        p.wait()
    PROCS.clear()
    subprocess.run(["pkill", "-x", "llama-server"])
    while subprocess.run(["pgrep", "-r", "R,S,D", "-x", "llama-server"], capture_output=True).returncode == 0:
        time.sleep(1)
    while int(smi("gpu=temperature.gpu")) > cool:
        time.sleep(5)


def server_cmd(model, ctx=None, mmproj=True, img_tokens=None, ub=None):
    env = readenv(f"{G}/{RIG[model]}/tpu.env")
    cmd = [BIN, "-m", env["MODEL_PATH"], "--host", "127.0.0.1", "--port", "8080", "-ngl", "99",
           "-c", str(ctx or env["CONTEXT_SIZE"]), "-ctk", env["KV_CACHE_TYPE"], "-ctv", env["KV_CACHE_TYPE"],
           "-fa", "1", "-t", "6", "-tb", "12", "--parallel", "1", "--reasoning", "off", "--metrics"]
    if env.get("OVERRIDE_TENSORS"):
        cmd += ["-ot", env["OVERRIDE_TENSORS"]]
    if env.get("SPEC_DRAFT_MODEL"):
        cmd += ["-md", env["SPEC_DRAFT_MODEL"], "--spec-type", "draft-mtp", "-ngld", "all",
                "--spec-draft-n-max", env.get("SPEC_DRAFT_N_MAX", "2")]
    if mmproj:
        cmd += ["--mmproj", MMPROJ[model]]
    else:
        cmd += ["--no-mmproj"]
    if img_tokens:
        cmd += ["--image-min-tokens", str(img_tokens), "--image-max-tokens", str(img_tokens)]
    if ub:
        cmd += ["-b", str(max(ub, 2048)), "-ub", str(ub)]
    return cmd


def launch(cmd, log_path):
    lg = open(log_path, "w")
    p = subprocess.Popen(cmd, stdout=lg, stderr=subprocess.STDOUT, start_new_session=True)
    PROCS.append(p)
    for _ in range(900):
        if p.poll() is not None:
            return None
        try:
            urllib.request.urlopen(URL + "/health", timeout=2)
            return p
        except Exception:
            time.sleep(1)
    p.kill()
    return None


def post(body, timeout=1800):
    req = urllib.request.Request(URL + "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(req, timeout=timeout))


def b64(path):
    return base64.b64encode(open(path, "rb").read()).decode()


def image_msg(png, text):
    return [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "data:image/png;base64," + b64(png)}},
                                         {"type": "text", "text": text}]}]


def audio_msg(wav, text=ASR):
    return [{"role": "user", "content": [{"type": "text", "text": text},
                                         {"type": "input_audio", "input_audio": {"data": b64(wav), "format": "wav"}}]}]


def ask(messages, max_tokens=64, grammar=None):
    t = time.time()
    body = {"messages": messages, "temperature": 0, "max_tokens": max_tokens, "cache_prompt": False,
            "chat_template_kwargs": {"enable_thinking": False}}
    if grammar:
        body["grammar"] = grammar
    d = post(body)
    return d, time.time() - t
