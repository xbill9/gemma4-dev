#!/usr/bin/env python3
"""First-light serving check: two prompts, greedy, 256 tokens, prompt cache off.

Starts `make serve` or `make serve-cpu` from the rig with or without the drafter,
sends each prompt once, prints llama-server's own decode timing and draft counts,
and the server's resident set. Usage: serve_bench.py <out_dir>
"""
import json
import os
import subprocess
import sys
import time
import urllib.request

RIG = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
OUT = sys.argv[1]
URL = "http://127.0.0.1:8080"
DRAFT = "/home/xbill/models/gemma-4-E2B-it-qat-assistant/gemma-4-E2B-it-qat-assistant-q4_0-exact.gguf"
PROMPTS = {
    "code": "Write a Python function that parses an ISO 8601 date string and returns a datetime, with error handling and a docstring.",
    "story": "Write a short story about a lighthouse keeper who finds a message in a bottle.",
}


def post(body):
    req = urllib.request.Request(URL + "/v1/chat/completions", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as r:
        return json.load(r)


def wait_up(proc):
    for _ in range(300):
        if proc.poll() is not None:
            raise SystemExit("server exited")
        try:
            urllib.request.urlopen(URL + "/health", timeout=2)
            return
        except Exception:
            time.sleep(1)
    raise SystemExit("server not up")


def arm(target, spec):
    name = f"{target}-{'spec' if spec else 'nospec'}"
    log = open(os.path.join(OUT, f"srv-{name}.log"), "w")
    # A make argument: tpu.env's `SPEC_DRAFT_MODEL=` would override an environment variable.
    proc = subprocess.Popen(["make", "-C", RIG, target, f"SPEC_DRAFT_MODEL={DRAFT if spec else ''}"], stdout=log, stderr=subprocess.STDOUT,
                            start_new_session=True)
    try:
        wait_up(proc)
        for pname, text in PROMPTS.items():
            r = post({"messages": [{"role": "user", "content": text}], "max_tokens": 256,
                      "temperature": 0, "cache_prompt": False})
            t = r.get("timings", {})
            rss = subprocess.run(["ps", "-o", "rss=", "-C", "llama-server"], capture_output=True,
                                 text=True).stdout.split()
            print(f"{name} {pname} {t.get('predicted_per_second', 0):.2f} tok/s "
                  f"{t.get('predicted_n')} tok draft={t.get('draft_n')} accepted={t.get('draft_n_accepted')} "
                  f"rss_kib={','.join(rss)}", flush=True)
    finally:
        os.killpg(proc.pid, 15)
        proc.wait()
        time.sleep(3)


for target in ("serve", "serve-cpu"):
    for spec in (False, True):
        arm(target, spec)
