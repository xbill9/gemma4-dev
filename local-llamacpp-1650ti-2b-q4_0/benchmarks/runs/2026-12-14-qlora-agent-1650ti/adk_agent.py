"""The 2026-11-26 workspace agent task, run as a Google ADK agent against llama.cpp on the GTX 1650 Ti (yogagpu).

Copied from local-llamacpp-3050oem-2b-q4_0/benchmarks/runs/2026-12-12-qlora-agent-e2b-3050oem/adk_agent.py; only
the arms and the context override differ. Arms e2b-1650ti and e2b-lora-qat-1650ti use the 1650 Ti rig's tpu.env
(no -ot, drafter n-max 1) with CTX=131072 as in the 2026-12-01 1650 Ti agent run; LORA names the adapter GGUF.

    python3 adk_agent.py OUT_DIR ARM FIRST_SEED N_SEEDS     (resumable: skips tasks already in tasks.jsonl)

ARM names a model and its server (see ARMS). Each task is its own ADK session on the seeded workspace (one
question, system instruction, tools), like the old study's "-fresh" arms. ADK 2.16.1 LlmAgent, model via
LiteLlm("openai/...") at llama-server's /v1, temperature 0, max 1024 output tokens, thinking off on the server.
Tools are plain Python functions with the old study's descriptions; at most 12 tool calls per task. Scored by
ws.score(), unchanged. Seeds 0-49 are the old study's 500 test tasks; training runs use seeds from 1000 up.
Every task row keeps its whole trajectory as OpenAI-style messages, for training.
"""

import asyncio, json, os, subprocess, sys, time, urllib.request
import ws
from google.adk.agents import LlmAgent
from google.adk.models.lite_llm import LiteLlm
from google.adk.runners import InMemoryRunner
from google.genai import types

OUT, ARM, FIRST, N = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
G = "/home/xbill/gemma4-dev"
URL = "http://127.0.0.1:8080"
MAX_CALLS = 12
LORA = os.environ.get("LORA")  # adapter GGUF for lora arms
ARMS = {  # arm: rig, extra server args
    "e2b": ("local-llamacpp-3050oem-2b-q4_0", []),
    "e4b": ("local-llamacpp-3050oem-4b-q4_0", []),
    "12b": ("local-llamacpp-3050oem-12b-q4_0", []),
    "e2b-1650ti": ("local-llamacpp-1650ti-2b-q4_0", []),
}
if ARM.startswith("e2b-lora"):
    rig = "local-llamacpp-1650ti-2b-q4_0" if ARM.endswith("-1650ti") else "local-llamacpp-3050oem-2b-q4_0"
    ARMS[ARM] = (rig, ["--lora", LORA])


def readenv(rig):
    env = {}
    for line in open(f"{G}/{rig}/tpu.env"):
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, v = line.split("=", 1)
            env[k] = v.strip('"')
    return env


def gpu():
    return subprocess.run(
        ["nvidia-smi", "--query-gpu=temperature.gpu,memory.used", "--format=csv,noheader,nounits"],
        capture_output=True,
        text=True,
    ).stdout.strip()


def start():
    rig, extra = ARMS[ARM]
    e = readenv(rig)
    subprocess.run(["pkill", "-x", "llama-server"])
    while subprocess.run(["pgrep", "-x", "llama-server"], capture_output=True).returncode == 0:
        time.sleep(1)
    while float(gpu().split(",")[0]) > float(os.environ.get("COOL_C", "45")):
        time.sleep(5)
    cmd = [
        e["LLAMA_SERVER_BIN"],
        "-m",
        e["MODEL_PATH"],
        "--host",
        "127.0.0.1",
        "--port",
        "8080",
        "-ngl",
        "99",
        "-c",
        os.environ.get("CTX", e["CONTEXT_SIZE"]),
        "-ctk",
        e["KV_CACHE_TYPE"],
        "-ctv",
        e["KV_CACHE_TYPE"],
        "-fa",
        "1",
        "-t",
        "6",
        "-tb",
        "12",
        "--parallel",
        "1",
        "--reasoning",
        "off",
        "--metrics",
        "--jinja",
    ]
    if e.get("OVERRIDE_TENSORS"):
        cmd += ["-ot", e["OVERRIDE_TENSORS"]]
    if e.get("SPEC_DRAFT_MODEL"):
        cmd += [
            "-md",
            e["SPEC_DRAFT_MODEL"],
            "--spec-type",
            "draft-mtp",
            "-ngld",
            "all",
            "--spec-draft-n-max",
            e.get("SPEC_DRAFT_N_MAX", "2"),
        ]
    cmd += extra
    log = open(os.path.join(OUT, f"server-{ARM}.log"), "w")
    srv = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    for _ in range(600):
        if srv.poll() is not None:
            raise RuntimeError(f"server exited, see server-{ARM}.log")
        try:
            urllib.request.urlopen(URL + "/health", timeout=2)
            print(f"{time.strftime('%F %T')} server up {ARM}: card {gpu()} | {' '.join(cmd)}", flush=True)
            return srv
        except Exception:
            time.sleep(1)
    raise RuntimeError("server timeout")


from adk_agent_tools import CUR, TOOLS


agent = LlmAgent(
    name="ops",
    instruction=ws.SYSTEM,
    tools=TOOLS,
    model=LiteLlm(model="openai/gemma", api_base=URL + "/v1", api_key="none"),
    generate_content_config=types.GenerateContentConfig(temperature=0, max_output_tokens=1024),
)
runner = InMemoryRunner(agent=agent, app_name="ws")


async def task(seed, ti, kind, q, truth, files):
    CUR.update(files=files, answer=None)
    s = await runner.session_service.create_session(app_name="ws", user_id="u")
    msgs = [{"role": "system", "content": ws.SYSTEM}, {"role": "user", "content": q}]
    calls = bad = 0
    via = None
    prose = None
    t0 = time.time()
    prompt_n = []
    tools = []
    agen = runner.run_async(
        user_id="u", session_id=s.id, new_message=types.Content(role="user", parts=[types.Part(text=q)])
    )
    try:
        async for ev in agen:
            if ev.usage_metadata and ev.usage_metadata.prompt_token_count:
                prompt_n.append(ev.usage_metadata.prompt_token_count)
            parts = (ev.content.parts if ev.content else None) or []
            fcs = [p.function_call for p in parts if p.function_call]
            frs = [p.function_response for p in parts if p.function_response]
            text = "".join(p.text for p in parts if p.text and not p.thought)
            if ev.author == "ops" and fcs:
                msgs.append(
                    {
                        "role": "assistant",
                        "content": text,
                        "tool_calls": [
                            {
                                "id": f.id,
                                "type": "function",
                                "function": {"name": f.name, "arguments": json.dumps(f.args or {})},
                            }
                            for f in fcs
                        ],
                    }
                )
                for f in fcs:
                    calls += 1
                    tools.append([f.name, f.args])
            elif frs:
                for r in frs:
                    out = (r.response or {}).get("result", json.dumps(r.response))
                    bad += str(out).startswith(("Unknown tool", "No such", "Tool error", "Empty search"))
                    msgs.append({"role": "tool", "tool_call_id": r.id, "name": r.name, "content": str(out)})
            elif ev.author == "ops" and text:
                msgs.append({"role": "assistant", "content": text})
                prose = text
            if CUR["answer"] is not None or calls >= MAX_CALLS:
                break
    finally:
        await agen.aclose()
    answer = CUR["answer"]
    via = "tool" if answer is not None else ("prose" if prose is not None else None)
    if answer is None:
        answer = prose
    ok = ws.score(answer, via, truth)
    return {
        "arm": ARM,
        "session": seed,
        "task": ti,
        "kind": kind,
        "question": q,
        "truth": truth,
        "answer": answer,
        "via": via,
        "right": ok,
        "tool_calls": calls,
        "bad_calls": bad,
        "tools": tools,
        "prompt_n": prompt_n,
        "wall_s": round(time.time() - t0, 2),
        "messages": msgs,
    }


async def main():
    path = os.path.join(OUT, "tasks.jsonl")
    done = set()
    if os.path.exists(path):
        done = {(r["arm"], r["session"], r["task"]) for r in map(json.loads, open(path))}
    todo = [(s, ti) for s in range(FIRST, FIRST + N) for ti in range(ws.TASKS) if (ARM, s, ti) not in done]
    if not todo:
        print(f"{ARM}: done", flush=True)
        return
    srv = start()
    out = open(path, "a")
    try:
        for s in sorted({s for s, _ in todo}):
            files, tasks = ws.workspace(s)
            for ti, (kind, q, truth) in enumerate(tasks):
                if (s, ti) not in todo:
                    continue
                try:
                    row = await task(s, ti, kind, q, truth, files)
                except Exception as x:
                    row = {
                        "arm": ARM,
                        "session": s,
                        "task": ti,
                        "kind": kind,
                        "question": q,
                        "truth": truth,
                        "right": False,
                        "error": repr(x)[:300],
                    }
                out.write(json.dumps(row) + "\n")
                out.flush()
                print(
                    f"{time.strftime('%T')} {ARM} s{s} t{ti} {kind}: {'ok ' if row['right'] else 'BAD'} "
                    f"{str(row.get('answer', row.get('error')))!r:.40} calls {row.get('tool_calls')}",
                    flush=True,
                )
    finally:
        srv.terminate()
        srv.wait()


asyncio.run(main())
