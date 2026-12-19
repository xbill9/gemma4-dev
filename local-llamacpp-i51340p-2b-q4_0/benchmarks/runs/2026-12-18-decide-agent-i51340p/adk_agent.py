"""The workspace agent task (ws.py) as a Google ADK agent on the i5-1340P, adapter chosen per request.

    python3 adk_agent.py OUT_DIR ARM FIRST_SEED N_SEEDS SCALE     (resumable: skips tasks already in tasks.jsonl)

From local-llamacpp-1650ti-2b-q4_0/benchmarks/runs/2026-12-14-qlora-agent-1650ti/adk_agent.py. The server is
already up (serve.sh with --lora ... --lora-init-without-apply); SCALE is the adapter's strength sent with every
request, 0 = plain E2B, 1 = the agent adapter. No drafter. Same scoring, tools and limits (12 tool calls).
"""

import asyncio, json, os, sys, time
import ws
from google.adk.agents import LlmAgent
from google.adk.models.lite_llm import LiteLlm
from google.adk.runners import InMemoryRunner
from google.genai import types

OUT, ARM, FIRST, N, SCALE = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), float(sys.argv[5])
URL = "http://127.0.0.1:8080"
MAX_CALLS = 12

from adk_agent_tools import CUR, TOOLS


agent = LlmAgent(
    name="ops",
    instruction=ws.SYSTEM,
    tools=TOOLS,
    model=LiteLlm(model="openai/gemma", api_base=URL + "/v1", api_key="none",
                  extra_body={"lora": [{"id": 0, "scale": SCALE}]}, timeout=600),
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
        out.close()


asyncio.run(main())
