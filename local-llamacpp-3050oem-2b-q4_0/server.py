"""Local llama.cpp lifecycle and inference MCP server — RTX 3050 OEM, Gemma 4 E2B q4_0.

Forked 2026-10-13 from local-llamacpp-1650ti-2b-q4_0 onto the RTX 3050 OEM (GA106,
sm_86, 8 GiB) in the host `gpu`. Like every `local` rig, there is no control plane. The card is in the machine. Nothing here provisions capacity,
waits for it, discovers an endpoint, or releases anything.

So the tools that dominate a sibling's server.py — find_tpu, create_*_queued_resource,
manage_queued_resource, the zone-status skip list — have no analogue and are
deliberately absent. If a `find_*` tool ever appears in this file, the rig has the
wrong name (NAMING.md, "`local` is the absence of a control plane").

What is left is the half that is actually the same everywhere: start the model
server, check it, ask it something, and report what the hardware is doing.

MEMORY, BECAUSE IT IS THE ONLY REAL CONSTRAINT HERE: the artifact is 2.62 GB on
disk but only ~1.2 GiB has to be resident, because per_layer_token_embd (1.32 GB,
50% of the file) is created with TENSOR_READ_LAZY in llama.cpp's
src/models/gemma4.cpp and served by GET_ROWS out of the mmap. Full offload fits a
4 GiB card, so this 8 GiB card has room for far more KV or a second model. Do not "fix" a memory worry by lowering
N_GPU_LAYERS or passing --no-mmap; the second one breaks the mechanism outright.
See CLAUDE.md.

STATUS 2026-10-13: first light on the exact Q4_0 GGUF (v2). tpu.env's
LLAMA_CPP_COMMIT is authoritative.
"""

import asyncio
import logging
import os
import signal
import subprocess
from pathlib import Path
from typing import Optional

import httpx
from dotenv import load_dotenv
from mcp.server.mcpserver import MCPServer

from attest import EXPECTED_DEVICE, attest_port, describe, mismatch
from attest import pid_owning_port as _pid_owning_port

RIG_DIR = Path(__file__).resolve().parent
load_dotenv(RIG_DIR / "tpu.env")

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

# The registered key prefixes every tool name, so it must match the directory or
# two loaded rigs are indistinguishable at the call site (root CLAUDE.md).
RIG_NAME = RIG_DIR.name
MCP_SERVER_NAME = os.environ.get("MCP_SERVER_NAME", RIG_NAME)

MODEL_NAME = os.environ.get("MODEL_NAME", "xbill9/gemma-4-E2B-it-qat-q4_0-exact-gguf")
MODEL_PATH = os.environ.get("MODEL_PATH", "")
LLAMA_SERVER_BIN = os.environ.get("LLAMA_SERVER_BIN", "")
HOST = os.environ.get("HOST", "127.0.0.1")
PORT = os.environ.get("PORT", "8080")
ENDPOINT = os.environ.get("ENDPOINT", f"http://{HOST}:{PORT}")
N_GPU_LAYERS = os.environ.get("N_GPU_LAYERS", "99")
CONTEXT_SIZE = os.environ.get("CONTEXT_SIZE", "8192")
KV_CACHE_TYPE = os.environ.get("KV_CACHE_TYPE", "f16")
FLASH_ATTENTION = os.environ.get("FLASH_ATTENTION", "1")
THREADS = os.environ.get("THREADS", "4")
THREADS_BATCH = os.environ.get("THREADS_BATCH", "8")
PARALLEL_SLOTS = os.environ.get("PARALLEL_SLOTS", "1")
# Thinking on/off/auto for the whole server; tpu.env explains why it is off.
REASONING = os.environ.get("REASONING", "off")
METRICS = os.environ.get("METRICS", "0")
# Passed as -ot when set. tpu.env puts per_layer_token_embd on the card; see there.
OVERRIDE_TENSORS = os.environ.get("OVERRIDE_TENSORS", "")
# Speculative decoding with Google's E2B assistant drafter; tpu.env has the numbers.
SPEC_DRAFT_MODEL = os.environ.get("SPEC_DRAFT_MODEL", "")
SPEC_DRAFT_N_MAX = os.environ.get("SPEC_DRAFT_N_MAX", "2")
# GPU-side token picking; see tpu.env, BACKEND_SAMPLING.
BACKEND_SAMPLING = os.environ.get("BACKEND_SAMPLING", "0")

RUN_DIR = RIG_DIR / "run"
PID_FILE = RUN_DIR / "llama-server.pid"
LOG_FILE = RUN_DIR / "llama-server.log"

mcp = MCPServer(MCP_SERVER_NAME)


async def run_command(cmd: list[str], timeout: int = 120) -> tuple[int, str, str]:
    """Run a command with no shell. Never shell=True — see CLAUDE.md."""
    try:
        proc = await asyncio.create_subprocess_exec(
            *cmd,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        stdout, stderr = await asyncio.wait_for(proc.communicate(), timeout=timeout)
        return proc.returncode or 0, stdout.decode(errors="replace"), stderr.decode(errors="replace")
    except asyncio.TimeoutError:
        return 124, "", f"timed out after {timeout}s"
    except FileNotFoundError:
        return 127, "", f"not found: {cmd[0]}"


def _pidfile_pid() -> Optional[int]:
    """The pid this server recorded when it started llama-server, if still alive.

    Checked against /proc rather than trusted, because a stale pid file outlives
    a Ctrl-C and there is no control plane here to ask for the truth.
    """
    if not PID_FILE.exists():
        return None
    try:
        pid = int(PID_FILE.read_text().strip())
    except (ValueError, OSError):
        return None
    return pid if Path(f"/proc/{pid}").exists() else None


def _read_pid() -> Optional[int]:
    """The running llama-server's pid, or None if nothing is serving.

    Two sources, in order: the pid file `start_model_server` writes, then the
    process actually holding the listening socket on PORT.

    THE PID FILE ALONE IS NOT ENOUGH, AND IT FAILS IN BOTH DIRECTIONS. It goes
    stale when a server dies (handled above, since 2026-09-03), and it is simply
    ABSENT whenever the server was started any other way — which is the normal
    case here, not an edge one: `make serve` is foreground by design and writes
    no pid file at all. Before 2026-09-08 that absence was read as "not running",
    so against a healthy server `model_server_status` returned ❌ and, worse,
    `stop_model_server` returned "✅ Not running." while the process kept the
    card. `make status` curls /health directly and disagreed with both.
    """
    pid = _pidfile_pid()
    if pid is not None:
        return pid
    try:
        return _pid_owning_port(int(PORT))
    except ValueError:  # PORT unparseable; nothing to discover against
        return None


@mcp.tool()
async def gpu_status() -> str:
    """Report the local GPU: name, compute capability, VRAM total/used/free, driver."""
    rc, out, err = await run_command(
        [
            "nvidia-smi",
            "--query-gpu=name,compute_cap,memory.total,memory.used,memory.free,driver_version",
            "--format=csv,noheader",
        ],
        timeout=30,
    )
    if rc != 0:
        return f"❌ nvidia-smi failed (rc={rc}): {err.strip() or out.strip()}"

    line = out.strip()
    body = [f"📡 **GPU** — `{RIG_NAME}`", "", f"```\n{line}\n```", ""]

    # sm_75 is shared with the T4 rigs and the cards are NOT equivalent: the T4 is
    # TU104 and has tensor cores, TU116/TU117 has none. Say so at the point of use
    # rather than hoping the reader checks CLAUDE.md.
    if "1650" in line or "1660" in line:
        body.append(
            "⚠️  GTX 16-series (TU116/TU117): compute capability 7.5 but **no tensor "
            "cores**. Do not compare throughput against the T4-based `g4dn`/`g5g` "
            "rigs on the strength of a matching compute capability."
        )
    return "\n".join(body)


@mcp.tool()
async def model_info() -> str:
    """Report the configured checkpoint, where it is, and the resident-vs-lazy split."""
    path = Path(MODEL_PATH) if MODEL_PATH else None
    if path is None:
        return "❌ MODEL_PATH is unset. It is set in `tpu.env`, which is the source of truth."
    if not path.exists():
        return f"❌ Model file not found: `{path}`\n\nSet `MODEL_PATH` in `tpu.env`."

    size_gb = path.stat().st_size / 1e9
    return (
        f"📡 **Model** — `{RIG_NAME}`\n\n"
        f"- **Name:** `{MODEL_NAME}`\n"
        f"- **Path:** `{path}`\n"
        f"- **On disk:** {size_gb:.2f} GB\n"
        f"- **Quantization:** every weight matrix is Q4_0, embeddings included — the exact "
        f"rebuild of Google's GGUF on the QAT grid (v2, 2026-09-29). Only 1.1 MB of F32 "
        f"norms is stored otherwise.\n"
        f"- **Resident on GPU:** 1223.91 MiB of weights (measured). `per_layer_token_embd` "
        f"(1.32 GB, 50% of the file) is `TENSOR_READ_LAZY` and is served by GET_ROWS out "
        f"of the mmap.\n\n"
        f"Run `inspect_gguf.py` to re-derive the split from the artifact rather than "
        f"trusting these numbers."
    )


def _server_command(context_size: Optional[str] = None) -> list[str]:
    """The llama-server argv. Must carry the same flags as `make serve`.

    A test enforces that parity: on 2026-09-10 this list lacked -fa, -t and
    --parallel and the MCP-started server came up with 4 slots and 6 threads.
    """
    cmd = [
        LLAMA_SERVER_BIN,
        "-m",
        MODEL_PATH,
        "--host",
        HOST,
        "--port",
        str(PORT),
        "-ngl",
        str(N_GPU_LAYERS),
        "-c",
        str(context_size or CONTEXT_SIZE),
        "-ctk",
        KV_CACHE_TYPE,
        "-ctv",
        KV_CACHE_TYPE,
        "-fa",
        FLASH_ATTENTION,
        "-t",
        THREADS,
        "-tb",
        THREADS_BATCH,
        # llama.cpp splits -c across slots, and its default is more than one.
        "--parallel",
        PARALLEL_SLOTS,
        "--reasoning",
        REASONING,
    ]
    # llama.cpp serves /metrics only when asked; without this it answers 501.
    # Operational visibility only — see tpu.env, METRICS, for why it must not
    # become the benchmark decode source.
    if METRICS == "1":
        cmd.append("--metrics")
    if OVERRIDE_TENSORS:
        cmd += ["-ot", OVERRIDE_TENSORS]
    if SPEC_DRAFT_MODEL:
        cmd += ["-md", SPEC_DRAFT_MODEL, "--spec-type", "draft-mtp", "-ngld", "all",
                "--spec-draft-n-max", SPEC_DRAFT_N_MAX]
    if BACKEND_SAMPLING == "1":
        cmd.append("--backend-sampling")
    # NOTE: no --no-mmap, ever. TENSOR_READ_LAZY "requires mmap for now", so
    # disabling it forces the 1.32 GB per-layer embedding tensor to be
    # materialised and turns a comfortable fit into an OOM.
    return cmd


def _spawn_detached(cmd: list[str]) -> int:
    """Start llama-server as a daemon that OUTLIVES this process, and return its pid.

    DELIBERATELY NOT asyncio.create_subprocess_exec, which is what `run_command`
    uses and what this did until 2026-09-16. Asyncio's subprocess transport KILLS
    a live child when it is torn down: BaseSubprocessTransport.__del__ calls
    close(), and close() calls _proc.kill() on a child that has not exited.
    `start_new_session=True` does not save it -- MEASURED 2026-09-16, a spawned
    `sleep 60` is dead within a second of the interpreter exiting.

    So a server started through this tool did not survive, while `make serve` (a
    plain exec) was unaffected. That is very likely why "no pid file" is
    documented here as the NORMAL case: the path that writes one could not leave
    a server running.

    subprocess.Popen only warns when collected with a live child; it does not
    kill it. Still no shell -- the rule in CLAUDE.md is against shell=True, not
    against the module.
    """
    with open(LOG_FILE, "ab") as log:
        proc = subprocess.Popen(
            cmd,
            stdout=log,
            stderr=log,
            stdin=subprocess.DEVNULL,
            start_new_session=True,
        )
    return proc.pid


@mcp.tool()
async def start_model_server(context_size: Optional[str] = None) -> str:
    """Start llama-server on the local GPU. No-op if it is already running."""
    if not LLAMA_SERVER_BIN or not Path(LLAMA_SERVER_BIN).exists():
        return f"❌ llama-server not found at `{LLAMA_SERVER_BIN}`. Set `LLAMA_SERVER_BIN` in `tpu.env`."
    if not MODEL_PATH or not Path(MODEL_PATH).exists():
        return f"❌ Model not found at `{MODEL_PATH}`. Set `MODEL_PATH` in `tpu.env`."

    existing = _read_pid()
    if existing is not None:
        return f"✅ Already running (pid {existing}) at {ENDPOINT}. Use `stop_model_server` first to restart."

    RUN_DIR.mkdir(exist_ok=True)
    cmd = _server_command(context_size)
    pid = _spawn_detached(cmd)
    PID_FILE.write_text(str(pid))
    return (
        f"📡 Started llama-server (pid {pid}) → {ENDPOINT}\n\n"
        f"```\n{' '.join(cmd)}\n```\n\n"
        f"Loading is not instant. Poll `model_server_status`; log at `{LOG_FILE}`."
    )


@mcp.tool()
async def stop_model_server() -> str:
    """Stop the running llama-server. Teardown is complete — nothing is billed here."""
    pid = _read_pid()
    if pid is None:
        PID_FILE.unlink(missing_ok=True)
        return "✅ Not running."
    # `_read_pid` now also finds a server this process did not start, so this
    # stops a `make serve` too. It used to return "✅ Not running." at a live
    # process holding the card — a success message for a teardown that did not
    # happen, which is the worse half of the 2026-09-08 pid-file bug.
    discovered = _pidfile_pid() is None
    try:
        os.kill(pid, signal.SIGTERM)
    except OSError as exc:
        return f"❌ Could not signal pid {pid}: {exc}"
    PID_FILE.unlink(missing_ok=True)
    origin = f" — found on port {PORT}, not started through this server" if discovered else ""
    return f"✅ Sent SIGTERM to llama-server (pid {pid}){origin}. VRAM is released on exit."


@mcp.tool()
async def model_server_status() -> str:
    """Check whether llama-server is up, and whether the process serving is THIS arm."""
    # /health DECIDES, the pid annotates. The endpoint is a known literal here
    # rather than the end of a QR -> node -> external IP chain, so probing it
    # costs nothing and it is the actual claim this tool makes. Gating on the pid
    # first is what made this return ❌ against a healthy server on 2026-09-08.
    pid = _read_pid()
    if pid is None:
        who = "pid unknown"
    elif _pidfile_pid() == pid:
        who = f"pid {pid}"
    else:
        who = f"pid {pid}, found on port {PORT} — not started through this server, so `{LOG_FILE}` may not be its log"

    # UP IS NOT THE SAME QUESTION AS OURS. The CPU twin serves the same model on
    # this same port -- that shared endpoint is what makes the two comparable --
    # so the device, read off the live process, decides the prefix.
    try:
        att = attest_port(int(PORT))
    except ValueError:
        att = {"serving": False, "port": PORT}
    wrong_arm = mismatch(att)

    try:
        async with httpx.AsyncClient(timeout=10) as client:
            resp = await client.get(f"{ENDPOINT}/health")
    except httpx.HTTPError as exc:
        if pid is None:
            return f"❌ llama-server is not running. Endpoint would be {ENDPOINT}."
        return f"📡 Process is up ({who}) but {ENDPOINT} is not answering yet ({exc}). Still loading?"

    if resp.status_code != 200:
        return f"📡 Reachable at {ENDPOINT} ({who}) but `/health` → {resp.status_code}. Still loading?"

    if wrong_arm:
        return (
            f"❌ **Healthy, but it is not this arm.** {wrong_arm}\n\n"
            f"`/health` → 200 at {ENDPOINT}, so something IS serving — it is the "
            f"`{att.get('device')}` arm, and this rig is `{EXPECTED_DEVICE}`. A number "
            f"taken now would be labelled with the wrong device.\n\n"
            f"Stop it (`stop_model_server`) and start this arm, or measure it from the "
            f"rig it belongs to."
        )
    return f"✅ Serving at {ENDPOINT} ({who}). `/health` → 200.\n\nArm attested **{att['device']}** — {describe(att)}"


@mcp.tool()
async def query_model(prompt: str, max_tokens: int = 1024) -> str:
    """Send a chat completion to the local endpoint and return the reply.

    Uses /v1/chat/completions, not /v1/completions — raw completions return an
    empty string on `-it` checkpoints (root CLAUDE.md).

    GEMMA 4 IS A REASONING MODEL AND THIS IS THE SECOND WAY TO GET AN EMPTY
    STRING HERE. llama.cpp routes the thinking block to `reasoning_content` and
    leaves `content` empty until it closes. MEASURED 2026-09-03: "Name three TPU
    generations" spent 1274 characters reasoning before writing 22 characters of
    answer, so at max_tokens=64 the reply is `finish_reason: length` with an
    EMPTY content and a truncated thought. That reads as a broken deploy and is
    not one — hence the 1024 default, and the explicit report below.
    """
    # The CPU twin serves the same model on this same port, so "did I get a reply"
    # does not establish which device produced it.
    try:
        wrong_arm = mismatch(attest_port(int(PORT)))
    except ValueError:
        wrong_arm = None
    if wrong_arm:
        return (
            f"❌ Refusing to query: {wrong_arm}. This rig is the `{EXPECTED_DEVICE}` arm. "
            f"Use `model_server_status` for the full attestation."
        )

    payload = {
        "model": MODEL_NAME,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
    }
    try:
        async with httpx.AsyncClient(timeout=180) as client:
            resp = await client.post(f"{ENDPOINT}/v1/chat/completions", json=payload)
        if resp.status_code != 200:
            return f"❌ {resp.status_code} from {ENDPOINT}: {resp.text[:500]}"
        data = resp.json()
        choice = data["choices"][0]
        message = choice["message"]
        text = message.get("content") or ""
        reasoning = message.get("reasoning_content") or ""
        usage = data.get("usage", {})
        timings = data.get("timings", {})

        if not text and reasoning:
            return (
                f"📡 **Reasoning only — no answer yet.** `finish_reason: "
                f"{choice.get('finish_reason')}` after {usage.get('completion_tokens', '?')} tokens, "
                f"all of them thinking.\n\n"
                f"This is Gemma 4 reasoning, not a broken server. Re-run with a larger "
                f"`max_tokens` (currently {max_tokens}).\n\n"
                f"<details>\n\n{reasoning[:800]}\n\n</details>"
            )

        parts = ["✅ **Reply**", "", text, "", "---"]
        if reasoning:
            parts.append(f"_(plus {len(reasoning)} chars of reasoning, suppressed)_")
        parts.append(
            f"prompt {usage.get('prompt_tokens', '?')} tok · "
            f"completion {usage.get('completion_tokens', '?')} tok"
            + (f" · {timings['predicted_per_second']:.1f} tok/s" if "predicted_per_second" in timings else "")
        )
        return "\n".join(parts)
    except httpx.HTTPError as exc:
        return f"❌ Could not reach {ENDPOINT}: {exc}. Is llama-server running?"
    except (KeyError, IndexError, ValueError) as exc:
        return f"❌ Unexpected response shape from {ENDPOINT}: {exc}"


@mcp.tool()
async def attest_arm() -> str:
    """Report which binary is answering on the endpoint, read from /proc — not from config.

    Any llama-server on port 8080 answers the same way, whichever rig or build
    started it, and an HTTP response says nothing about which device produced it. Everything below is read off the live process, so a
    disagreement between `tpu.env` and reality shows up rather than being assumed
    away.
    """
    try:
        att = attest_port(int(PORT))
    except ValueError:
        return f"❌ PORT is not an integer: `{PORT}`"
    if not att["serving"]:
        return f"📡 Nothing is listening on port {PORT}. Expected arm: **{EXPECTED_DEVICE}** (`{RIG_NAME}`)."

    verdict = mismatch(att)
    lines = [
        f"{'❌' if verdict else '✅'} **Arm attested: {att['device']}** (this rig expects **{EXPECTED_DEVICE}**)",
        "",
        f"- **pid:** {att['pid']}",
        f"- **exe:** `{att['exe']}`",
        f"- **sha256:** `{att['exe_sha256'][:16]}…` — the pairing identity. Two arms are "
        f"comparable only if they were built from one commit; the hash is what actually ran.",
        f"- **`-ngl`:** {att['n_gpu_layers']}",
        f"- **GPU libraries mapped:** {', '.join(att['gpu_libs']) if att['gpu_libs'] else 'none'}",
        f"- **CUDA_VISIBLE_DEVICES:** "
        f"{'(empty — devices hidden)' if att['cuda_visible_devices'] == '' else att['cuda_visible_devices'] or '(unset)'}",
        f"- **model:** `{att['model_arg']}`",
        f"- **threads:** `-t {att['threads']}` `-tb {att['threads_batch']}` · **ctx:** {att['ctx_size']}",
    ]
    if verdict:
        lines += ["", f"⚠️  {verdict}"]
    if att["device"] == "mixed":
        lines += [
            "",
            "⚠️  **mixed**: a GPU backend is mapped into the process AND `-ngl` is 0. "
            "That computes on the CPU but is not a clean CPU arm — the device is "
            "initialised and llama.cpp can still move large prefill batches onto it.",
        ]
    return "\n".join(lines)


@mcp.tool()
async def get_help() -> str:
    """List the tools this rig exposes."""
    tools = await mcp.list_tools()
    lines = [f"📡 **{MCP_SERVER_NAME}** — local llama.cpp rig, RTX 3050 OEM, Gemma 4 E2B q4_0", ""]
    for tool in tools:
        lines.append(f"- **{tool.name}** — {(tool.description or '').splitlines()[0]}")
    lines += [
        "",
        "No provisioning tools, by design: the hardware is local and there is no "
        'control plane to call. See NAMING.md, "`local` is the absence of a control plane".',
    ]
    return "\n".join(lines)


if __name__ == "__main__":
    mcp.run()
