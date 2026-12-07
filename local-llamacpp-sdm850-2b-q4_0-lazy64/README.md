# local-llamacpp-sdm850-2b-q4_0-lazy64

`llama-server` from [`ggml-org/llama.cpp`](https://github.com/ggml-org/llama.cpp),
driven directly, serving
[`xbill9/gemma-4-E2B-it-lazy-capped64-q4_0-gguf`](https://huggingface.co/xbill9/gemma-4-E2B-it-lazy-capped64-q4_0-gguf)
on the **CPU only** of a Lenovo Yoga C630 (Snapdragon 850).

**Status 2026-12-07: serving. First light: decode 5.11 tok/s on the 4 Gold cores, prefill 9.40 on all 8**
(`benchmarks/runs/2026-12-07-first-light-sdm850`), the base weights' speed.
The sister of `../local-llamacpp-sdm850-2b-q4_0`: same machine, binary and flags,
with the lazy-capped64 fine-tune in place of the exact QAT Q4_0 GGUF.

| | |
| --- | --- |
| Platform | `local` — no control plane; the hardware is in this machine |
| Runtime | `llamacpp` — one process, one GGUF named on the command line |
| Hardware | `sdm850` — Snapdragon 850, 4 Kryo 385 Gold + 4 Silver, NEON, no dot product, 7.3 GiB RAM |
| Model | `2b` — `google/gemma-4-E2B-it` |
| Encoding | `q4_0` — every weight matrix Q4_0, on the QAT grid |
| Fine-tune | `lazy64` — LoRA trained on 64-token-capped GSM8K thinking ([lazy-gemma](https://github.com/xbill9/lazy-gemma)) |

## Quick start

```bash
make install     # pip install -r requirements.txt into the system python3
pip install cmake huggingface_hub
make build       # CPU-only llama.cpp (GGML_CUDA=OFF) at ~/llama.cpp/build-cpu
make download    # the GGUF, into MODEL_PATH's directory — public repo, no login
make info        # resident-vs-lazy split, read off the artifact
make serve       # llama-server in the foreground, -ngl 0, no CUDA device visible
make query       # one chat completion against 127.0.0.1:8081 — slow on a CPU
```

`tpu.env` is the source of truth. The directory name is documentation — never copy
a slot value into a flag.

## CPU only, enforced

`-ngl 0` and an empty `CUDA_VISIBLE_DEVICES` are hardcoded rather than configured,
and `start_model_server` refuses a llama-server binary built with a GPU backend.
Tests assert all three.

## Thread settings come from the parent

`-t 4 -tb 8` (decode on the 4 Gold cores) was measured on this host by
`local-llamacpp-sdm850-2b-q4_0` with the base weights; the tensor shapes here are
identical. See `CLAUDE.md`.

## Layout

```
tpu.env            source of truth — model, host, endpoint, serving flags
server.py          MCP server (`MCPServer`): CPU/model info, start/stop, status, query
inspect_gguf.py    re-derives the resident-vs-lazy split from the artifact
sweep.py           context x concurrency benchmark harness
Makefile           build / download / serve / status / query / info / test / lint
tests/             offline unittest suite
benchmarks/        schema + README synced from the monorepo root
```

## See also

`../MODELS.md` (E2B structure, KV cost), `../NAMING.md` (the `local` platform and
slot 3), `../local-llamacpp-sdm850-2b-q4_0/` (the base weights on this machine, with
measurements), `CLAUDE.md` (working notes for this rig).
