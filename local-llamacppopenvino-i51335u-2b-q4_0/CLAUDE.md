# CLAUDE.md — local-llamacppopenvino-i51335u-2b-q4_0

Guidance for working inside this rig. The siblings are not layers; nothing is
imported across a rig boundary. Read this file before changing anything.

## What this rig is

`llama-server` from `ggml-org/llama.cpp`, built with its **OpenVINO** backend,
serving the **exact Q4_0 GGUF** of Gemma 4 E2B-it
(`xbill9/gemma-4-E2B-it-qat-q4_0-exact-gguf`, v2) on the **Iris Xe integrated GPU**
of a Lenovo Yoga 7 14IRL8 (Core i5-1335U). The backend translates llama.cpp's
graphs into OpenVINO graphs, compiles them for the GPU and runs them through
Intel's OpenCL runtime. No control plane, no MCP server.

It is one of three rigs on this host that differ only in llama.cpp's GPU backend:
`local-llamacpp-i51335u-2b-q4_0` (Vulkan), `local-llamacppsycl-i51335u-2b-q4_0`,
and this one. Same GGUF, same commit, same worktree, one build directory each.
Slot 2 carries the backend (`NAMING.md`, slot 2).

**STATUS 2026-12-02: first light on `7182ef71e`, level with Vulkan.**
pp512 366.52 ± 40.35 t/s and tg128 20.78 tok/s against Vulkan's 359.78 / 20.65
the same day; through `llama-server` 1.04x Vulkan on two prompts
(`benchmarks/runs/2026-12-02-first-light-openvino-i51335u`). Replies are coherent;
answer quality not measured, and OpenVINO's own doc says accuracy validation for
quantized models is still in progress.

## Memory: the three switches in tpu.env are load-bearing

At default settings the backend is **killed by the OOM killer while loading** on
this 5.6 GiB host (RSS up to 4.6 GB). The rig serves with:

- `GGML_OPENVINO_DEVICE=GPU` — without it the backend runs on the CPU.
- `GGML_OPENVINO_MEMORY_OPTIMIZE=1` and `GGML_OPENVINO_SPILL_DIR=/home/xbill/ov-spill`
  (on nvme; never tmpfs) — streaming requantization and a disk-backed weight buffer.
- **`GGML_OPENVINO_RELEASE_WEIGHTS=0`** — `MEMORY_OPTIMIZE` alone releases host
  weights after the first compile, and the next graph (generation, after a prompt)
  then fails with `cannot compile a new graph after releasing host weights`.

Even so the peak is 3.54 GB RSS with 248 MiB left available. **Close Chrome before
long runs**, and do not raise `CONTEXT_SIZE` without watching memory.
`llama-bench` on this backend needs `-fa 1` (llama.cpp's `OPENVINO.md`).

## Building

`make build` adds `build-openvino` to `~/llama.cpp-7182ef7` (shared with the other
two rigs). Needs the OpenVINO 2026.4.1 runtime archive at `/opt/intel/openvino`
(the version llama.cpp's `OPENVINO.md` script pins at this commit; archive SHA-256
in `tpu.env`) and `ocl-icd-opencl-dev opencl-headers opencl-clhpp-headers
intel-opencl-icd ninja-build`. Every recipe sources `OPENVINO_SETUPVARS` first.

## Conventions

- System `python3`, never a virtualenv. `tpu.env` is the source of truth.
- The CPU governor is `powersave`; record it with every run.
- Mark anything not measured on this host as untested.

## Canonical root references

`@MODELS.md`, `@HARDWARE.md`, `@QUANTIZATION.md`, `@NAMING.md`, `@RIG-ANALYSIS.md`.
