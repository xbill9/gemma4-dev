# CLAUDE.md — local-llamacppsycl-i51335u-2b-q4_0

Guidance for working inside this rig. The siblings are not layers; nothing is
imported across a rig boundary. Read this file before changing anything.

## What this rig is

`llama-server` from `ggml-org/llama.cpp`, built with its **SYCL** backend (Intel
oneAPI, Level Zero), serving the **exact Q4_0 GGUF** of Gemma 4 E2B-it
(`xbill9/gemma-4-E2B-it-qat-q4_0-exact-gguf`, v2) on the **Iris Xe integrated GPU**
of a Lenovo Yoga 7 14IRL8 (Core i5-1335U). No control plane, no MCP server.

It is one of three rigs on this host that differ only in llama.cpp's GPU backend:
`local-llamacpp-i51335u-2b-q4_0` (Vulkan), this one, and
`local-llamacppopenvino-i51335u-2b-q4_0`. Same GGUF, same commit, same worktree,
one build directory each. Slot 2 carries the backend (`NAMING.md`, slot 2).

**STATUS 2026-12-02: first light on `7182ef71e`, the slowest of the three.**
pp512 216.67 t/s and tg128 14.91 tok/s at `-fa 0`, 0.60x / 0.72x Vulkan the same
day (`benchmarks/runs/2026-12-02-first-light-sycl-i51335u`). `-fa 0` is 1.11x
`-fa 1` here. Replies are coherent; answer quality not measured.

## This host

Same machine as the Vulkan rig; its `CLAUDE.md` has the table. Iris Xe (RPL-U),
8 GiB LPDDR5 shared with the CPU, 5.6 GiB available to the kernel. SYCL sees the
GPU as `[level_zero:gpu:0]`, 4,867 MiB.

## Building

`make build` adds `build-sycl` to `~/llama.cpp-7182ef7` (shared with the Vulkan and
OpenVINO rigs; this rig touches only its own build directory). Needs:

- Intel compute runtime from Debian: `intel-opencl-icd libze-intel-gpu1 libze1`.
- oneAPI from Intel's apt repo (`/etc/apt/sources.list.d/oneAPI.list`):
  `intel-oneapi-compiler-dpcpp-cpp intel-oneapi-mkl-devel intel-oneapi-dnnl-devel`
  (2026.2.1 / 2026.2 / 2026.1 installed; llama.cpp's doc verifies 2026.1).
- `cmake ninja-build`.

Every recipe sources `ONEAPI_SETVARS` first. The build took 8m38s at `-j3`;
`icpx` is memory-hungry, so keep `BUILD_JOBS` at 3–4 on this host.

## Conventions

- System `python3`, never a virtualenv. `tpu.env` is the source of truth.
- The CPU governor is `powersave`; record it with every run.
- Mark anything not measured on this host as untested.

## Canonical root references

`@MODELS.md`, `@HARDWARE.md`, `@QUANTIZATION.md`, `@NAMING.md`, `@RIG-ANALYSIS.md`.
