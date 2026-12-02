# CLAUDE.md — local-llamacpp-i51335u-2b-q4_0

Guidance for working inside this rig. The siblings are not layers; nothing is
imported across a rig boundary. Read this file before changing anything.

## What this rig is

`llama-server` from `ggml-org/llama.cpp`, driven directly, serving the **exact Q4_0
GGUF** of Gemma 4 E2B-it (`xbill9/gemma-4-E2B-it-qat-q4_0-exact-gguf`, v2) on the
**Iris Xe integrated GPU** of a Lenovo Yoga 7 14IRL8 (Core i5-1335U), through
llama.cpp's **Vulkan** backend on Mesa ANV. No CUDA, no SYCL, no control plane.
Sibling of `local-llamacpp-r57530u-2b-q4_0` (the Radeon iGPU rig): same commit,
same GGUF, same Makefile shape; slot 3 is the only slot that differs.
On this host two more rigs serve the same GGUF on the same iGPU through other llama.cpp
backends: `local-llamacppsycl-i51335u-2b-q4_0` (0.72x this rig's generation) and
`local-llamacppopenvino-i51335u-2b-q4_0` (level). This rig keeps plain `llamacpp` (`NAMING.md`, slot 2).

**STATUS 2026-12-02: first light on `7182ef71e`.** Every layer runs on the iGPU.
pp512 **359.8** t/s and tg128 **20.65** tok/s on the iGPU at `-fa 0`, against
98.3 / 25.98 for the CPU build at `-t 12`: **the iGPU reads prompts 3.66x the CPU
and generates 0.79x it** (`benchmarks/runs/2026-12-02-first-light-i51335u`).
`make serve` is the iGPU arm, `make serve-cpu` the CPU arm from the same binary.
**No drafter**: on two prompts it gave 0.97x / 0.77x on the iGPU. Answer quality
not yet measured here.

## This host

| | |
| :--- | :--- |
| Machine | Lenovo **Yoga 7 14IRL8**, bare metal, nvme + ext4, hostname `debian13u` |
| CPU | Intel Core **i5-1335U**, 2 P-cores (4.6 GHz, HT) + 8 E-cores (3.4 GHz), 12 threads, `avx2 fma avx_vnni`, no AVX-512 |
| GPU | Intel Iris Xe Graphics (RPL-U), PCI `8086:a7a1`, i915, 100–1,250 MHz; llama.cpp: fp16, int dot, no bf16, no matrix cores |
| Memory | 8 GiB LPDDR5 (rated 6400, configured 5200 MT/s), **unified**; kernel reports 5.6 GiB available; one 4.14 GiB Vulkan heap |
| OS | Debian forky/sid, kernel 7.4.0-rc5, gcc 16.2.0, Mesa 26.2.8 |

`make gpu-freq` reads i915's clock. The iGPU and the CPU share one memory bus and
one power limit; do not expect discrete-GPU ratios.

## Settings that differ from the Radeon sibling (measured here)

- **`FLASH_ATTENTION=0`** on the iGPU: 1.16x generation and 1.39x prompt over `-fa 1`.
- **CPU arm `-t 12`**, best on both tests (the Radeon host's best was `-t 6`).
- **`SPEC_DRAFT_MODEL` empty.** `make draft` still fetches the drafter to `SPEC_DRAFT_PATH`.

## The model and the memory budget

`per_layer_token_embd` (1.321 GB, half the file) is `TENSOR_READ_LAZY` and stays
in the mmap; it is never uploaded. `make info` re-derives the split.
**Never pass `--no-mmap`.** `make verify` checks the SHA-256 in `tpu.env`.
`CACHE_RAM=512` is kept from the sibling (its 5.8 GiB host was OOM-killed at
llama-server's default); on this 5.6 GiB host it is untested at the default.

## Building llama.cpp

`LLAMA_CPP_DIR` (`~/llama.cpp-7182ef7`) is this host's clone at `7182ef71e`.
`build-vulkan` serves; `build-cpu` has no GPU backend compiled in. Needs
`cmake glslc libvulkan-dev spirv-headers` (and `vulkan-tools` for `vulkaninfo`).
`BUILD_JOBS` defaults to 4. **Never a bare `-j`.**

## Conventions

- System `python3` (pyenv here), `python3 -m pip install -r requirements.txt`. **Never a virtualenv.**
- `tpu.env` is the source of truth and is committed. Never add `*.env` to `.gitignore`.
- The CPU governor is `powersave`; first light ran on it. Record the governor with every run.
- Mark anything not measured on this host as untested.

## Canonical root references

`@MODELS.md`, `@HARDWARE.md`, `@QUANTIZATION.md`, `@NAMING.md`,
`@RIG-ANALYSIS.md`. Read them before deriving their numbers here.
