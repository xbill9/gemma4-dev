# CLAUDE.md — local-llamacpp-r57530u-2b-q4_0

Guidance for working inside this rig. The siblings are not layers; nothing is
imported across a rig boundary. Read this file before changing anything.

## What this rig is

`llama-server` from `ggml-org/llama.cpp`, driven directly, serving the **exact Q4_0
GGUF** of Gemma 4 E2B-it (`xbill9/gemma-4-E2B-it-qat-q4_0-exact-gguf`, v2) on the
**Radeon integrated GPU** of a Lenovo Yoga 6 13ABR8 (Ryzen 5 7530U), through
llama.cpp's **Vulkan** backend on Mesa RADV. No CUDA, no ROCm, no control plane.

**STATUS 2026-12-01: serving on `7182ef71e`.** First light: tg128 **32.37** tok/s and pp512
348.18 t/s on the iGPU, 1.26x / 3.08x the CPU build at `-t 6`; 1,616 of 2,048 MiB carve-out
in use while serving at `-c 8192` (`benchmarks/runs/2026-12-01-first-light-r57530u`).
**It serves with the exact Q4_0 drafter at 2 drafted tokens**: 1.317x greedy (30.8 → 40.6
tok/s), code 1.89x, story 1.17x (`benchmarks/runs/2026-12-01-drafter-r57530u`).
**Answer quality matches the RTX 3050**: GSM8K 0.9014 without the drafter and 0.9030 with it, BFCL
simple 0.9225 in both; the drafter finishes GSM8K 1.49x sooner (`benchmarks/runs/2026-12-01-accuracy-r57530u`).
**Keep `CACHE_RAM=512`**: at llama-server's 8,192 MiB default prompt-cache cap the kernel's
out-of-memory killer ended the server mid-GSM8K on this 5.8 GiB host; with 512 the rest of the run
had no kill. The cache as the cause is inferred from that, not isolated.
**A ROCm arm exists and Vulkan stays the default**: gfx90c is unsupported by ROCm, so `make build-rocm`
targets gfx900 and `make serve BACKEND=rocm` runs with `HSA_OVERRIDE_GFX_VERSION=9.0.0` (without it:
`invalid device function`). Decode 31.68 tok/s against Vulkan's 32.47, prompts 204 against 347, BFCL
368/400 against 369, and the model sits in GTT rather than the carve-out (`benchmarks/runs/2026-12-02-rocm-r57530u`).

No MCP server and no `attest.py`: `tpu.env`, a Makefile and measurements, the
pattern of the 3050 LiteRT-LM and vLLM rigs. The siblings' `attest.py` reads CUDA
libraries out of `/proc/<pid>/maps`, which says nothing about a Vulkan process.

## This host

| | |
| :--- | :--- |
| Machine | Lenovo **Yoga 6 13ABR8** (DMI 83B2), bare metal, nvme + ext4, hostname `debian` |
| CPU | AMD Ryzen 5 **7530U**, Zen 3, 6 cores / 12 threads, `avx2 fma`, no AVX-512 |
| GPU | AMD Radeon Graphics, PCI `1002:15e7` (Barcelo), GCN 5 / Vega, **gfx90c**, sclk 400–2000 MHz |
| Memory | 8 GiB LPDDR4-4266 soldered, **unified**: BIOS carves 2 GiB "VRAM" out of it, the kernel sees ~5.8 GiB; GTT 2.82 GiB more is mappable by the GPU |
| OS | Debian sid, kernel 7.4.0-rc5+, gcc 16.2.0, Mesa 26.2.8 (RADV RENOIR) |

`make gpu-mem` reads amdgpu's own counters. **"VRAM" here is system RAM**, so a
model on the iGPU and the same model on the CPU compete for one memory bus; do not
expect discrete-GPU ratios.

## The model and the memory budget

`per_layer_token_embd` (1.321 GB, half the file) is `TENSOR_READ_LAZY` and stays
in the mmap; it is never uploaded. `make info` re-derives the split from the file.
**Never pass `--no-mmap`.** SHA-256 in `tpu.env`; `make verify` checks it.

## Building llama.cpp

`LLAMA_CPP_DIR` (`~/llama.cpp-7182ef7`) is this rig's own clone at `7182ef71e`,
the commit the 3050 and 1650 Ti E2B/12B rigs serve on. Two builds in it:

- `build-vulkan` — `GGML_VULKAN=ON`, the serving binary. Needs `glslc`,
  `libvulkan-dev`, `spirv-headers` from apt.
- `build-cpu` — no GPU backend compiled in, for the CPU arm, so a CPU number
  cannot include any GPU work whatever llama.cpp's offload rules are.

`BUILD_JOBS` defaults to 6. **Never a bare `-j`**: this host has ~5.8 GiB of RAM.

## Measuring here

- One APU, one cooler: the iGPU and the CPU share the package temperature
  (`k10temp` Tctl) and power limit. `bench.sh` waits for Tctl ≤ 65 °C before each
  cell and logs Tctl, GPU temperature, sclk and APU power around it.
- **Thermals:** iGPU cells end at Tctl 86 °C, CPU cells at 99–100 °C. This host idles at
  ~62 °C under the `performance` governor, so `COOL_C` is 65, not the 3050's 40.
- **CPU threads:** `-t 6` decodes 1.20x `-t 12` (25.68 vs 21.37 tok/s).
- `REASONING=off` as on every llama.cpp sibling; a request opts back in with
  `"chat_template_kwargs": {"enable_thinking": true}`.

## Conventions

- Use the system `python3` and install into it. **Never create a virtualenv.** On this
  host `python3` is pyenv's, so `apt install python3-numpy` does not reach it; use
  `python3 -m pip install -r requirements.txt` (`make info` needs numpy for gguf-py).
- `tpu.env` is the source of truth and is committed. Never add `*.env` to `.gitignore`.
- Mark anything not measured on this host as untested.

## Canonical root references

`@MODELS.md`, `@HARDWARE.md`, `@QUANTIZATION.md`, `@NAMING.md`,
`@RIG-ANALYSIS.md`. Read them before deriving their numbers here.
