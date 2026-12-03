# CLAUDE.md — local-llamacpp-i51235u-2b-q4_0

Guidance for working inside this rig. The siblings are not layers; nothing is
imported across a rig boundary. Read this file before changing anything.

## What this rig is

`llama-server` from `ggml-org/llama.cpp`, driven directly, serving the **exact Q4_0
GGUF** of Gemma 4 E2B-it (`xbill9/gemma-4-E2B-it-qat-q4_0-exact-gguf`, v2) on the
**Iris Xe integrated GPU** of a Samsung Galaxy Book2 360 (730QED, Core i5-1235U),
through llama.cpp's **Vulkan** backend on Mesa ANV. No CUDA, no SYCL, no control plane.
Sibling of `local-llamacpp-i51335u-2b-q4_0` (the 13th-gen Iris Xe rig): same commit,
same GGUF, same Makefile; slot 3 is the only slot that differs.

**STATUS 2026-12-02: first light on `7182ef71e`.** Every layer runs on the iGPU.
pp512 **358.3** t/s and tg128 **18.60** tok/s on the iGPU at `-fa 0`, against
68.5 / 22.08 for the CPU build at `-t 12`: **the iGPU reads prompts 5.23x the CPU
and generates 0.84x it** in llama-bench; through the server the two generate within
the CPU arm's run-to-run spread (up to 20%), the iGPU within 1%
(`benchmarks/runs/2026-12-02-first-light-i51235u`). `make serve` is the iGPU arm,
`make serve-cpu` the CPU arm from the same binary. **No drafter**: over six prompts it
gives 0.936x / 0.857x / 0.864x at 1 / 2 / 3 drafted tokens (code alone gains, up to 1.32x), at
the Radeon sibling's acceptance, because a drafted step costs 2.27x a plain one here against 1.48x
there (`benchmarks/runs/2026-12-02-drafter-i51235u`). **BFCL simple 0.9225** with and without
the drafter, identical calls on 400/400, the Radeon's score (`benchmarks/runs/2026-12-02-accuracy-i51235u`;
**GSM8K 0.8984** without it, level with the Radeon's 0.9014, McNemar p = 0.597). Through
`llama-server` prompts read fast for the first 5–12 requests and then at about 11–20 t/s, against
`llama-bench` pp100 264.86 t/s the same hour; GPU clock, heat and paging are ruled out, generation
is unaffected, and the cause inside the server is unmeasured. The host prompt cache (`CACHE_RAM`)
adds a ~6 s wait per request; `CACHE_RAM=0` took 0.875x the time on 40 GSM8K questions with
identical replies, untested at scale (`benchmarks/runs/2026-12-03-slowprompt-i51235u`).

## This host

| | |
| :--- | :--- |
| Machine | Samsung **730QED** (Galaxy Book2 360), bare metal, nvme + ext4, hostname `samsung` |
| CPU | Intel Core **i5-1235U**, 2 P-cores (4.4 GHz, HT) + 8 E-cores, 12 threads, `avx2 fma avx_vnni`, no AVX-512 |
| GPU | Intel Iris Xe Graphics (Alder Lake-UP3 GT2), PCI `8086:46a8`, i915, 100–1,200 MHz; llama.cpp: fp16, int dot, no bf16, no matrix cores |
| Memory | 8 GiB LPDDR4X-4267 (8 x 1 GiB), **unified**; 7.5 GiB to the kernel; one 5.59 GiB Vulkan heap |
| OS | Debian forky/sid, kernel 7.4.0-rc5, gcc 16.2.0, Mesa 26.2.8 |

`make gpu-freq` reads i915's clock. The iGPU and the CPU share one memory bus and
one power limit; do not expect discrete-GPU ratios. Against the i51335u sibling this
host differs in memory (LPDDR4X-4267 vs LPDDR5-5200) as well as CPU generation.

## Settings (measured here)

- **`FLASH_ATTENTION=0`** on the iGPU: 1.15x generation and 1.42x prompt over `-fa 1`.
- **CPU arm `-t 12`**, best on both tests.
- **`SPEC_DRAFT_MODEL` empty.** `make draft` still fetches the drafter to `SPEC_DRAFT_PATH`.
- **Override a `tpu.env` value as a make argument** (`make serve SPEC_DRAFT_MODEL=...`),
  not an environment variable: `include tpu.env` assigns every key, and a makefile
  assignment beats the environment. An exported `SPEC_DRAFT_MODEL` is silently ignored.

## The model and the memory budget

`per_layer_token_embd` (1.321 GB, half the file) is `TENSOR_READ_LAZY` and stays
in the mmap; it is never uploaded. `make info` re-derives the split.
**Never pass `--no-mmap`.** `make verify` checks the SHA-256 in `tpu.env`.
`CACHE_RAM=512` is kept from the siblings; untested here at the default.

## Building llama.cpp

`LLAMA_CPP_DIR` (`~/llama.cpp-7182ef7`) is this host's clone at `7182ef71e`.
`~/llama.cpp` is a different, older checkout (`efe3626b1`); this rig does not use it.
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
