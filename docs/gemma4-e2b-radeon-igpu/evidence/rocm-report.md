# 2026-12-02 — ROCm on the Radeon iGPU (gfx90c), against Vulkan

**Answer: ROCm runs on this unsupported chip with one override, decodes level with Vulkan and
reads prompts at about 0.59x its speed, so Vulkan stays the serving backend.** The HIP build of
llama.cpp `7182ef71e` targets gfx900 and runs with `HSA_OVERRIDE_GFX_VERSION=9.0.0`; without the
override it aborts. Decode 31.68 tok/s against Vulkan's 32.47 (0.976x), prompt processing 204.39
against 347.13 (0.589x), same day. BFCL simple 368/400 through ROCm with and without the drafter,
against 369/400 through Vulkan.

## Setup

- **ROCm:** Debian sid packages, ROCm 6.4 (`libamdhip64-6 6.4.3-6`, `librocblas4 6.4.4-4`,
  `libhipblas2 6.4.4-1`, `hipcc 7.0.2+dfsg-6`; `host.txt`). `rocminfo` reports the GPU as `gfx90c`.
  gfx90c is not on AMD's supported-GPU list. Debian's rocBLAS ships kernels for gfx900 and none for
  gfx90c.
- **Build:** `make build-rocm`: `-DGGML_HIP=ON -DGPU_TARGETS=gfx900`, clang 21, `llama-server` and
  `llama-bench` in 456 s at `-j4`.
- **Override:** `HSA_OVERRIDE_GFX_VERSION=9.0.0` makes the runtime report the GPU as gfx900
  (`Device 0: AMD Radeon Graphics, gfx900:xnack+`). Without it: `ROCm error: invalid device
  function`, exit status 134 (`host.txt`). `make serve BACKEND=rocm` sets it.
- `run.sh`: llama-bench cells interleaved Vulkan / ROCm with Tctl ≤ 65 °C before each, then
  `make serve BACKEND=rocm` without and with the drafter (2 tokens), one chat request and BFCL simple
  (400) at concurrency 1 each, paired against `../2026-12-01-accuracy-r57530u` with `gen_compare.py`.
  The drafter arm was re-run alone (`ARMS=q4x-n2 SKIP_BENCH=1`).

## Speed (`results/`, llama-bench `-p 512 -n 128 -r 5`, `-ngl 99 -t 6`, f16 KV)

| cell | pp512 tok/s | tg128 tok/s |
| --- | ---: | ---: |
| Vulkan, fa 1 | 347.13 ± 1.56 | 32.47 ± 0.02 |
| ROCm, fa 1 | 204.39 ± 1.64 | 31.68 ± 0.10 |
| ROCm, fa 0 | 204.07 ± 2.06 | 30.12 ± 0.62 |
| Vulkan, fa 1, repeat | 348.00 ± 0.81 | 32.47 ± 0.02 |
| ROCm, fa 1, repeat | 195.08 ± 12.42 | 31.71 ± 0.02 |

ROCm decodes 0.976x Vulkan and processes prompts 0.589x (0.561x on the repeat). Flash attention
off costs ROCm 5% of decode.

## Memory

ROCm leaves the carve-out almost empty and allocates in GTT (system memory the GPU maps):

| | carve-out ("VRAM") | GTT |
| --- | ---: | ---: |
| before the server | 375 MiB | 66 MiB |
| ROCm server up, no drafter | 376 MiB | 1,630 MiB |
| ROCm server up, drafter | 370 MiB | 1,690 MiB |
| Vulkan server up, no drafter (first light) | 1,616 MiB | 1,563 MiB |

## BFCL simple, 400 questions

| arm | right | ROCm vs Vulkan (95% range) | only Vulkan right | only ROCm right | same reply |
| --- | ---: | ---: | ---: | ---: | ---: |
| no drafter | 368 = 0.920 | −0.003 (−0.010 to +0.005) | 2 | 1 | 393 / 400 |
| drafter, 2 tokens | 368 = 0.920 | −0.003 (−0.013 to +0.007) | 3 | 2 | 391 / 400 |

Same reply = same text and same parsed function calls (`calls-compare.txt`). On Vulkan the drafter
changes no reply (400/400); on ROCm it changes 8. Different kernels round differently, which most likely flips a few
greedy choices (not traced per token); every range includes zero.

| arm | time asking, s | median decode tok/s | median prompt tok/s | drafted tokens accepted |
| --- | ---: | ---: | ---: | ---: |
| ROCm, no drafter | 1,089 | 28.78 | 101.0 | — |
| ROCm, drafter | 1,031 | 37.81 | 96.1 | 0.927 |
| Vulkan, no drafter | 769 | 29.13 | 197.5 | — |
| Vulkan, drafter | 585 | 50.45 | 200.5 | 0.932 |

BFCL takes 1.416x as long through ROCm without the drafter and 1.762x with it, because its requests
are short and prompt processing is a large share of each. The drafter shortens the ROCm pass 1.056x
against Vulkan's 1.315x: the same share of drafted tokens is accepted, and decode per reply gains
1.314x on ROCm against 1.732x on Vulkan. Checking a draft is a small batch through the model, which
ROCm runs slower here, as it does prompts; that mechanism is inferred, not profiled. The first chat
request after the drafter server started decoded at 18.53 tok/s; the BFCL medians are the figure.

## What it means for the rig

`BACKEND=vulkan` stays the default. ROCm is usable on gfx90c through the gfx900 override and gives
the same answers, but Vulkan is as fast on decode, 1.70x on prompts, needs no override and nothing
beyond Mesa.
