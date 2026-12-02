---
title: "Gemma 4 E2B on a Laptop's Integrated Radeon GPU with llama.cpp Vulkan and a Speculative Drafter"
published: false
description: "Gemma 4 E2B in an exact Q4_0 GGUF runs on the Radeon iGPU of a Ryzen 5 7530U laptop at 32 tokens a second through llama.cpp's Vulkan backend, 41 with a 2-token drafter. It scores GSM8K 0.9014 and BFCL simple 0.9225, the same as an RTX 3050 on the same questions, and the drafter finishes GSM8K 1.49x sooner without changing the score."
tags: gemma, vulkan, llm, amd
cover_image: https://raw.githubusercontent.com/xbill9/gemma4-dev/main/docs/gemma4-e2b-radeon-igpu/devto-cover.6ea8c17c.jpg
---

Gemma 4 E2B runs on the integrated Radeon GPU of a Ryzen 5 7530U laptop through llama.cpp's Vulkan backend. The exact Q4_0 GGUF decodes at 32.37 tokens a second there, 1.26x the CPU of the same chip, and fits in the 2 GiB the BIOS sets aside for the GPU with 432 MiB to spare.

With the exact Q4_0 drafter proposing 2 tokens at a time, decoding averages 40.6 tokens a second over six prompts. On the full GSM8K and BFCL simple sets the laptop scores what an RTX 3050 desktop scores on the same questions, GSM8K 0.9014 and BFCL 0.9225. The drafter finishes GSM8K in 3.55 hours against 5.28, and changes two answers, both from wrong to right.

This article provides a step by step deployment guide for Gemma 4 E2B on the integrated GPU of a Ryzen 5 7530U laptop with llama.cpp and Vulkan, with a speed sweep of the drafter and a full GSM8K and BFCL run with and without it. The rig is a Makefile and a `tpu.env`, so serving is one command.

https://github.com/xbill9/gemma4-dev/tree/main/local-llamacpp-r57530u-2b-q4_0

---

#### The Findings

**The iGPU serves Gemma 4 E2B at 32.37 tokens a second.** That is `llama-bench` tg128 with every layer on the GPU. Prompt processing runs at 348 tokens a second, 3.08x the CPU of the same chip.

**The model needs 1.20 GiB on the GPU.** The GGUF is 2.605 GB, but its 1.321 GB per-layer embedding table stays in the memory-mapped file and is read from system RAM. Serving at an 8,192-token context holds 1,616 of the 2,048 MiB carve-out.

**A 2-token drafter is the fastest setting: 1.317x.** Over six prompts the drafter takes decoding from 30.8 to 40.6 tokens a second, and code reaches 1.89x. One drafted token gives 1.289x and three give 1.145x.

**Accuracy matches the RTX 3050.** GSM8K 1,189 of 1,319 and BFCL simple 369 of 400 without the drafter, the same counts as the 3050 rig. With the drafter, GSM8K 1,191 and BFCL 369.

**The drafter finishes GSM8K 1.49x sooner.** 79% of drafted tokens are accepted on GSM8K and 93% on BFCL, against 48% on the six chat prompts, because worked arithmetic and function calls are predictable text.

**What to do with it.**

- 🟢 Serve the exact Q4_0 GGUF on the iGPU with the drafter at 2 tokens: about 41 tokens a second, same answers.
- 🟢 Keep `-ngl 99` and the memory map: the per-layer table never has to fit in the carve-out.
- ⚠️ Cap llama-server's prompt cache at 512 MiB on an 8 GB laptop (`--cache-ram 512`).
- ❌ Three drafted tokens fall back to 1.145x: the third is accepted too rarely to pay for itself.

---

#### What Was Measured

Three runs on one laptop, all on llama.cpp `7182ef71e` with the same GGUF. First, `llama-bench` prompt and decode speed on the iGPU and on a CPU-only build of the same commit. Second, six chat prompts against `llama-server` with no drafter and with 1, 2 and 3 drafted tokens, three greedy passes each, then no drafter again. Third, all 1,319 GSM8K questions and all 400 BFCL simple questions through `llama-server`, one request at a time, with the drafter at 2 tokens and without it.

The RTX 3050 numbers come from that rig's own run of the same questions, with the same GGUF, the same drafter file at 2 tokens and the same token limits, on a CUDA build of llama.cpp `77c4540ce` at a 131,072-token context.

---

#### At This Point You Should Have…

- A machine with an AMD integrated GPU and a working Mesa RADV Vulkan driver, here a Lenovo Yoga 6 13ABR8 with a Ryzen 5 7530U
- `glslc`, `libvulkan-dev` and `spirv-headers` from apt, and cmake
- Python 3 with numpy, pyyaml and python-dotenv
- A clone of [gemma4-dev](https://github.com/xbill9/gemma4-dev)

---

#### Step 1 — The Machine

The GPU is the one inside the APU, a Barcelo part with gfx90c compute units. Its 2 GiB of "VRAM" is carved out of the laptop's 8 GiB, and the kernel sees the rest:

```
$ vulkaninfo --summary
	deviceName         = AMD Radeon Graphics (RADV RENOIR)
	driverInfo         = Mesa 26.2.8-1

$ free -m
               total        used        free      shared  buff/cache   available
Mem:            5776        1460        1099           8        3519        4315
```

The rig names the part `r57530u` in its directory, because an integrated GPU has no model number of its own. GPU and CPU share one memory bus, one cooler and one power limit.

---

#### Step 2 — Build llama.cpp with Vulkan

`make build` builds llama.cpp `7182ef71e` twice: with the Vulkan backend to serve, and with no GPU backend at all, so a CPU number cannot include any GPU work.

```
$ make build
$ ~/llama.cpp-7182ef7/build-vulkan/bin/llama-server --version
version: 0.7.0-dev (build 11699, commit 7182ef71e)
built with GNU 16.2.0 for Linux x86_64
```

`BUILD_JOBS` defaults to 6. A bare `-j` starts every compile at once, and 5,776 MiB of RAM does not hold that.

---

#### Step 3 — The Model and What Has to Fit

`make download` fetches the exact Q4_0 GGUF of Gemma 4 E2B, where every weight matrix is Q4_0, embeddings included. `make verify` checks it against the SHA-256 in `tpu.env`, and `make info` reads the file to show which part has to live on the GPU:

```
$ make verify
/home/xbill/models/gemma-4-E2B-it-qat-q4_0-exact-v2/gemma-4-E2B-it-q4_0-exact.gguf: OK

$ make info
  tensors:  541
  total:    2.605 GB
      1321.2 MB  per_layer_token_embd.weight  Q4_0    [8960, 262144]  <- LAZY, host-resident
  lazy (never on GPU):        1.321 GB  (51% of file)
  must be resident:           1.283 GB = 1.20 GiB
```

The per-layer embedding table is read a row at a time from the memory-mapped file, so it stays in system RAM. Never start the server with `--no-mmap`.

---

#### Step 4 — Serve on the iGPU

`make serve` runs `llama-server` with every layer on the GPU (`-ngl 99`), an 8,192-token context, f16 K/V cache and flash attention. `make query` sends one chat request:

```
$ make query > chat.json
$ python3 -c "import json;d=json.load(open('chat.json'));print(d['choices'][0]['message']['content']);print(d['timings']['predicted_per_second'])"
A TPU, or Tensor Processing Unit, is a specialized hardware accelerator designed to speed up machine learning workloads, particularly those involving matrix multiplications common in deep learning.
31.233501658398186
```

`make gpu-mem` reads the amdgpu driver's own counters, before the server starts and while it serves:

```
before: VRAM 220 / 2048 MiB  GTT 46 / 2888 MiB
serving: VRAM 1616 / 2048 MiB  GTT 1563 / 2888 MiB
```

GTT is system memory the GPU maps. The carve-out and the GTT both come out of the laptop's 8 GiB.

---

#### Step 5 — Speed on the GPU and the CPU

`llama-bench` with 512 prompt tokens and 128 generated, five repetitions per setting, the package cooled to 65 °C before each:

```
cell             backend     ngl          pp512 t/s        tg128 t/s
vk-fa1-f16       Vulkan       99    348.18 ±   1.21    32.37 ±  0.02
vk-fa0-f16       Vulkan       99    339.64 ±   1.04    31.82 ±  0.02
vk-fa1-q8        Vulkan       99    345.25 ±   1.44    31.68 ±  0.13
cpu-t6           CPU          -1    112.89 ±   1.09    25.68 ±  0.03
cpu-t12          CPU          -1    118.20 ±   2.86    21.37 ±  0.18
vk-fa1-f16-rep   Vulkan       99    348.85 ±   0.69    32.37 ±  0.03
```

The iGPU decodes 1.26x the CPU and processes prompts 3.08x as fast. Flash attention and an f16 K/V cache are the fastest GPU settings, by about 2%. On the CPU, six threads decode 1.20x as fast as twelve.

---

#### Step 6 — The Drafter

The exact Q4_0 drafter is a small model trained to guess Gemma 4 E2B's next tokens. `llama-server` lets it propose a few tokens, checks them in one pass of the full model, and keeps the ones the full model agrees with, so the reply comes out the same model's text, faster. `make draft` fetches it at a pinned revision and checks its SHA-256, and `make serve` loads it from `tpu.env`:

```
SPEC_DRAFT_MODEL=/home/xbill/models/gemma-4-E2B-it-qat-assistant/gemma-4-E2B-it-qat-assistant-q4_0-exact.gguf
SPEC_DRAFT_HF=xbill9/gemma-4-E2B-it-qat-assistant-q4_0-exact-gguf
SPEC_DRAFT_HF_REVISION=6188294ee6f23cedadd98013fa664b3e1ba7159f
SPEC_DRAFT_N_MAX=2
```

The server flags are `-md <drafter> --spec-type draft-mtp -ngld all --spec-draft-n-max 2`. `make serve SPEC_DRAFT_MODEL=` serves without it.

---

#### Step 7 — How Many Tokens to Draft

Six prompts, 256 tokens each, greedy, median of three passes, in tokens a second (speed against no drafter, share of drafted tokens accepted):

```
                             none                  q4x-n1                  q4x-n2                  q4x-n3              none-again
code         30.2 (1.00x) [0.00]    47.6 (1.58x) [0.90]    56.9 (1.89x) [0.85]    54.8 (1.82x) [0.78]    29.8 (0.99x) [0.00]
chat         30.8 (1.00x) [0.00]    39.7 (1.29x) [0.61]    39.9 (1.29x) [0.47]    34.4 (1.12x) [0.37]    29.6 (0.96x) [0.00]
story        30.9 (1.00x) [0.00]    36.9 (1.20x) [0.50]    36.2 (1.17x) [0.38]    28.6 (0.93x) [0.25]    29.5 (0.95x) [0.00]
explain      30.9 (1.00x) [0.00]    37.4 (1.21x) [0.53]    37.1 (1.20x) [0.40]    31.2 (1.01x) [0.31]    29.4 (0.95x) [0.00]
facts        30.9 (1.00x) [0.00]    40.1 (1.30x) [0.64]    41.1 (1.33x) [0.50]    38.4 (1.24x) [0.47]    29.4 (0.95x) [0.00]
summary      31.1 (1.00x) [0.00]    37.4 (1.20x) [0.51]    35.6 (1.15x) [0.36]    29.7 (0.96x) [0.29]    29.4 (0.95x) [0.00]
GREEDY geomean tok/s: {'none': 30.8, 'q4x-n1': 39.7, 'q4x-n2': 40.6, 'q4x-n3': 35.3, 'none-again': 29.5}
```

| Drafted tokens | Tokens / s | Against none | Accepted |
|---|---|---|---|
| none | 30.8 | 1.000x | — |
| 1 | 39.7 | 1.289x | 61% |
| 2 | 40.6 | 1.317x | 48% |
| 3 | 35.3 | 1.145x | 39% |

Two tokens is the fastest by a small margin, and the code prompt gains most. The second pass with no drafter reads 0.958x the first, so the laptop ran about 4% slower by the end of the sweep; the drafter settings ran in between, so their gains are if anything understated. At temperature 0.8 the 2-token drafter gives 1.256x.

---

#### Step 8 — GSM8K and BFCL, with and without the Drafter

The scorer sends every question to `/v1/chat/completions` one at a time, up to 2,048 tokens for GSM8K and 512 for BFCL, and checks the final number or the function call. The run log:

```
2026-12-01T21:53:01-05:00 START bfcl_simple none tctl=79
2026-12-01T21:57:18-05:00 END bfcl_simple none rc=0 tctl=78 {"task": "bfcl_simple", "max_tokens": 512, "n": 400, "right": 369, "accuracy": 0.9225, "errors": 0, "truncated": 0, "wall_s": 257.2}
2026-12-01T21:57:18-05:00 START gsm8k none tctl=78
2026-12-02T03:14:17-05:00 END gsm8k none rc=0 tctl=75 {"task": "gsm8k", "max_tokens": 2048, "n": 1319, "right": 1189, "accuracy": 0.9014, "errors": 0, "truncated": 3, "wall_s": 19018.5}
```

| Task | No drafter | Drafter, 2 tokens | Only one side right |
|---|---|---|---|
| GSM8K, 1,319 | 1,189 = 0.9014 | 1,191 = 0.9030 | 0 none, 2 drafter |
| BFCL simple, 400 | 369 = 0.9225 | 369 = 0.9225 | 0 and 0 |

The drafter changes the wording of 48 GSM8K replies out of 1,319 and of no BFCL reply; it changes two GSM8K answers, both from wrong to right. Pairing the two runs question by question, the difference in GSM8K is +0.002 with a 95% range of +0.000 to +0.004.

---

#### Step 9 — How Much Time the Drafter Saves

| Task | Arm | Tokens written | Time asking | Tokens / s | Accepted |
|---|---|---|---|---|---|
| GSM8K | none | 534,583 | 5.28 h | 28.11 | — |
| GSM8K | drafter | 534,449 | 3.55 h | 41.86 | 79% |
| BFCL | none | 12,772 | 769 s | 16.61 | — |
| BFCL | drafter | 12,772 | 585 s | 21.82 | 93% |

The drafter saves 104 minutes on one pass of GSM8K, 1.49x. That is more than the six-prompt sweep's 1.317x: on worked arithmetic 79% of drafted tokens are kept, against 48% on the chat prompts. BFCL replies are short function calls, 32 tokens on average, and the gain there is 1.31x.

---

#### 🔎 Tip: Cap the Prompt Cache on an 8 GB Laptop

`llama-server` keeps recent prompt states in system RAM, up to a cap that defaults to 8,192 MiB:

```
-cram, --cache-ram N                    set the maximum cache size in MiB (default: 8192, 0 for decision
```

This laptop has 5,776 MiB after the carve-out. At the default cap, after 1,215 GSM8K questions the server held 2.97 GB of anonymous memory and the kernel ended it:

```
Out of memory: Killed process 34519 (llama-server) total-vm:13058656kB, anon-rss:2965260kB, file-rss:2308kB, shmem-rss:0kB, UID:1000 pgtables:20344kB oom_score_adj:200
```

With `CACHE_RAM=512` in `tpu.env`, passed as `--cache-ram 512`, the rest of the run finished with no kill, and the server held 0.8 GiB of resident memory midway through the no-drafter GSM8K pass. The cache as the cause is inferred from that sequence; the server was not profiled.

---

#### Compare and Contrast

The same GGUF, drafter file and questions on an RTX 3050 desktop, CUDA build of llama.cpp `77c4540ce`:

| | GSM8K | BFCL simple | Only one side right (GSM8K) |
|---|---|---|---|
| 🥇 iGPU, drafter | 0.9030 | 0.9225 | 30 iGPU, 22 3050 |
| 🥈 iGPU, no drafter | 0.9014 | 0.9225 | 20 iGPU, 20 3050 |
| 🥈 RTX 3050, no drafter | 0.9014 | 0.9225 | — |
| RTX 3050, drafter | 0.8969 | 0.9250 | — |

- **iGPU against RTX 3050.** 🟢 Identical totals without the drafter. ⚠️ The totals agree and 40 GSM8K questions differ, 20 each way; each 95% range includes zero.
- **Drafter against none, on the iGPU.** 🟢 Same or better on every question, 1.49x faster on GSM8K. ⚠️ A second model to download and keep in the carve-out.

---

#### So, Which One?

Serve the exact Q4_0 GGUF on the iGPU with the drafter at 2 tokens. It decodes about a third faster than the model alone on chat, half again as fast on arithmetic, and the answers match the model alone and a desktop RTX 3050.

Use the CPU build only when the GPU is busy: it decodes at 25.68 tokens a second, 0.79x the iGPU, and its prompt processing is a third of the GPU's.

---

#### Summary

The goal of this article was to serve Gemma 4 E2B on a laptop's integrated Radeon GPU and check that it answers as well as a discrete GPU. The key to the solution was llama.cpp's Vulkan backend with the exact Q4_0 GGUF, its per-layer table left in the memory map, and the exact Q4_0 drafter at 2 tokens. The results were:

- 🟢 32.37 tokens a second on the iGPU, 1.26x the CPU of the same chip, in 1,616 of the 2,048 MiB carve-out.
- 🟢 40.6 tokens a second with the 2-token drafter over six prompts, 1.317x, and 1.89x on code.
- 🟢 GSM8K 0.9014 and BFCL simple 0.9225 without the drafter, the RTX 3050's scores on the same questions.
- 🟢 With the drafter, GSM8K 0.9030 and BFCL 0.9225 in 1.49x and 1.31x less time.
- ⚠️ `--cache-ram 512` keeps the server inside 8 GB of RAM through a full GSM8K run.

Scope: one Lenovo Yoga 6 13ABR8 with a Ryzen 5 7530U and its Radeon iGPU (Barcelo, gfx90c, Mesa 26.2.8 RADV, 2 GiB carve-out), Debian sid, kernel 7.4.0-rc5, llama.cpp `7182ef71e`, `xbill9/gemma-4-E2B-it-qat-q4_0-exact-gguf` and its drafter at revision `6188294`. One request at a time, thinking off, an 8,192-token context. One GSM8K and BFCL pass per setting on 2026-12-01 and 2026-12-02; the drafter run's GSM8K was split over three server starts, and its first 1,215 questions and the first 265 no-drafter BFCL questions ran at the default prompt cache cap. The speed sweep is six prompts with three greedy passes each, and the laptop slowed about 4% across it. No batched serving was measured. The RTX 3050 figures come from that rig's run on 2026-10-14: CUDA build of llama.cpp `77c4540ce`, a 131,072-token context with the per-layer table on the card, and its own copy of the scoring script.

The strategy for serving Gemma 4 E2B on an integrated laptop GPU was validated with an incremental step by step approach.

---

#### References

- [gemma4-dev on GitHub](https://github.com/xbill9/gemma4-dev)
- [The rig: local-llamacpp-r57530u-2b-q4_0](https://github.com/xbill9/gemma4-dev/tree/main/local-llamacpp-r57530u-2b-q4_0)
- [First light: llama-bench on the iGPU and CPU](https://github.com/xbill9/gemma4-dev/tree/main/local-llamacpp-r57530u-2b-q4_0/benchmarks/runs/2026-12-01-first-light-r57530u)
- [The drafter sweep](https://github.com/xbill9/gemma4-dev/tree/main/local-llamacpp-r57530u-2b-q4_0/benchmarks/runs/2026-12-01-drafter-r57530u)
- [The GSM8K and BFCL run](https://github.com/xbill9/gemma4-dev/tree/main/local-llamacpp-r57530u-2b-q4_0/benchmarks/runs/2026-12-01-accuracy-r57530u)
- [This article's evidence](https://github.com/xbill9/gemma4-dev/tree/main/docs/gemma4-e2b-radeon-igpu/evidence)
- [Exact Q4_0 Gemma 4 E2B GGUF on Hugging Face](https://huggingface.co/xbill9/gemma-4-E2B-it-qat-q4_0-exact-gguf)
- [Exact Q4_0 drafter on Hugging Face](https://huggingface.co/xbill9/gemma-4-E2B-it-qat-assistant-q4_0-exact-gguf)
- [llama.cpp](https://github.com/ggml-org/llama.cpp)

Hope you enjoyed it!
