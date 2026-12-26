# 2026-12-22 — where the time goes: drivers, clocks and the drafter, RTX 3050 OEM

**Answer: the driver is not the limit. CPU-side token picking is.** NVIDIA's stock 615.78.08 module and
nvdriver (`nvidia_rs`) were loaded in turn in the same boot. They match within 3% on every launch, sync and copy
operation, within 0.6% on every benchmark and serving setting, and all responses are byte-identical across four
arms. The largest single gain comes from llama.cpp's `--backend-sampling` (`-bs`), which picks each token on
the GPU. It adds **1.067x without the drafter and 1.117x with it**, and the output does not change. With `-bs`,
nvdriver's P2 unlock and a +2000 memory offset, the rig generates **131.2 tok/s without the drafter and 174.2 with
it, 1.193x and 1.151x stock as the rig serves today** (110.0 / 151.3).

## Setup

Kernel `7.4.0-rc7-xbill-hsw-nova+`, llama.cpp `d1044bc82`, the rig's GGUFs and serving flags at `-c 8192
--parallel 1`. nvdriver `0a5f658` with 580.178.04 userspace. Stock 615.78.08 was built against the same kernel tree
into `~/nvidia-run/615-nova-build` and loaded with `insmod`; nothing was installed. `switch.sh stock|rs` moves the GPU
between them. `ab.sh` runs stock, rs, stock, rs, and each arm contains:
- `lat2` three times
- `llama-bench` pp512/tg128 and checks of 1–8 tokens
- four serving arms (`bs.py`: six prompts, greedy ×3, 256 tokens, prompt cache off)

For parity in `ab.sh`, nvidia_rs runs with `disable_cuda_p2=0`, like stock. The sampling and draft runs use
`disable_cuda_p2=1`. The PCIe link is gen3 x8 on both drivers (`ab/*/env.txt`).

## 1. Stock against nvdriver (`ab-summary.txt`)

| | stock (2 arms) | nvdriver (2 arms) | rs / stock |
| --- | ---: | ---: | ---: |
| launch + wait, one kernel | 4.73 µs | 4.84–4.89 µs | 1.029 |
| launch a 1044-kernel CUDA graph (call) | 2.61 µs | 2.50 µs | 0.958 |
| read 1 MB / 3 MB to the host | 162.8 / 481 µs | 162.7–162.8 / 481 µs | 1.000 |
| llama-bench pp512 / tg128 | 4233 / 118.8 | 4225 / 118.6 | 0.998 / 0.999 |
| serving, plain | 110.5 | 110.6 | 1.000 |
| serving, plain + `-bs` | 117.8 | 118.0 | 1.002 |
| serving, drafter 2 | 151.5 | 151.7 | 1.001 |
| serving, drafter 2 + `-bs` | 169.8 | 170.0 | 1.001 |

During a drafter request the GPU sits idle 4.08 ms of a 14.91 ms step on stock (27%) and 4.06 of 14.73 on nvdriver
(28%, earlier the same evening, same method). The nvdriver plain-decode trace was not captured: the machine
rebooted before it ran.

## 2. Why the clocks move little

Per-token time fitted from the memory and core offset steps (`2026-12-22-nvdriver-memoc-3050oem`,
`2026-12-22-nvdriver-coreoc-3050oem`): of 8.87 ms per token, **5.57 ms (63%) follows the memory clock, 1.73 ms (20%)
the core clock, and 1.57 ms (18%) neither**. A plain-decode trace on nvdriver (`--cuda-graph-trace=node`) splits the
GPU's 8.13 ms per token into:

- **6.78 ms in 242 matrix-vector kernels**, averaging 28 µs. The memory clock moves only part of this.
- **1.36 ms in 699 small kernels**, 1–9 µs each (norms, quantize, attention, rope).

The server adds a further 0.8 ms per token over `llama-bench` (118.8 against 110.5 tok/s). `-bs` recovers most of it
(117.8).

## 3. Why the drafter gains little

Main-model checks of several tokens in one pass, at 256 tokens of context (`ab/*/verify.json`, both drivers alike):

| tokens checked | 1 | 2 | 3 | 4 | 5 | 8 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| ms (stock) | 9.05 | 8.98 | 9.86 | 10.80 | 11.49 | 15.48 |
| x one token | 1.00 | 0.99 | 1.09 | 1.19 | 1.27 | 1.71 |

A pass that is bound only by memory would cost about the same for 1 or 8 tokens. Here each token past 2 adds
about 9%, so drafting 3 or 4 tokens loses more than it gains.

Splitting a drafter step (drafting 2, nvdriver, without `-bs`, from the measured speed and acceptance):

| part of the step | ms |
| --- | ---: |
| main-model check of 3 tokens | 9.70 |
| drafting | 3.00 (1.50 per drafted token) |
| **step total** | **12.70** |

With drafting free, the step would run at 198 tok/s. The trace places the cost of drafting in the gaps between
GPU work: 2.0 ms after each check and 1.5 ms before it. CPU samples taken inside those gaps (`perf_event_paranoid`
lowered to 1 for the run and restored) show what the serving thread was doing:

| CPU work inside the gaps | share |
| --- | ---: |
| token picking, `set_logits` filling a 262,144-entry table per position | 24.6% |
| token picking, partial sort | 10.5% |
| waiting on syncs and copies (including 3 MB of scores per step to the host) | 26% |
| `cudaGraphLaunch` | 15% |

`-bs` moves the token picking onto the GPU.

## 4. GPU token picking and draft length (`sampling/`, nvdriver, `disable_cuda_p2=1`)

| setting | tok/s | identical to the same setting without `-bs` |
| --- | ---: | ---: |
| plain | 112.6 | — |
| plain + `-bs` | 120.2 (1.067x) | 6 / 6 |
| drafter 2 | 152.4 | — |
| **drafter 2 + `-bs`** | **170.3–170.6 (1.117x)** | 6 / 6 |
| drafter 3 + `-bs` | 162.8 | |
| drafter 4 + `-bs` | 151.3 | |
| drafter 3 / 4 / 6 + `-bs` + `--spec-draft-p-min 0.8` | 143.0 / 144.1 / 142.7 | |
| plain + `-bs` + memory +2000 | 131.2 | 6 / 6 |
| drafter 2 + `-bs` + memory +2000 | 174.2 | 6 / 6 |

Two drafted tokens remain best because checking more costs too much (section 3). The confidence cutoff, which
helped the GTX 1650, lowers speed here.

## Scope

One card, 256-token replies, one request at a time, six prompts. `-bs` is labelled experimental in llama.cpp; it was
checked here only by byte-identical greedy output, and it was not tested with sampled output or several requests at
once. The rig's `tpu.env` is unchanged. Not done: the nvdriver plain-decode trace, a per-kernel bandwidth profile
(`ncu`) of the matrix-vector kernel at 1–8 tokens.

## Files

`switch.sh`, `ab.sh`, `trace.sh`, `summarize_ab.py`, `ab-summary.txt`, `ab/<n>-<driver>/` (`env.txt`, `lat2.jsonl`,
`bench.json`, `verify.json`, `serve.jsonl`, server logs, `clocks.csv`, `dmesg-errors.txt`; traces kept local only (`.nsys-rep` records the process environment, so it is not committed)),
`lat2.cu` (extended from yogagpu's `latency-yogagpu.cu`), `bs.py`, `sampling/` (`bs.out`, `draft-sweep.out`,
`mem2000.out`).
