# 2026-12-22 — memory clock offset on nvdriver, RTX 3050 OEM

**Answer: +2000 runs clean and is the fastest step tried.** With nvdriver's
`disable_cuda_p2=1` and `mem_clk_offset_mhz=2000` the memory runs at 8000 MHz.
Generation is then 1.088x without the drafter and 1.025x with it, against the same driver at 7000 MHz.
Against stock NVIDIA (P2, 6800 MHz), that is **1.113x without the drafter (122.4 against 110.0 tok/s)
and 1.032x with it (156.2 against 151.3)**. Every response stayed byte-identical at every step from 0 to
+2250, and the kernel log gained no Xid or fault line. **The limit is between +2250 (8125 MHz, clean) and +2500
(8250 MHz): at +2500 every response changes, with no crash and no kernel-log line.**

## Setup

One boot of `7.4.0-rc7-xbill-hsw-nova+`, nvdriver `0a5f658` loaded with `runtime_engines=1
pci_target=* disable_cuda_p2=1`, 580.178.04 userspace, llama.cpp `d1044bc82`, the rig's GGUFs.
`mem_clk_offset_mhz` is writable while the driver runs. A write of N asks the GSP firmware for
N/2 MHz on the memory clock nvidia-smi reports: 500 gives `mclk_khz 0x3d090` (250,000 kHz) and a
maximum of 7251 MHz.

`memoc.py` steps the offset 0, 500, 1000, 1500, 2000, 0. At each step it starts one llama-server
with the rig's serving flags at `-c 8192 --parallel 1` and no drafter. It runs six prompts, greedy
×3 plus one sampled pass (temperature 0.8, seed 1234), 256 tokens, prompt cache off, GPU ≤40 °C per
step. Every response is compared with the first step's. The run would stop at the first changed
response or new kernel-log error line. The drafter run at +2000 uses `spec_ab.py` from
`2026-12-22-nvdriver-3050oem` (no drafter / exact Q4_0 drafter at 2 tokens / again). It is compared
with that script's `disable_cuda_p2=1` run at +0 in `2026-12-22-nvdriver-p2-3050oem/p2off/`, from
earlier in the same boot.

## Without the drafter (`steps.jsonl`, `results.jsonl`)

| offset | memory clock | greedy tok/s | x +0 | sampled tok/s | largest spread | identical | mean power |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 7000 MHz | 112.7 | 1.000 | 112.6 | 0.5% | 24 / 24 | 91.1 W |
| 500 | 7250 MHz | 115.2 | 1.022 | 115.2 | 0.2% | 24 / 24 | 92.1 W |
| 1000 | 7500 MHz | 117.7 | 1.045 | 117.5 | 0.3% | 24 / 24 | 93.8 W |
| 1500 | 7750 MHz | 119.9 | 1.065 | 119.8 | 0.5% | 24 / 24 | 95.3 W |
| **2000** | **8000 MHz** | **122.4** | **1.086** | **122.2** | 0.3% | 24 / 24 | 96.8 W |
| 0, repeated | 7000 MHz | 112.6 | 0.999 | 112.7 | 0.2% | 24 / 24 | 91.1 W |

- **Each +250 MHz adds 1.9–2.2%**, evenly across the range. 14.3% more memory clock gives 8.6%
  more generation.
- The repeated +0 step lands 0.1% from the first, so the gains are the offset.
- The card held its memory clock at the step's value in every working sample, and peaked at 61 °C.
- `clocks-0.csv` holds the repeated +0 step; the first +0 step's clock log was overwritten by it.

## With the drafter, as the rig serves

| arm | mode | +0 tok/s | +2000 tok/s | ratio | acceptance (both) |
| --- | --- | ---: | ---: | ---: | ---: |
| no drafter | greedy | 112.5 | 122.4 | 1.088 | — |
| no drafter | sampled | 112.6 | 122.2 | 1.086 | — |
| **drafter, 2 tokens** | **greedy** | **152.4** | **156.2** | **1.025** | 0.461 |
| drafter, 2 tokens | sampled | 148.4 | 153.4 | 1.033 | 0.437 |
| drafter, repeated last | greedy | 152.5 | 156.4 | 1.025 | 0.461 |
| drafter, repeated last | sampled | 148.7 | 152.0 | 1.022 | 0.437 |

- **The drafter gains less from memory speed than plain generation does.** Each drafted step checks
  three positions against one read of the weights. That plausibly makes it less bound by memory,
  but this run does not measure that.
- All 72 responses are byte-identical to the +0 run. Memory held 8000 MHz in all 125 working
  samples, 100.9 W mean, 61 °C maximum.

## The limit (`limit/`, `limit2/`)

The same `memoc.py`, continued above +2000 with +0 as the reference each time. It stops at a step
where the maximum memory clock stops rising, which would be the firmware's clamp; the clamp was
not reached.

| offset | memory clock | greedy tok/s | x +0 | responses identical to +0 |
| ---: | ---: | ---: | ---: | ---: |
| 0 | 7000 MHz | 112.6 | 1.000 | 24 / 24 |
| 2250 | 8125 MHz | 123.4 | 1.096 | **24 / 24** |
| 2500 | 8250 MHz | 124.4 | 1.106 | **0 / 24** |

**At +2500 the errors are silent.** The server ran, decode was 10.6% faster, nothing reached the
kernel log, and every response came back fluent and plausible but different from +0. For example,
the greedy reply to "List the planets…" (`sample-facts-0.txt`, `sample-facts-2500.txt`) keeps the
same structure and facts, but rewords Venus and Earth, drops Olympus Mons being the tallest
mountain, and drops Jupiter's Great Red Spot. Only the byte-for-byte check against +0 shows it.
This card runs +2250 clean in these short runs. +2000 leaves one step of margin below that.

## Against stock NVIDIA

| | stock 615.78.08 (P2, 6800 MHz) | nvdriver P0 +2000 (8000 MHz) | ratio |
| --- | ---: | ---: | ---: |
| no drafter, greedy | 110.0 | 122.4 | **1.113** |
| drafter, greedy | 151.3 | 156.2 | **1.032** |

Stock numbers are from `2026-12-22-nvdriver-3050oem` (other boot, same llama.cpp, GGUFs and script).

## Scope

One card, 256-token replies, one request at a time, about 3 minutes per step. Byte-identical output and a
clean kernel log over that span is a short stability check, not a soak test. Not tried: offsets
between +2250 and +2500, the GPU core offset (`gpc_clk_offset_mhz`), prefill, long context, concurrency. The
offset resets to 0 when the driver is reloaded and is 0 again now.

## Files

`memoc.py` (the steps), `steps.jsonl` (verdict per step), `results.jsonl`, `clocks-<offset>.csv`,
`server-<offset>.log`, `run.out`, `env.txt`; `limit/` (0, 2500) and `limit2/` (0, 2250), same layout, plus `sample-facts-*.txt`; `drafter-oc2000/` (the drafter run at +2000:
`results.jsonl`, `summary.txt`, `clocks.csv`, server logs).
