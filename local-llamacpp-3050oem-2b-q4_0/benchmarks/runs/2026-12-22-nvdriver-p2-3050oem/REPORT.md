# 2026-12-22 — nvdriver `disable_cuda_p2=1` on the RTX 3050 OEM

**Answer: +1.8% generation without the drafter, +0.3–0.9% with it, same power, same output.**
NVIDIA's driver holds CUDA work in performance state P2, with memory at 6800 MHz instead of
7000 MHz. nvdriver's `disable_cuda_p2=1` keeps the card in P0 at 7000 MHz while llama.cpp runs.
That 2.9% higher memory clock gives 1.8% more tokens per second at one request without the
drafter. With the drafter, as the rig serves, the gain is 0.3–0.9%, the size of the run's own
variation.

## Setup

One boot of `7.4.0-rc7-xbill-hsw-nova+`, nvdriver `0a5f658` (`nvidia_rs.ko`) with 580.178.04
userspace, llama.cpp `d1044bc82`, the rig's GGUFs. `run.sh` loads `nvidia_rs` with
`runtime_engines=1 pci_target=* disable_cuda_p2=1`, runs `spec_ab.py` from
`2026-12-22-nvdriver-3050oem` (no drafter / exact Q4_0 drafter at 2 tokens / that drafter again;
six prompts, greedy ×3 plus one sampled pass, 256 tokens, `-c 8192 --parallel 1`, GPU ≤40 °C per
arm), detaches and unloads the driver, reloads it with `disable_cuda_p2=0`, and runs the same
again. nvidia-smi logged P-state, clocks, power and temperature at 1 Hz throughout.

## Clocks and power (`compare.txt`, samples above 50 W)

| | `disable_cuda_p2=0` | `disable_cuda_p2=1` |
| --- | --- | --- |
| P-state while working | P2 (131 of 132 samples) | **P0** (131 of 131) |
| memory clock | 6800 MHz | **7000 MHz** |
| SM clock | 1890–1912 MHz | 1890–1912 MHz |
| power, mean (min–max) | 95.6 W (61.9–103.7) | 95.6 W (63.2–104.3) |
| temperature, max | 60 °C | 60 °C |

Stock NVIDIA 615.78.08 behaves as `disable_cuda_p2=0` does: P2 with memory at 6801 MHz under
llama.cpp (`stock-pstate.txt`).

## Speed

Geometric mean over six prompts of the median of three greedy runs (sampled: one run).

| arm | mode | `=0` tok/s | `=1` tok/s | ratio | acceptance (both) |
| --- | --- | ---: | ---: | ---: | ---: |
| **no drafter** | **greedy** | **110.5** | **112.5** | **1.018** | — |
| no drafter | sampled | 110.6 | 112.6 | 1.018 | — |
| drafter, 2 tokens | greedy | 151.8 | 152.4 | 1.004 | 0.461 |
| drafter, 2 tokens | sampled | 147.9 | 148.4 | 1.003 | 0.437 |
| drafter, repeated last | greedy | 151.2 | 152.5 | 1.009 | 0.461 |
| drafter, repeated last | sampled | 147.9 | 148.7 | 1.006 | 0.437 |

- **Without the drafter the gain is clear:** 1.013–1.020 on every prompt, against the largest
  within-cell spread of 0.4% (`=0`) and 1.1% (`=1`).
- **With the drafter it is small:** per prompt 0.998–1.013, overlapping the run's own variation.
- **The memory clock rises 2.9%; generation without the drafter rises 1.8%.**
- **The `=0` arm reproduces the driver A/B's nvdriver run** from the previous boot: 110.5 /
  151.8 tok/s against 110.5 / 152.3.

## Output

**72 of 72 responses are byte-identical between the two settings**, greedy and sampled.

## Scope

One card, one model with its drafter, one request at a time, 256-token replies. No Xid or fault
lines in the kernel log during either arm. Not measured: prefill, long context, concurrency,
and memory clock offsets (`mem_clk_offset_mhz`), which this setting leaves at zero.

## Files

`run.sh` (both arms in one boot; `run.sh default:0` runs one), `compare_p2.py` → `compare.txt`,
`stock-pstate.txt`, and per arm in `p2off/` and `default/`: `env.txt`, `clocks.csv`,
`results.jsonl`, `summary.txt`, `run.out`, server logs, `dmesg-errors.txt` (empty).
