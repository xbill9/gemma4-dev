# 2026-12-22 — nvdriver (`nvidia_rs.ko`) against stock NVIDIA, RTX 3050 OEM

**Answer: level.** The open-source Rust kernel driver serves this rig at the stock driver's speed,
with and without the drafter, and every one of the 72 responses is byte-identical across the
two drivers, sampled ones included.

## Setup

| | stock | nvdriver |
| --- | --- | --- |
| kernel | `7.4.0-rc7-xbill-hsw+` | `7.4.0-rc7-xbill-hsw-nova+` (same commit `f6d1bb828be5`, nova-core added) |
| kernel driver | NVIDIA open modules 615.78.08 (DKMS) | `nvidia_rs.ko` 0.4.0, nvdriver `0a5f658` |
| GPU firmware | GSP-RM 615.78.08 | GSP-RM 580.178.04 (`gsp_ga10x.bin`) |
| userspace (`libcuda`, `nvidia-smi`) | 615.78.08, installed | 580.178.04, unpacked to `~/nvidia-run`, via `LD_LIBRARY_PATH` |

nvdriver's GA10x path speaks the 580.178.04 GSP-RM interface, so its arm needs 580 userspace;
the variable is therefore the whole driver stack, kernel module through `libcuda`, not the kernel
module alone. Everything else is fixed: llama.cpp `d1044bc82` (built against CUDA 13.4, which
runs on the 580 driver's CUDA 13.0), the rig's GGUFs (sha256 checked against `tpu.env`), and
`spec_ab.py` from `2026-10-14-drafter-q4exact-3050oem` with three arms: no drafter, the exact
Q4_0 drafter at 2 drafted tokens, and that drafter again last. Six prompts, greedy ×3 plus one
sampled pass (temperature 0.8, seed 1234), 256 tokens, `-c 8192 --parallel 1`, GPU cooled to
≤40 °C per arm. nvdriver ran first, stock after a reboot. Both report P8 idle, 2100 / 7001 MHz
maximum SM / memory clock, 120 W limit. nvdriver loaded with `runtime_engines=1 pci_target=*`
and every other parameter at its default; no clock offsets.

## Speed (`compare_drivers.py`, `compare.txt`)

Geometric mean over six prompts of the median of three greedy runs (sampled: one run).

| arm | mode | stock tok/s | nvdriver tok/s | nvdriver / stock | acceptance (both) |
| --- | --- | ---: | ---: | ---: | ---: |
| no drafter | greedy | 110.0 | 110.5 | 1.005 | — |
| no drafter | sampled | 110.3 | 110.6 | 1.003 | — |
| **drafter, 2 tokens** | **greedy** | **151.3** | **152.3** | **1.006** | 0.461 |
| drafter, 2 tokens | sampled | 147.8 | 148.7 | 1.006 | 0.437 |
| drafter, repeated last | greedy | 151.4 | 151.6 | 1.001 | 0.461 |
| drafter, repeated last | sampled | 147.8 | 147.9 | 1.001 | 0.437 |

- **The differences are inside the run's own variation.** nvdriver's two drafter passes differ by
  0.5% (152.3, 151.6); stock's by 0.1%. Within one prompt the three greedy repeats spread up to
  0.9% (nvdriver) and 0.6% (stock). Per prompt, nvdriver/stock ranges 0.997–1.013.
- **The drafter's gain is the same on both:** 1.376x stock, 1.378x nvdriver, greedy; 1.34x
  sampled on both. Code 1.82x, story 1.14x on both.
- **VRAM after warm-up:** 2,770 / 2,850 MiB on nvdriver against 2,779 / 2,861 MiB on stock
  (no drafter / drafter), 9–11 MiB less.

## Output

**72 of 72 responses are byte-identical across drivers**, every arm, greedy and sampled. Within
each driver, the drafter changes all 18 greedy replies against no drafter, as on 2026-10-14;
that is drafting itself, and it is the same 18 replies on both drivers.

## Scope

One card (GA106, RTX 3050 OEM), one model with its drafter, one request at a time, 256-token
replies. Not measured: prefill, long context, concurrency, power draw, and nvdriver's opt-in
settings (`disable_cuda_p2=1`, clock offsets). The tensor-core FP32-accumulate unlock does not
apply: nvdriver's probe reads this card as half rate with the lock register write-protected
(`plm ffffff8f`, bit 4 clear).

## Files

`spec_ab.py` (the run), `summarize.py` (per-driver tables), `compare_drivers.py` → `compare.txt`,
`RUN.md` (how each arm was started), `stock/` and `nvidia_rs/`: `env.txt`, `results.jsonl`,
`summary.txt`, `run.out`, one server log per arm.
