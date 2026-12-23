# 2026-12-22 — GPU core clock offset on nvdriver, RTX 3050 OEM

**Answer: +200 runs clean. It speeds prompt processing 6% and generation 2%.** With
`gpc_clk_offset_mhz=200` the core runs at 2085–2100 MHz under load instead of 1890–1905. Prompt
processing gains 5.8% at 512 tokens and 6.1% at 2048 tokens. Generation gains 1.9–2.0%. Every response
stays byte-identical, and the kernel log gains no Xid or fault line. The limit was not reached.

## Setup

One boot of `7.4.0-rc7-xbill-hsw-nova+`, nvdriver `0a5f658` with `disable_cuda_p2=1` and
`mem_clk_offset_mhz=0` (`env.txt`), 580.178.04 userspace, llama.cpp `d1044bc82`, the rig's GGUFs.
`gpc_clk_offset_mhz` is writable while the driver runs. A write of N asks the GSP firmware for N MHz:
50 gives `gpc_khz 0xc350` (50,000 kHz) and a maximum SM clock of 2145 MHz, up from 2100.

`coreoc.py` steps the offset 0, 50, 100, 150, 200, 0. At each step it runs `llama-bench`: pp512,
pp2048 and tg128, 3 repetitions, `-fa on`, f16 KV, the rig's `-ot`. It then starts one llama-server
with no drafter at `-c 8192 --parallel 1`. The server answers six prompts, greedy ×3 plus one sampled
pass, 256 tokens, prompt cache off, GPU ≤40 °C before each part. Every response is compared with
step 0's. The run would stop at a changed response, a new kernel-log error line, a failed benchmark,
or a maximum SM clock that stops rising.

## Results (`steps.jsonl`, `results.jsonl`, `bench-*.json`, `clocks-*.csv`)

| offset | SM clock under load | max SM | pp512 tok/s | x | pp2048 tok/s | x | tg128 tok/s | x | serving tok/s | x | identical |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 1890–1905 MHz | 2100 | 4210.9 | 1.000 | 4086.5 | 1.000 | 120.8 | 1.000 | 112.6 | 1.000 | 24 / 24 |
| 50 | 1935–1950 | 2145 | 4267.2 | 1.013 | 4145.6 | 1.014 | 121.3 | 1.005 | 113.1 | 1.004 | 24 / 24 |
| 100 | 1987–2002 | 2197 | 4335.4 | 1.030 | 4214.5 | 1.031 | 122.0 | 1.010 | 113.7 | 1.010 | 24 / 24 |
| 150 | 2040–2055 | 2250 | 4404.8 | 1.046 | 4283.0 | 1.048 | 122.6 | 1.016 | 114.2 | 1.014 | 24 / 24 |
| **200** | **2085–2100** | 2295 | **4455.1** | **1.058** | **4337.6** | **1.061** | 123.2 | 1.020 | 114.7 | 1.019 | 24 / 24 |
| 0, repeated | 1890–1905 | 2100 | 4212.2 | 1.000 | 4086.1 | 1.000 | 120.7 | 0.999 | 112.5 | 0.999 | 24 / 24 |

- **The core clock under load rises 10.2%.** Prompt processing gains 5.8–6.1% and generation 1.9–2.0%.
  This is the reverse of the memory offset (`2026-12-22-nvdriver-memoc-3050oem`). There, 14.3% more
  memory clock gave 8.6% more generation.
- **Gains are even across the steps:** about 1.4% prompt processing and 0.5% generation per +50 MHz.
- **The repeated step 0 lands within 0.1% of the first**, so the gains come from the offset.
- **Power is 91.0 W mean at +0 and 92.7 W at +200.** The card peaked at 58 °C at every step.
- **tg128 (`llama-bench`) reads higher than the serving column.** It times generation alone, while the
  server's figure is a chat reply through the API. Both move together.

## Scope

One card, short runs of about 5 minutes per step. Byte-identical output and a clean kernel log over that
span is a short stability check, not a soak test. Not tried: core offsets above +200, the core and memory
offsets together, the drafter at a core offset, long context, concurrency. The offset is 0 again now and
resets when the driver is reloaded.

## Files

`coreoc.py` (the steps), `env.txt`, `steps.jsonl` (verdict and benchmark per step), `results.jsonl`,
`bench-<step>-<offset>.json` and `.log`, `clocks-<step>-<offset>.csv`, `server-<step>-<offset>.log`, `run.out`.
