# 2026-12-01 — first light, Radeon iGPU of a Ryzen 5 7530U

`local-llamacpp-r57530u-2b-q4_0`, the exact Q4_0 E2B GGUF (v2, SHA-256 `419db9a6…`, checked
after download with `make verify`) on the integrated Radeon of a Lenovo Yoga 6 13ABR8, llama.cpp
`7182ef71e` built with `make build` (Vulkan on Mesa RADV, and a second build with no GPU backend
for the CPU arm; gcc 16.2.0).

## Host

| | |
| :--- | :--- |
| GPU | AMD Radeon Graphics, PCI `1002:15e7` (Barcelo), GCN 5 / Vega, gfx90c, sclk 400–2000 MHz. llama.cpp: `AMD Radeon Graphics (RADV RENOIR) (radv) \| uma: 1 \| fp16: 1 \| bf16: 0 \| int dot: 0 \| matrix cores: none`, 4936 MiB reported |
| Memory | 8 GiB LPDDR4-4266, unified: a 2 GiB BIOS carve-out reads as VRAM, GTT 2,888 MiB, ~5.8 GiB left to the kernel |
| CPU | AMD Ryzen 5 7530U, Zen 3, 6C/12T, AVX2, no AVX-512; `performance` governor, all cores at 4.54 GHz |
| OS | Debian sid, kernel 7.4.0-rc5+, Mesa 26.2.8 |

## Method

`bench.sh`: `llama-bench -p 512 -n 128 -r 5`, six cells in fixed order, each started once the
package (k10temp Tctl) read ≤65 °C (this host idles at about 62 °C), with Tctl, GPU temperature,
sclk and APU power recorded before and after (`results/cells.txt`). The last cell repeats the first.
Raw JSON and logs in `results/`, table and ratios in `results/summary.txt` (`summarize.py`).

## Results

| cell | pp512 t/s | tg128 t/s |
| :--- | ---: | ---: |
| iGPU, `-ngl 99 -fa 1`, f16 KV (serving config) | 348.18 ± 1.21 | **32.37** ± 0.02 |
| iGPU, `-fa 0`, f16 KV | 339.64 ± 1.04 | 31.82 ± 0.02 |
| iGPU, `-fa 1`, q8_0 KV | 345.25 ± 1.44 | 31.68 ± 0.13 |
| CPU build, `-t 6` | 112.89 ± 1.09 | 25.68 ± 0.03 |
| CPU build, `-t 12` | 118.20 ± 2.86 | 21.37 ± 0.18 |
| iGPU, serving config, repeat | 348.85 ± 0.69 | 32.37 ± 0.03 |

- **The iGPU is the faster arm:** 3.08x the best-decoding CPU cell on prefill and 1.26x on decode
  (`-t 6`); against `-t 12`, 2.95x and 1.52x.
- **Flash attention pays a little:** `-fa 0` is 0.975x prefill, 0.983x decode. Kept on.
- **q8_0 KV costs a little:** 0.992x prefill, 0.979x decode. Kept at f16.
- **On the CPU, 12 threads decode slower than 6** (0.832x) and prefill 1.047x faster.
- **Repeat:** 1.002x / 1.000x of the first cell. iGPU cells ended at Tctl 86 °C and GPU 75–76 °C;
  both CPU cells ended at Tctl 99–100 °C. The sclk and power columns are sampled after each
  cell finishes, so they show the idle state, not the clock under load.
- **Read rate implied by decode:** 1.283 GB of resident weights × 32.37 tok/s = 41.5 GB/s, before
  any KV-cache reads. This host's peak memory bandwidth was not measured, so how close that is to
  the limit is untested.

## Serving

`make serve` (tpu.env flags: `-ngl 99 -c 8192 -ctk f16 -ctv f16 -fa 1 -t 6 -tb 6 --parallel 1
--reasoning off --metrics`):

- **Memory (`serve/vram.txt`, amdgpu counters):** VRAM 220 → 1,616 MiB of 2,048 (+1,396 MiB),
  GTT 46 → 1,563 MiB (+1,517 MiB). The resident weights are 1,224 MiB (`make info`, 1.283 GB);
  the rest of the VRAM rise is the 8,192-token KV cache and compute buffers. That the GTT rise
  is the mmap'd file mapped for the GPU (the lazy `per_layer_token_embd` is 1.321 GB) is a
  reading, not measured. Both fell back to 220 / 46 MiB when the server stopped.
- **384 MiB of carve-out is left** with the server up. Since llama.cpp sees 4,936 MiB (carve-out
  plus GTT), a longer context may still fit; untested.
- One chat completion, temperature 0, "In one sentence, what is a TPU?": correct one-sentence
  answer, 32 tokens, llama-server timings 31.23 tok/s decode (0.965x the bench's tg128) and 51.87
  t/s prompt on an 18-token prompt (`serve/chat.json`).
- This llama.cpp build at verbosity 3 logs no per-backend buffer sizes (`serve/llama-server.log`);
  the memory figures above are amdgpu's.

## Against other hosts

Indicative only: different hosts, and the 3050 and 1650 Ti first lights used other commits.

| host | arm | pp512 t/s | tg128 t/s |
| :--- | :--- | ---: | ---: |
| this (Radeon iGPU, Vulkan) | GPU | 348.18 | 32.37 |
| this (Ryzen 5 7530U) | CPU, `-t 6` | 112.89 | 25.68 |
| GTX 1650 Ti (`f95b0d9`) | CUDA | 344–345 | 81.59–81.92 |
| RTX 3050 OEM (`77c4540ce`) | CUDA | 3,859.96 | 116.14 |

Prefill on this iGPU is 1.01x the 1650 Ti's; decode is 0.40x of it.

## Not done

Long context, concurrency, Google's drafter, GSM8K/BFCL.
