# 2026-12-06 — first light, Snapdragon 7c Gen 2 (Samsung Galaxy Book Go)

Gemma 4 E2B-it, `xbill9/gemma-4-E2B-it-qat-q4_0-w4a16-ct-text-emb4` at revision
`db715f83da4f13289761d7c45f4d19ceac84695d` (2,731 MiB on disk), `cpu_engine.py`,
python3-torch 2.14.1+debian, python3-transformers 5.12.1, Debian forky/sid arm64,
kernel 7.4.0-rc5. GNOME session running.

## Method

`python3 first_light.py --threads N --max-new 48`, one chat prompt ("Explain in two
sentences why the sky is blue.", 19 tokens with the template), greedy. Speeds are the
engine's own wall-clock timings; memory from `/proc/self/status` and `ru_maxrss`.
One run per cell, not a sweep.

## Results

| cell | load | prefill tok/s | decode tok/s | peak RSS | file |
| --- | ---: | ---: | ---: | ---: | --- |
| 2 Gold (`taskset 0xC0`, 2 threads) | 28.3 s | 1.38 | 1.029 | 2,065 MiB | `first_light_t2_gold.json` |
| all 8, 8 threads | 25.3 s | 2.03 | 1.104 | 2,208 MiB | (not kept) |
| all 8, 8 threads, repeat | — | 2.06 | 1.095 | 2,197 MiB | `first_light_t8.json` |

All three runs produced the same 48-token reply. After load, 1,570 MiB `RssAnon` with
939 MiB of the process in swap (2 Gold run); the vocabulary tables stay file-backed.
`/usr/bin/time` for the 2 Gold run: 1:42 wall, 2,115,444 kB max RSS, 295,078 major faults.

## Findings

1. **The repack loads and answers on this machine.** All 277 linears run int4 through
   `aten._weight_int4pack_mm_for_cpu`, which on a 6144x1536 test matrix matched the
   checkpoint's dequantized weights with a max difference of 0.0 (fp32 activations).
2. **About 1.1 tok/s decode, against 8.33 for llama.cpp's Q4_0 on the same CPU**
   (`local-llamacpp-sc7180p-2b-q4_0`, 2026-10-11, different weights encoding and day,
   so indicative only). The PyTorch CPU int4 kernel has no dot-product path here.
3. **Unlike llama.cpp, all 8 cores beat the 2 Gold cores**, slightly on decode and by
   1.5x on prefill.
