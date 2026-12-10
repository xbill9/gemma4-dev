# First light — Unsloth on the i7-1360P CPU, 2026-12-10

Gemma 4 E2B (`google/gemma-4-E2B-it-qat-q4_0-unquantized`, bf16) through Unsloth 2026.12.6
`FastModel` on the CPU of the Yoga 9 14IRP8. Unsloth found no GPU and used its CPU fallback;
this CPU has no native bf16, so Unsloth emulates it. transformers 5.19.0, torch 2.14.1+cpu.
Platform profile `performance` for every cell (`profile.txt`, and each JSON row).
Greedy, thinking off, one process per cell. Figures from `analysis.txt` and `compare.txt`.

## Threads (code prompt, 64 tokens, three passes, order rotated)

| Threads | Decode tok/s | Median | Prompt tok/s (30 tokens), median |
| --- | --- | --- | --- |
| 4 | 8.302, 7.922, 7.337 | **7.922** | 21.447 |
| 8 | 6.877, 5.697, 5.515 | 5.697 | 17.961 |
| 12 | 8.018, 6.233, 6.154 | 6.233 | 27.273 |
| 16 | 3.623, 4.825, 5.89 | 4.825 | 14.053 |

4 threads has the best median decode speed, the same count the llama.cpp CPU arm uses.

## 256 tokens at 4 threads, three passes

| Prompt | Decode tok/s | First token (s) | Replies identical across passes |
| --- | --- | --- | --- |
| code (30 prompt tokens) | 7.348, 7.358, 7.328 | 1.555, 1.562, 1.55 | yes |
| story (25 prompt tokens) | 7.013, 7.356, 7.438 | 1.448, 1.464, 1.453 | yes |

Decode tok/s is (new tokens − 1) / (time for the 256-token call − time for a 1-token call).
Peak RSS 5255 MiB (the safetensors file is memory-mapped). Load 1.82–1.88 s with the file in
page cache. Package temperature 71–87 °C.

## Against llama.cpp on the same laptop

`local-llamacpp-i71360p-2b-q4_0`, `2026-12-10-repeats-i71360p`, `performance`, the same two
prompts (same prompt token counts, 30 and 25), 256 tokens, three passes each:

| Prompt | llama.cpp CPU median | llama.cpp Iris Xe median | Unsloth CPU median | Unsloth / llama.cpp CPU |
| --- | --- | --- | --- | --- |
| code | 23.37 | 22.6 | 7.348 | 0.314 |
| story | 22.75 | 22.67 | 7.356 | 0.323 |

The checkpoints hold the same QAT Q4_0 values: llama.cpp reads them as Q4_0 blocks, Unsloth
as bf16. The code reply matches llama.cpp's for all 160 recorded characters (both arms).
The story reply matches for 90 characters, then Unsloth writes "the relentless sigh of the
sea." where llama.cpp writes "of the Atlantic."

## Not measured

The Iris Xe under Unsloth (torch here is the CPU build), other platform profiles, prompts
longer than 30 tokens, LoRA training.

`sweep1/` is a single-pass sweep run before the three-pass one (same cells); it chose no
thread count and is kept as recorded.
