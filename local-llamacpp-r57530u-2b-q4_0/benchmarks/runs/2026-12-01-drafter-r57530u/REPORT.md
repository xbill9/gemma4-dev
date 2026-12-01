# 2026-12-01 — speculative decoding with the exact Q4_0 drafter, Radeon iGPU (Ryzen 5 7530U)

**Answer: the drafter pays on this iGPU, best at 2 drafted tokens: 1.317x greedy (30.8 → 40.6
tok/s, geometric mean of six prompts), 1.256x sampled.** 1 token gives 1.289x, 3 tokens 1.145x.
Code gains most (1.89x at 2 tokens), the story prompt least (1.17x).

## Setup

`run.sh` on this host (`debian`, Lenovo Yoga 6 13ABR8), llama-server build 11699 (`7182ef71e`,
Vulkan, Mesa 26.2.8 RADV; `host.txt`).

- **Drafter:** `xbill9/gemma-4-E2B-it-qat-assistant-q4_0-exact-gguf` at revision `6188294`, SHA-256
  `060f5a01…` checked (`host.txt`), fetched by the rig's `make draft`.
- **Target and flags** from the rig's `tpu.env`: exact Q4_0 E2B GGUF v2, `-ngl 99 -ctk f16 -ctv f16
  -fa 1 -t 6 -tb 6 --reasoning off`, `-c 8192 --parallel 1`, drafter `--spec-type draft-mtp -ngld all`.
- **`spec_ab.py`**, copied from the 1650 Ti run (`local-llamacpp-1650ti-2b-q4_0/benchmarks/runs/
  2026-10-14-drafter-1650ti`) with only the sensor reads changed: six prompts, greedy ×3 plus one
  sampled pass (temperature 0.8, seed 1234), 256 tokens, prompt cache off; arms no drafter, 1 / 2 /
  3 drafted tokens, no drafter again. Package (Tctl) cooled to ≤65 °C before each arm.

## Results (`e2b/summary.txt`)

| greedy, median of 3 | none | 1 token | 2 tokens | 3 tokens | none again |
| --- | ---: | ---: | ---: | ---: | ---: |
| code | 30.2 | 47.6 (1.58x) | **56.9 (1.89x)** | 54.8 (1.82x) | 29.8 |
| chat | 30.8 | 39.7 (1.29x) | 39.9 (1.29x) | 34.4 (1.12x) | 29.6 |
| story | 30.9 | 36.9 (1.20x) | 36.2 (1.17x) | 28.6 (0.93x) | 29.5 |
| explain | 30.9 | 37.4 (1.21x) | 37.1 (1.20x) | 31.2 (1.01x) | 29.4 |
| facts | 30.9 | 40.1 (1.30x) | 41.1 (1.33x) | 38.4 (1.24x) | 29.4 |
| summary | 31.1 | 37.4 (1.20x) | 35.6 (1.15x) | 29.7 (0.96x) | 29.4 |
| **geometric mean, tok/s** | **30.8** | 39.7 | **40.6** | 35.3 | 29.5 |
| **x vs none** | 1.000 | 1.289 | **1.317** | 1.145 | 0.958 |
| pooled acceptance | — | 0.613 | 0.480 | 0.388 | — |

- **Sampled** (temperature 0.8): 1.230x / 1.256x / 1.036x at 1 / 2 / 3 tokens.
- **Drift:** the closing no-drafter arm reads 0.958x the opening one greedy (0.946x sampled), so the
  host slowed about 4% across the run. The drafted arms ran in between, so their ratios against the
  opening arm are if anything understated; 2 tokens ran after 1 token and still read higher.
- **Greedy text:** with the drafter, 6 of 18 greedy replies differ from no drafter at every draft
  length; the two no-drafter arms agree on 18 of 18.
- Within-cell spread at most 4.5%.

## Against the other cards

Same drafter file and acceptance per draft length on every card: 0.61 / 0.48 / 0.39 here against
the 1650 Ti's 0.62 / 0.50 / 0.39. The best length differs: 2 tokens here (1.32x), as on the 3050
(1.40x), against 1 token on the 1650 Ti (1.18x). Different commits on the other cards, so the
gains are indicative.

## Serving change

`tpu.env` `SPEC_DRAFT_N_MAX=2`; `make serve` now loads the drafter. Answer quality with and
without it is scored in `../2026-12-01-accuracy-r57530u`.
