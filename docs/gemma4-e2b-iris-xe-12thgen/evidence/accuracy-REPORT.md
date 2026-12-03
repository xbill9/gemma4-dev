# 2026-12-02 answer quality — local-llamacpp-i51235u-2b-q4_0

Gemma 4 E2B exact Q4_0 on the Iris Xe iGPU of the Core i5-1235U (Vulkan, Mesa ANV 26.2.8),
llama.cpp `7182ef71e`, served as the rig serves (`make serve`: `-ngl 99 -fa 0 -c 8192
--parallel 1`, prompt cache at the server default), scored by `benchmarks/gen-eval/gen_eval.py`
one request at a time. Two arms: no drafter (`none`) and the exact Q4_0 E2B QAT drafter at 2
drafted tokens (`q4x-n2`, passed as a make argument). Governor `powersave`. `run.sh` is adapted
from the Radeon sibling's `2026-12-01-accuracy-r57530u`, which scored the same question sets.

Status: done. BFCL simple for both arms, then EmbeddingGemma 2 parity on the same iGPU
(`local-llamacpp-i51235u-embed2`), then GSM8K without the drafter (22:30:52 to 12:30:02).

#### BFCL simple, 400 questions (`compare.py` → `compare.txt`)

| arm | right | accuracy | 95% Wilson | wall time |
| :-- | --: | --: | :-- | --: |
| none | 369 | 0.9225 | 0.8921–0.9449 | 5,824 s |
| q4x-n2 | 369 | 0.9225 | 0.8921–0.9449 | 6,358 s |
| Radeon 7530U none | 369 | 0.9225 | 0.8921–0.9449 | 769 s |
| Radeon 7530U q4x-n2 | 369 | 0.9225 | 0.8921–0.9449 | 585 s |

- **The drafter changes no answer here**: the two arms return identical tool calls on 400 of
  400 questions (0 / 0 discordant, McNemar p = 1.000).
- **Level with the Radeon iGPU**: 398 of 400 identical tool calls in each arm, 1 / 1 discordant
  (p = 1.000).

#### Speed through the scorer

| arm | prompt time | prompt t/s | generation time | generation tok/s | outside both |
| :-- | --: | --: | --: | --: | --: |
| none | 2,905 s | 22.9 | 724 s | 17.6 | 2,195 s |
| q4x-n2 | 3,309 s | 20.1 | 624 s | 20.5 | 2,425 s |
| Radeon none | 334 s | 198.8 | 426 s | 30.0 | 8 s |

The run took 7.58x the Radeon's wall time without the drafter and 10.86x with it. Generation
held 17.6 tok/s throughout, the drafter sweep's figure. Prompt reading did not: the first 12
questions averaged 2.52 s each with prompts at 84–162 t/s (`server-none.log`); from question 12
on they averaged 14.93 s, prompts read at about 20 t/s, and a median 6.33 s passed between a request
being picked up and its slot starting, against 0.28 s for the first 11 (`gap.py` → `gap.txt`). The drafter arm was in that state from its first question.
The drafter sweep's server logs show the same intermittent slow prompts on 21–37-token prompts.
GPU clock and CPU frequency were not sampled during these two cells; `sample_host.sh` records
them once a second from 22:04 on (`gpu-host.log`). The cause is unmeasured.

So the drafter's 1.16x on generation (20.5 against 17.6 tok/s; tool calls are short and
code-like) is outweighed by the slow prompt reads, and the drafter arm finished 0.916x as fast.

#### GSM8K, 1,319 questions, no drafter (`gsm8k_compare.py` → `gsm8k-compare.txt`)

| arm | right | accuracy | 95% Wilson | cut off at 2,048 | wall time |
| :-- | --: | --: | :-- | --: | --: |
| Iris Xe none | 1,185 | 0.8984 | 0.8809–0.9136 | 5 | 50,348 s (13.99 h) |
| Radeon 7530U none | 1,189 | 0.9014 | 0.8842–0.9164 | 3 | 19,018 s (5.28 h) |
| Radeon 7530U q4x-n2 | 1,191 | 0.9030 | 0.8858–0.9178 | 4 | 12,767 s |

- **Level with the Radeon iGPU**: 14 questions right only here, 18 right only there (−0.0030,
  McNemar p = 0.597); identical reply text on 796 of 1,319.
- Time: prompts 11,015 s at 11.8 t/s, generation 31,519 s at 16.79 tok/s, 7,815 s outside both;
  2.65x the Radeon's wall time. Generation is long here (529,051 tokens), so the slow prompt reads
  cost a smaller share than in BFCL.
- **The prompt slowdown repeated at the same point**: questions 0–10 read prompts at 57–130 t/s,
  from question 11 on at about 11 t/s (median per quarter 11.1–11.7) for the remaining 13.9 h,
  with a median 6.20 s from a request being picked up (`slot get_availabl`) to its slot starting
  (`launch_slot_`) against 0.31 s for the first 11 (`gap.txt`).
  Generation held 16.96–16.97 tok/s median in every quarter.
- `gpu-host.log` through the cell, hourly: GPU clock median 1,200 MHz every hour, package 72–74 °C
  median, MemAvailable 2,424 falling to 1,480 MiB, swap 780–898 MiB. Neither the GPU clock nor heat
  changed with the slowdown. Cause: see `2026-12-03-slowprompt-i51235u`.
