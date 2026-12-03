# 2026-12-02 answer quality — local-llamacpp-i51235u-2b-q4_0

Gemma 4 E2B exact Q4_0 on the Iris Xe iGPU of the Core i5-1235U (Vulkan, Mesa ANV 26.2.8),
llama.cpp `7182ef71e`, served as the rig serves (`make serve`: `-ngl 99 -fa 0 -c 8192
--parallel 1`, prompt cache at the server default), scored by `benchmarks/gen-eval/gen_eval.py`
one request at a time. Two arms: no drafter (`none`) and the exact Q4_0 E2B QAT drafter at 2
drafted tokens (`q4x-n2`, passed as a make argument). Governor `powersave`. `run.sh` is adapted
from the Radeon sibling's `2026-12-01-accuracy-r57530u`, which scored the same question sets.

Status: BFCL simple done for both arms. EmbeddingGemma 2 parity ran next on the same iGPU
(`local-llamacpp-i51235u-embed2`), then GSM8K without the drafter; GSM8K results are added
here when that cell ends.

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
on they averaged 14.93 s, prompts read at about 20 t/s, and about 3 s passed between a request
arriving and its slot starting. The drafter arm was in that state from its first question.
The drafter sweep's server logs show the same intermittent slow prompts on 21–37-token prompts.
GPU clock and CPU frequency were not sampled during these two cells; `sample_host.sh` records
them once a second from 22:04 on (`gpu-host.log`). The cause is unmeasured.

So the drafter's 1.16x on generation (20.5 against 17.6 tok/s; tool calls are short and
code-like) is outweighed by the slow prompt reads, and the drafter arm finished 0.916x as fast.
