# 2026-12-01 — GSM8K and BFCL on the Radeon iGPU (Ryzen 5 7530U), with and without the drafter

**Answer: the iGPU scores what the RTX 3050 scores, and the drafter leaves the score unchanged while
finishing GSM8K 1.49x sooner.** GSM8K 0.9014 without the drafter and 0.9030 with it (2 questions
apart, both in the drafter's favour); BFCL simple 0.9225 in both arms, with 400 of 400 replies
identical. Against the 3050 on the same questions: GSM8K 0.9014 against 0.9014, BFCL 0.9225
against 0.9225.

## Setup

`run.sh` on this host (`debian`, Lenovo Yoga 6 13ABR8), llama-server `7182ef71e` (Vulkan), served by
the rig's `make serve`: exact Q4_0 E2B GGUF v2, `-ngl 99 -c 8192 --parallel 1 -fa 1 -ctk f16 -ctv f16
--reasoning off`. Scored by `benchmarks/gen-eval/gen_eval.py` one request at a time, GSM8K at
`GEN_EVAL_MAX_TOKENS=2048` (all 1,319) and BFCL simple (all 400), as the 3050 run.

- **Drafter arm `q4x-n2`:** the exact Q4_0 drafter, `--spec-type draft-mtp -ngld all
  --spec-draft-n-max 2` (the length `../2026-12-01-drafter-r57530u` measured best).
- **No-drafter arm `none`:** the same server without `-md`.
- **Prompt cache:** the server's host-RAM prompt cache ran at llama-server's default cap (8,192 MiB)
  for the drafter arm's first 1,215 GSM8K questions and at 512 MiB (`tpu.env` `CACHE_RAM`) for the
  rest of the run. At the default cap llama-server grew to 2.97 GB anonymous memory on this 5.8 GiB
  host and the kernel's out-of-memory killer ended it; the 104 questions that got no reply were asked
  again (`gen_eval.py --resume` keeps every row without an error). The cache changes speed, not the
  reply.

## Scores

| Task | none | drafter | difference (95% range) | only none right | only drafter right |
| --- | ---: | ---: | ---: | ---: | ---: |
| GSM8K (1,319) | 1189 = **0.9014** | 1191 = **0.9030** | +0.002 (+0.000 to +0.004) | 0 | 2 |
| BFCL simple (400) | 369 = **0.9225** | 369 = **0.9225** | +0.000 | 0 | 0 |

Paired by question with `gen_compare.py` (10,000 resamples). GSM8K replies are identical in 1,271
of 1,319 questions; BFCL in 400 of 400. Truncated at 2,048 tokens: 3 (none) and 4 (drafter).

## Against the RTX 3050 (`local-llamacpp-3050oem-2b-q4_0/benchmarks/runs/2026-10-14-accuracy-fullctx-3050oem`)

| Pair | 3050 | iGPU | difference (95% range) | only 3050 right | only iGPU right |
| --- | ---: | ---: | ---: | ---: | ---: |
| GSM8K, no drafter | 0.9014 | 0.9014 | +0.000 (−0.009 to +0.009) | 20 | 20 |
| GSM8K, drafter | 0.8969 | 0.9030 | +0.006 (−0.005 to +0.017) | 22 | 30 |
| BFCL, no drafter | 0.9225 | 0.9225 | +0.000 (−0.007 to +0.007) | 1 | 1 |
| BFCL, drafter | 0.9250 | 0.9225 | −0.003 (−0.007 to +0.000) | 1 | 0 |

Same weights and drafter file, different GPU, backend (Vulkan against CUDA) and llama.cpp commit.
Every range includes zero.

## Speed

| Task | Arm | completion tokens | time asking, s | tokens / s | median per-reply decode, tok/s | drafted tokens accepted |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| GSM8K | none | 534,583 | 19,018 | 28.11 | 29.26 | — |
| GSM8K | drafter | 534,449 | 12,767 | 41.86 | 45.37 | 0.793 |
| BFCL | none | 12,772 | 769 | 16.61 | 29.13 | — |
| BFCL | drafter | 12,772 | 585 | 21.82 | 50.45 | 0.932 |

Time is the sum of per-request seconds, so the drafter arm's figure spans its three server sessions.
GSM8K took 5.28 h without the drafter and 3.55 h with it (1.49x); BFCL 1.315x. Both run faster than
the six-prompt sweep's 1.317x because GSM8K and BFCL replies are predictable (79% and 93% of drafted
tokens accepted against 48% there).

## Files

`{gsm8k,bfcl_simple}-{none,q4x-n2}.jsonl` and `.log`, `server-*.log` (the drafter arm's log covers
its last session), `metrics-after-*.prom`, `state.log`, `run.out`.
