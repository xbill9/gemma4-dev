# 2026-12-07 — first light, Snapdragon 850 (Lenovo Yoga C630), lazy-capped64

Gemma 4 E2B-it, lazy-capped64 Q4_0 GGUF (`xbill9/gemma-4-E2B-it-lazy-capped64-q4_0-gguf` @ `5cec90f`,
SHA-256 `750e7783…`, verified after download), llama.cpp `23b0202a1` (the parent rig's build, same
binary), CPU only, Debian sid arm64.

## Method

`bench.sh` is the parent rig's `2026-10-11-first-light-sdm850/bench.sh` with only `MODEL` changed:
`llama-bench -p 512 -n 128 -r 3 -fa 1 -ngl 0`, the same six cells in the same order, each started once the
hottest CPU sensor reads ≤55 °C. The llama-server was stopped for the run. GNOME session running, fanless.

## Results (tok/s, mean ± stddev of 3)

"base tg128" is the parent rig's 2026-10-11 run on the exact QAT Q4_0 GGUF, same machine and binary.

| cell | flags | pp512 | tg128 | base tg128 | tg ratio | °C start → end |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| 4 Gold | `-t 4 -C 0xF0` | 7.38 ± 0.14 | 5.11 ± 0.02 | 5.00 | 1.024 | 49.4 → 80.7 |
| all 8 | `-t 8` | 9.40 ± 0.04 | 2.35 ± 0.07 | 2.18 | 1.079 | 54.4 → 80 |
| 4, unpinned | `-t 4` | 7.00 ± 0.02 | 4.95 ± 0.04 | 5.01 | 0.988 | 55.7 → 78.7 |
| 2 Gold | `-t 2 -C 0x30` | 4.33 ± 0.00 | 3.21 ± 0.01 | 3.26 | 0.985 | 55.1 → 74.3 |
| 4 Gold + 2 Silver | `-t 6 -C 0xF3` | 8.17 ± 0.03 | 4.38 ± 0.04 | 4.59 | 0.956 | 54.8 → 79.7 |
| 4 Silver | `-t 4 -C 0x0F` | 3.21 ± 0.00 | 2.28 ± 0.00 | 2.28 | 1.001 | 55.7 → 55.4 |

## Findings

1. **Per-token speed is the base model's.** Decode on the 4 Gold cores (the serving setting) is 5.11 tok/s
   against 5.00; across the six cells the ratio runs 0.956 to 1.079. Prefill is within 3% in every cell
   (base 7.14 / 9.22 / 6.97 / 4.39 / 8.26 / 3.22). Expected: same tensors, shapes and Q4_0 format, only the
   stored levels differ.
2. **The thread findings carry over unchanged.** Decode on 4 Gold, prefill on all 8; all 8 decode at under
   half of 4 Gold (2.35); Silver-only 2.28 in both runs.
3. **The fine-tune's gain is in tokens per answer, which this run does not measure.** On the RTX 3050 OEM the
   model card reports 454.0 tokens per correct GSM8K answer against the base's 994.9. At ~5 tok/s that
   difference is wall-clock time on this machine; a GSM8K run of both rigs here is the measurement that would
   show it.

## Caveats

- Two runs eight weeks apart, one pass each, fixed order; no A-B-B-A interleaving. Differences of a few
  percent are within run-to-run variation on a fanless chassis.
- The 4 Gold cell started at 49.4 °C (the parent's at 55.4); every Gold cell ended at 74-81 °C, so all ran
  in the throttling range.
