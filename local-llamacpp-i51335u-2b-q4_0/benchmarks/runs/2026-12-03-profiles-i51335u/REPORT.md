# Gemma 4 E2B on the i5-1335U: balanced and performance platform profiles

2026-12-03, Lenovo Yoga 7 14IRL8 (`debian13u`), Core i5-1335U, Iris Xe (RPL-U, max 1,250 MHz), LPDDR5 configured at
5,200 MT/s, on mains power, llama.cpp `7182ef71e` (`build-vulkan`, `build-cpu`), exact Q4_0 E2B GGUF. CPU governor
`powersave`. The host was at `performance` before the run (`original-profile.txt`) and was returned to it.
`run.sh` repeats the first-light cells (`../2026-12-02-first-light-i51335u`) with the CPU at 4, 8 and 12 threads;
`profiles.sh` runs it under each profile after 60 s. GPU clock in `<profile>/freq.log`.

| profile | iGPU pp512 fa0 | iGPU tg128 fa0 | CPU tg128 -t 4 / 8 / 12 | CPU pp512 -t 12 | iGPU clock at 1,250 MHz |
| :-- | --: | --: | :-- | --: | :-- |
| balanced | 368.54 ± 1.66 | 20.88 ± 0.00 | 20.74 / 21.43 / 20.62 | 77.57 ± 0.35 | 52 of 60 s |
| performance | 370.77 ± 0.64 | 20.83 ± 0.01 | 21.82 / 26.90 / 25.22 | 95.11 ± 0.31 | 52 of 61 s |

- **The first-light numbers were taken at `performance`.** They reproduce there: iGPU tg128 1.009x and pp512 1.031x
  first light, CPU `-t 12` 0.971x.
- **The profile moves the CPU, not the iGPU.** The iGPU holds 1,250 MHz and ~20.9 tok/s under both.
- At `performance` the CPU generates 1.291x the iGPU (8 threads, 26.90 / 20.83). At `balanced` they are level:
  iGPU 0.974x the best CPU setting (20.88 / 21.43).
- The i7-1360P (`local-llamacpp-i71360p-2b-q4_0/benchmarks/runs/2026-12-03-igpu-vulkan-i71360p`) reverses the
  balanced result: its 1,500 MHz iGPU generates 1.183x its CPU there, and is level at `performance`.
