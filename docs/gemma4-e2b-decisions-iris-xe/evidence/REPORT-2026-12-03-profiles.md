# Gemma 4 E2B on pika: Iris Xe of an i5-1340P, four platform profiles

2026-12-03, Samsung Galaxy Book3 360 (730QFG, host `pika`), Core i5-1340P (4 P + 8 E cores, 16 threads), Iris Xe
(RPL-P, max 1,450 MHz), 8 GiB LPDDR4 at 4,267 MT/s, on mains power, kernel 7.4.0-rc4. llama.cpp `7182ef71e` built
here (`build-vulkan`, `build-cpu`), exact Q4_0 E2B GGUF (sha256 `419db9a6…`). Chrome was open during the runs
(`host.txt`). Host was at `performance` (`original-profile.txt`) and was returned to it. `run.sh` and
`profiles.sh` as in the i7-1360P and i5-1335U profile runs, 60 s settle per profile. No rig directory exists for
this host beyond this run.

| profile | iGPU pp512 fa0 | iGPU tg128 fa0 | CPU tg128 -t 4 / 8 / 16 | CPU pp512 -t 16 | iGPU clock, mean of busy seconds |
| :-- | --: | --: | :-- | --: | --: |
| low-power | 167.66 ± 5.47 | 11.27 ± 0.09 | 8.08 / 9.15 / 7.37 | 43.08 ± 0.43 | 633 MHz |
| quiet | 341.47 ± 5.94 | 12.91 ± 2.53 | 11.05 / 16.43 / 14.34 | 58.44 ± 14.71 | 804 MHz |
| balanced | 349.78 ± 7.48 | 16.66 ± 0.58 | 12.71 / 16.03 / 12.40 | 76.88 ± 13.14 | 912 MHz |
| performance | 350.02 ± 6.47 | 16.37 ± 0.03 | 11.93 / 16.07 / 14.25 | 75.71 ± 0.89 | 1,048 MHz |

- **The GPU never holds its 1,450 MHz top clock**, under any profile: at most 2 sampled seconds at ≥ 1,400 MHz.
- iGPU and best CPU generate level at `balanced` (1.039x) and `performance` (1.019x); the CPU leads at `quiet`
  (iGPU 0.790x) and the iGPU at `low-power` (1.232x).
- The iGPU reads prompts 4.55x (balanced) and 4.62x (performance) the best CPU setting.
- At `performance` its iGPU generates 0.786x the i5-1335U's (16.37 / 20.83), on slower memory and a lower held clock.
- Flash attention off is faster on the iGPU at every profile.
