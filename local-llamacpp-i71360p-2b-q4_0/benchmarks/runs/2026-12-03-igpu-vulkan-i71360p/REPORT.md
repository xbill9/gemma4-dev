# Gemma 4 E2B on the Iris Xe iGPU of an i7-1360P, three platform profiles

2026-12-03. Lenovo Yoga 9 14IRP8, Core i7-1360P (4 P + 8 E cores, 16 threads), Iris Xe (RPL-P, 100–1,500 MHz),
LPDDR5 configured at 5,200 MT/s, on mains power. llama.cpp `7182ef71e` (Vulkan build `build-vulkan`, Mesa ANV;
CPU build `build-cpu`), exact Q4_0 E2B GGUF (sha256 `419db9a6…`). CPU governor `powersave`. Host facts in `host.txt`.
Same cells as `local-llamacpp-i51335u-2b-q4_0/benchmarks/runs/2026-12-02-first-light-i51335u` (`run.sh`),
repeated under each ACPI platform profile (`profiles.sh`, 60 s settle before each; the host was left at `low-power`).
GPU clock sampled once a second in `<profile>/freq.log`. Filed under this CPU rig because the iGPU rule gives
an iGPU rig on this host the same name.

#### llama-bench, 3 repetitions, tokens a second

| profile | iGPU pp512 fa0 | iGPU tg128 fa0 | iGPU tg128 fa1 | CPU tg128 -t 4 / 8 / 16 | CPU pp512 -t 16 | iGPU clock at 1,500 MHz |
| :-- | --: | --: | --: | :-- | --: | :-- |
| low-power | 477.90 ± 4.22 | 20.15 ± 1.15 | 17.28 ± 0.34 | 22.38 / 9.75 / 7.74 | 103.55 ± 22.42 | 7 of 70 s (mostly 1,100–1,200) |
| balanced | 538.17 ± 0.74 | 25.30 ± 0.06 | 21.68 ± 0.15 | 21.39 / 21.37 / 8.95 | 102.90 ± 20.22 | 40 of 44 s |
| performance | 537.93 ± 0.05 | 26.18 ± 0.33 | 21.57 ± 0.30 | 26.49 / 24.47 / 22.63 | 143.79 ± 4.83 | 41 of 44 s |

- **Which generates faster depends on the profile.** iGPU / best CPU: 1.183x at `balanced` (25.30 / 21.39),
  0.988x at `performance` (26.18 / 26.49), level within the spread.
- The iGPU reads prompts 5.22x (balanced) and 3.74x (performance) the best CPU setting.
- At full clock the iGPU generates 1.225x the i5-1335U's iGPU (25.30 / 20.65), against a clock ratio of 1.200
  (1,500 / 1,250) on memory configured at the same 5,200 MT/s: generation follows the GPU clock.
- Flash attention off stays faster on the iGPU (1.17x generation at `balanced`).
- The i5-1335U laptop's platform profile was not recorded, so its CPU-beats-iGPU result may be profile-bound.

Not measured: llama-server replies, answer quality, sustained thermals, SYCL and OpenVINO on this host.
