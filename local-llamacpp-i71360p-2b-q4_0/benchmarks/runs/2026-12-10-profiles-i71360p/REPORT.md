# Gemma 4 E2B on yoga9i: Iris Xe of an i7-1360P, three platform profiles

2026-12-10, Lenovo Yoga 9 14IRP8 (83B1, host `yoga9i`), Core i7-1360P (4 P + 8 E cores, 16 threads), Iris Xe
(RPL-P, max 1,500 MHz), 16 GiB LPDDR5 configured at 5,200 MT/s, on mains power, kernel 7.4.0-rc6, governor
`powersave`. llama.cpp `7182ef71e` (`~/llama.cpp/build-vulkan`, Mesa ANV; `~/llama.cpp/build-cpu`), exact Q4_0 E2B
GGUF (sha256 `419db9a6…`). Chrome was open during the runs (`host.txt`). The sister of
`local-llamacpp-i51340p-2b-q4_0/benchmarks/runs/2026-12-03-profiles-i51340p`: same `run.sh` cells, same
`profiles.sh` with a 60 s settle per profile. This host offers `low-power`, `balanced` and `performance` (no `quiet`).
Host was at `performance` (`original-profile.txt`) and was returned to it. Filed under this CPU rig because the
iGPU rule gives an iGPU rig on this host the same name.

#### llama-bench, 3 repetitions, tokens a second

| profile | iGPU pp512 fa0 | iGPU tg128 fa0 | iGPU tg128 fa1 | CPU tg128 -t 4 / 8 / 16 | CPU pp512 -t 16 | iGPU clock, mean of busy seconds | seconds at 1,500 MHz |
| :-- | --: | --: | --: | :-- | --: | --: | :-- |
| low-power | 492.32 ± 13.51 | 24.87 ± 0.23 | 17.72 ± 0.05 | 14.40 / 9.22 / 6.86 | 88.20 ± 4.65 | 1,182 MHz | 18 of 67 |
| balanced | 513.66 ± 13.14 | 24.94 ± 0.19 | 21.90 ± 0.09 | 25.61 / 16.95 / 8.78 | 98.69 ± 15.73 | 1,473 MHz | 40 of 47 |
| performance | 507.89 ± 11.23 | 25.33 ± 0.23 | 22.13 ± 0.21 | 24.48 / 23.91 / 21.63 | 130.52 ± 2.89 | 1,444 MHz | 39 of 44 |

Busy seconds are those above the 100 MHz idle clock in `<profile>/freq.log`.

- **The iGPU generates at about 25 tok/s under every profile**; the CPU is what moves. iGPU / best CPU: 1.727x at
  `low-power`, 0.974x at `balanced`, 1.035x at `performance` (level within the spread at the last two).
- The iGPU reads prompts 5.58x (low-power), 5.20x (balanced) and 3.89x (performance) the best CPU setting.
- Against the 12-03 run on this host: iGPU generation 0.986x / 0.968x at `balanced` / `performance`, and 1.234x at
  `low-power`, where the GPU held 1,500 MHz for 18 s against 7 s on 12-03. Best CPU generation 0.643x at
  `low-power`, 1.197x at `balanced`, 0.924x at `performance`.
- At `performance` this iGPU generates 1.547x and reads prompts 1.451x pika's i5-1340P iGPU (16.37 / 350.02),
  which held a mean of 1,048 MHz on LPDDR4 at 4,267 MT/s.
- Flash attention off stays faster on the iGPU: 1.40x generation at `low-power`, 1.14x at the other two.
- The CPU at `-t 4` is fastest for generation at `low-power` and `balanced`; more threads slow it down there.

Not measured: llama-server replies, answer quality, sustained thermals, SYCL and OpenVINO on this host.
