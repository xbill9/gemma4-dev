# Repeats: three llama-bench passes per profile, llama-server with repeats, prompt length, temperature

2026-12-10 13:39–14:24, yoga9i (i7-1360P, Iris Xe), the binaries, model and cells of `../2026-12-10-profiles-i71360p`
(pass 1) and `../2026-12-10-serve-profiles-i71360p`. `bench-passes.sh`: passes 2 and 3 of `run.sh`, profile order
rotated per pass (pass 2 performance → balanced → low-power, pass 3 balanced → low-power → performance), 60 s settle,
`freq.log` with `x86_pkg_temp` as a third column. `serve2.py`: per profile, three passes, the arm that goes first
alternating by pass, one fresh server per arm per pass; the code and story prompts for generation and raw-token
prompts of 16–2,048 tokens (n_predict 1) for prompt reading; package temperature before and after each request.
Every figure below is in `analysis.txt` (`analyze.py`). Host ended at `performance`.

#### llama-bench, three passes per profile, tokens a second

| profile | iGPU tg128 | best CPU tg128 | iGPU / CPU tg | iGPU pp512 | iGPU / CPU pp |
| :-- | :-- | :-- | :-- | :-- | :-- |
| low-power | 24.87 / 20.41 / 18.43 | 14.40 / 21.90 / 21.61 | 1.727 / 0.932 / 0.853 | 492.32 / 525.78 / 292.56 | 5.58 / 6.05 / 3.50 |
| balanced | 24.94 / 26.22 / 26.32 | 25.61 / 26.14 / 22.38 | 0.974 / 1.003 / 1.176 | 513.66 / 525.98 / 532.57 | 5.20 / 5.72 / 6.67 |
| performance | 25.33 / 26.28 / 25.97 | 24.48 / 26.72 / 26.63 | 1.035 / 0.984 / 0.975 | 507.89 / 530.24 / 525.96 | 3.89 / 3.58 / 3.49 |

- At `low-power` the iGPU's generation follows the clock it holds: mean busy clock 1,182 / 1,103 / 959 MHz and
  18 / 6 / 1 busy seconds at 1,500 MHz in passes 1 / 2 / 3. Pass 1 is the fast outlier for the iGPU and the slow
  outlier for the CPU.
- At `balanced` and `performance` the two generate level in all six passes (0.974x–1.176x).
- 4 CPU threads generate fastest in every pass but one (`balanced` pass 3: 8 threads, 22.38 against 22.04).
- Package temperature peaked at 73 °C (`low-power`), 84 °C (`balanced`) and 83 °C (`performance`) during the
  iGPU tests of passes 2 and 3.

#### llama-server generation, 3 passes × 2 prompts per arm (all 36 replies hit 256 tokens)

| profile | iGPU, tok/s | CPU, tok/s | iGPU / CPU, means | package temp |
| :-- | :-- | :-- | --: | :-- |
| low-power | 16.30–19.77, mean 17.42 | 20.01–21.18, mean 20.66 | 0.843x | 55–61 °C |
| balanced | 15.34–23.16, mean 19.87 | 19.19–23.49, mean 21.02 | 0.945x | 57–69 °C |
| performance | 22.55–23.41, mean 22.77 | 20.77–24.95, mean 23.10 | 0.986x | 66–94 °C |

Through `llama-server` the iGPU generates below its `llama-bench` speed (22.77 against 25.33–26.28 at `performance`)
and at or below the CPU at every profile.

#### llama-server prompt reading, median of 3, tokens a second (iGPU / CPU)

| tokens | low-power | balanced | performance |
| --: | :-- | :-- | :-- |
| 16 | 39.64 / 56.07 (0.71x) | 36.40 / 46.76 (0.78x) | 46.70 / 65.66 (0.71x) |
| 32 | 68.20 / 62.30 (1.09x) | 64.36 / 51.88 (1.24x) | 88.26 / 83.20 (1.06x) |
| 64 | 130.29 / 61.22 (2.13x) | 100.50 / 54.95 (1.83x) | 161.80 / 89.21 (1.81x) |
| 128 | 185.66 / 65.34 (2.84x) | 163.60 / 54.66 (2.99x) | 245.02 / 99.67 (2.46x) |
| 256 | 238.53 / 68.42 (3.49x) | 210.61 / 58.52 (3.60x) | 325.40 / 86.81 (3.75x) |
| 512 | 264.08 / 68.08 (3.88x) | 229.91 / 75.06 (3.06x) | 362.85 / 96.44 (3.76x) |
| 1024 | 270.84 / 67.48 (4.01x) | 255.32 / 92.28 (2.77x) | 363.62 / 97.69 (3.72x) |
| 2048 | 240.72 / 62.80 (3.83x) | 261.85 / 75.09 (3.49x) | 365.06 / 99.87 (3.66x) |

The CPU reads 16-token prompts faster at every profile; from 64 tokens every iGPU pass beats every CPU pass. A
2,048-token prompt takes 5.61 s on the iGPU and 20.51 s on the CPU at `performance` (medians).
