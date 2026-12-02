# 2026-12-02 drafter sweep — local-llamacpp-i51235u-2b-q4_0

Gemma 4 E2B exact Q4_0 on the Iris Xe iGPU of the Core i5-1235U (ADL GT2, Vulkan, Mesa ANV
26.2.8), llama.cpp `7182ef71e`, with the exact Q4_0 E2B QAT drafter
(`xbill9/gemma-4-E2B-it-qat-assistant-q4_0-exact-gguf@6188294`, SHA-256 checked, `host.txt`).
Governor `powersave`. `run.sh` → `spec_ab.py` → `summarize.py`, adapted from the Radeon sibling's
`2026-12-01-drafter-r57530u` with the sensors changed (coretemp, i915).

Six prompts, 256 tokens, prompt cache off, one `llama-server` per arm at `-c 8192 --parallel 1`
with the rig's serving flags (`-ngl 99 -fa 0`). Greedy x3 and one sampled pass (temperature 0.8,
seed 1234) per prompt. No drafter first and last. 120 requests (`e2b/results.jsonl`). The GPU
clock read 1,200 MHz, its maximum, after every request; package temperature 65–74 °C.

#### Result (`e2b/summary.txt`)

```
GREEDY decode tok/s, median of 3 (x vs none) [acceptance]
                             none                  q4x-n1                  q4x-n2                  q4x-n3              none-again
code         17.1 (1.00x) [0.00]    18.8 (1.10x) [0.90]    20.0 (1.17x) [0.85]    22.6 (1.32x) [0.79]    17.2 (1.00x) [0.00]
chat         17.1 (1.00x) [0.00]    16.4 (0.96x) [0.65]    14.5 (0.85x) [0.48]    15.0 (0.88x) [0.41]    17.2 (1.01x) [0.00]
story        17.0 (1.00x) [0.00]    14.1 (0.83x) [0.42]    12.5 (0.73x) [0.33]    11.4 (0.67x) [0.23]    17.2 (1.01x) [0.00]
explain      17.0 (1.00x) [0.00]    15.9 (0.94x) [0.60]    14.5 (0.85x) [0.47]    13.9 (0.82x) [0.35]    17.2 (1.01x) [0.00]
facts        17.2 (1.00x) [0.00]    16.6 (0.97x) [0.66]    15.6 (0.91x) [0.54]    16.2 (0.94x) [0.47]    17.2 (1.00x) [0.00]
summary      17.2 (1.00x) [0.00]    14.6 (0.85x) [0.46]    12.0 (0.70x) [0.30]    11.9 (0.69x) [0.25]    17.2 (1.00x) [0.00]
GREEDY geomean x vs none: {'none': 1.0, 'q4x-n1': 0.936, 'q4x-n2': 0.857, 'q4x-n3': 0.864, 'none-again': 1.005}
GREEDY pooled acceptance: {'none': 0.0, 'q4x-n1': 0.609, 'q4x-n2': 0.482, 'q4x-n3': 0.39, 'none-again': 0.0}
SAMPLED geomean x vs none: {'none': 1.0, 'q4x-n1': 0.904, 'q4x-n2': 0.818, 'q4x-n3': 0.802, 'none-again': 1.004}
max within-cell spread %: {'none': 1.0, 'q4x-n1': 0.2, 'q4x-n2': 0.3, 'q4x-n3': 0.2, 'none-again': 0.6}
```

- **The drafter slows this iGPU down on five of six prompts.** Geometric mean 0.936x at 1 drafted
  token, 0.857x at 2, 0.864x at 3 (greedy); 0.80–0.90x sampled.
- **Only code gains**: 1.10x / 1.17x / 1.32x at 1 / 2 / 3 tokens, where 79–90% of drafted tokens
  are accepted.
- **Acceptance matches the Radeon sibling** at each draft length (pooled 0.609 / 0.482 / 0.390
  here, 0.613 / 0.480 / 0.388 there), where the same drafter gave 1.289x / 1.317x / 1.145x. So the
  loss is the cost of a drafted step on this GPU, not the drafter's guesses.
- No drift: the closing no-drafter arm reads 1.005x the opening one, and no cell spread above 1%.
- Greedy text with the drafter differs from without it on 12 of 18 replies at every draft length.

The rig keeps `SPEC_DRAFT_MODEL` empty.
