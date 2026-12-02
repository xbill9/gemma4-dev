# 2026-12-02 first light — local-llamacppsycl-i51335u-2b-q4_0

Gemma 4 E2B exact Q4_0 GGUF (SHA-256 `419db9a6…`) on the Iris Xe iGPU of a Core i5-1335U (Lenovo
Yoga 7 14IRL8) through llama.cpp `7182ef71e` built with `GGML_SYCL=ON GGML_SYCL_F16=ON` by oneAPI
2026.2.1 (`icx`/`icpx`, MKL 2026.2, oneDNN 2026.1), Intel compute runtime 26.27.39122. Same host,
day, GGUF and commit as the Vulkan rig's first light
(`local-llamacpp-i51335u-2b-q4_0/benchmarks/runs/2026-12-02-first-light-i51335u`). CPU governor
`powersave`. Host facts in `host.txt`, devices in `sycl-ls.txt`.

#### The GPU through SYCL

```
[level_zero:gpu][level_zero:0] Intel(R) oneAPI Unified Runtime over Level-Zero, Intel(R) Iris(R) Xe Graphics 12.3.0 [1.15.39122]
  SYCL0: Intel(R) Iris(R) Xe Graphics (4867 MiB, 2921 MiB free)
```

#### llama-bench, 3 repetitions (`bench.md`)

| backend | flags | pp512 t/s | tg128 tok/s |
| :-- | :-- | --: | --: |
| SYCL | `-ngl 99 -fa 0` | 216.67 ± 0.57 | 14.91 ± 0.04 |
| SYCL | `-ngl 99 -fa 1` | 194.24 ± 0.63 | 13.48 ± 0.04 |
| Vulkan (sibling, same day) | `-ngl 99 -fa 0` | 359.78 ± 1.58 | 20.65 ± 0.02 |
| CPU build (sibling, same day) | `-t 12 -fa 1` | 98.34 ± 0.42 | 25.98 ± 0.12 |

SYCL at its best setting reads prompts at 0.60x Vulkan and generates at 0.72x Vulkan, 0.57x the CPU.

#### Through llama-server (`smoke.sh`, `replies-sycl.jsonl`)

Greedy, 256 tokens, prompt cache off, `-fa 0 -c 8192`: 14.91 tok/s (code prompt) and 14.83 tok/s
(story prompt); Vulkan on the same two prompts 18.92 / 18.93. Replies are coherent; the code reply
matches OpenVINO's first 160 characters, and the story reply diverges from Vulkan's and OpenVINO's
in its second sentence. Server resident set 995,716 KiB. `make serve` was healthy 8 s after start.

#### Not measured

SYCL environment switches (`GGML_SYCL_*`), the drafter, answer quality, long context, several
requests at once.
