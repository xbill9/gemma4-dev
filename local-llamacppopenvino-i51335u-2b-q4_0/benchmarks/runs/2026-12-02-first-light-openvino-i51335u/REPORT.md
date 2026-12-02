# 2026-12-02 first light — local-llamacppopenvino-i51335u-2b-q4_0

Gemma 4 E2B exact Q4_0 GGUF (SHA-256 `419db9a6…`) on the Iris Xe iGPU of a Core i5-1335U (Lenovo
Yoga 7 14IRL8) through llama.cpp `7182ef71e` built with `GGML_OPENVINO=ON` against the OpenVINO
2026.4.1 runtime archive, Intel OpenCL runtime 26.27.39122. Same host, day, GGUF and commit as the
Vulkan rig's first light (`local-llamacpp-i51335u-2b-q4_0/benchmarks/runs/2026-12-02-first-light-i51335u`).
CPU governor `powersave`. Host facts in `host.txt`, devices in `devices.txt`.

#### The GPU through OpenVINO

```
  OPENVINO0: GGML_OPENVINO_DEVICE=CPU (selected) - 13th Gen Intel(R) Core(TM) i5-1335U (5657 MiB, 5657 MiB free)
  OPENVINO1: GGML_OPENVINO_DEVICE=GPU - Intel(R) Iris(R) Xe Graphics (iGPU) (4867 MiB, 4085 MiB free)
```

The backend selects the CPU unless `GGML_OPENVINO_DEVICE=GPU` is set; every run below sets it.

#### Memory: what it takes to load on this 5.6 GiB host

`mon*.log` sample GPU clock, available memory (MiB) and llama-bench RSS (KiB) once a second.

| attempt | settings | result |
| :-- | :-- | :-- |
| 1 (`bench.err`) | defaults, `-fa 0,1` | killed by the kernel OOM killer at load, anon RSS 2,366,004 KiB |
| 2 (`tg.err`, `mon.log`) | defaults, `-fa 0`, tg only | killed at load, RSS up to 4,613,736 KiB |
| 3 (`bench-fa1.*`, `mon2.log`) | `-fa 1`, `GGML_OPENVINO_MEMORY_OPTIMIZE=1`, spill dir on nvme | pp512 ran (388.45 ± 2.82); generation failed: `ggml-openvino: cannot compile a new graph after releasing host weights` |
| 4 (`bench-fa1b.*`, `mon3.log`) | as 3 plus `GGML_OPENVINO_RELEASE_WEIGHTS=0` | completed; peak RSS 3,537,716 KiB, lowest available 248 MiB |

llama.cpp's `OPENVINO.md` says `llama-bench` on this backend requires `-fa 1`; attempts 1 and 2 did
not reach the point where that would show. Attempt 4's settings are the rig's (`tpu.env`).

#### llama-bench, 3 repetitions (`bench-fa1b.md`)

| backend | flags | pp512 t/s | tg128 tok/s |
| :-- | :-- | --: | --: |
| OpenVINO GPU | `-ngl 99 -fa 1`, attempt-4 switches | 366.52 ± 40.35 | 20.78 ± 0.71 |
| Vulkan (sibling, same day) | `-ngl 99 -fa 0` | 359.78 ± 1.58 | 20.65 ± 0.02 |
| CPU build (sibling, same day) | `-t 12 -fa 1` | 98.34 ± 0.42 | 25.98 ± 0.12 |

Level with Vulkan on both tests; the prompt figure varies by ±40 across three repetitions.

#### Through llama-server (`smoke.sh`, `replies-openvino.jsonl`)

Greedy, 256 tokens, prompt cache off, `-fa 1 -c 8192`: 19.69 tok/s (code prompt) and 19.60 tok/s
(story prompt), 1.04x Vulkan's 18.92 / 18.93 on the same prompts. Replies are coherent; the story
reply's first 160 characters match Vulkan's, the code reply's match SYCL's. Server resident set
782,504 KiB after the two requests. `make serve` was healthy 22 s after start.

#### Not measured

`-fa 0` on a server, stateful execution (`GGML_OPENVINO_STATEFUL_EXECUTION`), the compiled-model
cache, the drafter, answer quality, long context, several requests at once. OpenVINO's own doc says
accuracy validation for quantized models is still in progress, so answer quality matters here more
than on the other two backends.
