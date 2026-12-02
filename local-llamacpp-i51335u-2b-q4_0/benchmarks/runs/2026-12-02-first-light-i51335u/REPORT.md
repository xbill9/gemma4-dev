# 2026-12-02 first light — local-llamacpp-i51335u-2b-q4_0

Gemma 4 E2B exact Q4_0 GGUF (SHA-256 `419db9a6…`) on a Lenovo Yoga 7 14IRL8: Core i5-1335U
(2 P + 8 E cores, 12 threads), Iris Xe Graphics (RPL-U) through llama.cpp `7182ef71e` with Vulkan on
Mesa ANV 26.2.8, 8 GiB LPDDR5-5200 shared by both. CPU governor `powersave` (the host default).
`host.txt` holds the host facts.

#### Can it use the GPU?

Yes. llama.cpp finds one Vulkan device:

```
ggml_vulkan: 0 = Intel(R) Iris(R) Xe Graphics (RPL-U) (Intel open-source Mesa driver) | uma: 1 | fp16: 1 | bf16: 0 | fp4: 0 | warp size: 32 | shared memory: 49152 | int dot: 1 | matrix cores: none
  Vulkan0: Intel(R) Iris(R) Xe Graphics (RPL-U) (4242 MiB, 3727 MiB free)
```

Every layer loads on it at `-ngl 99`, and the GPU held its maximum clock, 1,250 MHz, for 35 of the 40
seconds sampled during the decode run (`freq.log`; the other samples are before and after).

#### llama-bench, 3 repetitions

| arm | flags | pp512 t/s | tg128 tok/s | file |
| :-- | :-- | --: | --: | :-- |
| iGPU | `-ngl 99 -fa 0` | 359.78 ± 1.58 | 20.65 ± 0.02 | `igpu-pp-fa0.md`, `igpu-fa.md` |
| iGPU | `-ngl 99 -fa 1` | 259.70 ± 0.42 | 17.87 ± 0.01 | `igpu.md` |
| CPU build | `-t 4 -fa 1` | 76.81 ± 0.08 | 22.12 ± 0.12 | `cpu.md` |
| CPU build | `-t 6 -fa 1` | 77.87 ± 0.42 | 24.59 ± 2.92 | `cpu.md` |
| CPU build | `-t 12 -fa 1` | 98.34 ± 0.42 | 25.98 ± 0.12 | `cpu.md` |

- The iGPU reads prompts **3.66x** the best CPU setting (359.78 / 98.34).
- The CPU generates **1.26x** the iGPU (25.98 / 20.65).
- On the iGPU flash attention off is faster on both tests: 1.39x prompt, 1.16x generation.

#### Through llama-server, greedy, 256 tokens, prompt cache off

Two prompts, one run each, `-c 8192 --parallel 1`; drafter = the exact Q4_0 E2B QAT assistant at
2 drafted tokens. Printed output:

```
spec=False 18.69 tok/s 256 tok None None          # iGPU, code prompt
spec=False 18.47 tok/s 256 tok None None          # iGPU, story prompt
spec=True 18.18 tok/s 256 tok 217 146             # iGPU + drafter, code
spec=True 14.17 tok/s 256 tok 281 114             # iGPU + drafter, story
cpu spec=False 26.47 tok/s None None              # CPU -t 12, code
cpu spec=False 25.57 tok/s None None              # CPU -t 12, story
cpu spec=True 29.0 tok/s 209 150                  # CPU + drafter, code
cpu spec=True 20.58 tok/s 292 109                 # CPU + drafter, story
```

The drafter gives 0.97x / 0.77x on the iGPU and 1.10x / 0.80x on the CPU, so the rig serves without
it. Two prompts is a first look, not a drafter study.

Server resident set with the model on the iGPU: 179,456 KiB without the drafter, 345,736 KiB with it
(`ps -o rss`); the weights live in the Vulkan heap, which `ps` does not count.

Later the same day the two prompts were rerun with `smoke.sh`, beside the SYCL and OpenVINO rigs'
runs: 18.92 / 18.93 tok/s, server resident set 198,168 KiB (`server-vulkan.log`,
`replies-vulkan.jsonl`).

#### Not measured

Answer quality (GSM8K, BFCL), long context, several requests at once, thermals under sustained load,
and the `performance` governor.
