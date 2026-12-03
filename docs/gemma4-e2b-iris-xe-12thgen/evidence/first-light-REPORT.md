# 2026-12-02 first light — local-llamacpp-i51235u-2b-q4_0

Gemma 4 E2B exact Q4_0 GGUF (SHA-256 `419db9a6…`, checked) on a Samsung 730QED (Galaxy Book2 360):
Core i5-1235U (2 P + 8 E cores, 12 threads), Iris Xe Graphics (ADL GT2, 100–1,200 MHz) through
llama.cpp `7182ef71e` with Vulkan on Mesa ANV 26.2.8, 8 GiB LPDDR4X-4267 shared by both.
CPU governor `powersave` (the host default). `host.txt` holds the host facts.

#### Can it use the GPU?

Yes. llama.cpp finds one Vulkan device (`devices.txt`, `igpu-fa0.err`):

```
ggml_vulkan: 0 = Intel(R) Iris(R) Xe Graphics (ADL GT2) (Intel open-source Mesa driver) | uma: 1 | fp16: 1 | bf16: 0 | fp4: 0 | warp size: 32 | shared memory: 49152 | int dot: 1 | matrix cores: none
  Vulkan0: Intel(R) Iris(R) Xe Graphics (ADL GT2) (5729 MiB, 5156 MiB free)
```

Every layer loads on it at `-ngl 99`. The GPU clock was at its maximum, 1,200 MHz, in 58 of 80
one-second samples across both iGPU bench runs (`freq.log`; the rest are load and idle gaps).

#### llama-bench, 3 repetitions

| arm | flags | pp512 t/s | tg128 tok/s | file |
| :-- | :-- | --: | --: | :-- |
| iGPU | `-ngl 99 -fa 0` | 358.28 ± 0.64 | 18.60 ± 0.02 | `igpu-fa0.md` |
| iGPU | `-ngl 99 -fa 1` | 253.05 ± 0.37 | 16.12 ± 0.01 | `igpu-fa1.md` |
| CPU build | `-t 4 -fa 1` | 50.02 ± 5.05 | 16.81 ± 0.11 | `cpu.md` |
| CPU build | `-t 6 -fa 1` | 53.04 ± 2.91 | 18.96 ± 2.58 | `cpu.md` |
| CPU build | `-t 12 -fa 1` | 68.50 ± 1.81 | 22.08 ± 3.35 | `cpu.md` |

- The iGPU reads prompts **5.23x** the best CPU setting (358.28 / 68.50).
- The CPU generates **1.19x** the iGPU in llama-bench (22.08 / 18.60), with a wide spread (± 3.35).
- On the iGPU flash attention off is faster on both tests: 1.42x prompt, 1.15x generation.

Against the 13th-gen sibling `local-llamacpp-i51335u-2b-q4_0` (same commit, GGUF and flags, measured
the same day on another laptop): iGPU prompt 0.996x and generation 0.901x; CPU `-t 12` prompt 0.697x
and generation 0.850x. The two hosts differ in memory (LPDDR4X-4267 here, LPDDR5-5200 there) as
well as CPU generation, so these ratios describe the two laptops, not the chips alone.

#### Through llama-server, greedy, 256 tokens, prompt cache off

`serve_bench.py`: two prompts, one request each, `-c 8192 --parallel 1`, the tpu.env serving
settings; drafter = the exact Q4_0 E2B QAT assistant at 2 drafted tokens. Printed output
(`serve.txt`):

```
serve-nospec code 17.11 tok/s 256 tok draft=None accepted=None rss_kib=243012
serve-nospec story 17.16 tok/s 256 tok draft=None accepted=None rss_kib=249148
serve-spec code 17.32 tok/s 256 tok draft=216 accepted=147 rss_kib=367160
serve-spec story 12.39 tok/s 256 tok draft=305 accepted=102 rss_kib=367296
serve-cpu-nospec code 21.10 tok/s 256 tok draft=None accepted=None rss_kib=4082432
serve-cpu-nospec story 17.47 tok/s 256 tok draft=None accepted=None rss_kib=4087832
serve-cpu-spec code 18.24 tok/s 256 tok draft=214 accepted=147 rss_kib=4318716
serve-cpu-spec story 16.35 tok/s 256 tok draft=305 accepted=102 rss_kib=4318852
```

An earlier pass of the same script without a drafter gave iGPU 16.98 / 17.07 and CPU 17.52 / 19.99
tok/s (code / story): the iGPU repeats within 1%, the CPU arm moves by up to 20% between passes.

- The drafter gives **1.01x** (code) and **0.72x** (story) on the iGPU, acceptance 0.68 / 0.33, so the
  rig serves without it, as its sibling does.
- On the CPU arm the drafter ranges 0.82–1.04x against the two no-drafter passes.
- Through the server the iGPU and CPU generate within the CPU's own run-to-run spread.

Server resident set with the model on the iGPU: about 243–249 MiB without the drafter, 367 MiB with
it (`ps -o rss`, KiB above); the weights live in the Vulkan heap, which `ps` does not count. The CPU
arm holds about 4.0 GiB resident.

#### Not measured

Answer quality (GSM8K, BFCL), long context, several requests at once, thermals under sustained load,
and the `performance` governor.
