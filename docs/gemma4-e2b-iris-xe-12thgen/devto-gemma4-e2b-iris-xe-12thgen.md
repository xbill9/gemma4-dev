---
title: "Gemma 4 E2B on a 12th-Gen Intel Laptop: The Drafter, and the Answers"
published: false
description: "On the Iris Xe GPU of a Core i5-1235U, Google's speculative drafter keeps as many guessed tokens as it does on a Radeon laptop and still slows generation to 0.86x, because each drafted step costs 2.27x a plain one. The answers match the Radeon's: BFCL 0.9225 with and without the drafter."
tags: gemma, intel, vulkan, llm
---

The Iris Xe GPU inside a 12th-generation Intel laptop runs Gemma 4 E2B through llama.cpp's Vulkan backend at 18.6 tokens a second. On a Radeon laptop of the same class the same drafter model lifts generation 1.32x. This article measures the drafter on the Intel GPU at 1, 2 and 3 guessed tokens, explains why it loses there, and scores the answers with and without it.

The drafter's guesses are kept as often as on the Radeon at every length. Generation still drops to 0.86x at 2 guessed tokens, because a drafted step on the Iris Xe takes 2.27x the time of a plain one, against 1.48x on the Radeon. The answers hold: 369 of 400 function-calling questions right with and without the drafter, the same tool calls on all 400, and the Radeon's score on the same questions.

This article provides a step by step guide to serving Gemma 4 E2B on the Iris Xe GPU of a Core i5-1235U laptop with llama.cpp and Vulkan, with the drafter swept across three draft lengths and answer quality scored on BFCL and GSM8K. The rig is a Makefile and a `tpu.env`, so serving is one command.

https://github.com/xbill9/gemma4-dev/tree/main/local-llamacpp-i51235u-2b-q4_0

---

#### The Findings

**The drafter slows this GPU down.** Over six prompts, generation runs at 0.936x, 0.857x and 0.864x of no drafter at 1, 2 and 3 guessed tokens. Only the code prompt gains: 1.10x, 1.17x and 1.32x.

**The guesses are as good as on the Radeon.** 60.9%, 48.2% and 39.0% of drafted tokens are kept at 1, 2 and 3, against 61.3%, 48.0% and 38.8% on the Radeon 7530U, where the drafter gave 1.289x, 1.317x and 1.145x.

**A drafted step costs more here.** Each step yields 1.95 tokens at 2 guessed tokens on both GPUs. On the Iris Xe that step takes 133.2 ms against 58.5 ms for a plain one, 2.27x; on the Radeon 48.2 ms against 32.5, 1.48x.

**The answers hold.** BFCL simple 0.9225 with and without the drafter, identical tool calls on 400 of 400 questions, and level with the Radeon (398 of 400 identical).

**GSM8K: running.**

**Reading prompts slowed down partway through scoring.** The first 12 BFCL questions took 2.52 seconds each; from the 13th on, 14.93, with prompts read at about 20 tokens a second where the first ones read at 84–162. Generation held 17.6 tokens a second throughout.

**What to do with it.**

- 🟢 Serve on the GPU without the drafter: 17.1 tokens a second through `llama-server`, within 1% from run to run.
- 🟢 The drafter costs no answers, so it is safe to try for code-heavy work, where it gives up to 1.32x.
- ❌ On every prompt but code the drafter loses 9–30% at 2 guessed tokens.
- ⚠️ Expect prompt reading to vary: the same server read prompts both at full speed and at about a sixth of it on the same day.

---

#### What Was Measured

One laptop, one model file, one llama.cpp commit. First, `llama-bench` and two prompts through `llama-server`, with and without the drafter, on the GPU and on a CPU-only build. Then the drafter at 1, 2 and 3 guessed tokens against no drafter, on six prompts. Then BFCL simple (400 function-calling questions) and GSM8K (1,319 grade-school maths questions) through the server as the rig serves, with and without the drafter for BFCL and without it for GSM8K.

---

#### At This Point You Should Have…

- A laptop with an Intel Iris Xe integrated GPU and the Mesa ANV Vulkan driver, here a Samsung Galaxy Book2 360 with a Core i5-1235U
- `cmake`, `glslc`, `libvulkan-dev` and `spirv-headers` from apt
- Your user in the `render` group
- A clone of [gemma4-dev](https://github.com/xbill9/gemma4-dev)

---

#### Step 1 — The Machine

The i5-1235U has 2 performance cores and 8 efficiency cores, 12 threads, and an Iris Xe GPU (ADL GT2) that runs at up to 1,200 MHz. GPU and CPU share 8 GiB of LPDDR4X-4267. llama.cpp sees one Vulkan device:

```
ggml_vulkan: 0 = Intel(R) Iris(R) Xe Graphics (ADL GT2) (Intel open-source Mesa driver) | uma: 1 | fp16: 1 | bf16: 0 | fp4: 0 | warp size: 32 | shared memory: 49152 | int dot: 1 | matrix cores: none
  Vulkan0: Intel(R) Iris(R) Xe Graphics (ADL GT2) (5729 MiB, 5156 MiB free)
```

The CPU governor is the default `powersave` for every number in this article.

---

#### Step 2 — Build and Serve

The rig builds llama.cpp `7182ef71e` twice, with Vulkan and with no GPU code, and serves the exact Q4_0 GGUF of Gemma 4 E2B, checked against its SHA-256:

```
make build
make model verify
make serve        # every layer on the GPU, -fa 0, -c 8192
```

`llama-bench`, three repetitions:

| Arm | Flags | Prompt, tokens / s | Generate, tokens / s |
|---|---|---|---|
| GPU | `-ngl 99 -fa 0` | 358.28 | 18.60 |
| GPU | `-ngl 99 -fa 1` | 253.05 | 16.12 |
| CPU | `-t 12 -fa 1` | 68.50 | 22.08 ± 3.35 |

Flash attention off is 1.42x faster on prompts and 1.15x on generation, so the rig serves with `FLASH_ATTENTION=0`. The CPU generates faster in `llama-bench` but varies by up to 20% between passes through the server, where the GPU repeats within 1%. The GPU reads prompts 5.23x the CPU.

---

#### Step 3 — The Drafter

The exact Q4_0 drafter is a small model that guesses the next tokens; the full model checks them in one step and keeps the ones it agrees with. `make draft` fetches it, and it is switched on with a make argument:

```
make draft
make serve SPEC_DRAFT_MODEL=/home/xbill/models/gemma-4-E2B-it-qat-assistant/gemma-4-E2B-it-qat-assistant-q4_0-exact.gguf SPEC_DRAFT_N_MAX=2
```

🔎 Tip: pass it as a make argument. The Makefile reads `tpu.env` with `include`, so the empty `SPEC_DRAFT_MODEL=` there beats an exported environment variable and the server starts without the drafter.

Six prompts, 256 tokens, the prompt cache off, three greedy passes each, and no drafter measured first and last. Generation in tokens a second, the median of three, with the share of drafted tokens kept:

```
                             none                  q4x-n1                  q4x-n2                  q4x-n3              none-again
code         17.1 (1.00x) [0.00]    18.8 (1.10x) [0.90]    20.0 (1.17x) [0.85]    22.6 (1.32x) [0.79]    17.2 (1.00x) [0.00]
chat         17.1 (1.00x) [0.00]    16.4 (0.96x) [0.65]    14.5 (0.85x) [0.48]    15.0 (0.88x) [0.41]    17.2 (1.01x) [0.00]
story        17.0 (1.00x) [0.00]    14.1 (0.83x) [0.42]    12.5 (0.73x) [0.33]    11.4 (0.67x) [0.23]    17.2 (1.01x) [0.00]
explain      17.0 (1.00x) [0.00]    15.9 (0.94x) [0.60]    14.5 (0.85x) [0.47]    13.9 (0.82x) [0.35]    17.2 (1.01x) [0.00]
facts        17.2 (1.00x) [0.00]    16.6 (0.97x) [0.66]    15.6 (0.91x) [0.54]    16.2 (0.94x) [0.47]    17.2 (1.00x) [0.00]
summary      17.2 (1.00x) [0.00]    14.6 (0.85x) [0.46]    12.0 (0.70x) [0.30]    11.9 (0.69x) [0.25]    17.2 (1.00x) [0.00]
GREEDY geomean x vs none: {'none': 1.0, 'q4x-n1': 0.936, 'q4x-n2': 0.857, 'q4x-n3': 0.864, 'none-again': 1.005}
```

The closing run without the drafter reads 1.005x the opening one, and no cell varied more than 1% across its three passes. The GPU clock read 1,200 MHz, its maximum, after every request. Only the code prompt, where 79–90% of guesses are kept, gains.

---

#### Step 4 — Why the Drafter Loses Here

The same drafter on the Radeon 7530U keeps the same share of its guesses and gains 1.32x at 2 tokens. Counting the tokens each step yields and dividing by the speed-up gives the time of a drafted step:

```
Iris Xe i5-1235U   q4x-n1: tokens/step 1.603 speedup 0.939 step cost 1.7068x plain (plain step 58.5 ms, drafted step 99.9 ms)
Iris Xe i5-1235U   q4x-n2: tokens/step 1.953 speedup 0.859 step cost 2.2749x plain (plain step 58.5 ms, drafted step 133.2 ms)
Iris Xe i5-1235U   q4x-n3: tokens/step 2.154 speedup 0.857 step cost 2.5119x plain (plain step 58.5 ms, drafted step 147.0 ms)
Radeon 7530U       q4x-n1: tokens/step 1.606 speedup 1.287 step cost 1.2477x plain (plain step 32.5 ms, drafted step 40.5 ms)
Radeon 7530U       q4x-n2: tokens/step 1.948 speedup 1.314 step cost 1.4822x plain (plain step 32.5 ms, drafted step 48.2 ms)
Radeon 7530U       q4x-n3: tokens/step 2.142 speedup 1.136 step cost 1.8849x plain (plain step 32.5 ms, drafted step 61.3 ms)
```

Both GPUs get 1.6, 1.95 and 2.15 tokens a step. A drafted step pays back only if it costs less than that many plain steps. On the Radeon a 2-token step costs 1.48 plain steps and returns 1.95 tokens. On the Iris Xe it costs 2.27 and returns the same 1.95. Guessing one token adds 41.4 ms to a step here and 8.0 ms on the Radeon.

---

#### Step 5 — Function Calling

BFCL simple asks for one tool call per question, 400 questions, scored by exact match against the expected call. The scorer sends one question at a time to the rig's server as it serves:

| Arm | Right | Accuracy | 95% range |
|---|---|---|---|
| Iris Xe, no drafter | 369 | 0.9225 | 0.8921–0.9449 |
| Iris Xe, drafter at 2 | 369 | 0.9225 | 0.8921–0.9449 |
| Radeon 7530U, no drafter | 369 | 0.9225 | 0.8921–0.9449 |
| Radeon 7530U, drafter at 2 | 369 | 0.9225 | 0.8921–0.9449 |

The two Iris Xe arms return the same tool call on all 400 questions. Against the Radeon, each arm matches on 398 of 400, with one question right only here and one right only there (McNemar p = 1.000).

---

#### Step 6 — Maths

GSM8K: running.

---

#### Step 7 — Reading Prompts

Generation held 17.6 tokens a second through both BFCL runs. Reading prompts did not:

| Arm | Wall time | Reading prompts | Generating | Outside both |
|---|---|---|---|---|
| Iris Xe, no drafter | 5,824 s | 2,905 s (22.9 tokens / s) | 724 s (17.6 tokens / s) | 2,195 s |
| Iris Xe, drafter at 2 | 6,358 s | 3,309 s (20.1 tokens / s) | 624 s (20.5 tokens / s) | 2,425 s |
| Radeon 7530U, no drafter | 769 s | 334 s (198.8 tokens / s) | 426 s (30.0 tokens / s) | 8 s |

The server's own log shows the change at the 13th question:

```
prompt eval time =    1023.06 ms /   126 tokens (    8.12 ms per token,   123.16 tokens per second)
prompt eval time =    8216.45 ms /   108 tokens (   76.08 ms per token,    13.14 tokens per second)
```

From there each question took 14.93 seconds against 2.52 before, and about 3 seconds passed between a request arriving and the server starting it. The drafter arm ran in that state from its first question, so its 1.16x on generation was outweighed and it finished at 0.916x the speed of no drafter. The drafter sweep's server logs show the same slow reads on 21–37-token prompts at times. The cause is unmeasured; a once-a-second record of the GPU clock starts with the GSM8K run.

---

#### Compare and Contrast

The same model file and commit on the two integrated GPUs, through `llama-server`:

| | Iris Xe, i5-1235U | Radeon, Ryzen 5 7530U |
|---|---|---|
| Generate, no drafter | 17.1 tokens / s | 30.8 tokens / s |
| Best drafter setting | none | 2 tokens, 1.317x |
| Drafted tokens kept, 2 tokens | 48.2% | 48.0% |
| Drafted step, 2 tokens | 2.27x a plain step | 1.48x a plain step |
| BFCL simple | 0.9225 | 0.9225 |
| BFCL, 400 questions | 5,824 s | 769 s |

- **Iris Xe.** 🟢 Same answers as the Radeon, steady generation. ❌ The drafter loses on five of six prompts. ⚠️ Prompt reading slowed to about 20 tokens a second for hours at a time.
- **Radeon.** 🟢 1.80x the generation speed without a drafter, and the drafter adds 1.32x. 🟢 Same answers.

---

#### So, Which One?

On a 12th-generation Intel laptop, serve Gemma 4 E2B on the Iris Xe GPU without the drafter. It answers as well as the Radeon laptop and generates at 17.1 tokens a second. Turn the drafter on only for code, where it reaches 1.32x at 3 guessed tokens.

---

#### Summary

The goal of this article was to find out whether Google's speculative drafter pays on a 12th-generation Intel laptop GPU, and whether serving there costs any answers. The key to the solution was sweeping the drafter across three draft lengths on six prompts and scoring the served model on BFCL and GSM8K with and without it. The results were:

- 🟢 BFCL simple 0.9225 with and without the drafter, identical tool calls on all 400 questions, level with the Radeon iGPU.
- 🟢 Generation through the server holds 17.1 tokens a second, within 1% from run to run.
- ❌ The drafter runs at 0.936x, 0.857x and 0.864x at 1, 2 and 3 guessed tokens.
- ⚠️ The drafter's guesses are as good as on the Radeon; a drafted step costs 2.27x a plain one here against 1.48x there.
- ⚠️ Prompt reading dropped to about 20 tokens a second partway through scoring, for reasons not measured.

Scope: one Samsung Galaxy Book2 360 (730QED) with a Core i5-1235U, Iris Xe (ADL GT2), 8 GiB LPDDR4X-4267, Debian sid, kernel 7.4.0-rc5, Mesa 26.2.8 ANV, llama.cpp `7182ef71e`, `xbill9/gemma-4-E2B-it-qat-q4_0-exact-gguf` and the exact Q4_0 E2B QAT drafter, CPU governor `powersave`, all on 2026-12-02. The drafter sweep is six prompts, 256 tokens, three greedy passes and one sampled pass each, prompt cache off. BFCL and GSM8K ran one request at a time with the prompt cache on, as the rig serves, thinking off. Radeon figures come from the sibling rig's runs of 2026-12-01 on the same commit, file and question sets. Several requests at once, long contexts, sustained heat and the `performance` governor were not measured.

The strategy for serving Gemma 4 E2B on a 12th-generation Intel laptop GPU was validated with an incremental step by step approach.

---

#### References

- [gemma4-dev on GitHub](https://github.com/xbill9/gemma4-dev)
- [The rig: local-llamacpp-i51235u-2b-q4_0](https://github.com/xbill9/gemma4-dev/tree/main/local-llamacpp-i51235u-2b-q4_0)
- [The Radeon rig: local-llamacpp-r57530u-2b-q4_0](https://github.com/xbill9/gemma4-dev/tree/main/local-llamacpp-r57530u-2b-q4_0)
- [Gemma 4 E2B on an Intel Iris Xe Laptop: Vulkan, SYCL, OpenVINO or the CPU?](https://dev.to/gde/gemma-4-e2b-on-an-intel-iris-xe-laptop-vulkan-sycl-openvino-or-the-cpu-437f)
- [This article's evidence](https://github.com/xbill9/gemma4-dev/tree/main/docs/gemma4-e2b-iris-xe-12thgen/evidence)
- [Exact Q4_0 Gemma 4 E2B GGUF on Hugging Face](https://huggingface.co/xbill9/gemma-4-E2B-it-qat-q4_0-exact-gguf)
- [Exact Q4_0 E2B QAT drafter on Hugging Face](https://huggingface.co/xbill9/gemma-4-E2B-it-qat-assistant-q4_0-exact-gguf)
- [llama.cpp](https://github.com/ggml-org/llama.cpp)
- [BFCL](https://gorilla.cs.berkeley.edu/leaderboard.html)
- [GSM8K](https://github.com/openai/grade-school-math)

Hope you enjoyed it!
