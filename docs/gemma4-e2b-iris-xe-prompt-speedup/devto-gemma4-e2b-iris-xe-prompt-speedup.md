---
title: "One llama.cpp Commit Makes Gemma 4 E2B Read Prompts 2.59x Faster on an Intel Iris Xe"
published: false
description: "Gemma 4 E2B on the Iris Xe GPU inside a Core i5-1340P laptop, on an October and a December build of llama.cpp. Prompt reading goes from 387 to 1,166 tokens a second, and one Gemma 4 commit accounts for most of it. Replies stay near 20 tokens a second on the GPU and the CPU, and a speculative drafter helps with code."
tags: gemma, vulkan, llm, llamacpp
cover_image: https://raw.githubusercontent.com/xbill9/gemma4-dev/main/docs/gemma4-e2b-iris-xe-prompt-speedup/devto-cover.b56af25c.jpg
---

Updating llama.cpp makes Gemma 4 E2B read prompts 3.01x faster on the Iris Xe GPU inside a Core i5-1340P laptop: 1,166 tokens a second, up from 387. The model file, the driver and the laptop are the same. Most of the gain comes from a single commit, which on its own takes prompt reading from 346 to 897 tokens a second.

Replies are still written at about 20 tokens a second, on the GPU or the CPU. So the reason to use the integrated GPU is reading: documents, code and the growing context of an agent.

This article provides a step by step guide to building llama.cpp with Vulkan for an Intel laptop GPU, measuring the two builds side by side, testing the commit behind the gain, and trying a speculative drafter on top.

https://github.com/xbill9/gemma4-dev/tree/main/local-llamacpp-i51340p-2b-q4_0

---

#### The Findings

**Prompt reading is 3.01x faster on the GPU.** A 512-token prompt reads at 1,166 tokens a second on the December build against 387 on the October one.

**One commit gives 2.59x of it.** [Pull request 31356](https://github.com/ggml-org/llama.cpp/pull/31356) stops running 20 of E2B's 35 layers on prompt tokens that do not need them.

**Through the server, a 2,000-token prompt is ready in 2.58 seconds.** The October build took 10.03 seconds and the December CPU build 11.75, at the median of six.

**The CPU gains too.** With 8 threads it reads 512 tokens at 370 tokens a second, up from 83. The GPU reads 3.15x faster than that.

**Writing is level.** The GPU writes 19.6 tokens a second and the CPU 20.4, closer together than repeated runs of either.

**The drafter pays for code.** With 3 drafted tokens, a code prompt runs 1.31x faster. Across six mixed prompts the drafter is slower, 0.91x to 0.94x.

---

#### What Was Measured

- **Laptop:** Samsung Galaxy Book3 360, Core i5-1340P, Iris Xe (RPL-P), 8 GB of memory shared by the CPU and the GPU, `performance` power profile.
- **Model:** [an exact Q4_0 repack](https://huggingface.co/xbill9/gemma-4-E2B-it-qat-q4_0-exact-gguf) of Google's QAT weights for Gemma 4 E2B, a 2.6 GB file.
- **Builds:** llama.cpp `7182ef7` from 2026-10-16 and `18e1bd7` from 2026-12-20, each with a Vulkan build and a CPU-only build.
- **Tests:** `llama-bench`, long prompts through `llama-server`, four kinds of chat request, the web UI in Chrome, and a six-prompt drafter test.

---

#### At This Point You Should Have…

- A laptop with an Intel Iris Xe GPU and the Mesa Vulkan driver
- `cmake`, `ninja`, `glslc`, `libvulkan-dev` and `spirv-headers` from apt
- About 2.7 GB of disk for the model and the drafter
- Python 3 with `huggingface_hub`

---

#### Step 1 — Check the GPU

```
$ vulkaninfo --summary
	deviceName         = Intel(R) Iris(R) Xe Graphics (RPL-P)
	driverInfo         = Mesa 26.3.2-2
```

The Vulkan driver that ships with the desktop is enough. Intel's oneAPI toolkit is not needed for this path.

---

#### Step 2 — Build llama.cpp With Vulkan

```bash
git clone https://github.com/ggml-org/llama.cpp && cd llama.cpp
git checkout 18e1bd7e513971330432b4d0f5b217cf5237dbc1
cmake -S . -B build-vulkan -G Ninja -DCMAKE_BUILD_TYPE=Release -DGGML_VULKAN=ON
cmake --build build-vulkan -j6 --target llama-bench llama-server
```

The build takes 453 seconds on this laptop. It finds the GPU:

```
$ build-vulkan/bin/llama-bench --list-devices
Available devices:
  Vulkan0: Intel(R) Iris(R) Xe Graphics (RPL-P) (5722 MiB, 3248 MiB free)
```

---

#### Step 3 — Download the Model

```bash
hf download xbill9/gemma-4-E2B-it-qat-q4_0-exact-gguf \
  gemma-4-E2B-it-q4_0-exact.gguf --local-dir models
```

---

#### Step 4 — Compare the Two Builds

```bash
build-vulkan/bin/llama-bench -m models/gemma-4-E2B-it-q4_0-exact.gguf \
  -ngl 99 -t 4 -fa 0 -p 512 -n 128 -r 3
```

The two GPU builds take turns, two passes each. Tokens a second:

| Test | October build | December build | Change |
|---|---|---|---|
| GPU, read 512 tokens | 387 | **1,166** | 3.01x |
| GPU, write 128 tokens | 18.5 | 19.6 | 1.06x |
| CPU, read 512 tokens | 83 | 370 | 4.48x |
| CPU, write 128 tokens | 18.9 | 20.4 | 1.08x |

The CPU rows use 8 threads, which beat 16 on the December build for both reading and writing. The small writing gains are within the spread between repeats.

---

#### Step 5 — Find the Commit

There are 1,849 commits between the two builds. One of them is titled "gemma4: graph optimizations (massive gains on pp for E2B and E4B)", and its description explains the idea.

Reading a prompt fills a cache that later tokens look back at. In E2B, 20 of the 35 layers add nothing to that cache; they reuse what the lower layers stored. For those layers, only the last token of the prompt matters, because it produces the first word of the reply. The commit drops the other tokens before they reach them.

Building the commit and the one just before it tests this on the laptop. `llama-bench`, GPU, two passes each, tokens a second:

| Test | Just before | With the commit | Change |
|---|---|---|---|
| Read 512 tokens | 346 | **897** | 2.59x |
| Write 64 tokens | 15.4 | 16.1 | 1.05x |

The commit merged on 2026-11-03. Its author reports large gains for E2B on an Apple M4 Pro and a Snapdragon phone, smaller ones for E4B, and none for the 26B model, where every layer fills the cache. Only E2B on this laptop was tested here.

---

#### Step 6 — Long Prompts Through the Server

`llama-bench` uses made-up tokens, so the next test uses text. Three prompts of 1,983 to 2,120 tokens each hide a code in a real document and ask for it. Every build reads each prompt twice, with the prompt cache off:

| Build | Median wait | Range | Codes found |
|---|---|---|---|
| 🥇 GPU, December | **2.58 s** | 2.10 to 3.06 s | 6 of 6 |
| 🥈 GPU, October | 10.03 s | 8.79 to 12.29 s | 6 of 6 |
| 🥉 CPU, December | 11.75 s | 11.03 to 14.80 s | 6 of 6 |

In tokens a second, the December GPU build reads 3.93x faster than the October one and 4.60x faster than the December CPU build.

---

#### Step 7 — Serve It

```bash
build-vulkan/bin/llama-server -m models/gemma-4-E2B-it-q4_0-exact.gguf \
  -ngl 99 -fa off -t 4 -c 4096 -np 1 --jinja --host 127.0.0.1 --port 8080
```

Four requests through the API check that the replies hold up:

```
[fact] 'Canberra' tools=[] finish=stop gen=3 tok @ 12.42/s
[json] '{\n  "name": "Maria",\n  "age": 34\n}' tools=[] finish=stop gen=25 tok @ 16.52/s
[tool] '' tools=[{'name': 'get_weather', 'arguments': '{"city":"Paris"}'}] finish=tool_calls gen=15 tok @ 19.16/s
```

The fourth, a paragraph of prose, ran at 19.28 tokens a second.

The same address serves a chat page. One question typed into it in Chrome:

```
In two sentences, why does an integrated GPU share memory with the CPU?
```

```
An integrated GPU shares memory with the CPU primarily to eliminate the need for costly data transfers between the two processors, which significantly reduces latency. This unified memory pool allows both the CPU and the GPU to access graphics assets and data efficiently, maximizing performance in a compact form factor.
```

The page has thinking on by default, so the reply was 366 tokens with the reasoning included, written at 17.58 tokens a second.

---

#### Step 8 — Add the Drafter

Google publishes a small companion model for E2B that guesses the next few tokens. The main model checks the guesses in one batch. The [exact Q4_0 drafter](https://huggingface.co/xbill9/gemma-4-E2B-it-qat-assistant-q4_0-exact-gguf) is 59 MB, and three flags switch it on:

```bash
  -md gemma-4-E2B-it-qat-assistant-q4_0-exact.gguf \
  --spec-type draft-mtp -ngld all --spec-draft-n-max 3
```

Writing speed against no drafter, on six prompts with 96-token replies:

| Prompt | 1 drafted | 2 drafted | 3 drafted |
|---|---|---|---|
| Code | 1.06x | 1.19x | **1.31x** |
| Facts | 0.96x | 0.99x | 1.04x |
| Chat | 0.99x | 0.97x | 0.95x |
| Explanation | 0.91x | 0.80x | 0.78x |
| Story | 0.86x | 0.80x | 0.74x |
| Summary | 0.89x | 0.77x | 0.78x |
| **All six** | **0.94x** | **0.91x** | **0.91x** |

Code is predictable: the main model accepts 75% of the guesses at 3 drafted tokens, and the code prompt goes from 18.3 to 24.1 tokens a second. On the story it accepts 26%, and the rejected guesses cost more time than the accepted ones save.

---

#### Why the CPU Keeps Up at Writing

Reading handles many tokens at once, so computing power sets the speed, and the GPU has more of it. Writing handles one token at a time, and each one needs most of the model's weights fetched from memory again. The GPU and the CPU share the same memory, which is the likely reason they finish level. Memory bandwidth was not measured.

---

#### 🔎 Tip: Leave Flash Attention Off on This GPU

On the October build, flash attention cuts prompt reading from 387 to 278 tokens a second. The December build closes most of that gap, 1,129 against 1,166, and writing averages 17.5 tokens a second with it on and 19.6 with it off. Use `-fa off`.

---

#### Compare and Contrast

- **GPU through Vulkan.** 🟢 Reads a 512-token prompt 3.15x faster than the CPU, and real 2,000-token prompts 4.60x faster. 🟢 Leaves most of the CPU to other work. ⚠️ Writes at the CPU's speed.
- **CPU, 8 threads.** 🟢 Writes as fast as the GPU, with no Vulkan driver or shader build. ❌ Waits 11.75 seconds on a 2,000-token prompt.
- **GPU with the drafter.** 🟢 1.31x on the code prompt. ❌ Down to 0.74x on prose.

---

#### So, Which One?

Use the GPU build with flash attention off and no drafter. It matches the CPU on writing and is well ahead on reading, so anything with a document, a codebase or a tool loop in it comes back sooner. For short questions, either works.

Add the drafter with `--spec-draft-n-max 3` for a server that mostly writes code, and time it on your own prompts first.

If the installed llama.cpp predates November 2026, update it before buying anything.

---

#### Summary

The goal of this article was to measure what a newer llama.cpp does for Gemma 4 E2B on an Intel Iris Xe laptop GPU. The key to the solution was running an October and a December build in turns on the same file, then building the one commit that explains most of the difference. The results were:

- 🟢 Prompt reading on the GPU goes from 387 to 1,166 tokens a second, 3.01x.
- 🟢 One commit gives 2.59x by itself.
- 🟢 A 2,000-token prompt is ready in 2.58 seconds through the server, down from 10.03.
- ⚠️ Writing stays near 20 tokens a second on the GPU and the CPU.
- 🟢 The drafter speeds up the code prompt 1.31x.
- ❌ Across six mixed prompts the drafter is slower, 0.91x to 0.94x.

Scope: one Samsung Galaxy Book3 360 (Core i5-1340P, 8 GB) on Debian sid, kernel 7.4.0-rc7, Mesa 26.3.2, 2026-12-20. Chrome was open and the laptop was swapping during the `llama-bench` runs. GPU figures are two passes of three repetitions per build; the CPU and flash attention figures are one pass of three. The drafter test is two passes of six prompts, and its no-drafter speed moved from 17.85 to 16.43 tokens a second from start to end of the test, so differences of a few percent are ties. Two of the six replies were worded differently with the drafter, and answer quality was not scored. Battery use, prompts past 2,120 tokens and several requests at once were not measured.

The strategy for running Gemma 4 E2B on an Intel Iris Xe laptop with a current llama.cpp was validated with an incremental step by step approach.

---

#### References

- [gemma4-dev on GitHub](https://github.com/xbill9/gemma4-dev)
- [The two-build runs](https://github.com/xbill9/gemma4-dev/tree/main/local-llamacpp-i51340p-2b-q4_0/benchmarks/runs/2026-12-20-build-18e1bd7-i51340p)
- [The single-commit runs](https://github.com/xbill9/gemma4-dev/tree/main/local-llamacpp-i51340p-2b-q4_0/benchmarks/runs/2026-12-20-graph-commit-i51340p)
- [The drafter runs](https://github.com/xbill9/gemma4-dev/tree/main/local-llamacpp-i51340p-2b-q4_0/benchmarks/runs/2026-12-20-drafter-i51340p)
- [This article's evidence](https://github.com/xbill9/gemma4-dev/tree/main/docs/gemma4-e2b-iris-xe-prompt-speedup/evidence)
- [llama.cpp pull request 31356](https://github.com/ggml-org/llama.cpp/pull/31356)
- [Gemma 4 E2B on an Intel Iris Xe Laptop at Every Power Profile](https://dev.to/gde/gemma-4-e2b-on-an-intel-iris-xe-laptop-at-every-power-profile-1lo2)
- [Exact Q4_0 Gemma 4 E2B GGUF](https://huggingface.co/xbill9/gemma-4-E2B-it-qat-q4_0-exact-gguf)
- [Exact Q4_0 Gemma 4 E2B drafter](https://huggingface.co/xbill9/gemma-4-E2B-it-qat-assistant-q4_0-exact-gguf)

Hope you enjoyed it!
