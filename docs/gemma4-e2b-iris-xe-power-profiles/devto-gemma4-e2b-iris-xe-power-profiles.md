---
title: "Gemma 4 E2B on an Intel Iris Xe Laptop at Every Power Profile"
published: false
description: "Gemma 4 E2B on the Iris Xe GPU and the CPU of a Core i7-1360P laptop, through llama.cpp, under the low-power, balanced and performance platform profiles, three passes each. The GPU reads prompts of 64 tokens or more 1.81x to 4.01x faster than the CPU; the two generate level at balanced and performance; at low-power the GPU's speed follows the clock it holds."
tags: gemma, intel, vulkan, llm
cover_image: https://raw.githubusercontent.com/xbill9/gemma4-dev/main/docs/gemma4-e2b-iris-xe-power-profiles/devto-cover.b4afa174.jpg
---

On a Core i7-1360P laptop, Gemma 4 E2B writes its answer at about the same speed on the Iris Xe GPU as on the CPU cores: 22.38 to 26.72 tokens a second at the `balanced` and `performance` power profiles, whichever does the work. The GPU's lead is in reading the prompt. From 64 tokens up it reads 1.81x to 4.01x faster in every run, so a 2,048-token document is ready in 5.61 seconds instead of 20.51. The power profile mostly moves the CPU, except at `low-power`, where the GPU's speed drops with the clock it can hold.

Linux laptops have a power setting, the ACPI platform profile, that decides how much power the processor may draw: `low-power`, `balanced` or `performance`. It changes how fast a local language model runs, on the CPU cores and on the integrated GPU. This article runs Gemma 4 E2B on both halves of one Intel Core i7-1360P under each profile, three times each, with the same llama.cpp commit and the same model file throughout.

This article provides a step by step deployment guide for Gemma 4 E2B on the Iris Xe integrated GPU of a Lenovo Yoga 9 14IRP8 laptop with llama.cpp's Vulkan build, measured beside a CPU-only build under each power profile, then served through `llama-server` and its web UI. It is the sister of the same runs on a Samsung Galaxy Book3 360 with a Core i5-1340P.

https://github.com/xbill9/gemma4-dev/tree/main/local-llamacpp-i71360p-2b-q4_0

---

#### The Findings

**The GPU reads prompts of 64 tokens or more faster than the CPU, in every pass at every profile.** Through `llama-server` it reads them 1.81x to 4.01x faster (medians), and 2.77x to 4.01x from 256 tokens up. A 2,048-token prompt takes 5.61 seconds on the GPU and 20.51 on the CPU at `performance`.

**Short prompts favour the CPU.** At 16 tokens the GPU reads at 0.71x to 0.78x the CPU's speed. The two meet near 32 tokens, and at that length both finish in about half a second.

**At `balanced` and `performance` the two generate level.** Across six `llama-bench` passes the GPU generated 24.94 to 26.32 tokens a second and the best CPU setting 22.38 to 26.72, a ratio of 0.974x to 1.176x.

**At `low-power` the GPU's speed follows the clock it holds.** Its three passes generated 24.87, 20.41 and 18.43 tokens a second while its clock averaged 1,182, 1,103 and 959 MHz.

**Through `llama-server` the CPU generates as fast as the GPU or faster, by the mean of six replies.** GPU against CPU: 0.843x at `low-power`, 0.945x at `balanced`, 0.986x at `performance`. The GPU server averaged 22.77 tokens a second at `performance`, below its 25.33 to 26.28 in `llama-bench`.

**Four CPU threads generate fastest** in eight of nine passes. At `balanced`, 16 threads ran at 0.343x to 0.811x the speed of 4.

**This laptop's GPU generates 1.547x to 1.605x the i5-1340P's** at `performance`, its clock averaging 1,444 to 1,479 MHz while busy against 1,048.

**What to do with it.**

- 🟢 Serve on Vulkan with flash attention off when prompts run past a few dozen tokens: documents, code, long chats. A 2,048-token prompt is ready 3.66x sooner than on the CPU.
- 🟢 At `balanced` and `performance` either build generates at 22.38 to 26.72 tokens a second in `llama-bench`.
- ⚠️ At `low-power` the GPU's generation speed varies between runs with its clock, 18.43 to 24.87 tokens a second here.
- ⚠️ For one-line questions the CPU answers first: it reads 16-token prompts 1.28x to 1.41x faster.
- ❌ More CPU threads slow generation at every profile, most at `balanced`, where 16 threads ran at 0.343x to 0.811x the speed of 4.

---

#### What Was Measured

One laptop, one model file, one llama.cpp commit, two builds, on 2026-12-10. Under each platform profile, after 60 seconds to settle, three passes of `llama-bench`: the GPU with a 512-token prompt and 128 generated tokens, three repetitions, flash attention off and on, then the CPU build at 4, 8 and 16 threads. The order of profiles changed from pass to pass. The GPU clock was sampled once a second, and the CPU package temperature with it in passes 2 and 3.

Then `llama-server` under each profile: three passes, the build that went first alternating by pass, each pass generating 256 tokens for two prompts and reading prompts of 16 to 2,048 tokens. Package temperature was read before and after every request. Then one conversation through `llama-server`'s web UI in Chrome.

Only speed was measured. Answer quality was not run.

---

#### At This Point You Should Have…

- A laptop with an Intel Iris Xe integrated GPU and the Mesa ANV Vulkan driver, here a Lenovo Yoga 9 14IRP8 with a Core i7-1360P
- `cmake`, `glslc`, `libvulkan-dev` and `spirv-headers` from apt
- A `/sys/firmware/acpi/platform_profile` file, and `sudo` to write it
- The exact Q4_0 GGUF of Gemma 4 E2B from Hugging Face, `xbill9/gemma-4-E2B-it-qat-q4_0-exact-gguf`
- A clone of [gemma4-dev](https://github.com/xbill9/gemma4-dev)

---

#### Step 1 — The Machine

The i7-1360P has 4 performance cores and 8 efficiency cores, 16 threads, and an Iris Xe GPU that runs at up to 1,500 MHz. GPU and CPU share LPDDR5 configured at 5,200 MT/s:

```
$ vulkaninfo --summary
	deviceName         = Intel(R) Iris(R) Xe Graphics (RPL-P)
	driverInfo         = Mesa 26.3.2-2

$ cat /sys/class/drm/card0/gt_RP0_freq_mhz
1500

$ cat /sys/firmware/acpi/platform_profile_choices
low-power balanced performance
```

The CPU governor is `powersave` for every number here, the laptop is on mains power, and Chrome is open.

---

#### Step 2 — Two Builds of One Commit

Both builds come from llama.cpp at `7182ef71e`. The Vulkan build puts every layer on the GPU; the CPU build has no GPU code at all:

```
$ llama-server --list-devices
Available devices:
  Vulkan0: Intel(R) Iris(R) Xe Graphics (RPL-P) (11800 MiB, 6731 MiB free)
```

`llama-server` downloads its web UI at build time for the build number it is given. A shallow clone counts too few commits for that number, so pass the real one:

```
cmake -S . -B build-vulkan -DGGML_VULKAN=ON -DGGML_NATIVE=ON -DCMAKE_BUILD_TYPE=Release -DLLAMA_BUILD_NUMBER=11699
cmake --build build-vulkan --target llama-server -j 12
```

```
-- UI: downloading from b11699: https://huggingface.co/buckets/ggml-org/llama-ui/resolve/b11699/dist.tar.gz
-- UI: archive verified and extracted
```

Both serve the same file, SHA-256 `419db9a6…`, where every weight matrix is Q4_0.

---

#### Step 3 — Switching the Profile

The profile is one file in `/sys`. The run script writes each profile in turn, waits 60 seconds, runs the same tests and puts the original back:

```
orig=$(cat /sys/firmware/acpi/platform_profile); echo "$orig" > original-profile.txt
for p in $(cat /sys/firmware/acpi/platform_profile_choices); do
  echo $p | sudo tee /sys/firmware/acpi/platform_profile >/dev/null; sleep 60
  mkdir -p $p; cat /sys/firmware/acpi/platform_profile > $p/profile.txt; (cd $p && sh ../run.sh)
done
echo $orig | sudo tee /sys/firmware/acpi/platform_profile >/dev/null
```

`run.sh` samples `/sys/class/drm/card0/gt_act_freq_mhz` once a second while the GPU test runs.

---

#### Step 4 — Generation at Each Profile

`llama-bench`, generation on the GPU with flash attention off, three passes at `low-power` and at `performance`:

```
# low-power, passes 1, 2, 3
| gemma4 E2B Q4_0                |   2.43 GiB |     4.63 B | Vulkan     |  99 |   0 |           tg128 |         24.87 ± 0.23 |
| gemma4 E2B Q4_0                |   2.43 GiB |     4.63 B | Vulkan     |  99 |   0 |           tg128 |         20.41 ± 0.84 |
| gemma4 E2B Q4_0                |   2.43 GiB |     4.63 B | Vulkan     |  99 |   0 |           tg128 |         18.43 ± 0.12 |
# performance, passes 1, 2, 3
| gemma4 E2B Q4_0                |   2.43 GiB |     4.63 B | Vulkan     |  99 |   0 |           tg128 |         25.33 ± 0.23 |
| gemma4 E2B Q4_0                |   2.43 GiB |     4.63 B | Vulkan     |  99 |   0 |           tg128 |         26.28 ± 0.02 |
| gemma4 E2B Q4_0                |   2.43 GiB |     4.63 B | Vulkan     |  99 |   0 |           tg128 |         25.97 ± 0.02 |
```

All three profiles, generation in tokens a second, passes 1 / 2 / 3:

| Profile | GPU | Best CPU | GPU / CPU |
|---|---|---|---|
| low-power | 24.87 / 20.41 / 18.43 | 14.40 / 21.90 / 21.61 | 1.727 / 0.932 / 0.853 |
| balanced | 24.94 / 26.22 / 26.32 | 25.61 / 26.14 / 22.38 | 0.974 / 1.003 / 1.176 |
| performance | 25.33 / 26.28 / 25.97 | 24.48 / 26.72 / 26.63 | 1.035 / 0.984 / 0.975 |

At `balanced` and `performance` the GPU stays between 24.94 and 26.32 and the two builds are level. At `low-power` both move between passes; pass 1 was the GPU's fastest and the CPU's slowest. The GPU's clock moved with its speed:

| Low-power pass | GPU generate | Mean clock while busy | Busy seconds at 1,500 MHz |
|---|---|---|---|
| 1 | 24.87 | 1,182 MHz | 18 of 52 |
| 2 | 20.41 | 1,103 MHz | 6 of 52 |
| 3 | 18.43 | 959 MHz | 1 of 59 |

At `balanced` and `performance` the clock averaged 1,351 to 1,479 MHz in every pass. Package temperature peaked at 73 °C during the GPU tests at `low-power` and at 84 °C at `balanced`. Flash attention off is faster on the GPU in every pass, 1.07x to 1.40x on generation.

---

#### Step 5 — The CPU's Thread Count

Generation at 4, 8 and 16 threads, pass 1, tokens a second:

| Profile | 4 threads | 8 threads | 16 threads |
|---|---|---|---|
| low-power | 14.40 | 9.22 | 6.86 |
| balanced | 25.61 | 16.95 | 8.78 |
| performance | 24.48 | 23.91 | 21.63 |

Four threads were fastest in eight of the nine passes; the ninth (`balanced`, pass 3) had 8 threads at 22.38 against 22.04. 16 threads ran at 0.476x to 0.868x the speed of 4 at `low-power`, 0.343x to 0.811x at `balanced` and 0.884x to 0.938x at `performance`. Prompt reading is fastest at 16 threads.

---

#### Step 6 — Generation Through llama-server

Each build served two prompts, a Python function and a short story, greedy, 256 tokens, prompt cache off, thinking off, `-c 8192`, three passes per profile, a fresh server for every pass. The GPU server at `performance`, pass 1:

```
prompt eval time =     564.17 ms /    30 tokens (   18.81 ms per token,    53.18 tokens per second)
eval time =   11310.64 ms /   256 tokens (   44.36 ms per token,    22.55 tokens per second)
prompt eval time =     542.66 ms /    25 tokens (   21.71 ms per token,    46.07 tokens per second)
eval time =   10893.99 ms /   256 tokens (   42.72 ms per token,    23.41 tokens per second)
```

Six replies per build per profile, generated tokens a second:

| Profile | GPU | CPU | GPU / CPU, means |
|---|---|---|---|
| low-power | 16.30 to 19.77, mean 17.42 | 20.01 to 21.18, mean 20.66 | 0.843x |
| balanced | 15.34 to 23.16, mean 19.87 | 19.19 to 23.49, mean 21.02 | 0.945x |
| performance | 22.55 to 23.41, mean 22.77 | 20.77 to 24.95, mean 23.10 | 0.986x |

By the mean, the CPU server generates as fast as the GPU server or faster at every profile; by the median the GPU leads at `balanced`, 20.78 against 20.51. The GPU runs below its `llama-bench` speed. At `balanced` the GPU's replies spread from 15.34 to 23.16. Package temperature reached 94 °C during the `performance` passes. All 36 replies ran to the 256-token limit.

---

#### Step 7 — Prompt Reading by Length

The same servers read raw prompts of 16 to 2,048 tokens cut from one fixed text, one generated token each, three times per length. Median tokens a second, GPU / CPU:

| Tokens | low-power | balanced | performance |
|---|---|---|---|
| 16 | 39.64 / 56.07 | 36.40 / 46.76 | 46.70 / 65.66 |
| 32 | 68.20 / 62.30 | 64.36 / 51.88 | 88.26 / 83.20 |
| 64 | 130.29 / 61.22 | 100.50 / 54.95 | 161.80 / 89.21 |
| 128 | 185.66 / 65.34 | 163.60 / 54.66 | 245.02 / 99.67 |
| 256 | 238.53 / 68.42 | 210.61 / 58.52 | 325.40 / 86.81 |
| 512 | 264.08 / 68.08 | 229.91 / 75.06 | 362.85 / 96.44 |
| 1024 | 270.84 / 67.48 | 255.32 / 92.28 | 363.62 / 97.69 |
| 2048 | 240.72 / 62.80 | 261.85 / 75.09 | 365.06 / 99.87 |

The CPU reads 16-token prompts faster at every profile. From 64 tokens, every GPU pass beats every CPU pass. At `performance` a 2,048-token prompt takes 5.61 seconds on the GPU and 20.51 on the CPU.

---

#### Step 8 — The Web UI

`llama-server` serves a chat page at its own address. With the GPU build at `performance`, one question typed into it in Chrome:

```
In two sentences, why does a laptop's power profile change how fast its CPU runs?
```

```
Laptop power profiles are designed to manage battery life and thermal output by dynamically adjusting the system's energy allocation. When a power saving mode is active, the CPU is restricted to lower clock speeds to conserve battery, whereas a performance mode allows the CPU to run at its maximum frequency for demanding tasks.
```

The page has thinking on by default, so the reply was 436 tokens including the reasoning. The server's log for that request:

```
prompt eval time =     955.12 ms /   118 tokens (    8.09 ms per token,   123.54 tokens per second)
       eval time =   21163.57 ms /   436 tokens (   48.65 ms per token,    20.55 tokens per second)
```

The GPU clock averaged 1,394 MHz over the 25 busy seconds and sat at 1,500 MHz for 21 of them.

---

#### Step 9 — Against the Same Laptop a Week Earlier, and the i5-1340P

The same `llama-bench` cells ran once on this laptop on 2026-12-03 with Mesa 26.2.8 and kernel 7.4.0-rc5. Its GPU results fall inside the 2026-12-10 three-pass range at all three profiles. Its CPU results fall inside at `performance` and outside at the other two: 22.38 at `low-power`, above the 2026-12-10 range of 14.40 to 21.90, and 21.39 at `balanced`, below 22.38 to 26.14.

The i5-1340P in the Galaxy Book3 360 has the same Iris Xe, rated to 1,450 MHz, and LPDDR4X at 4,267 MT/s. In its one pass at `performance` its GPU generated 16.37 tokens a second and averaged 1,048 MHz while busy, and it reached 1,400 MHz or more for at most 2 sampled seconds at any profile. This laptop's GPU generates 1.547x to 1.605x as fast.

---

#### 🔎 Tip: Read the Profile, and Run It Three Times

```
cat /sys/firmware/acpi/platform_profile
```

Record it beside every number. At `low-power` one pass on this laptop put the GPU 1.727x ahead of the CPU and the next two put it 0.932x and 0.853x behind. Three passes with the order of profiles rotated show which results hold.

---

#### Compare and Contrast

The two builds through `llama-server` at `performance`: generation as the mean of six replies, prompt times as the median of three:

| Build | Generate | 16-token prompt | 2,048-token prompt |
|---|---|---|---|
| 🥇 GPU, Vulkan | 22.77 | 0.34 s | 5.61 s |
| 🥈 CPU, 4 threads | 23.10 | 0.24 s | 20.51 s |

- **GPU through Vulkan.** 🟢 Reads prompts of 64 tokens or more 1.81x to 4.01x faster, leaves the CPU cores to the desktop. ⚠️ Generation speed follows its clock at `low-power`. ⚠️ Flash attention must be off for its best speed.
- **CPU at 4 threads.** 🟢 Through the server, generates at the GPU's mean speed or faster at every profile. 🟢 Answers one-line questions first. ❌ A 2,048-token prompt waits 20.51 seconds at `performance` and 32.61 at `low-power`.

---

#### So, Which One?

Serve on the GPU through Vulkan with flash attention off. Generation is level at `balanced` and `performance`, the GPU server averages 0.843x the CPU's at `low-power`, and the GPU reads anything longer than a short question 1.81x to 4.01x faster, so pasted documents, code and long conversations come back sooner, and the CPU stays free for the desktop.

The CPU build is the better choice for short one-line exchanges on an otherwise idle laptop, where it reads the prompt first and generates as fast.

---

#### Summary

The goal of this article was to find how the laptop's power profile changes Gemma 4 E2B's speed on the Iris Xe GPU and the CPU of a Core i7-1360P. The key to the solution was running the same `llama-bench` and `llama-server` tests under each platform profile three times, in rotated order, with the GPU clock and the CPU temperature recorded. The results were:

- 🟢 The GPU reads prompts of 64 tokens or more 1.81x to 4.01x faster than the CPU, in every pass at every profile.
- ⚠️ The CPU reads 16-token prompts faster, 0.71x to 0.78x for the GPU.
- 🟢 At `balanced` and `performance` the two generate level, 0.974x to 1.176x in `llama-bench`.
- ⚠️ At `low-power` the GPU generated 24.87, 20.41 and 18.43 tokens a second in three passes, following its clock.
- ⚠️ Through `llama-server` the GPU generates at 0.843x to 0.986x the CPU.
- 🟢 This laptop's GPU generates 1.547x to 1.605x the i5-1340P's.

Scope: one Lenovo Yoga 9 14IRP8 with a Core i7-1360P (Iris Xe to 1,500 MHz, LPDDR5 at 5,200 MT/s, Mesa 26.3.2 ANV), Debian sid, kernel 7.4.0-rc6, llama.cpp `7182ef71e`, `xbill9/gemma-4-E2B-it-qat-q4_0-exact-gguf`, CPU governor `powersave`, mains power, Chrome open, all on 2026-12-10. `llama-bench`: three passes per profile, three repetitions per cell. `llama-server`: three passes per profile, two generation prompts and eight prompt lengths per pass, one request at a time, thinking off; prompt-reading figures are medians of three. Package temperature was not recorded in the first `llama-bench` pass. The 2026-12-03 run on this laptop and the i5-1340P run are one pass each, with Mesa 26.2.8 and kernels 7.4.0-rc5 and rc4. Answer quality, battery power, several requests at once and contexts past 2,048 tokens were not measured.

The strategy for serving Gemma 4 E2B on an Intel Iris Xe laptop under each power profile was validated with an incremental step by step approach.

---

#### References

- [gemma4-dev on GitHub](https://github.com/xbill9/gemma4-dev)
- [The i7-1360P rig: local-llamacpp-i71360p-2b-q4_0](https://github.com/xbill9/gemma4-dev/tree/main/local-llamacpp-i71360p-2b-q4_0)
- [The llama-bench profile runs](https://github.com/xbill9/gemma4-dev/tree/main/local-llamacpp-i71360p-2b-q4_0/benchmarks/runs/2026-12-10-profiles-i71360p)
- [The repeat runs: three passes, prompt lengths, temperature](https://github.com/xbill9/gemma4-dev/tree/main/local-llamacpp-i71360p-2b-q4_0/benchmarks/runs/2026-12-10-repeats-i71360p)
- [The llama-server profile runs](https://github.com/xbill9/gemma4-dev/tree/main/local-llamacpp-i71360p-2b-q4_0/benchmarks/runs/2026-12-10-serve-profiles-i71360p)
- [The i5-1340P profile runs](https://github.com/xbill9/gemma4-dev/tree/main/local-llamacpp-i51340p-2b-q4_0/benchmarks/runs/2026-12-03-profiles-i51340p)
- [This article's evidence](https://github.com/xbill9/gemma4-dev/tree/main/docs/gemma4-e2b-iris-xe-power-profiles/evidence)
- [Gemma 4 E2B on an Intel Iris Xe Laptop: Vulkan, SYCL, OpenVINO or the CPU?](https://dev.to/gde/gemma-4-e2b-on-an-intel-iris-xe-laptop-vulkan-sycl-openvino-or-the-cpu-437f)
- [Exact Q4_0 Gemma 4 E2B GGUF on Hugging Face](https://huggingface.co/xbill9/gemma-4-E2B-it-qat-q4_0-exact-gguf)
- [llama.cpp](https://github.com/ggml-org/llama.cpp)

Hope you enjoyed it!
