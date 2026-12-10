---
title: "Gemma 4 E2B on an Intel Iris Xe Laptop at Every Power Profile"
published: false
description: "Gemma 4 E2B on the Iris Xe GPU of a Core i7-1360P laptop, through llama.cpp's Vulkan build, under the low-power, balanced and performance platform profiles. The GPU generates 24.87 to 25.33 tokens a second at all three and reads 512-token prompts 3.89x to 5.58x faster than the CPU. The CPU's best generation speed moves from 14.40 to 25.61 with the profile."
tags: gemma, intel, vulkan, llm
cover_image: https://raw.githubusercontent.com/xbill9/gemma4-dev/main/docs/gemma4-e2b-iris-xe-power-profiles/devto-cover.b4afa174.jpg
---

Linux laptops have a power setting, the ACPI platform profile, that decides how much power the processor may draw: `low-power`, `balanced` or `performance`. It changes how fast a local language model runs, and it changes the CPU cores and the integrated GPU by different amounts. This article runs Gemma 4 E2B on both halves of one Intel Core i7-1360P under each profile, with the same llama.cpp commit and the same model file throughout.

This article provides a step by step deployment guide for Gemma 4 E2B on the Iris Xe integrated GPU of a Lenovo Yoga 9 14IRP8 laptop with llama.cpp's Vulkan build, measured beside a CPU-only build under each power profile, then served through `llama-server` and its web UI. It is the sister of the same runs on a Samsung Galaxy Book3 360 with a Core i5-1340P.

https://github.com/xbill9/gemma4-dev/tree/main/local-llamacpp-i71360p-2b-q4_0

---

#### The Findings

**The GPU holds its speed at every profile.** `llama-bench` generation on the Iris Xe was 24.87, 24.94 and 25.33 tokens a second at `low-power`, `balanced` and `performance`, within 1.018x of each other.

**The CPU follows the profile.** The best CPU generation speed was 14.40, 25.61 and 24.48 tokens a second at the same three profiles, a spread of 1.778x.

**The GPU reads 512-token prompts 3.89x to 5.58x faster than the CPU** at every profile. A 2,000-token prompt waits about 4 seconds on the GPU and 15 to 23 seconds on the CPU (arithmetic from the prompt speeds).

**Generation is level at `balanced` and `performance`.** GPU against the best CPU setting: 0.974x and 1.035x in `llama-bench`, 1.135x and 0.928x through `llama-server`.

**`low-power` varies from run to run.** The GPU generated 1.727x the CPU in `llama-bench` and 0.987x through `llama-server`. The GPU held its 1,500 MHz top clock for 18 of 67 sampled seconds there, against 40 of 47 at `balanced`.

**Short prompts go the other way.** Through `llama-server`, the CPU read the 25- and 30-token test prompts 1.50x to 2.28x faster than the GPU at every profile. At that length both finish in under a second.

**Four CPU threads generate fastest.** At `balanced`, 16 threads ran at 0.343x the speed of 4.

**This GPU generates 1.547x the i5-1340P's Iris Xe** at `performance`, 25.33 against 16.37 tokens a second. The i7-1360P's GPU averaged 1,444 MHz while busy and the i5-1340P's 1,048 MHz.

**What to do with it.**

- 🟢 Serve on Vulkan with flash attention off: 512-token prompts 3.89x to 5.58x the CPU, generation about 25 tokens a second at every profile, the CPU left free.
- 🟢 At `low-power` the GPU keeps its speed and the CPU drops to as low as 14.40 tokens a second.
- ⚠️ At `performance` the CPU generates as fast as the GPU. It still reads prompts at a quarter of the GPU's speed.
- ❌ More CPU threads slow generation: 16 threads ran at 0.343x to 0.884x the speed of 4.

---

#### What Was Measured

One laptop, one model file, one llama.cpp commit, two builds. Under each platform profile, after 60 seconds to settle: `llama-bench` on the GPU with a 512-token prompt and 128 generated tokens, three repetitions, flash attention off and on, with the GPU clock sampled once a second; then the CPU build at 4, 8 and 16 threads. Then both builds serving two greedy 256-token prompts through `llama-server`, one pass each, under each profile. Then one conversation through `llama-server`'s web UI in Chrome.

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

#### Step 4 — The GPU at Each Profile

```
| model                          |       size |     params | backend    | ngl |  fa |            test |                  t/s |
# low-power
| gemma4 E2B Q4_0                |   2.43 GiB |     4.63 B | Vulkan     |  99 |   0 |           pp512 |       492.32 ± 13.51 |
| gemma4 E2B Q4_0                |   2.43 GiB |     4.63 B | Vulkan     |  99 |   0 |           tg128 |         24.87 ± 0.23 |
# balanced
| gemma4 E2B Q4_0                |   2.43 GiB |     4.63 B | Vulkan     |  99 |   0 |           pp512 |       513.66 ± 13.14 |
| gemma4 E2B Q4_0                |   2.43 GiB |     4.63 B | Vulkan     |  99 |   0 |           tg128 |         24.94 ± 0.19 |
# performance
| gemma4 E2B Q4_0                |   2.43 GiB |     4.63 B | Vulkan     |  99 |   0 |           pp512 |       507.89 ± 11.23 |
| gemma4 E2B Q4_0                |   2.43 GiB |     4.63 B | Vulkan     |  99 |   0 |           tg128 |         25.33 ± 0.23 |
```

Generation stays between 24.87 and 25.33 tokens a second and prompt reading between 492.32 and 513.66. The GPU clock is what the profile changes:

| Profile | Seconds sampled | Mean clock while busy | Seconds at 1,500 MHz |
|---|---|---|---|
| low-power | 67 | 1,182 MHz | 18 |
| balanced | 47 | 1,473 MHz | 40 |
| performance | 44 | 1,444 MHz | 39 |

Flash attention off is faster at every profile: 1.40x on generation at `low-power` and 1.14x at the other two.

---

#### Step 5 — The CPU at Each Profile

```
| model                          |       size |     params | backend    | threads |  fa |            test |                  t/s |
# low-power
| gemma4 E2B Q4_0                |   2.43 GiB |     4.63 B | CPU        |       4 |   1 |           tg128 |         14.40 ± 2.45 |
| gemma4 E2B Q4_0                |   2.43 GiB |     4.63 B | CPU        |      16 |   1 |           pp512 |         88.20 ± 4.65 |
# balanced
| gemma4 E2B Q4_0                |   2.43 GiB |     4.63 B | CPU        |       4 |   1 |           tg128 |         25.61 ± 0.57 |
| gemma4 E2B Q4_0                |   2.43 GiB |     4.63 B | CPU        |      16 |   1 |           pp512 |        98.69 ± 15.73 |
# performance
| gemma4 E2B Q4_0                |   2.43 GiB |     4.63 B | CPU        |       4 |   1 |           tg128 |         24.48 ± 1.26 |
| gemma4 E2B Q4_0                |   2.43 GiB |     4.63 B | CPU        |      16 |   1 |           pp512 |        130.52 ± 2.89 |
```

Generation at 4, 8 and 16 threads, tokens a second:

| Profile | 4 threads | 8 threads | 16 threads |
|---|---|---|---|
| low-power | 14.40 | 9.22 | 6.86 |
| balanced | 25.61 | 16.95 | 8.78 |
| performance | 24.48 | 23.91 | 21.63 |

Four threads are fastest at every profile; 16 threads ran at 0.476x their speed at `low-power`, 0.343x at `balanced` and 0.884x at `performance`. Prompt reading is fastest at 16 threads and rises from 88.20 to 130.52 tokens a second between `low-power` and `performance`.

---

#### Step 6 — Through llama-server

Each build served two prompts, a Python function and a short story, greedy, 256 tokens, prompt cache off, thinking off, `-c 8192`. The GPU server at `performance`:

```
prompt eval time =     571.42 ms /    30 tokens (   19.05 ms per token,    52.50 tokens per second)
eval time =   11046.45 ms /   256 tokens (   43.32 ms per token,    23.08 tokens per second)
prompt eval time =     518.83 ms /    25 tokens (   20.75 ms per token,    48.19 tokens per second)
eval time =   11070.29 ms /   256 tokens (   43.41 ms per token,    23.03 tokens per second)
```

| Profile | GPU, code | GPU, story | CPU, code | CPU, story |
|---|---|---|---|---|
| low-power | 22.50 | 17.07 | 19.48 | 20.62 |
| balanced | 23.63 | 23.25 | 22.50 | 18.79 |
| performance | 23.08 | 23.03 | 25.39 | 24.28 |

The CPU server read these short prompts faster at every profile, 109.44 and 109.81 tokens a second at `performance` against 52.50 and 48.19 on the GPU, 1.50x to 2.28x across the three profiles. Longer prompts favour the GPU: the 118-token prompt in Step 7 read at 123.54 tokens a second, and `llama-bench`'s 512-token prompt at 507.89.

Averaged over the two prompts, the GPU server generates at 0.987x the CPU server at `low-power`, 1.135x at `balanced` and 0.928x at `performance`. Each cell is one pass. Both builds open the code reply with the same text; the story replies part after 104 characters ("forty years" on the GPU, "thirty years" on the CPU).

---

#### Step 7 — The Web UI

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

#### Step 8 — Against the Same Laptop a Week Earlier, and the i5-1340P

The same `llama-bench` cells ran on this laptop on 2026-12-03 with an older Mesa (26.2.8) and kernel. At `balanced` and `performance` the GPU generated at 0.986x and 0.968x of that run, and the best CPU at 1.197x and 0.924x. At `low-power` the GPU generated at 1.234x and the CPU at 0.643x, so the low-power result is the one that moves between runs.

The i5-1340P in the Galaxy Book3 360 has the same Iris Xe, rated to 1,450 MHz, and LPDDR4X at 4,267 MT/s. At `performance` its GPU generated at 16.37 tokens a second and averaged 1,048 MHz while busy, and it reached 1,400 MHz or more for at most 2 sampled seconds at any profile. This laptop's GPU generates 1.547x and reads prompts 1.451x as fast.

---

#### 🔎 Tip: Read the Profile Before You Measure

```
cat /sys/firmware/acpi/platform_profile
```

The CPU's generation speed changed by 1.778x across the three profiles here, and the GPU's by 1.018x. Record it beside every CPU number.

---

#### Compare and Contrast

The two builds at each profile, `llama-bench` generation and prompt reading in tokens a second:

| Build | low-power | balanced | performance | Prompt, best profile |
|---|---|---|---|---|
| 🥇 GPU, Vulkan | 24.87 | 24.94 | 25.33 | 513.66 |
| 🥈 CPU, 4 threads | 14.40 | 25.61 | 24.48 | 130.52 (16 threads) |

- **GPU through Vulkan.** 🟢 About 25 tokens a second at every profile, 512-token prompts read 3.89x to 5.58x the CPU, the CPU cores left to the desktop. ⚠️ Flash attention must be off for its best speed.
- **CPU at 4 threads.** 🟢 Level with the GPU on generation at `balanced` and `performance`. ⚠️ Drops to 14.40 tokens a second at `low-power` in `llama-bench`. ❌ A 2,000-token prompt waits 15 to 23 seconds.

---

#### So, Which One?

Serve on the GPU through Vulkan with flash attention off. It reads long prompts about five times faster than the CPU at every profile, generates at about 25 tokens a second whichever profile the laptop is in, and leaves the CPU cores free.

The CPU build generates as fast as the GPU at `balanced` and `performance`, at 4 threads. The GPU still reads 512-token prompts 3.89x to 5.20x faster at those profiles, and the CPU's generation speed depends on a setting the desktop can change.

---

#### Summary

The goal of this article was to find how the laptop's power profile changes Gemma 4 E2B's speed on the Iris Xe GPU and the CPU of a Core i7-1360P. The key to the solution was running the same `llama-bench` and `llama-server` tests under each platform profile with the GPU clock sampled once a second. The results were:

- 🟢 The GPU generates at 24.87 to 25.33 tokens a second at all three profiles.
- 🟢 The GPU reads 512-token prompts 3.89x to 5.58x faster than the CPU; the CPU reads 25- to 30-token prompts 1.50x to 2.28x faster.
- ⚠️ The CPU's best generation speed moves from 14.40 to 25.61 tokens a second with the profile.
- ⚠️ At `low-power` the GPU and CPU results vary between runs; through `llama-server` they were level (0.987x).
- ❌ 16 CPU threads generate at 0.343x to 0.884x the speed of 4.
- 🟢 This laptop's GPU generates 1.547x the i5-1340P's, holding a higher clock.

Scope: one Lenovo Yoga 9 14IRP8 with a Core i7-1360P (Iris Xe to 1,500 MHz, LPDDR5 at 5,200 MT/s, Mesa 26.3.2 ANV), Debian sid, kernel 7.4.0-rc6, llama.cpp `7182ef71e`, `xbill9/gemma-4-E2B-it-qat-q4_0-exact-gguf`, CPU governor `powersave`, mains power, Chrome open, all on 2026-12-10. `llama-bench` cells are three repetitions each; `llama-server` cells are one pass each, one request at a time, thinking off. The 2026-12-03 comparison ran on the same laptop with Mesa 26.2.8 and kernel 7.4.0-rc5; the i5-1340P ran on 2026-12-03 with kernel 7.4.0-rc4 and Mesa 26.2.8. Prompt waits are arithmetic from the `llama-bench` prompt speeds. Answer quality, battery power, long contexts, several requests at once and sustained heat were not measured.

The strategy for serving Gemma 4 E2B on an Intel Iris Xe laptop under each power profile was validated with an incremental step by step approach.

---

#### References

- [gemma4-dev on GitHub](https://github.com/xbill9/gemma4-dev)
- [The i7-1360P rig: local-llamacpp-i71360p-2b-q4_0](https://github.com/xbill9/gemma4-dev/tree/main/local-llamacpp-i71360p-2b-q4_0)
- [The llama-bench profile runs](https://github.com/xbill9/gemma4-dev/tree/main/local-llamacpp-i71360p-2b-q4_0/benchmarks/runs/2026-12-10-profiles-i71360p)
- [The llama-server profile runs](https://github.com/xbill9/gemma4-dev/tree/main/local-llamacpp-i71360p-2b-q4_0/benchmarks/runs/2026-12-10-serve-profiles-i71360p)
- [The i5-1340P profile runs](https://github.com/xbill9/gemma4-dev/tree/main/local-llamacpp-i51340p-2b-q4_0/benchmarks/runs/2026-12-03-profiles-i51340p)
- [This article's evidence](https://github.com/xbill9/gemma4-dev/tree/main/docs/gemma4-e2b-iris-xe-power-profiles/evidence)
- [Gemma 4 E2B on an Intel Iris Xe Laptop: Vulkan, SYCL, OpenVINO or the CPU?](https://dev.to/gde/gemma-4-e2b-on-an-intel-iris-xe-laptop-vulkan-sycl-openvino-or-the-cpu-437f)
- [Exact Q4_0 Gemma 4 E2B GGUF on Hugging Face](https://huggingface.co/xbill9/gemma-4-E2B-it-qat-q4_0-exact-gguf)
- [llama.cpp](https://github.com/ggml-org/llama.cpp)

Hope you enjoyed it!
