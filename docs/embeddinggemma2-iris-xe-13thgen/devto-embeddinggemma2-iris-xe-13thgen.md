---
title: "EmbeddingGemma 2 on a 13th-Gen Intel Laptop: Flash Attention Off Again"
published: false
description: "EmbeddingGemma 2 runs on the Iris Xe GPU of a Core i5-1340P laptop through llama.cpp's Vulkan backend. With flash attention on, a 6,898-token document came back 73% similar to the reference with no error. With it off, every embedding matches the reference as closely as the CPU does, at 1.34x to 1.76x the CPU's speed."
tags: gemma, embeddings, vulkan, llm
cover_image: https://raw.githubusercontent.com/xbill9/gemma4-dev/main/docs/embeddinggemma2-iris-xe-13thgen/devto-cover.bf8cfbf4.jpg
---

EmbeddingGemma 2 runs on the Iris Xe GPU inside a 13th-generation Intel laptop through llama.cpp's Vulkan backend, and it embeds a 6,898-token document in 17.6 seconds, 1.34x faster than the same laptop's CPU. The setting that makes it work is the one the 12th-generation Core i5-1235U needed: flash attention off.

With flash attention on, the long document came back only 73% similar to the reference embedding, in all three settings tried, and the server reported no error. In all three, the short texts sent after it came back wrong as well. In a later run flash attention on gave the right answer but took 66 seconds. With flash attention off every embedding is 99.999952% similar to the reference or better, the same as the CPU build.

This article provides a step by step deployment guide for EmbeddingGemma 2 on the integrated GPU of a Core i5-1340P laptop with llama.cpp and Vulkan, with a parity check of every setting against sentence-transformers. The rig is a Makefile and a `tpu.env`, so serving is one command.

https://github.com/xbill9/gemma4-dev/tree/main/local-llamacpp-i51340p-embed2

---

#### The Findings

**With flash attention on, long inputs come back wrong without any error.** The 6,898-token document was 73% similar to the reference in all three flash-attention settings at the full context, and the three short texts after it were 63% similar in every one.

**The kernel logged GPU work that never finished.** Each of those three servers left four `Fence expiration time out i915-0000:00:02.0:llama-server` lines in the kernel log when it was stopped. No other setting left one.

**When flash attention on gets it right, it is slow.** In a second run every length was right, but the 6,898-token document took 66.0 seconds, 3.75x the time with it off.

**With flash attention off the GPU matches the CPU.** 99.999952% similar or better over nine texts of 16 to 6,898 tokens, against 99.999956% for the CPU-only build.

**The newer chip is level with the older one here.** The i5-1340P's GPU clocks to 1,450 MHz against the i5-1235U's 1,200, and it takes the same 2.4 seconds on 1,818 tokens and 1.14x the i5-1235U's time on 6,898.

**What to do with it.**

- 🟢 Serve the F32 GGUF on the GPU with flash attention off: 17.6 seconds for 6,898 tokens, 1.34x the CPU, as accurate as the CPU.
- ❌ Do not serve with flash attention on: wrong embeddings with no error, or 3.75x slower.
- ⚠️ With flash attention off at the full context the server holds about 4.2 GiB of the laptop's 8, and leaves no room for a chat model beside it.

---

#### What Was Measured

Nine texts, each embedded one at a time through `llama-server`'s `/v1/embeddings`, against `google/embeddinggemma-2` in sentence-transformers 6.1.0 at fp32 on the CPU. The texts, scripts and settings are the i5-1235U laptop's, so the two runs line up text for text.

Eight server settings: F32 and bf16 weights on the GPU and the CPU-only build, then four F32 settings on the GPU that switch flash attention, the K/V cache and the context length. Then prefixes of the long document from 513 to 6,898 tokens, with flash attention on and off, each followed by a short query. Accuracy is the cosine similarity to the reference embedding of the same text, as a percentage: 100% means the two point the same way. Memory is the laptop's available memory, read once a second during each setting.

---

#### At This Point You Should Have…

- A laptop with an Intel Iris Xe integrated GPU and the Mesa ANV Vulkan driver, here a Samsung Galaxy Book3 360 with a Core i5-1340P
- `cmake`, `glslc`, `libvulkan-dev` and `spirv-headers` from apt
- Python 3 with sentence-transformers, transformers, CPU torch and torchvision, and Pillow
- A clone of [gemma4-dev](https://github.com/xbill9/gemma4-dev)

---

#### Step 1 — The Machine

The i5-1340P's Iris Xe (RPL-P) runs at up to 1,450 MHz and shares 8 GiB of LPDDR4X-4267 with the CPU. There is no carve-out: llama.cpp can map up to 5,722 MiB of system memory for the GPU.

```
$ llama-server --list-devices
Available devices:
  Vulkan0: Intel(R) Iris(R) Xe Graphics (RPL-P) (5722 MiB, 3006 MiB free)
```

The GPU reports fp16 and no bf16, so the rig serves F32. The run used the `performance` platform profile, which the rig logs before every run.

---

#### Step 2 — Build, Convert, Check

The rig builds llama.cpp `7182ef71e` with Vulkan and with no GPU code, downloads the model at a pinned revision, and converts it to F32 and bf16 GGUFs:

```
make build download gguf verify
```

Both files hash as recorded in `tpu.env`, and their tensors match the i5-1235U and Radeon laptops' byte for byte:

```
49445b8171695c40ed7686a199300a68da548b2d9e970d9b6f2b10c1e1f99b27 413 /home/xbill/models/embed2/embeddinggemma-2-F32.gguf
f1545b1bc03a548af83498a1582e27c2bfc0578d5b7924f3917bdc3c7cbe8129 413 /home/xbill/models/embed2/embeddinggemma-2-bf16.gguf
```

llama.cpp's tokenizer gives the reference's token count on every text: 19, 30, 22, 16, 1,818, 6,898, 27, 34 and 20.

---

#### Step 3 — Parity with Flash Attention On

```
== f32-vk
1-cos vs ST     : ['1.0e-07', '8.7e-08', '1.7e-07', '2.6e-08', '9.5e-06', '2.7e-01', '3.6e-01', '3.7e-01', '3.7e-01']
max 1-cos       : 3.70e-01   max|elem diff|: 1.89e-01
```

`1-cos` is how far the similarity falls short of 1. The sixth text, 6,898 tokens, is 0.27 short: 73% similar. The three short texts sent after it are 63–64% similar. The bf16 file and an F32 K/V cache fail the same way:

| Setting, flash attention on | 1,818 tokens | 6,898 tokens | Texts after it |
|---|---|---|---|
| F32 | 99.99905% | 73% | 3 of 3 wrong |
| F32, K/V in f32 | 99.99905% | 73% | 3 of 3 wrong |
| bf16 | 99.9987% | 73% | 3 of 3 wrong |

The server logged no error. The kernel log has four entries per server, written when the script stopped it:

```
Dec 06 17:56:47 pika kernel: Fence expiration time out i915-0000:00:02.0:llama-server[108279]:92c!
Dec 06 17:57:50 pika kernel: Fence expiration time out i915-0000:00:02.0:llama-server[108892]:792!
Dec 06 17:58:56 pika kernel: Fence expiration time out i915-0000:00:02.0:llama-server[109507]:928!
```

A fence marks a piece of submitted GPU work as done. These never were. Every setting with flash attention off, and the short-context setting with it on, left no such entry. With a 2,048-token context, flash attention on returns right answers, 99.99905% on 1,818 tokens, in 5.858 seconds against 2.846 with it off.

---

#### Step 4 — Parity with Flash Attention Off

```
== f32-vk-fa0
1-cos vs ST     : ['6.8e-08', '7.6e-08', '1.4e-07', '2.1e-08', '2.1e-07', '1.2e-07', '4.6e-08', '4.8e-07', '4.2e-08']
max 1-cos       : 4.80e-07   max|elem diff|: 1.41e-04
```

| Setting | 1,818 tokens | 6,898 tokens | Worst of nine |
|---|---|---|---|
| F32, GPU, flash attention off | 99.999979% | 99.999988% | 99.999952% |
| F32, CPU | 99.999974% | 99.999982% | 99.999956% |
| bf16, CPU | 99.99959% | 99.9979% | 99.9979% |

The GPU is level with the CPU. The query's similarity to its matching document is 0.7627 and to the unrelated one 0.5821, as in the reference. bf16 costs about two thousandths of a percent on the CPU, as it did on both other laptops, so F32 stays the file to serve. These are the i5-1235U's figures to the last digit shown.

---

#### Step 5 — Is It the Length?

Prefixes of the long document, a fresh server with flash attention on and then off, each length twice, each followed by the 19-token query. This time flash attention on returned right answers at every length, and the query after it was right too:

```
tokens rep             1-cos fa1 vs fa0      s fa1      s fa0     next query fa1
   513   0                      1.1e-06      0.825      0.494            1.0e-07
  2049   0                      8.2e-06      7.596      2.933            1.0e-07
  4097   0                      2.9e-05     25.187      7.817            1.0e-07
  6145   0                      5.2e-05     53.266     14.704            1.0e-07
  6898   0                      6.2e-05     66.066     17.814            1.0e-07
```

It took 66.0 seconds on 6,898 tokens on the mean of two passes, against 17.6 with it off, where the wrong answer in Step 3 took 20.5. So flash attention on gave a slow right answer in one run and a faster wrong one in another, as on the i5-1235U. Its error also grows with length, to 6.2e-5 at 6,898 tokens, where flash attention off stays at 1.2e-7 from the reference.

---

#### Step 6 — Serve

`tpu.env` sets `FLASH_ATTENTION=off`:

```
make serve        # llama-server --embeddings --pooling mean -ngl 99 -fa off -c 8192 -b 8192 -ub 8192, port 8081
make embed        # one query with its task prefix
```

The model expects a task prefix on every input, `task: search result | query: ` for queries and `title: none | text: ` for documents. The server adds none, so the client writes them.

🔎 Tip: the Makefile reads `tpu.env` with `include`, so a key there beats an exported environment variable. Override with a make argument: `make serve FLASH_ATTENTION=on`.

---

#### Step 7 — Time and Memory

One request at a time, F32:

| | 1,818 tokens | 6,898 tokens |
|---|---|---|
| i5-1340P GPU, flash attention off | 760 tok/s (2.392 s) | 392 tok/s (17.615 s) |
| i5-1340P CPU, 12 threads | 433 tok/s (4.201 s) | 291 tok/s (23.683 s) |
| i5-1235U GPU, flash attention off | 763 tok/s (2.382 s) | 445 tok/s (15.515 s) |
| Radeon 7530U GPU, flash attention on | 1,206 tok/s (1.508 s) | 877 tok/s (7.866 s) |

The i5-1340P's GPU is 1.76x its CPU at 1,818 tokens and 1.34x at 6,898. It takes 1.00x the i5-1235U's time at 1,818 tokens and 1.14x at 6,898, and 1.59x and 2.24x the Radeon laptop's.

With no server the laptop had a median of 4,487 MiB available. Serving with flash attention off, available memory fell to 168 MiB on the long document: the server holds about 4.2 GiB at its peak, most of it the attention buffer for an 8,192-token input. With flash attention on it held about 3.1 GiB, and the CPU build about 1.25 GiB. Whether that memory pressure explains the slower long document against the i5-1235U was not measured.

---

#### Compare and Contrast

| | Iris Xe, i5-1340P | Iris Xe, i5-1235U | Radeon, Ryzen 5 7530U |
|---|---|---|---|
| Flash attention | off | off | on |
| Worst similarity | 99.999952% | 99.999952% | 99.998% |
| 6,898 tokens | 17.6 s | 15.5 s | 7.9 s |
| Flash attention, the other way | wrong without error, or 3.75x slower | wrong without error, or 4.62x slower | runs out of GPU memory |

- **i5-1340P.** 🟢 As accurate as the CPU at the full context, 1.34x–1.76x its speed. ❌ Flash attention on returns wrong embeddings here, the same as on the i5-1235U. ⚠️ About 4.2 GiB held while serving.
- **i5-1235U.** 🟢 The same accuracy and the same setting. ⚠️ Level on 1,818 tokens and 1.14x faster on 6,898.
- **Radeon.** 🟢 2.24x faster than the i5-1340P on long inputs. ⚠️ 99.998% on long inputs, from its flash-attention kernel.

---

#### So, Which One?

On an Intel Iris Xe laptop, 12th or 13th generation, serve EmbeddingGemma 2's F32 GGUF on the GPU with flash attention off. It matches the reference as closely as the CPU and reads a 6,898-token document in about 18 seconds. The higher GPU clock of the i5-1340P bought nothing on this workload. If a chat model has to share the laptop, the CPU build is the safe choice; a shorter context with flash attention off on the GPU holds about 2.2 GiB and gave right answers up to 2,048 tokens.

---

#### Summary

The goal of this article was to serve EmbeddingGemma 2 on a 13th-generation Intel laptop's integrated GPU and check it against the reference. The key to the solution was llama.cpp's Vulkan backend with an F32 GGUF, checked text by text against sentence-transformers in fp32, setting by setting. The results were:

- 🟢 With flash attention off, 99.999952% similar to the reference or better over 16 to 6,898 tokens, level with the CPU build.
- 🟢 6,898 tokens in 17.6 seconds, 1.34x the CPU; 1,818 tokens in 2.4 seconds, 1.76x.
- ❌ With flash attention on, the 6,898-token document came back 73% similar with no error, and the next three requests were wrong too, in all three settings.
- ⚠️ In another run flash attention on was right but took 66.0 seconds, 3.75x slower.
- ⚠️ Level with the i5-1235U on 1,818 tokens and 1.14x its time on 6,898, despite a 1.21x higher GPU clock.
- ⚠️ The server holds about 4.2 GiB with flash attention off at the full context.

Scope: one Samsung Galaxy Book3 360 (730QFG) with a Core i5-1340P, Iris Xe (RPL-P), 8 GiB LPDDR4X-4267, Debian sid, kernel 7.4.0-rc5, Mesa 26.2.8 ANV, `performance` platform profile, llama.cpp `7182ef71e`, `google/embeddinggemma-2` at revision `f9972ac`, text tower only. The reference is sentence-transformers 6.1.0 with transformers 5.19.0 and torch 2.15.0 on the CPU. Nine texts, one request at a time, one parity run per setting and one length run, all on 2026-12-06, with other applications open: the laptop had 4,487 MiB available before the first server against 6,084 MiB on the i5-1235U. CPU threads were not swept. i5-1235U figures come from that rig's run on 2026-12-02 and Radeon figures from that rig's run on 2026-12-01, with the same texts and scripts. How often flash attention on fails, what the driver did to the unfinished work, why the i5-1340P is slower on long inputs, several requests at once, image and audio inputs, and Matryoshka truncation were not measured.

The strategy for serving EmbeddingGemma 2 on a 13th-generation Intel integrated laptop GPU was validated with an incremental step by step approach.

---

#### References

- [gemma4-dev on GitHub](https://github.com/xbill9/gemma4-dev)
- [The rig: local-llamacpp-i51340p-embed2](https://github.com/xbill9/gemma4-dev/tree/main/local-llamacpp-i51340p-embed2)
- [The parity run: scripts, outputs and logs](https://github.com/xbill9/gemma4-dev/tree/main/local-llamacpp-i51340p-embed2/benchmarks/runs/2026-12-06-parity-i51340p)
- [The i5-1235U rig: local-llamacpp-i51235u-embed2](https://github.com/xbill9/gemma4-dev/tree/main/local-llamacpp-i51235u-embed2)
- [The Radeon rig: local-llamacpp-r57530u-embed2](https://github.com/xbill9/gemma4-dev/tree/main/local-llamacpp-r57530u-embed2)
- [This article's evidence](https://github.com/xbill9/gemma4-dev/tree/main/docs/embeddinggemma2-iris-xe-13thgen/evidence)
- [EmbeddingGemma 2 on Hugging Face](https://huggingface.co/google/embeddinggemma-2)
- [llama.cpp](https://github.com/ggml-org/llama.cpp)

Hope you enjoyed it!
