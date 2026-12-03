---
title: "EmbeddingGemma 2 on an Intel Iris Xe Laptop: Turn Flash Attention Off"
published: false
description: "EmbeddingGemma 2 runs on the Iris Xe GPU of a Core i5-1235U laptop through llama.cpp's Vulkan backend. With flash attention on, a 6,898-token document came back 73% similar to the reference with no error reported. With it off, every embedding matches the reference as closely as the CPU does, at 1.58x the CPU's speed."
tags: gemma, embeddings, vulkan, llm
---

EmbeddingGemma 2 runs on the Iris Xe GPU inside a 12th-generation Intel laptop through llama.cpp's Vulkan backend, and it embeds a 6,898-token document in 15.5 seconds, 1.58x faster than the same laptop's CPU. That holds with one setting changed from the Radeon laptop it was copied from: flash attention off.

With flash attention on, the long document came back only 73% similar to the reference embedding, and the server reported no error. In two of three runs the short texts sent after it came back wrong as well. In a later run it gave the right answer but took 76 seconds. With flash attention off every embedding is 99.99995% similar to the reference or better, the same as the CPU build.

This article provides a step by step deployment guide for EmbeddingGemma 2 on the integrated GPU of a Core i5-1235U laptop with llama.cpp and Vulkan, with a parity check of every setting against sentence-transformers. The rig is a Makefile and a `tpu.env`, so serving is one command.

https://github.com/xbill9/gemma4-dev/tree/main/local-llamacpp-i51235u-embed2

---

#### The Findings

**With flash attention on, long inputs can come back wrong without any error.** The 6,898-token document was 73% similar to the reference in all three flash-attention settings at the full context. In two of them the short texts that followed were wrong too.

**The kernel logged GPU work that never finished.** Each of those three servers left `Fence expiration time out i915-0000:00:02.0:llama-server` in the kernel log when it was stopped.

**When flash attention on gets it right, it is slow.** In a second run every length was right, but the 6,898-token document took 76.1 seconds, 4.62x the time with it off.

**With flash attention off the GPU matches the CPU.** 99.999952% similar or better over nine texts of 16 to 6,898 tokens, against 99.999956% for the CPU-only build.

**The full 8,192-token context fits with flash attention off.** llama.cpp sees 5,729 MiB of GPU memory here. On the Radeon laptop's 2 GiB the same setting crashed the server. The cost is memory: the server holds about 4.8 GiB of the laptop's 8.

**What to do with it.**

- 🟢 Serve the F32 GGUF on the GPU with flash attention off: 15.5 seconds for 6,898 tokens, 1.58x the CPU, as accurate as the CPU.
- ❌ Do not serve with flash attention on: wrong embeddings with no error, or 4.5x slower.
- ⚠️ With flash attention off the server holds about 4.8 GiB and leaves no room for a chat model beside it.

---

#### What Was Measured

Nine texts, each embedded one at a time through `llama-server`'s `/v1/embeddings`, against `google/embeddinggemma-2` in sentence-transformers 6.1.0 at fp32 on the CPU. The texts, scripts and settings are the Radeon laptop's, so the two runs line up text for text.

Eight server settings: F32 and bf16 weights on the GPU and the CPU-only build, then four F32 settings on the GPU that switch flash attention and the K/V cache. Then prefixes of the long document from 513 to 6,898 tokens, with flash attention on and off, each followed by a short query. Accuracy is the cosine similarity to the reference embedding of the same text, as a percentage: 100% means the two point the same way.

---

#### At This Point You Should Have…

- A laptop with an Intel Iris Xe integrated GPU and the Mesa ANV Vulkan driver, here a Samsung Galaxy Book2 360 with a Core i5-1235U
- `cmake`, `glslc`, `libvulkan-dev` and `spirv-headers` from apt
- Python 3 with sentence-transformers, transformers, CPU torch and torchvision, and Pillow
- A clone of [gemma4-dev](https://github.com/xbill9/gemma4-dev)

---

#### Step 1 — The Machine

The i5-1235U's Iris Xe (ADL GT2) runs at up to 1,200 MHz and shares 8 GiB of LPDDR4X-4267 with the CPU. There is no carve-out: llama.cpp can map up to 5,729 MiB of system memory for the GPU.

```
$ llama-server --list-devices
Available devices:
  Vulkan0: Intel(R) Iris(R) Xe Graphics (ADL GT2) (5729 MiB, 5156 MiB free)
```

The GPU reports fp16 and no bf16, so the rig serves F32.

---

#### Step 2 — Build, Convert, Check

The rig builds llama.cpp `7182ef71e` with Vulkan and with no GPU code, downloads the model at a pinned revision, and converts it to F32 and bf16 GGUFs:

```
make build download gguf verify
```

Both files hash as recorded in `tpu.env`, and their tensors match the Radeon laptop's byte for byte:

```
49445b8171695c40ed7686a199300a68da548b2d9e970d9b6f2b10c1e1f99b27 413 /home/xbill/models/embed2/embeddinggemma-2-F32.gguf
f1545b1bc03a548af83498a1582e27c2bfc0578d5b7924f3917bdc3c7cbe8129 413 /home/xbill/models/embed2/embeddinggemma-2-bf16.gguf
```

llama.cpp's tokenizer gives the reference's token count on every text: 19, 30, 22, 16, 1,818, 6,898, 27, 34 and 20.

---

#### Step 3 — Parity with Flash Attention On

The Radeon rig serves with flash attention on, because without it a 6,898-token input ran that GPU out of memory. The same setting here:

```
== f32-vk
1-cos vs ST     : ['1.0e-07', '8.7e-08', '1.7e-07', '2.6e-08', '9.5e-06', '2.7e-01', '3.6e-01', '3.7e-01', '3.7e-01']
max 1-cos       : 3.67e-01   max|elem diff|: 1.16e-01
```

`1-cos` is how far the similarity falls short of 1. The sixth text, 6,898 tokens, is 0.27 short: 73% similar. The three short texts sent after it are 63–64% similar. The bf16 file and an F32 K/V cache fail the same way on the long text:

| Setting, flash attention on | 1,818 tokens | 6,898 tokens | Texts after it |
|---|---|---|---|
| F32 | 99.99905% | 73% | 3 of 3 wrong |
| F32, K/V in f32 | 99.99905% | 73% | 1 of 3 wrong |
| bf16 | 99.9987% | 73% | right |

The server answered every request with HTTP 200 and logged no error. The kernel log has one entry per server, written one second after the server's last line, when the script stopped it:

```
2026-12-02T22:06:25-0500 [120034.279551] Fence expiration time out i915-0000:00:02.0:llama-server[58805]:90a!
2026-12-02T22:07:26-0500 [120095.326178] Fence expiration time out i915-0000:00:02.0:llama-server[59670]:796!
2026-12-02T22:08:36-0500 [120165.732598] Fence expiration time out i915-0000:00:02.0:llama-server[61437]:924!
```

A fence marks a piece of submitted GPU work as done. These never were. Every setting with flash attention off, and every short-context setting, left no such entry.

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

The GPU is level with the CPU. The query's similarity to its matching document is 0.7627 and to the unrelated one 0.5821, as in the reference. bf16 costs about two thousandths of a percent on the CPU, as it did on the Radeon, so F32 stays the file to serve.

---

#### Step 5 — Is It the Length?

Prefixes of the long document, a fresh server with flash attention on and then off, each length twice, each followed by the 19-token query. This time flash attention on returned right answers at every length, and the query after it was right too:

```
tokens rep             1-cos fa1 vs fa0      s fa1      s fa0     next query fa1
   513   0                      1.1e-06      0.976      0.673            1.0e-07
  2049   0                      8.2e-06      7.911      2.755            1.0e-07
  4097   0                      2.9e-05     28.720      8.984            1.0e-07
  6145   0                      5.2e-05     61.368     15.105            1.0e-07
  6898   0                      6.2e-05     76.114     16.459            1.0e-07
```

But it took 76.1 seconds on 6,898 tokens, against 16.5 with it off, where the wrong answer in Step 3 took 20.4. So flash attention on gave a slow right answer in one run and a faster wrong one in another. Its error also grows with length, to 6.2e-5 at 6,898 tokens, where flash attention off stays at 1.2e-7 from the reference.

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
| GPU, flash attention off | 763 tok/s (2.382 s) | 445 tok/s (15.515 s) |
| CPU, 12 threads | 584 tok/s (3.115 s) | 282 tok/s (24.495 s) |
| Radeon 7530U GPU, flash attention on | 1,206 tok/s (1.508 s) | 877 tok/s (7.866 s) |

The Iris Xe is 1.31x the CPU at 1,818 tokens and 1.58x at 6,898. The Radeon laptop is 1.58x and 1.97x faster than the Iris Xe. Two more passes of the 6,898-token text took 16.459 and 17.300 seconds.

With no server the laptop had 6,084 MiB available. With the server up it had 3,142 MiB with flash attention on and 1,208 MiB with it off: the server holds about 2.9 GiB and 4.8 GiB, most of it the attention buffer for an 8,192-token input.

---

#### Compare and Contrast

| | Iris Xe, i5-1235U | Radeon, Ryzen 5 7530U |
|---|---|---|
| Flash attention | off | on |
| Worst similarity | 99.999952% | 99.998% |
| 6,898 tokens | 15.5 s | 7.9 s |
| Full 8,192 context | fits, about 4.8 GiB | fits only with flash attention on |
| Flash attention, the other way | wrong without error, or 4.6x slower | runs out of GPU memory |

- **Iris Xe.** 🟢 As accurate as the CPU at the full context, 1.58x its speed. ❌ The setting that suits the Radeon returns wrong embeddings here. ⚠️ About 4.8 GiB held while serving.
- **Radeon.** 🟢 1.97x faster on long inputs. ⚠️ 99.998% on long inputs, from its flash-attention kernel.

---

#### So, Which One?

On an Intel Iris Xe laptop, serve EmbeddingGemma 2's F32 GGUF on the GPU with flash attention off. It matches the reference as closely as the CPU and reads a 6,898-token document in about 16 seconds. If a chat model has to share the laptop, the CPU build is the safe choice; a shorter context with flash attention off on the GPU was not measured.

---

#### Summary

The goal of this article was to serve EmbeddingGemma 2 on a 12th-generation Intel laptop's integrated GPU and check it against the reference. The key to the solution was llama.cpp's Vulkan backend with an F32 GGUF, checked text by text against sentence-transformers in fp32, setting by setting. The results were:

- 🟢 With flash attention off, 99.999952% similar to the reference or better over 16 to 6,898 tokens, level with the CPU build.
- 🟢 6,898 tokens in 15.5 seconds, 1.58x the CPU.
- ❌ With flash attention on, the 6,898-token document came back 73% similar with no error, and later requests could be wrong too.
- ⚠️ In another run flash attention on was right but took 76.1 seconds, 4.62x slower.
- ⚠️ The server holds about 4.8 GiB with flash attention off at the full context.

Scope: one Samsung Galaxy Book2 360 (730QED) with a Core i5-1235U, Iris Xe (ADL GT2), 8 GiB LPDDR4X-4267, Debian sid, kernel 7.4.0-rc5, Mesa 26.2.8 ANV, llama.cpp `7182ef71e`, `google/embeddinggemma-2` at revision `f9972ac`, text tower only. The reference is sentence-transformers 6.1.0 with transformers 5.19.0 and torch 2.15.0 on the CPU. Nine texts, one request at a time, one parity run per setting and one length run, all on 2026-12-02. Memory is the laptop's available memory with and without the server, sampled once a second. Radeon figures come from that rig's run on 2026-12-01 with the same texts and scripts. How often flash attention on fails, what the driver did to the unfinished work, several requests at once, image and audio inputs, Matryoshka truncation and a shorter context beside a chat model were not measured.

The strategy for serving EmbeddingGemma 2 on an Intel integrated laptop GPU was validated with an incremental step by step approach.

---

#### References

- [gemma4-dev on GitHub](https://github.com/xbill9/gemma4-dev)
- [The rig: local-llamacpp-i51235u-embed2](https://github.com/xbill9/gemma4-dev/tree/main/local-llamacpp-i51235u-embed2)
- [The parity run: scripts, outputs and logs](https://github.com/xbill9/gemma4-dev/tree/main/local-llamacpp-i51235u-embed2/benchmarks/runs/2026-12-02-parity-i51235u)
- [The Radeon rig: local-llamacpp-r57530u-embed2](https://github.com/xbill9/gemma4-dev/tree/main/local-llamacpp-r57530u-embed2)
- [This article's evidence](https://github.com/xbill9/gemma4-dev/tree/main/docs/embeddinggemma2-iris-xe-12thgen/evidence)
- [EmbeddingGemma 2 on Hugging Face](https://huggingface.co/google/embeddinggemma-2)
- [llama.cpp](https://github.com/ggml-org/llama.cpp)

Hope you enjoyed it!
