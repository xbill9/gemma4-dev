---
title: "EmbeddingGemma 2 on a Laptop's Integrated Radeon GPU with llama.cpp Vulkan"
published: false
description: "EmbeddingGemma 2 runs on the Radeon iGPU of a Ryzen 5 7530U laptop through llama.cpp's Vulkan backend, with a cosine distance of at most 2.0 × 10⁻⁵ from sentence-transformers fp32 and every ranking kept. F32 weights beat bf16 there on both accuracy and speed, and the error left on long inputs comes from Vulkan flash attention."
tags: gemma, embeddings, vulkan, llm
cover_image: https://raw.githubusercontent.com/xbill9/gemma4-dev/main/docs/embeddinggemma2-radeon-igpu/devto-cover.71f62adc.jpg
---

EmbeddingGemma 2 runs on the integrated Radeon GPU of a Ryzen 5 7530U laptop through llama.cpp's Vulkan backend. Against sentence-transformers in fp32 on the CPU, its embeddings stay within a cosine distance of 2.0 × 10⁻⁵ over nine texts of 16 to 6,898 tokens, and no ranking changes.

On this GPU the F32 GGUF is the one to serve. It is closer to the reference than bf16 and 1.32x faster on a 6,898-token input, because the GPU has no bf16 hardware. The error left on long inputs comes from llama.cpp's Vulkan flash-attention kernel, and below about 2k tokens turning it off brings the GPU level with the CPU.

This article provides a step by step deployment guide for EmbeddingGemma 2 on the integrated GPU of a Ryzen 5 7530U laptop with llama.cpp and Vulkan, with a parity check of every setting against sentence-transformers. The rig is a Makefile and a `tpu.env`, so serving is one command.

https://github.com/xbill9/gemma4-dev/tree/main/local-llamacpp-r57530u-embed2

---

#### The Findings

**The iGPU serves EmbeddingGemma 2 within a cosine distance of 2.0 × 10⁻⁵ of the reference.** That is the F32 GGUF on the GPU, worst case over nine texts. The query's similarity to its matching document is 0.7627 on both sides, and to the unrelated one 0.5821.

**bf16 is about as far off on either backend.** The bf16 GGUF reaches 2.5 × 10⁻⁵ on the GPU and 2.1 × 10⁻⁵ on the CPU, so its error comes from llama.cpp's bf16 arithmetic, not from the GPU. Google's warning that float16 is incompatible with this model does not come into it.

**F32 is faster than bf16 on this GPU.** 7.866 seconds against 10.407 for the 6,898-token input. The GPU is Vega-class gfx90c, with no bf16 hardware.

**Long inputs drift on the GPU because of flash attention.** At 1,818 tokens the F32 error is 2.0 × 10⁻⁶ with flash attention on and 2.2 × 10⁻⁷ with it off, where the CPU reaches 2.6 × 10⁻⁷. Storing K and V in f32 changes no digit.

**Flash attention stays on at the full 8,192-token context.** An encoder reads the whole input in one batch, and without flash attention a 6,898-token input ran the GPU out of memory and crashed the server.

**What to do with it.**

- 🟢 Serve the F32 GGUF on the iGPU: within a cosine distance of 2.0 × 10⁻⁵ of the reference, 2.30x the CPU on a 6,898-token input.
- 🟢 The server takes 1,355 MiB of the 2,048 MiB carve-out and 1,218 MiB of shared system memory.
- ⚠️ For reference-grade numbers on inputs up to 2k tokens, turn flash attention off at `-c 2048`: 5.2 × 10⁻⁷ worst case, 1.23x slower.
- ❌ Do not turn flash attention off at `-c 8192`: a 6,898-token input exhausts GPU memory.

---

#### What Was Measured

Nine texts, each embedded one at a time through `llama-server`'s `/v1/embeddings`, against `google/embeddinggemma-2` loaded in sentence-transformers 6.1.0 at fp32 on the CPU. Five texts come from the T4 rig's parity check, so the numbers line up with it. Four more add a 6,898-token document, a Unicode and emoji line, a code snippet and a second query.

Seven server settings: F32 and bf16 weights, each on the GPU build and the CPU-only build, then three F32 settings on the GPU that isolate flash attention and the K/V cache. The score is the cosine distance between each embedding and the reference's embedding of the same text: 1 minus their cosine similarity, so 0 means the two point the same way. Alongside it are the query-to-document similarities and the time per request.

---

#### At This Point You Should Have…

- A machine with an AMD integrated GPU and a working Mesa RADV Vulkan driver, here a Lenovo Yoga 6 13ABR8 with a Ryzen 5 7530U
- `glslc`, `libvulkan-dev` and `spirv-headers` from apt, and cmake
- Python 3 with sentence-transformers, transformers, CPU torch and torchvision, and Pillow
- A clone of [gemma4-dev](https://github.com/xbill9/gemma4-dev)

---

#### Step 1 — The Machine

The GPU is the one inside the APU. Its 2 GiB of "VRAM" is a carve-out of the laptop's 8 GiB, and llama.cpp also counts the system memory the GPU can map:

```
$ llama-server --list-devices
Available devices:
  Vulkan0: AMD Radeon Graphics (RADV RENOIR) (4934 MiB, 4486 MiB free)

$ vulkaninfo --summary
	deviceName         = AMD Radeon Graphics (RADV RENOIR)
	driverInfo         = Mesa 26.2.8-1
```

The kernel sees 5,773 MiB of the 8 GiB after the carve-out. The rig's `tpu.env` names the part, `r57530u`, because an integrated GPU has no model number of its own.

---

#### Step 2 — Build llama.cpp with Vulkan

The rig builds llama.cpp `7182ef71e`, the same commit as the other llama.cpp rigs, twice: once with the Vulkan backend to serve, and once with no GPU backend at all, so a CPU number cannot include any GPU work.

```
$ make build
$ ls ~/llama.cpp-7182ef7/build-*/bin/llama-server
/home/xbill/llama.cpp-7182ef7/build-cpu/bin/llama-server
/home/xbill/llama.cpp-7182ef7/build-vulkan/bin/llama-server
```

`BUILD_JOBS` defaults to 6. A bare `-j` starts every compile at once, and 5,773 MiB of RAM does not hold that.

---

#### Step 3 — Two GGUFs from One Snapshot

`make download` fetches the safetensors at a pinned revision, and `make gguf` converts it twice with the converter of the commit that serves it: F32 to serve, and bf16 to compare against.

```
$ make download gguf
$ make verify
/home/xbill/models/embed2/embeddinggemma-2-F32.gguf: OK
/home/xbill/models/embed2/embeddinggemma-2-bf16.gguf: OK
```

The F32 file is 1,099,801,888 bytes and the bf16 file 557,950,240. The conversion is exact, because every bf16 value has an F32 twin, so the F32 file holds the released weights unchanged.

The bf16 tensors match the BF16 file ggml-org publishes byte for byte, although the two files hash differently (see the tip below):

```
f1545b1bc03a548af83498a1582e27c2bfc0578d5b7924f3917bdc3c7cbe8129 413 embeddinggemma-2-bf16.gguf
f1545b1bc03a548af83498a1582e27c2bfc0578d5b7924f3917bdc3c7cbe8129 413 embeddinggemma-2-BF16.gguf
```

---

#### Step 4 — The Reference

`ref.py` loads the same snapshot in sentence-transformers at fp32 on the CPU, text tower only, and embeds each text on its own. The processor imports torchvision and Pillow even for text, so both have to be installed.

llama.cpp's tokenizer gives the same token count as the reference on every text:

```
tokens llama.cpp: [19, 30, 22, 16, 1818, 6898, 27, 34, 20]
tokens ST       : [19, 30, 22, 16, 1818, 6898, 27, 34, 20] MATCH
```

---

#### Step 5 — Serve on the iGPU

`make serve` runs `llama-server --embeddings --pooling mean` with every layer on the GPU, a context of 8,192 tokens and a batch of the same size. The encoder reads the whole input in one batch, so the batch has to be as large as the longest input.

```
$ make status
{"status":"ok"}  <- healthy
$ make embed
dim 768 norm 1.00000
$ make gpu-mem
VRAM 1735 / 2048 MiB  GTT 1294 / 2887 MiB
```

Before the server started the carve-out held 383 MiB; with it loaded, 1,738. A 6,898-token input added 7 MiB of carve-out and 87 MiB of mapped system memory.

The model expects a task prefix on every input, `task: search result | query: ` for queries and `title: none | text: ` for documents. The server adds none, so the client writes them, as `make embed` does.

---

#### Step 6 — Parity on the GPU and the CPU

`make parity` starts each setting on a spare port and runs the nine texts through it:

```
== f32-vk
1-cos vs ST     : ['7.8e-08', '8.5e-08', '1.6e-07', '3.3e-08', '2.0e-06', '2.0e-05', '5.2e-08', '5.0e-07', '4.5e-08']
max 1-cos       : 1.97e-05   max|elem diff|: 1.17e-03
q0.T4doc 0.7627 (ref 0.7627)  q0.bread 0.5821 (ref 0.5821)
== f32-cpu
1-cos vs ST     : ['5.5e-08', '7.0e-08', '1.4e-07', '1.9e-08', '2.6e-07', '1.7e-07', '5.6e-08', '4.4e-07', '4.4e-08']
max 1-cos       : 4.41e-07   max|elem diff|: 1.12e-04
```

`1-cos` in the output is that cosine distance. The worst of the nine texts, per setting:

| Weights and backend | 1,818 tokens | 6,898 tokens | Worst of nine |
|---|---|---|---|
| F32, iGPU | 2.0 × 10⁻⁶ | 2.0 × 10⁻⁵ | 2.0 × 10⁻⁵ |
| F32, CPU | 2.6 × 10⁻⁷ | 1.7 × 10⁻⁷ | 4.4 × 10⁻⁷ |
| bf16, iGPU | 7.3 × 10⁻⁶ | 2.5 × 10⁻⁵ | 2.5 × 10⁻⁵ |
| bf16, CPU | 4.1 × 10⁻⁶ | 2.1 × 10⁻⁵ | 2.1 × 10⁻⁵ |

Every embedding had unit length in every setting. The T4 rig's vLLM at fp32 reached 7.0 × 10⁻⁹ on its five texts, and the RTX 3050 llama.cpp rig with bf16 reached 3.2 × 10⁻⁶ on five texts of 19 to 1,368 tokens.

---

#### Step 7 — Where the Long-Input Error Comes From

On the GPU the F32 error grows with input length, from 3.3 × 10⁻⁸ on a short text to 2.0 × 10⁻⁵ at 6,898 tokens, while the CPU stays at 4.4 × 10⁻⁷ or below. Two settings separate the causes:

| F32 on the iGPU | 1,818 tokens | Worst of the texts |
|---|---|---|
| Flash attention on (default) | 2.0 × 10⁻⁶ | 2.0 × 10⁻⁵ |
| K and V stored in f32 | 2.0 × 10⁻⁶ | 2.0 × 10⁻⁵ |
| `-c 2048`, flash attention on | 2.0 × 10⁻⁶ | 2.0 × 10⁻⁶ |
| `-c 2048`, flash attention off | 2.2 × 10⁻⁷ | 5.2 × 10⁻⁷ |

The f32 K/V cache matches the default digit for digit, so the cache is clean. Turning flash attention off brings the 1,818-token text to 2.2 × 10⁻⁷, level with the CPU's 2.6 × 10⁻⁷, so the drift is in the Vulkan flash-attention kernel. The source of that kernel was not read; a reduced-precision accumulation would produce this pattern.

The `-c 2048` settings leave out the 6,898-token text, which needs the next step.

---

#### Step 8 — Flash Attention Off at 8,192 Tokens

With flash attention off, attention for the whole input is computed at once, and at 6,898 tokens that is more than this GPU can hold:

```
terminate called after throwing an instance of 'vk::DeviceLostError'
  what():  vk::Queue::submit: ErrorDeviceLost

$ sudo dmesg | grep -c 'Not enough memory'
479
[101470.976585] amdgpu 0000:04:00.0: [drm] *ERROR* Not enough memory for command submission!
```

The server died and the GPU did not reset; the desktop on the same GPU carried on. This was seen at llama.cpp `94be107` on the same day and not repeated at `7182ef71e`. The rig keeps `FLASH_ATTENTION=on` in `tpu.env`, and its parity run only turns it off at `-c 2048`.

---

#### Step 9 — Time per Request

One request at a time, in seconds:

| | 1,818 tokens | 6,898 tokens |
|---|---|---|
| F32, iGPU | 1.508 | 7.866 |
| F32, CPU, 6 threads | 2.945 | 18.084 |
| bf16, iGPU | 2.089 | 10.407 |
| bf16, CPU, 6 threads | 3.358 | 19.828 |
| F32, iGPU, `-c 2048`, flash attention off | 1.685 | — |

The short texts took 0.023 to 0.14 seconds in every setting, most of it request overhead. On long inputs the iGPU is 1.95x the CPU at 1,818 tokens and 2.30x at 6,898, and F32 is 1.39x and 1.32x bf16 on the iGPU.

---

#### 🔎 Tip: Hash the Tensors When You Compare GGUFs

The converter writes `general.name` from the name of the snapshot's directory, and the license and tags from its README. Two conversions of the same weights from two directories therefore hash differently. The rig records both hashes in `tpu.env`: `MODEL_SHA256` for the file `make gguf` writes, and `MODEL_TENSOR_SHA256` for the weights, from a short script that hashes each tensor's name and bytes:

```
$ python3 tensor_sha.py embeddinggemma-2-F32.gguf
49445b8171695c40ed7686a199300a68da548b2d9e970d9b6f2b10c1e1f99b27 413 embeddinggemma-2-F32.gguf
```

---

#### Compare and Contrast

| | Worst cosine distance | 6,898 tokens | Context |
|---|---|---|---|
| 🥇 F32, iGPU, flash attention on | 2.0 × 10⁻⁵ | 7.866 s | 8,192 |
| 🥈 F32, CPU | 4.4 × 10⁻⁷ | 18.084 s | 8,192 |
| 🥉 F32, iGPU, flash attention off | 5.2 × 10⁻⁷ | — | 2,048 |
| bf16, iGPU | 2.5 × 10⁻⁵ | 10.407 s | 8,192 |

- **F32, iGPU.** 🟢 Fastest, full context, every ranking kept. ⚠️ Long inputs drift to 2.0 × 10⁻⁵.
- **F32, CPU.** 🟢 Closest to the reference at every length. ❌ 2.30x slower on long inputs.
- **F32, iGPU, flash attention off.** 🟢 Level with the CPU. ❌ Inputs of 2k tokens at most.
- **bf16, iGPU.** ❌ Less accurate and slower than F32 on this GPU, for half the file.

---

#### So, Which One?

For search and retrieval, serve the F32 GGUF on the iGPU with flash attention on. Over all 36 pairs of texts, the GPU moves a similarity by 0.0012 at most, and it reads a long document in less than half the CPU's time.

For numbers that need to match the reference, use the CPU-only build at the full context, or the GPU with flash attention off when every input is under 2k tokens. Keep bf16 for a GPU with bf16 hardware.

---

#### Summary

The goal of this article was to serve EmbeddingGemma 2 on a laptop's integrated Radeon GPU and measure how close it comes to the reference. The key to the solution was llama.cpp's Vulkan backend with an F32 GGUF, checked text by text against sentence-transformers in fp32. The results were:

- 🟢 A cosine distance of 2.0 × 10⁻⁵ at most on the iGPU over 16 to 6,898 tokens, with every ranking kept and no similarity moved more than 0.0012.
- 🟢 F32 beats bf16 on this GPU: 2.0 × 10⁻⁵ against 2.5 × 10⁻⁵ worst case, and 1.32x faster at 6,898 tokens.
- 🟢 The iGPU reads a 6,898-token input in 7.866 seconds, 2.30x the CPU.
- ⚠️ The long-input error comes from Vulkan flash attention: 2.0 × 10⁻⁶ on and 2.2 × 10⁻⁷ off at 1,818 tokens.
- ❌ Flash attention off at 8,192 tokens exhausts the GPU's memory.

Scope: one Lenovo Yoga 6 13ABR8 with a Ryzen 5 7530U and its Radeon iGPU (Barcelo, gfx90c, Mesa 26.2.8 RADV, 2 GiB carve-out), Debian sid, kernel 7.4.0-rc5, llama.cpp `7182ef71e`, `google/embeddinggemma-2` at revision `f9972ac`, text tower only. The reference is sentence-transformers 6.1.0 with transformers 5.19.0 and torch 2.15.0 on the CPU. Nine texts, one request at a time, one run per setting on 2026-12-01 with no thermal control; the flash-attention-off crash was seen at llama.cpp `94be107` the same day. No batched throughput, no image or audio inputs, and no Matryoshka truncation were measured. The T4 and RTX 3050 figures come from those rigs' own runs on other texts and stacks.

The strategy for serving EmbeddingGemma 2 on an integrated laptop GPU was validated with an incremental step by step approach.

---

#### References

- [gemma4-dev on GitHub](https://github.com/xbill9/gemma4-dev)
- [The rig: local-llamacpp-r57530u-embed2](https://github.com/xbill9/gemma4-dev/tree/main/local-llamacpp-r57530u-embed2)
- [The parity run: scripts, outputs and logs](https://github.com/xbill9/gemma4-dev/tree/main/local-llamacpp-r57530u-embed2/benchmarks/runs/2026-12-01-parity-r57530u)
- [This article's evidence](https://github.com/xbill9/gemma4-dev/tree/main/docs/embeddinggemma2-radeon-igpu/evidence)
- [EmbeddingGemma 2 on Hugging Face](https://huggingface.co/google/embeddinggemma-2)
- [ggml-org EmbeddingGemma 2 GGUF](https://huggingface.co/ggml-org/embeddinggemma-2-GGUF)
- [llama.cpp](https://github.com/ggml-org/llama.cpp)

Hope you enjoyed it!
