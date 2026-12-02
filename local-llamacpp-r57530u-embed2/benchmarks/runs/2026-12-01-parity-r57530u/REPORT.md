# EmbeddingGemma 2 on the Radeon iGPU of a Ryzen 5 7530U: parity, 2026-12-01

**Verdict: EmbeddingGemma 2 serves on the iGPU through llama.cpp Vulkan and keeps every
ranking. The served F32 GGUF reaches 1−cos ≤ 2.0e-5 against sentence-transformers fp32.
Below about 2k tokens it reaches ≤ 2.0e-6, and ≤ 5.2e-7 with flash attention off. The error
that remains on long inputs comes from the Vulkan flash-attention kernel. On this GPU F32 is
both closer to the reference and faster than bf16.**

## Setup

- Lenovo Yoga 6 13ABR8, Ryzen 5 7530U, Radeon iGPU (Barcelo, gfx90c, RADV RENOIR, no bf16,
  no coopmat), 8 GiB unified memory, Mesa 26.2.8, kernel 7.4.0-rc5. `tpu.env` has the details.
- llama.cpp `7182ef71e`, two builds in `~/llama.cpp-7182ef7`: `build-vulkan` (the iGPU arm)
  and `build-cpu` (no GPU backend at all; the CPU arm, `-t 6`).
- Weights: `google/embeddinggemma-2@f9972ac`, converted by `7182ef71e`'s
  `convert_hf_to_gguf.py` to F32 (the served file) and to bf16. The bf16 tensors are
  byte-identical to `ggml-org/embeddinggemma-2-GGUF@6ea3e3a`'s BF16 file (`tensor_sha.py`).
  The F32 file came out byte-identical from llama.cpp `94be107`.
- Reference (`ref.py`): sentence-transformers 6.1.0, transformers 5.19.0, torch 2.15.0+cpu,
  fp32, text tower only, one text per call. These are the T4 rig's settings
  (`gpu-vllm-t4-embed2/.../2026-10-07-first-serve-t4/scripts/parity.py`).
- Texts (`texts.py`): the T4 rig's five, plus a 6,898-token document, a Unicode/emoji text,
  code and a query. llama.cpp's tokenizer gives the reference's token count on every text in
  every arm.
- Server (`run.sh`): `--embeddings --pooling mean -c 8192 -b 8192 -ub 8192 --parallel 1`,
  `-ngl 99 -fa on` on the iGPU. One request per text, sequential, after one warm-up request.

## 1−cos against the reference

| Arm | ≤ 34 tok (7 texts) | 1,818 tok | 6,898 tok | max |
|---|---|---|---|---|
| **F32, iGPU (served)** | 3.3e-8 – 5.0e-7 | 2.0e-6 | 2.0e-5 | **2.0e-5** |
| F32, CPU build | 1.9e-8 – 4.4e-7 | 2.6e-7 | 1.7e-7 | **4.4e-7** |
| bf16, iGPU | 1.2e-6 – 1.8e-5 | 7.3e-6 | 2.5e-5 | 2.5e-5 |
| bf16, CPU build | 1.3e-6 – 1.4e-5 | 4.1e-6 | 2.1e-5 | 2.1e-5 |
| F32, iGPU, K/V f32 | identical to the F32 iGPU row, digit for digit | | | |
| F32, iGPU, `-c 2048`, FA on | 3.3e-8 – 5.0e-7 | 2.0e-6 | — | 2.0e-6 |
| F32, iGPU, `-c 2048`, **FA off** | 2.5e-8 – 5.2e-7 | **2.2e-7** | — | 5.2e-7 |

For comparison, the T4 rig measured ≤ 7.0e-9 with vLLM fp32, and the 3050 llama.cpp rig
≤ 3.2e-6 with bf16 on five texts of 19–1,368 tokens.

Every output had unit norm. The query's similarity to the T4 document (0.7627) and to the
bread document (0.5821) matched the reference to within 3e-4 in every arm, and no ranking
changed.

## What it says

1. **bf16 costs about 1e-5 on both backends equally.** That is llama.cpp's bf16 arithmetic,
   not the iGPU. Google's "float16 is incompatible" warning is not what is being hit.
2. **With F32 weights, the iGPU error grows with input length; the CPU's does not.** The
   flash-attention kernel is the cause: with FA off, the 1,818-token text drops from 2.0e-6 to
   2.2e-7, level with the CPU, while f32 K/V changes nothing. A reduced-precision
   accumulation in Vulkan's scalar FA shader would explain it; the shader source was not read.
3. **FA cannot be turned off at the full context.** An encoder needs the whole input in one
   ubatch. At `-ub 8192` with `-fa off`, the 6,898-token text exhausted GPU memory: 479 lines
   of `amdgpu: Not enough memory for command submission!` in the kernel log, and
   `vk::DeviceLostError` from llama-server. There was no GPU reset, and the desktop carried
   on. This was seen at llama.cpp `94be107` on the same day and not repeated here; `run.sh`
   only runs FA off at `-c 2048`.

## Speed: one request, seconds, indicative

| | short | 1,818 tok | 6,898 tok |
|---|---|---|---|
| F32 iGPU | 0.03–0.05 | 1.51 | 7.87 |
| F32 CPU (`-t 6`) | 0.03–0.04 | 2.95 | 18.08 |
| bf16 iGPU | 0.03–0.08 | 2.09 | 10.41 |
| bf16 CPU | 0.02–0.05 | 3.36 | 19.83 |
| F32 iGPU, `-c 2048`, FA on / off | 0.03–0.06 | 1.37 / 1.69 | — |

Short texts are dominated by per-request overhead and cost the same everywhere. Long texts
run 2.0–2.3× faster on the iGPU, and F32 beats bf16 there (this GPU has no bf16 hardware).
Turning FA off costs 1.23× at 1,818 tokens.

These are single runs with no thermal control. The same arms at `94be107` earlier the same
day were 10–15% faster on the long texts (F32 iGPU 1.22 / 6.74 s), so treat the absolute
seconds as ±15%. The ratios held in both runs. There is no batched-throughput sweep.

## Memory while serving (`make serve`, F32, `-c 8192 -ub 8192`), `results/gpu-mem-serving.txt`

| | VRAM (2,048 MiB carve-out) | GTT (system RAM the GPU maps) |
|---|---|---|
| before | 383 MiB | 53 MiB |
| loaded | 1,738 MiB | 1,271 MiB |
| after a 6,898-token input | 1,745 MiB | 1,358 MiB |

That is about 1.36 GiB of carve-out and 1.27 GiB of GTT for the server. The E2B rig on this
machine holds 1,616 MiB of carve-out by itself, so **the two do not fit side by side in the
carve-out**. Whether they run together with spill into GTT is untested.

## Reproduce

```
make download gguf verify          # snapshot, both conversions, both hashes
make parity                        # ref.py if ref.npy is missing, then every arm of run.sh
ARMS="f32-vk" ./run.sh             # one arm (from this directory)
```

`results/` holds each arm's `cmp-*.txt`, raw embeddings (`*.npy`) and server log.
`ref.npy` / `ref_tokens.npy` are the reference.
