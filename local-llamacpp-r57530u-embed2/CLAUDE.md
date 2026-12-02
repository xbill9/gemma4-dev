# CLAUDE.md — local-llamacpp-r57530u-embed2

EmbeddingGemma 2 (`google/embeddinggemma-2`) served by `llama-server --embeddings` on the
**Radeon integrated GPU of a Ryzen 5 7530U** (Lenovo Yoga 6 13ABR8) through llama.cpp's
**Vulkan** backend. Created 2026-12-01. No MCP server: `tpu.env`, a Makefile, measurements.
`tpu.env` is the source of truth.

Siblings: `local-llamacpp-3050oem-embed2` (llama.cpp, bf16, RTX 3050), and the three vLLM
`*-embed2` rigs. On this machine, `local-llamacpp-r57530u-2b-q4_0` is the E2B rig, on the same
llama.cpp worktree and commit. Read `MODELS.md` § EmbeddingGemma 2 for the model itself.

**STATUS 2026-12-01: serving on `7182ef71e`.** Against sentence-transformers fp32, 1−cos is at
most 2.0e-5 over nine texts of 16–6,898 tokens, and no ranking changes
(`benchmarks/runs/2026-12-01-parity-r57530u`).

## What to know

- **It serves F32, not bf16.** gfx90c has no bf16 hardware. On it the F32 file is both closer
  to the reference (2.0e-5 vs 2.5e-5 worst case; ≤ 5e-7 vs ~1e-5 on short texts) and faster
  (7.9 vs 10.4 s on a 6,898-token input). It is 1.10 GB against 0.56 GB. bf16 → f32 is
  exact, so no slot 5. The bf16 file is kept as a comparison arm only.
- **Long-input error comes from the Vulkan flash-attention kernel, not the weights.** At
  1,818 tokens it is 2.0e-6 with FA on and 2.2e-7 with FA off; f32 K/V changes nothing.
- **Never serve `-fa off` at `-c 8192`.** The encoder needs one ubatch for the whole input,
  and without FA a ~7k-token input exhausts GPU memory: amdgpu logs "Not enough memory for
  command submission" and llama-server dies with `vk::DeviceLostError`. There is no GPU reset.
  For reference-grade numbers on inputs ≤ 2k tokens, use `-fa off -c 2048 -b 2048 -ub 2048`.
  At the full context, use `build-cpu` (≤ 4.4e-7, about 2.3× slower on long inputs).
- **Task prefixes are the client's job**: queries `task: search result | query: `, documents
  `title: none | text: `. The server adds nothing; `make embed` shows it done.
- **File hash ≠ weights.** The converter writes `general.name` from the snapshot directory's
  name and license/tags from its README. So the same tensors can carry different file hashes:
  this rig's bf16 file and ggml-org's BF16 are tensor-identical but differ by file hash.
  `MODEL_SHA256` is what `make download && make gguf` produces; `MODEL_TENSOR_SHA256` is the
  weights (`benchmarks/runs/2026-12-01-parity-r57530u/tensor_sha.py`).
- **It does not share the carve-out with the E2B rig.** This server holds ~1.36 GiB of the
  2 GiB carve-out plus ~1.27 GiB GTT, and E2B holds 1,616 MiB. Running both at once, spilling
  into GTT, is untested.
- **Port 8081**, beside E2B's 8080. `pkill -x llama-server` stops both rigs; they share the
  binary name.

## ROCm (2026-12-02): it runs, Vulkan still serves

`make build-hip` / `make serve-hip` build and serve the same F32 GGUF through llama.cpp's
ROCm/HIP backend (`benchmarks/runs/2026-12-02-rocm-r57530u/REPORT.md`). Not a new rig: the
GPU backend is not a naming slot (NAMING.md, slot 2), so it is a third build here, like
`build-cpu`.

- **gfx90c is not in Debian's rocBLAS.** The build targets gfx900 (`HIP_GPU_TARGET`) and
  every HIP run needs `HSA_OVERRIDE_GFX_VERSION=9.0.0` (`ROCM_GFX_OVERRIDE`); without it rocBLAS
  cannot find a kernel library. The packages: `hipcc libamdhip64-dev libhipblas-dev
  librocblas-dev rocminfo rocm-cmake`.
- **Slower and less accurate with FA on**: 604 against Vulkan's 990 tok/s at 6,898 tokens,
  and 1−cos 5.0e-4 against 2.0e-5 (99.95% against 99.998% similar). F32 and bf16 give the same
  error there, so it is ROCm's flash-attention kernel.
- **FA off is ROCm's strength**: essentially exact (1−cos ≤ 3.9e-11) and it fits `-c 8192`,
  which Vulkan cannot, because HIP buffers go to GTT, not the carve-out. But 93 s for 6,898
  tokens, and it peaked at 2,883 of 2,887 MiB GTT. For exact numbers up to 2k tokens,
  `-fa off -c 2048` on ROCm is 1.49 s at 1,818 tokens.
- **Never set `GGML_CUDA_ENABLE_UNIFIED_MEMORY=1`**: it hung the GPU during model load and
  forced a full GPU reset (it recovered; the desktop shares the GPU).
- ROCm leaves the carve-out at ~433 MiB, so it should not crowd out the E2B rig; running
  both at once is untested.

## Building

The same worktree as the E2B rig: `LLAMA_CPP_DIR=~/llama.cpp-7182ef7` at `7182ef71e`, with
`build-vulkan` (serves) and `build-cpu` (no GPU backend; the CPU arm). `make build` builds
`llama-server` and `llama-bench` in both. Vulkan needs `glslc`, `libvulkan-dev` and
`spirv-headers` from apt. **Never a bare `-j`**: this host has ~5.8 GiB of RAM.

`make gguf` runs the worktree's `convert_hf_to_gguf.py`. Installing llama.cpp's converter
requirements file **downgrades** torch, transformers and huggingface-hub in the shared
interpreter, and that breaks sentence-transformers. It happened on 2026-12-01 and was undone
with `pip install torch==2.15.0 torchvision==0.29.2` (CPU index), `transformers==5.19.0` and
`'huggingface-hub>=1.3,<2'`. The converter runs fine on those versions; don't install that
file again.

## Conventions

- Use the system `python3` (pyenv 3.14 here) and install into it. **Never create a virtualenv.**
  The parity reference needs `sentence-transformers==6.1.0`, `transformers==5.19.0`, CPU torch
  and torchvision, and `pillow` (the processor imports both even for text).
- `tpu.env` is committed. Never add `*.env` to `.gitignore`.
- Mark anything not measured on this host as untested.

## Canonical root references

`@MODELS.md`, `@HARDWARE.md`, `@QUANTIZATION.md`, `@NAMING.md`, `@RIG-ANALYSIS.md`.
