# CLAUDE.md — local-llamacpp-i51235u-embed2

EmbeddingGemma 2 (`google/embeddinggemma-2`) served by `llama-server --embeddings` on the
**Iris Xe integrated GPU of a Core i5-1235U** (Samsung Galaxy Book2 360, 730QED; ADL GT2, Mesa
ANV) through llama.cpp's **Vulkan** backend. Created 2026-12-02, forked from
`local-llamacpp-r57530u-embed2` (Makefile, parity scripts); slot 3 is the only slot that differs.
No MCP server: `tpu.env`, a Makefile, measurements. `tpu.env` is the source of truth.

On this machine `local-llamacpp-i51235u-2b-q4_0` is the E2B rig, on the same llama.cpp worktree
and commit. Read `MODELS.md` § EmbeddingGemma 2 for the model itself.

**STATUS 2026-12-02: serving on `7182ef71e` with flash attention OFF.** Against
sentence-transformers fp32, 1−cos ≤ 4.8e-7 over nine texts of 16–6,898 tokens, level with the
CPU-only build (`benchmarks/runs/2026-12-02-parity-i51235u`).

## What to know

- **Never serve `-fa on` here.** At `-c 8192` the 6,898-token text came back wrong (1−cos 0.27,
  73% similar) in all three flash-attention arms, and in two of them the short texts sent next
  were wrong too. llama-server reported nothing; dmesg logged i915 `Fence expiration time out`
  for each of those servers when it was stopped. A second run with `-fa on` gave right answers
  but took 76 s at 6,898 tokens against 16.5 s with it off. This is the reverse of the Radeon
  sibling, where `-fa on` is required.
- **`-fa off` fits the full context here** (5,729 MiB Vulkan heap; the Radeon's 2 GiB carve-out
  did not), but the server then holds about 4.8 GiB of the laptop's memory (2.9 GiB with
  `-fa on`). It will not run beside the E2B server; `-c 2048 -fa off` for that is untested.
- **It serves F32.** This iGPU reports no bf16; bf16 is 99.9979% similar on the CPU against
  F32's 99.999956%.
- Speed, `-fa off`: 763 tok/s at 1,818 tokens and 409–445 at 6,898, 1.31x / 1.58x the CPU
  build; the Radeon sibling is 1.58x / 1.97x faster.
- **Task prefixes are the client's job**: queries `task: search result | query: `, documents
  `title: none | text: `. `make embed` shows it done.
- **File hash ≠ weights.** `MODEL_SHA256` is what `make download && make gguf` produces;
  `MODEL_TENSOR_SHA256` is the weights (`tensor_sha.py`). Both match the Radeon rig's.
- **Port 8081**, beside E2B's 8080. `pkill -x llama-server` stops both rigs.

## Building

`LLAMA_CPP_DIR=~/llama.cpp-7182ef7` at `7182ef71e`, `build-vulkan` (serves) and `build-cpu`
(no GPU backend; the CPU arm), shared with the E2B rig. Needs `glslc libvulkan-dev
spirv-headers`. `BUILD_JOBS` 4. **Never a bare `-j`.** Do not install llama.cpp's converter
requirements file: it downgrades torch and transformers in the shared interpreter and breaks
sentence-transformers (see the Radeon sibling's CLAUDE.md).

## Conventions

- System `python3` (pyenv 3.14 here). **Never a virtualenv.** The reference needs
  `sentence-transformers==6.1.0`, `transformers==5.19.0`, CPU torch and torchvision, `pillow`.
- Override a `tpu.env` key with a make argument: `include tpu.env` beats an exported variable.
- `tpu.env` is committed. Never add `*.env` to `.gitignore`. Mark anything not measured here untested.

## Canonical root references

`@MODELS.md`, `@HARDWARE.md`, `@QUANTIZATION.md`, `@NAMING.md`, `@RIG-ANALYSIS.md`.
