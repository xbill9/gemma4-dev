# CLAUDE.md — local-llamacpp-i51340p-embed2

EmbeddingGemma 2 (`google/embeddinggemma-2`) served by `llama-server --embeddings` on the
**Iris Xe integrated GPU of a Core i5-1340P** (Samsung Galaxy Book3 360, 730QFG, hostname `pika`;
RPL-P, up to 1,450 MHz, Mesa ANV) through llama.cpp's **Vulkan** backend. Created 2026-12-06,
forked from `local-llamacpp-i51235u-embed2` (Makefile, parity scripts); slot 3 is the only slot
that differs. No MCP server: `tpu.env`, a Makefile, measurements. `tpu.env` is the source of truth.

On this machine `local-llamacpp-i51340p-2b-q4_0` holds the E2B measurements (its only run,
`2026-12-03-profiles-i51340p`, is committed as empty files). Read `MODELS.md` § EmbeddingGemma 2
for the model itself.

**STATUS 2026-12-06: serving on `7182ef71e` with flash attention OFF.** Against
sentence-transformers fp32, 1−cos ≤ 4.8e-7 over nine texts of 16–6,898 tokens, level with the
CPU-only build (`benchmarks/runs/2026-12-06-parity-i51340p`).

## What to know

- **Never serve `-fa on` here.** At `-c 8192` the 6,898-token text came back wrong (1−cos 0.27,
  73% similar) in all three flash-attention arms, and in all three the short texts sent next
  were wrong too (1−cos 0.36–0.37). llama-server reported nothing; the kernel logged i915
  `Fence expiration time out` for each of those servers when it was stopped. In the length test
  `-fa on` gave right answers but took 66 s at 6,898 tokens against 17.6 s off. The same as the
  i5-1235U sibling; the reverse of the Radeon sibling, where `-fa on` is required.
- **`-fa off` fits the full context** (5,722 MiB Vulkan heap) but holds about 4.2 GiB (4,319 MiB) of the
  laptop's memory at peak: available fell to 168 MiB during the run, with other work open. Close
  what you can before serving, and it will not run beside an E2B server.
- **It serves F32.** This iGPU reports no bf16; bf16 is 99.9979% similar on the CPU against
  F32's 99.999956%.
- Speed, `-fa off`: 760 tok/s at 1,818 tokens and 391–392 at 6,898, 1.76x / 1.34x the CPU build;
  level with the i5-1235U at 1,818 and 1.14x its time at 6,898 (memory pressure here unmeasured
  as a cause).
- **Record `platform_profile`** with any timing (`prep_and_run.sh` logs it). The parity run was
  `performance`.
- **Task prefixes are the client's job**: queries `task: search result | query: `, documents
  `title: none | text: `. `make embed` shows it done.
- **File hash ≠ weights.** `MODEL_SHA256` is what `make download && make gguf` produces;
  `MODEL_TENSOR_SHA256` is the weights (`tensor_sha.py`). Both match the i5-1235U and Radeon rigs'.
- **Port 8081**, beside E2B's 8080. `pkill -x llama-server` stops both.

## Building

`LLAMA_CPP_DIR=~/llama.cpp-7182ef7` at `7182ef71e`, `build-vulkan` (serves) and `build-cpu`
(no GPU backend; the CPU arm). Needs `glslc libvulkan-dev spirv-headers` (installed here).
`BUILD_JOBS` 4. **Never a bare `-j`.** Do not install llama.cpp's converter requirements file: it
downgrades torch and transformers in the shared interpreter and breaks sentence-transformers.
`make download` is unauthenticated here and ran at about 1 MB/s.

## Conventions

- System `python3` (pyenv 3.14 here). **Never a virtualenv.** The reference needs
  `sentence-transformers==6.1.0`, `transformers==5.19.0`, CPU torch and torchvision (2.15.0 /
  0.29.2 installed 2026-12-06), `pillow`.
- Override a `tpu.env` key with a make argument: `include tpu.env` beats an exported variable.
- `tpu.env` is committed. Never add `*.env` to `.gitignore`. Mark anything not measured here untested.

## Canonical root references

`@MODELS.md`, `@HARDWARE.md`, `@QUANTIZATION.md`, `@NAMING.md`, `@RIG-ANALYSIS.md`.
