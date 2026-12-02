# CLAUDE.md — local-llamacpp-3050oem-embed2

EmbeddingGemma 2 (`google/embeddinggemma-2`) served by `llama-server --embeddings` on the **RTX 3050 OEM**
in the desktop `gpu`, **on the same card as the E2B rig** (`local-llamacpp-3050oem-2b-q4_0`, port 8080);
this one serves on 8081. Created 2026-12-01 for the retrieval study
(`local-llamacpp-3050oem-2b-q4_0/benchmarks/runs/2026-12-01-rag-e2b-3050oem`). No MCP server: `tpu.env`, a
Makefile, measurements. `tpu.env` is the source of truth.

The sibling `*-embed2` rigs serve through vLLM's pooling runner (`gpu-vllm-t4-embed2`, `gpu-vllm-mi300x-embed2`,
`tpu-vllm-v5e1-embed2`); this is the first through llama.cpp. Read `MODELS.md` § EmbeddingGemma 2 for the
model itself.

## What to know

- **Same binary as the E2B rig**, llama.cpp `7182ef71e`, which knows the `gemma-embedding2` architecture.
  The shared checkout's source has moved on (`d1044bc82`); the build has not. Convert with the converter of
  the serving commit: `make gguf` makes a worktree at `LLAMA_CPP_COMMIT` and converts from it.
- **bf16 GGUF of the text encoder only** (542 MB of tensors, 413 tensors). Google says float16 is
  incompatible. bf16 holds the reference weights, so no slot 5.
- **Task prefixes are the client's job**: queries `task: search result | query: `, documents
  `title: none | text: `. The server adds nothing.
- **The encoder is not causal**, so an input must fit one micro-batch: `-ub` = `-c` = 8,192.
- **`pkill -x llama-server` stops both rigs.** They share the binary name.

## Measured 2026-12-01

- 1,449 MiB on the card alone at `-c 8192 -ub 8192`; **5,301 MiB with E2B as served beside it** (E2B at
  `-c 131072`, f16 cache, per-layer table on the card, drafter), of 8,192.
- Against the reference (transformers 5.25.0, fp32, CPU, mean pooling and L2 normalisation as
  `modules.json` says): 1 − cos ≤ 3.2e-6 on five texts of 19 to 1,368 tokens
  (`benchmarks/runs/2026-12-01-first-light-3050oem`).
- Indexing the NVIDIA driver README with facts spliced in: 440 passages of ≥ 1,100 characters (127k E2B
  tokens) in about 10 s, 1,518 passages of ≥ 300 characters in about 17 s, 32 passages per request.
