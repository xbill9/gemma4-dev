# CLAUDE.md — local-pytorch-sc7180p-2b-q4w4a16emb4

Gemma 4 E2B, the QAT W4A16 repack with int4 vocabulary tables, in plain PyTorch +
transformers on the **CPU** of the Samsung Galaxy Book Go (Snapdragon 7c Gen 2, SC7180P,
aarch64, fanless, 3.4 GiB). Local: nothing to provision.

**Sister of `local-llamacpp-sc7180p-2b-q4_0`, added 2026-12-06.** Same machine; slots 2
and 5 differ (PyTorch for llama.cpp, the compressed-tensors repack for the exact Q4_0
GGUF). Both hold Google's QAT Q4_0 grid. Read that rig's `CLAUDE.md` for the host:
cpu6-7 are the two Gold cores, cpu0-5 Silver, and memory is the binding constraint.

**State as of 2026-12-06: an engine and a first-light script; no server, MCP server or skill.**

- `cpu_engine.py` reads only `-text-emb4` at the revision in `tpu.env`. Every linear is
  repacked at load into PyTorch's CPU int4 layout and run with
  `aten._weight_int4pack_mm_for_cpu`, fp32 activations, zero point 0 — the checkpoint's
  dequantized weights exactly. `embed_tokens` and the 1.3 GB per-layer table stay
  memory-mapped int4; only touched rows are unpacked. Forward pass and K/V cache are
  transformers' own (DynamicCache), greedy decode.
- The `-ct-text` checkpoint the 1650 Ti / 3050 engines also download is not needed:
  `-text-emb4` carries its own decoder linears (its 35 layer files match `-ct-text`'s byte
  sizes; contents not compared).
- Packages: Debian `python3-torch` 2.14.1, `python3-transformers` 5.12.1,
  `python3-safetensors`, `python3-accelerate`; `hf_xet` 1.8.0 in the user site (download
  speed only). compressed-tensors is not used: the config's `quantization_config` is
  dropped and the int4 tensors are handled in `cpu_engine.py`.
- Threads: 8 (all cores) measured slightly ahead of the 2 Gold cores; the opposite of the
  llama.cpp sister.

Headline (`benchmarks/runs/2026-12-06-first-light-sc7180p/REPORT.md`): 1.10 tok/s decode,
2.0 tok/s prefill, 2.2 GiB peak RSS, 25 s load; 8.33 tok/s for llama.cpp on the same CPU.
