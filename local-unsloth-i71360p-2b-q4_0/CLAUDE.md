# CLAUDE.md — local-unsloth-i71360p-2b-q4_0

Gemma 4 E2B through **Unsloth** (`FastModel`) on the **CPU** of the Yoga 9 14IRP8
(i7-1360P, 15 GiB). Local: nothing to provision. `tpu.env` is authoritative.

**Sister of `local-llamacpp-i71360p-2b-q4_0`, added 2026-12-10.** Same laptop; slot 2
differs. Both serve the QAT Q4_0 grid: this rig reads `google/gemma-4-E2B-it-qat-q4_0-unquantized`
in bf16, the sister an exact Q4_0 GGUF built from the same checkpoint. Read the sister's
`CLAUDE.md` and `tpu.env` for the host (P/E cores, platform profiles, Iris Xe).

**State as of 2026-12-10: an engine and a first-light script; no server, MCP server or skill.**

- `unsloth_engine.py`: `FastModel.from_pretrained(dtype=bfloat16, load_in_4bit=False)`,
  then `FastModel.for_inference`. Unsloth 2026.12.6 finds no GPU and falls back to the CPU;
  the CPU has no native bf16 and Unsloth emulates it. float32 would not fit in 15 GiB.
- Install: `pip install --no-deps unsloth==2026.12.6 unsloth_zoo==2026.12.5` plus the
  missing pieces (datasets, trl, tyro, einops, hf_transfer, multiprocess, typeguard,
  structlog, json5, cut-cross-entropy, dill, xxhash), all `--no-deps`. A plain
  `pip install unsloth` would take transformers 5.19.0 down to 5.18.0; never run it.
- Unsloth prints banners on **stdout**; scripts keep only lines starting with `{`.
- Threads: 4 (best median of a three-pass sweep over 4/8/12/16).
- The Iris Xe is untested here: torch is the `+cpu` build.

Headline (`benchmarks/runs/2026-12-10-first-light-i71360p/REPORT.md`, `performance`
profile): 7.013–7.438 tok/s decode at 4 threads over 256 tokens, 0.314–0.323x llama.cpp's
CPU median on the same prompts; 5255 MiB peak RSS; replies identical across passes.
