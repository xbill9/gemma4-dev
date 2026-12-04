# Carve-out vs GTT placement — Ryzen 5 7530U iGPU, 2026-12-04

**Question.** Would a larger BIOS carve-out make Gemma 4 E2B faster on this iGPU?
The Yoga 6 13ABR8 BIOS offers at most 2 GiB (UMA frame buffer), so the carve-out itself cannot grow.
This run measures the same question the other way: how fast is the model with its buffers in the
carve-out, and how fast with them in GTT (ordinary system RAM the GPU maps)?

**Setup.** llama.cpp `7182ef71e`, `build-vulkan`, exact Q4_0 E2B GGUF, `-ngl 99 -fa 1 -t 6 -lm mmap`,
`llama-bench` pp512 / tg128, 5 repetitions per run, three alternating rounds per arm, platform profile
`performance`, no server running. Arm `carveout`: defaults. Arm `gtt`: `GGML_VK_PREFER_HOST_MEMORY=1`.
Peak amdgpu `mem_info_vram_used` / `mem_info_gtt_used` sampled every 0.5 s (`mem-*.txt`; idle 197 / 33 MiB).

| | carve-out arm | GTT arm | GTT / carve-out |
|---|---|---|---|
| pp512, t/s (three rounds) | 340.72, 329.92, 329.47 | 325.89, 327.87, 322.44 | 0.976 |
| tg128, tok/s (three rounds) | 31.52, 31.59, 31.19 | 30.59, 30.65, 30.53 | 0.973 |
| peak VRAM / GTT used, MiB | 1,973 / 72–175 | 199 / 1,844–1,846 | |

**Findings.**
- With the defaults, `llama-bench` already holds everything in the carve-out (1,973 of 2,048 MiB; GTT
  barely moves), so for this model at this context a larger carve-out has nothing left to take in.
- Moving all of it into GTT costs 2.4% on prompts and 2.7% on generation; the two arms' ranges do not
  overlap. That is the most a larger carve-out could recover for buffers that now spill to GTT.
- The serving setup at `-c 8192` (first light) held 1,616 MiB in the carve-out and 1,563 MiB in GTT, so a
  larger carve-out could at best move that GTT share and gain a few percent; untested, since the BIOS
  cannot be raised.
- With `-lm none` (weights copied, not memory-mapped) the GTT arm exhausts GTT (peak 2,732 of 2,888 MiB)
  and dies with `vk::DeviceLostError` (`probe-none.out`, `aborted-default-load/`).
