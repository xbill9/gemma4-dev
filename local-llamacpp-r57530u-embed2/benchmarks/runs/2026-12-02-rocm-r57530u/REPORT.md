# EmbeddingGemma 2 on the Radeon iGPU through ROCm/HIP: parity and speed, 2026-12-02

**Verdict: ROCm runs on this unsupported GPU, but Vulkan stays the backend to serve. With flash
attention on, as served, ROCm is 1.64x slower than Vulkan on a 6,898-token input (604 against
990 tok/s, same session) and 25x further from the reference (1−cos 5.0e-4 against 2.0e-5,
i.e. 99.95% against 99.998% similar), though no ranking changes. ROCm's one advantage is
flash attention off: there it is essentially exact (1−cos ≤ 3.9e-11) and, unlike Vulkan, it
fits the full 8,192-token context, at 74 tok/s on the long text.**

## Setup

Same machine, model files, texts and reference as `../2026-12-01-parity-r57530u` (`ref.npy`
copied, same SHA-256). New here:

- ROCm from Debian sid: hipcc 7.0.2, HIP runtime 6.4.3, rocBLAS 6.4.4, hipBLAS 6.4.4
  (`apt install hipcc libamdhip64-dev libhipblas-dev librocblas-dev rocminfo rocm-cmake`).
  `/dev/kfd` was already readable by the logged-in user through its ACL; no group change.
- `rocminfo` reports the GPU as `gfx90c:xnack+`. Debian's rocBLAS ships Tensile kernels for
  gfx803, gfx900, gfx906, gfx908, gfx90a, gfx1010, gfx1030, gfx1100–1102, and not gfx90c.
- So llama.cpp `7182ef71e` is built for **gfx900** (`make build-hip`, `-DGGML_HIP=ON
  -DGPU_TARGETS=gfx900`, 13 minutes at `-j2`) and every HIP arm runs with
  `HSA_OVERRIDE_GFX_VERSION=9.0.0`. Checked first with a 256×256 hipBLAS sgemm: without the
  override rocBLAS fails to find a kernel library; with it the result matched the CPU to 4.5e-6.
- `f32-vk` is the Vulkan build re-run in the same session as a timing control.

## Results (`results/cmp-*.txt`)

| Arm | worst 1−cos | as similarity | 1,818 tok | 6,898 tok | short texts |
|---|---|---|---|---|---|
| f32-vk (control, FA on) | 1.97e-05 | 99.998% | 1,471 tok/s (1.236 s) | 990 tok/s (6.971 s) | 0.032–0.049 s |
| **f32-hip (FA on)** | 5.02e-04 | 99.95% | 1,134 tok/s (1.603 s) | 604 tok/s (11.421 s) | 0.049–0.569 s |
| bf16-hip (FA on) | 5.02e-04 | 99.95% | 1,024 tok/s (1.776 s) | 597 tok/s (11.549 s) | 0.041–0.217 s |
| **f32-hip-fa0 (FA off, -c 8192)** | 3.90e-11 | 100.000000% | 1,118 tok/s (1.626 s) | 74 tok/s (93.113 s) | 0.052–2.359 s |
| f32-hip-short-fa1 (FA on, -c 2048) | 7.70e-05 | 99.992% | 1,317 tok/s (1.38 s) | — | 0.047–0.212 s |
| f32-hip-short-fa0 (FA off, -c 2048) | 9.21e-12 | 100.000000% | 1,223 tok/s (1.486 s) | — | 0.045–0.216 s |
| f32-hip-uma | **GPU hang, GPU reset** | | | | |

Every completed arm matched the reference token counts, gave unit-norm outputs, and kept the
query's similarities to within 3.1e-3 (largest pair shift, FA on). The first short text of
each arm includes warm-up and is the slow end of the "short texts" column.

## What it says

1. **ROCm's flash-attention kernel is the less accurate one.** FA on, the 6,898-token text
   is at 5.0e-4 on ROCm against 2.0e-5 on Vulkan; F32 and bf16 weights give the same 5.02e-4,
   so the weights do not matter there. FA off, ROCm is about 10⁷ times closer than with FA on
   (max element difference 1.05e-6), closer than llama.cpp's own CPU build (4.4e-7 on
   2026-12-01): rocBLAS sgemm plus a plain softmax reproduce torch fp32 almost exactly.
2. **FA off fits at 8,192 on ROCm, where Vulkan ran out of memory**, because the HIP buffers
   sit in GTT, not the 2 GiB carve-out: VRAM stayed at ~433 MiB in every HIP arm, and FA off
   at 8,192 peaked at 2,883 of 2,887 MiB GTT. That is within 4 MiB of the limit, so treat it
   as fitting this input on this day, not as headroom. And it is slow: 93 s for 6,898 tokens.
3. **Vulkan is faster at every length**: 1.64x at 6,898 tokens and 1.30x at 1,818 (FA on,
   F32), and after warm-up a short text takes 0.049–0.089 s on ROCm against 0.032–0.049 s.
4. **`GGML_CUDA_ENABLE_UNIFIED_MEMORY=1` hung the GPU** while loading the model: "HW
   Exception by GPU node-1 … GPU Hang", then a compute-ring reset that failed and a full
   MODE2 GPU reset that succeeded (`results/dmesg-gpu-reset.txt`). The desktop runs on the
   same GPU. Do not use it on this machine.
5. The bf16-hip arm's first attempt came straight after that reset, and its server never came
   up; the result above is a rerun with nothing else changed. No amdgpu errors were logged
   during the rerun or the FA-off-at-8,192 arm.
6. ROCm leaves the carve-out free (433 MiB used, about the desktop's baseline), so unlike the
   Vulkan server it should not crowd out the E2B rig's 1,616 MiB of carve-out. Running both
   at once is untested.

The Vulkan control took 11% less time on the long text than on 2026-12-01 (6.971 against
7.866 s), inside the ±15% noted there. Single runs, no thermal control, no batched throughput.

## Reproduce

```
make build-hip                     # needs the apt packages above
ARMS="f32-hip" ./run.sh            # from this directory; any arm in run.sh
make serve-hip                     # serve on ROCm (FA on, as tpu.env)
```
