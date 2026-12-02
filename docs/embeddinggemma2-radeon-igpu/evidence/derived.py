"""Arithmetic the article quotes, from the run-7182ef7 outputs. Prints derived.txt."""
import pathlib
import re

RUN = pathlib.Path(__file__).parent / "run-7182ef7"


def secs(arm):
    t = (RUN / f"cmp-{arm}.txt").read_text()
    return [float(x) for x in re.search(r"per-text seconds: \[(.*)\]", t).group(1).split(",")]


f32vk, f32cpu, bf16vk, bf16cpu = (secs(a) for a in ("f32-vk", "f32-cpu", "bf16-vk", "bf16-cpu"))
fa1, fa0 = secs("f32-vk-short-fa1"), secs("f32-vk-short-fa0")
print("CPU / iGPU, F32, 1,818 tok: %.2fx" % (f32cpu[4] / f32vk[4]))
print("CPU / iGPU, F32, 6,898 tok: %.2fx" % (f32cpu[5] / f32vk[5]))
print("bf16 / F32 on the iGPU, 6,898 tok: %.2fx" % (bf16vk[5] / f32vk[5]))
print("bf16 / F32 on the iGPU, 1,818 tok: %.2fx" % (bf16vk[4] / f32vk[4]))
print("FA off / FA on, iGPU, 1,818 tok at -c 2048: %.2fx" % (fa0[4] / fa1[4]))
m = (RUN / "gpu-mem-serving.txt").read_text()
v = [int(x) for x in re.findall(r"VRAM (\d+)", m)]
g = [int(x) for x in re.findall(r"GTT (\d+)", m)]
print("server adds %d MiB of carve-out and %d MiB of GTT (loaded - before)" % (v[1] - v[0], g[1] - g[0]))
print("a 6,898-token input adds %d MiB carve-out, %d MiB GTT" % (v[2] - v[1], g[2] - g[1]))
print("pairs of distinct texts: %d (9 choose 2)" % (9 * 8 // 2))
