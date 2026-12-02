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


# ── Throughput and similarity as a percentage (added 2026-12-02) ──────────────
def text(arm):
    return (RUN / f"cmp-{arm}.txt").read_text()


def tokens(arm):
    return [int(x) for x in re.search(r"tokens llama\.cpp: \[(.*?)\]", text(arm)).group(1).split(",")]


def dists(arm):
    t = text(arm)
    per = [float(x.strip(" '")) for x in re.search(r"1-cos vs ST\s*: \[(.*?)\]", t).group(1).split(",")]
    return per, float(re.search(r"max 1-cos\s*: (\S+)", t).group(1))


def pct(d):
    """Cosine similarity as a percentage, 100 * (1 - d), with the gap to 100% at two figures."""
    gap = float("%.2g" % (d * 100))
    dec = max(0, 1 - int(f"{gap:e}".split("e")[1]))
    return ("%.*f" % (dec, 100 - gap)).rstrip("0").rstrip(".") + "%"


ARMS = ["f32-vk", "f32-cpu", "bf16-vk", "bf16-cpu", "f32-vk-kvf32", "f32-vk-short-fa1", "f32-vk-short-fa0"]
print()
print("tokens per second, one request at a time (tokens / per-text seconds):")
for a in ARMS:
    tk, s = tokens(a), secs(a)
    print("  %-17s 1,818 tok: %5.0f tok/s" % (a, tk[4] / s[4]), end="")
    print("   6,898 tok: %5.0f tok/s" % (tk[5] / s[5]) if len(s) > 5 and tk[5] == 6898 else "")
print()
print("cosine similarity to the reference, as a percentage = 100 * (1 - 1-cos):")
for a in ARMS:
    per, mx = dists(a)
    long_ = "   6,898 tok: %s" % pct(per[5]) if len(per) > 5 and tokens(a)[5] == 6898 else ""
    print("  %-17s worst: %-11s 1,818 tok: %-11s%s   shortest-text best: %s"
          % (a, pct(mx), pct(per[4]), long_, pct(min(per))))
print("  other rigs (REPORT.md): T4 vLLM fp32 7.0e-9 -> %s, RTX 3050 bf16 3.2e-6 -> %s" % (pct(7.0e-9), pct(3.2e-6)))
sh = float(re.search(r"max \|sim - ref sim\| over all pairs: (\S+)", text("f32-vk")).group(1))
print("  largest shift in any pair's similarity, F32 iGPU: %.2f percentage points" % (sh * 100))
q = re.search(r"q0\.T4doc (\S+) \(ref (\S+)\)\s+q0\.bread (\S+) \(ref (\S+)\)", text("f32-vk")).groups()
print("  query similarities, iGPU (reference): T4 doc %.2f%% (%.2f%%), bread doc %.2f%% (%.2f%%)" % tuple(float(x) * 100 for x in q))


# ── ROCm/HIP arms, 2026-12-02 (run-rocm, copied from the rig's 2026-12-02-rocm-r57530u) ──
RUN = pathlib.Path(__file__).parent / "run-rocm"
print()
print("ROCm/HIP (gfx900 code, HSA_OVERRIDE_GFX_VERSION=9.0.0), same session as an f32-vk control:")
for a in ["f32-vk", "f32-hip", "bf16-hip", "f32-hip-fa0", "f32-hip-short-fa1", "f32-hip-short-fa0"]:
    tk, s = tokens(a), secs(a)
    per, mx = dists(a)
    long_ = "   6,898 tok: %4.0f tok/s (%.3f s)" % (tk[5] / s[5], s[5]) if tk[5] == 6898 else ""
    print("  %-17s worst: %-14s 1,818 tok: %5.0f tok/s (%.3f s)%s"
          % (a, pct(mx), tk[4] / s[4], s[4], long_))
vk, hip, fa0 = secs("f32-vk"), secs("f32-hip"), secs("f32-hip-fa0")
print("  Vulkan / ROCm speed, F32 FA on: %.2fx at 6,898 tok, %.2fx at 1,818 tok" % (hip[5] / vk[5], hip[4] / vk[4]))
print("  ROCm 1-cos / Vulkan 1-cos, worst, FA on: %.0fx" % (dists("f32-hip")[1] / dists("f32-vk")[1]))
print("  ROCm FA off at 8,192 vs FA on, 6,898 tok: %.1fx slower" % (fa0[5] / hip[5]))
print("  Vulkan control this session vs 2026-12-01 at 6,898 tok: %.0f%% less time" % (100 * (1 - vk[5] / 7.866)))
