"""Every accuracy and timing figure the article quotes, computed from the run's jsonl files.

usage: python3 derived.py   (run from anywhere in a gemma4-dev checkout; writes derived.txt beside it)
"""
import json
import math
import pathlib
import subprocess

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parents[2]
RUN = ROOT / "local-llamacpp-r57530u-2b-q4_0/benchmarks/runs/2026-12-01-accuracy-r57530u"
G3050 = ROOT / "local-llamacpp-3050oem-2b-q4_0/benchmarks/runs/2026-10-14-accuracy-fullctx-3050oem"
CMP = ROOT / "benchmarks/gen-eval/gen_compare.py"
out = []


def p(*a):
    out.append(" ".join(str(x) for x in a))


def load(path):
    return [json.loads(line) for line in open(path)]


for task in ("gsm8k", "bfcl_simple"):
    arms = {a: load(RUN / f"{task}-{a}.jsonl") for a in ("none", "q4x-n2")}
    for arm, rows in arms.items():
        right = sum(bool(r["right"]) for r in rows)
        tok = sum(r["completion_tokens"] for r in rows)
        sec = sum(r["seconds"] for r in rows)
        err = sum(bool(r.get("error")) for r in rows)
        trunc = sum(r.get("finish") == "length" for r in rows)
        t = [r["timings"] for r in rows if r.get("timings")]
        dn = sum(x.get("draft_n", 0) for x in t)
        da = sum(x.get("draft_n_accepted", 0) for x in t)
        acc = f"{da / dn:.3f}" if dn else "-"
        p(f"{task} {arm}: right {right}/{len(rows)} = {right / len(rows):.4f} errors {err} truncated {trunc} "
          f"tokens {tok} seconds {sec:.0f} hours {sec / 3600:.2f} tok/s {tok / sec:.2f} acceptance {acc}")
    same = sum(a["text"] == b["text"] for a, b in zip(arms["none"], arms["q4x-n2"]))
    p(f"{task} identical replies none vs drafter: {same} of {len(arms['none'])}")
    s0 = sum(r["seconds"] for r in arms["none"])
    s1 = sum(r["seconds"] for r in arms["q4x-n2"])
    p(f"{task} time ratio none / drafter: {s0 / s1:.3f}")
    for ref, test, lr, lt in [
        (RUN / f"{task}-none.jsonl", RUN / f"{task}-q4x-n2.jsonl", "none", "drafter"),
        (G3050 / f"{task}-e2b-none.jsonl", RUN / f"{task}-none.jsonl", "3050-none", "igpu-none"),
        (G3050 / f"{task}-e2b-q4x.jsonl", RUN / f"{task}-q4x-n2.jsonl", "3050-drafter", "igpu-drafter"),
    ]:
        r = subprocess.run(["python3", str(CMP), str(ref), str(test), lr, lt], capture_output=True, text=True)
        p(task, r.stdout.strip())
    for arm in ("none", "q4x"):
        rows = load(G3050 / f"{task}-e2b-{arm}.jsonl")
        right = sum(bool(r["right"]) for r in rows)
        p(f"{task} 3050 {arm}: right {right}/{len(rows)} = {right / len(rows):.4f}")

p("iGPU tg128 / CPU t6 tg128:", f"{32.37 / 25.68:.3f}", " pp512:", f"{348.18 / 112.89:.3f}")
p("geomean check drafter 2 tokens:", f"{40.6 / 30.8:.3f}")
p("gsm8k minutes saved per 1,319 questions:", f"{(19018.5 - 12767) / 60:.0f}")
p("carve-out spare while serving MiB:", 2048 - 1616)
p("CPU t6 / iGPU tg128:", f"{25.68 / 32.37:.3f}", " CPU t6/t12 tg128:", f"{25.68 / 21.37:.3f}")
p("GSM8K replies reworded by drafter:", 1319 - 1271)
p("BFCL mean completion tokens:", f"{12772 / 400:.1f}")
p("as quoted, rounded: CPU/iGPU decode", f"{25.68 / 32.37:.2f}x", "iGPU/CPU decode", f"{32.37 / 25.68:.2f}x",
  "iGPU/CPU prompt", f"{348.18 / 112.89:.2f}x", "GSM8K time", f"{19018.5 / 12767:.2f}x", "BFCL time", f"{769 / 585:.2f}x",
  "pp512", f"{348.18:.0f} tokens")
p("as quoted: GSM8K right without drafter", "1,189 of 1,319", "with drafter", "1,191 of 1,319")
p("iGPU alone / drafter, six-prompt means:", f"{30.8 / 40.6:.2f}x")
p("2,000-token prompt at pp512 speed, seconds:", f"{2000 / 348.18:.1f}")

# ── ROCm arm, 2026-12-02 (same GPU, HIP build for gfx900 with HSA_OVERRIDE_GFX_VERSION=9.0.0) ──
ROCM = ROOT / "local-llamacpp-r57530u-2b-q4_0/benchmarks/runs/2026-12-02-rocm-r57530u"
bench = {}
for cell in ("vk-fa1-f16", "rocm-fa1-f16", "rocm-fa0-f16", "vk-fa1-f16-rep", "rocm-fa1-f16-rep"):
    rows = json.load(open(ROCM / "results" / f"{cell}.json"))
    pp = next(r for r in rows if r["n_prompt"] == 512 and r["n_gen"] == 0)
    tg = next(r for r in rows if r["n_gen"] == 128 and r["n_prompt"] == 0)
    bench[cell] = (pp["avg_ts"], tg["avg_ts"])
    p(f"rocm-run bench {cell}: pp512 {pp['avg_ts']:.2f} ± {pp['stddev_ts']:.2f} tg128 {tg['avg_ts']:.2f} ± {tg['stddev_ts']:.2f}")
vk, rc = bench["vk-fa1-f16"], bench["rocm-fa1-f16"]
p(f"rocm / vulkan same day: tg128 {rc[1] / vk[1]:.3f}x pp512 {rc[0] / vk[0]:.3f}x  vulkan / rocm pp512 {vk[0] / rc[0]:.2f}x")
tgs = {c: next(r for r in json.load(open(ROCM / "results" / f"{c}.json")) if r["n_gen"] == 128)["samples_ts"]
       for c in ("vk-fa1-f16", "vk-fa1-f16-rep", "rocm-fa1-f16", "rocm-fa1-f16-rep")}
vs, rs = tgs["vk-fa1-f16"] + tgs["vk-fa1-f16-rep"], tgs["rocm-fa1-f16"] + tgs["rocm-fa1-f16-rep"]
p(f"tg128 repetitions: ROCm {len(rs)} in {min(rs):.2f}-{max(rs):.2f}, Vulkan {len(vs)} in {min(vs):.2f}-{max(vs):.2f}, "
  f"every ROCm below every Vulkan: {max(rs) < min(vs)}")
p(f"ROCm decode slower than Vulkan, percent: {(1 - rc[1] / vk[1]) * 100:.1f}")
p(f"as quoted, rounded: ROCm decode {rc[1]:.2f} Vulkan {vk[1]:.2f} ROCm prompt {rc[0]:.0f} Vulkan prompt {vk[0]:.0f} tokens")
med = lambda xs: sorted(xs)[len(xs) // 2] if len(xs) % 2 else sum(sorted(xs)[len(xs) // 2 - 1:len(xs) // 2 + 1]) / 2
bfcl = {}
for name, path in [("rocm-none", ROCM / "bfcl_simple-rocm-none.jsonl"), ("rocm-drafter", ROCM / "bfcl_simple-rocm-q4x-n2.jsonl"),
                   ("vulkan-none", RUN / "bfcl_simple-none.jsonl"), ("vulkan-drafter", RUN / "bfcl_simple-q4x-n2.jsonl")]:
    rows = load(path)
    right = sum(bool(r["right"]) for r in rows)
    sec = sum(r["seconds"] for r in rows)
    t = [r["timings"] for r in rows if r.get("timings")]
    dn = sum(x.get("draft_n", 0) for x in t)
    da = sum(x.get("draft_n_accepted", 0) for x in t)
    dec = med([x["predicted_per_second"] for x in t])
    bfcl[name] = (right, sec, dec)
    p(f"rocm-run bfcl {name}: right {right}/{len(rows)} = {right / len(rows):.4f} seconds {sec:.0f} median decode {dec:.2f} "
      f"acceptance {da / dn:.3f}" if dn else f"rocm-run bfcl {name}: right {right}/{len(rows)} = {right / len(rows):.4f} seconds {sec:.0f} median decode {dec:.2f}")
p(f"BFCL time rocm / vulkan: none {bfcl['rocm-none'][1] / bfcl['vulkan-none'][1]:.2f}x drafter {bfcl['rocm-drafter'][1] / bfcl['vulkan-drafter'][1]:.2f}x")
p(f"drafter median decode gain: rocm {bfcl['rocm-drafter'][2] / bfcl['rocm-none'][2]:.2f}x vulkan {bfcl['vulkan-drafter'][2] / bfcl['vulkan-none'][2]:.2f}x")
p(f"as quoted: ROCm BFCL 368 of 400 both arms, Vulkan 369 of 400; ROCm carve-out 376 MiB of 2,048, GTT 1,630 MiB")
_ = math
text = "\n".join(out) + "\n"
(HERE / "derived.txt").write_text(text)
print(text, end="")
