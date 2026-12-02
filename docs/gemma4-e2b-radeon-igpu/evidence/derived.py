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
_ = math
text = "\n".join(out) + "\n"
(HERE / "derived.txt").write_text(text)
print(text, end="")
