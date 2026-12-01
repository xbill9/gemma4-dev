"""Summarize llama-bench JSON cells into a table plus the ratios the report quotes.

Usage: python3 summarize.py <results_dir>   (writes <results_dir>/summary.txt)
"""

import json
import sys
from pathlib import Path

ORDER = ["vk-fa1-f16", "vk-fa0-f16", "vk-fa1-q8", "cpu-t6", "cpu-t12", "vk-fa1-f16-rep"]


def load(path: Path) -> dict:
    out = {}
    for row in json.loads(path.read_text()):
        key = "pp512" if row["n_prompt"] else "tg128"
        out[key] = (row["avg_ts"], row["stddev_ts"])
        out["backend"] = row.get("backends") or row.get("backend")
        out["n_gpu_layers"] = row.get("n_gpu_layers")
    return out


def main() -> None:
    d = Path(sys.argv[1])
    cells = {n: load(d / f"{n}.json") for n in ORDER if (d / f"{n}.json").exists()}
    lines = [f"{'cell':<16} {'backend':<10} {'ngl':>4} {'pp512 t/s':>18} {'tg128 t/s':>16}"]
    for n, c in cells.items():
        pp, tg = c["pp512"], c["tg128"]
        lines.append(f"{n:<16} {str(c['backend']):<10} {str(c['n_gpu_layers']):>4} "
                     f"{pp[0]:>9.2f} ± {pp[1]:>6.2f} {tg[0]:>8.2f} ± {tg[1]:>5.2f}")

    def ratio(a: str, b: str, k: str) -> str:
        if a in cells and b in cells:
            return f"{cells[a][k][0] / cells[b][k][0]:.3f}x"
        return "n/a"

    lines.append("")
    for a, b, label in [
        ("vk-fa0-f16", "vk-fa1-f16", "fa0 / fa1"),
        ("vk-fa1-q8", "vk-fa1-f16", "q8_0 KV / f16 KV"),
        ("vk-fa1-f16-rep", "vk-fa1-f16", "repeat / first"),
        ("vk-fa1-f16", "cpu-t6", "iGPU / CPU t6"),
        ("vk-fa1-f16", "cpu-t12", "iGPU / CPU t12"),
        ("cpu-t12", "cpu-t6", "CPU t12 / t6"),
    ]:
        lines.append(f"{label:<20} pp512 {ratio(a, b, 'pp512'):>8}   tg128 {ratio(a, b, 'tg128'):>8}")
    text = "\n".join(lines) + "\n"
    (d / "summary.txt").write_text(text)
    print(text, end="")


if __name__ == "__main__":
    main()
