"""Arithmetic quoted in the article, from evidence/summary.txt figures."""
held = {"f32-vk-short-fa0": 2302, "f32-vk-fa0": 4319, "f32-vk": 3139, "f32-cpu": 1279, "bf16-cpu": 1527}
for k, v in held.items():
    print(f"held {k}: {v} MiB = {v/1024:.2f} GiB")
print(f"1340P fa0 6898 tok/s {6898/17.615:.0f}, 1818 tok/s {1818/2.392:.0f}")
print(f"1235U fa0 6898 tok/s {6898/15.515:.0f}, 1818 tok/s {1818/2.382:.0f}")
print(f"CPU 1340P 6898 tok/s {6898/23.683:.0f}, 1818 {1818/4.201:.0f}")
print(f"Radeon 6898 tok/s {6898/7.866:.0f}, 1818 {1818/1.508:.0f}")
print(f"GPU clock 1340P/1235U {1450/1200:.2f}x")
print(f"length test 6898 fa1/fa0 {66.014/17.623:.2f}x")
print(f"parity fa1 wrong 6898 {20.535:.3f}s vs fa0 {17.615:.3f}s")
print(f"short ctx fa1 vs fa0 1818: {5.858/2.846:.2f}x")
print(f"fa0 vs CPU speed: 1818 {1.756:.2f}x, 6898 {1.344:.2f}x")
import re, pathlib
for line in pathlib.Path(__file__).with_name("summary.txt").read_text().splitlines():
    m = re.search(r"^(\S+).*WRONG.*\[([\d, ]+)\]", line)
    if m:
        after = [int(x) for x in m.group(2).split(",")][1:]
        print(f"{m.group(1)}: texts after the long one wrong {len(after)} of 3")
