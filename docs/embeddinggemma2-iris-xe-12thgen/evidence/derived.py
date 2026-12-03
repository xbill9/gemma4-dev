#!/usr/bin/env python3
"""Rounded forms the article quotes, from the parity outputs in this folder. Run from this folder."""
import re
def row(f):
    t = open(f).read()
    e = [float(x.strip(" '")) for x in re.search(r"1-cos vs ST\s*: \[(.*)\]", t).group(1).split(",")]
    s = [float(x) for x in re.search(r"per-text seconds: \[(.*)\]", t).group(1).split(",")]
    return e, s
for arm in ("f32-vk", "f32-vk-kvf32", "bf16-vk"):
    e, _ = row(f"evidence/cmp-{arm}.txt")
    print(f"{arm}: texts after the 6,898-token one wrong (1-cos > 1e-3): {sum(x > 1e-3 for x in e[6:])} of 3")
e, s = row("evidence/cmp-f32-vk-fa0.txt"); _, c = row("evidence/cmp-f32-cpu.txt")
print(f"fa0 6898: {s[5]:.1f} s; GPU/CPU speed 1818 {c[4]/s[4]:.2f}x 6898 {c[5]/s[5]:.2f}x; worst similarity {100*(1-max(e)):.5f}%")
fa1, fa0 = 76.114, 16.459; m1, m0 = (76.114 + 76.021) / 2, (16.459 + 17.300) / 2   # lengths-fa1-vs-fa0.txt, 6898 rows
print(f"6898 fa1/fa0 time: rep0 {fa1/fa0:.1f}x, mean of two {m1/m0:.1f}x")
