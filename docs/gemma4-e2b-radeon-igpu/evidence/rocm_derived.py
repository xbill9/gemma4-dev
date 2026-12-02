#!/usr/bin/env python3
"""Ratios the article quotes for ROCm against Vulkan, from the 2026-12-02 run's llama-bench JSON
and the BFCL figures in its REPORT.md (copied here as rocm-report.md)."""
import json
R = "/home/xbill/gemma4-dev/local-llamacpp-r57530u-2b-q4_0/benchmarks/runs/2026-12-02-rocm-r57530u/results"
cell = lambda f, gen: next(c["avg_ts"] for c in json.load(open(f"{R}/{f}.json")) if (c["n_gen"] > 0) == gen)
vtg, rtg = cell("vk-fa1-f16", True), cell("rocm-fa1-f16", True)
vpp, rpp = cell("vk-fa1-f16", False), cell("rocm-fa1-f16", False)
print(f"decode ROCm/Vulkan {rtg/vtg:.3f}x ({(1-rtg/vtg)*100:.1f}% slower), prompt {rpp/vpp:.3f}x")
print(f"BFCL time ROCm/Vulkan: no drafter {1089/769:.2f}x, drafter {1031/585:.2f}x")
print(f"drafter decode gain: ROCm {37.81/28.78:.2f}x, Vulkan {50.45/29.13:.2f}x")
print("serving memory ROCm, no drafter: carve-out 376 MiB, GTT 1,630 MiB; override HSA_OVERRIDE_GFX_VERSION=9.0.0")
