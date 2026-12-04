#!/bin/bash
# Does memory placement change speed? Arm A: default (buffers in the 2 GiB carve-out).
# Arm B: GGML_VK_PREFER_HOST_MEMORY=1 (buffers in GTT, ordinary system RAM).
# Both arms -lm mmap: with -lm none the GTT arm exhausts GTT (2,888 MiB) and dies with vk::DeviceLostError.
# Three alternating rounds; amdgpu VRAM/GTT use sampled at peak of each run.
set -u
cd "$(dirname "$0")"
. ../../../tpu.env 2>/dev/null || true
BENCH=/home/xbill/llama.cpp-7182ef7/build-vulkan/bin/llama-bench
M=/home/xbill/models/gemma-4-E2B-it-qat-q4_0-exact-v2/gemma-4-E2B-it-q4_0-exact.gguf
S=/sys/class/drm/card0/device
cat /sys/firmware/acpi/platform_profile > platform_profile.txt
for r in 1 2 3; do
  for arm in carveout gtt; do
    env_=""; [ $arm = gtt ] && env_="GGML_VK_PREFER_HOST_MEMORY=1"
    ( peakv=0; peakg=0; while sleep 0.5; do v=$(cat $S/mem_info_vram_used); g=$(cat $S/mem_info_gtt_used); [ $v -gt $peakv ] && peakv=$v; [ $g -gt $peakg ] && peakg=$g; echo "$((peakv>>20)) $((peakg>>20))" > mem-$arm-r$r.txt; done ) & W=$!
    env $env_ $BENCH -m $M -ngl 99 -fa 1 -t 6 -p 512 -n 128 -r 5 -lm mmap -o jsonl > bench-$arm-r$r.jsonl 2> bench-$arm-r$r.log
    kill $W
    echo "$arm r$r done"
  done
done
