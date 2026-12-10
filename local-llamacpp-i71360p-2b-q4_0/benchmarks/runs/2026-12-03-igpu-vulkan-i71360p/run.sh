#!/bin/sh
# 2026-12-03, Yoga 9 14IRP8 (i7-1360P), llama.cpp 7182ef71e, same cells as 2026-12-02-first-light-i51335u
M=/home/xbill/models/gemma-4-E2B-it-qat-q4_0-exact-v2/gemma-4-E2B-it-q4_0-exact.gguf
( while true; do echo "$(date +%s) $(cat /sys/class/drm/card0/gt_act_freq_mhz)"; sleep 1; done ) > freq.log & F=$!
/home/xbill/llama.cpp/build-vulkan/bin/llama-bench -m $M -ngl 99 -t 4 -fa 0,1 -p 512 -n 128 -r 3 -o md > igpu.md 2>igpu.err
kill $F
/home/xbill/llama.cpp/build-cpu/bin/llama-bench -m $M -t 4,8,16 -fa 1 -p 512 -n 128 -r 3 -o md > cpu.md 2>cpu.err
