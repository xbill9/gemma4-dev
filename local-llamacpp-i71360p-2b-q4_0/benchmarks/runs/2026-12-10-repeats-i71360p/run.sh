#!/bin/sh
# The cells of ../2026-12-10-profiles-i71360p/run.sh; freq.log adds x86_pkg_temp (millidegrees) as a third column.
M=/home/xbill/models/gemma-4-E2B-it-qat-q4_0-exact-v2/gemma-4-E2B-it-q4_0-exact.gguf
T=/sys/class/thermal/thermal_zone8/temp
( while true; do echo "$(date +%s) $(cat /sys/class/drm/card0/gt_act_freq_mhz) $(cat $T)"; sleep 1; done ) > freq.log & F=$!
/home/xbill/llama.cpp/build-vulkan/bin/llama-bench -m $M -ngl 99 -t 4 -fa 0,1 -p 512 -n 128 -r 3 -o md > igpu.md 2>igpu.err
kill $F
( while true; do echo "$(date +%s) $(cat $T)"; sleep 1; done ) > cpu-temp.log & F=$!
/home/xbill/llama.cpp/build-cpu/bin/llama-bench -m $M -t 4,8,16 -fa 1 -p 512 -n 128 -r 3 -o md > cpu.md 2>cpu.err
kill $F
