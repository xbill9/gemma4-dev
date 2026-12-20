#!/bin/sh
# Pinned build (7182ef7) against 18e1bd7, interleaved, 20 s between cells
M=$HOME/models/gemma-4-E2B-it-qat-q4_0-exact-v2/gemma-4-E2B-it-q4_0-exact.gguf
O=$HOME/llama.cpp-7182ef7; N=$HOME/llama.cpp-18e1bd7
{ uname -r; cat /sys/firmware/acpi/platform_profile; free -m; pgrep -c chrome; } > host.txt
cell() { # name, binary dir, args
  n=$1; b=$2; shift 2; sleep 20
  grep -E 'pswpin|pswpout' /proc/vmstat > $n.swap0
  $b/bin/llama-bench -m $M "$@" -p 512 -n 128 -r 3 -o json > $n.json 2> $n.err || echo "$n FAILED"
  grep -E 'pswpin|pswpout' /proc/vmstat > $n.swap1; }
for i in 1 2; do
  cell igpu-old-$i $O/build-vulkan -ngl 99 -t 4 -fa 0
  cell igpu-new-$i $N/build-vulkan -ngl 99 -t 4 -fa 0
done
cell igpu-old-fa1 $O/build-vulkan -ngl 99 -t 4 -fa 1
cell igpu-new-fa1 $N/build-vulkan -ngl 99 -t 4 -fa 1
cell cpu-old $O/build-cpu -t 8,16 -fa 1
cell cpu-new $N/build-cpu -t 8,16 -fa 1
