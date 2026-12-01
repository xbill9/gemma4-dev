#!/usr/bin/env bash
# First-light llama-bench cells on the Ryzen 5 7530U: Radeon iGPU through Vulkan,
# and the CPU through a build with no GPU backend. Each cell waits until the CPU
# (k10temp Tctl, which also covers the iGPU on this APU) is at or below COOL_C (65 C: this host idles at ~62 C Tctl under the performance governor), and
# records Tctl, amdgpu edge temperature, sclk and APU power before and after.
# Usage: bench.sh <out_dir>
set -euo pipefail
OUT=${1:?out dir}; mkdir -p "$OUT"
VK=/home/xbill/llama.cpp-7182ef7/build-vulkan/bin/llama-bench
CPU=/home/xbill/llama.cpp-7182ef7/build-cpu/bin/llama-bench
MODEL=/home/xbill/models/gemma-4-E2B-it-qat-q4_0-exact-v2/gemma-4-E2B-it-q4_0-exact.gguf
COOL_C=${COOL_C:-65}

hwmon() { local h; for h in /sys/class/hwmon/hwmon*; do if [[ $(cat "$h/name") == "$1" ]]; then echo "$h"; return 0; fi; done; echo "no hwmon named $1" >&2; return 1; }
K10=$(hwmon k10temp)
AMDGPU=$(hwmon amdgpu)
state() {
  local t g f p
  t=$(( $(cat "$K10/temp1_input") / 1000 ))
  g=$(( $(cat "$AMDGPU/temp1_input") / 1000 ))
  f=$(( $(cat "$AMDGPU/freq1_input") / 1000000 ))
  p=$(awk '{printf "%.1f", $1/1e6}' "$AMDGPU/power1_input")
  echo "Tctl=${t}C gpu=${g}C sclk=${f}MHz apu=${p}W"
}
cool() { while (( $(cat "$K10/temp1_input") / 1000 > COOL_C )); do sleep 5; done; }

# name | binary | flags. Serving config is vk-fa1-f16.
CELLS=(
  "vk-fa1-f16|$VK|-ngl 99 -fa 1 -ctk f16 -ctv f16 -t 6"
  "vk-fa0-f16|$VK|-ngl 99 -fa 0 -ctk f16 -ctv f16 -t 6"
  "vk-fa1-q8|$VK|-ngl 99 -fa 1 -ctk q8_0 -ctv q8_0 -t 6"
  "cpu-t6|$CPU|-fa 1 -ctk f16 -ctv f16 -t 6"
  "cpu-t12|$CPU|-fa 1 -ctk f16 -ctv f16 -t 12"
  "vk-fa1-f16-rep|$VK|-ngl 99 -fa 1 -ctk f16 -ctv f16 -t 6"
)
for c in "${CELLS[@]}"; do
  IFS='|' read -r name bin flags <<<"$c"
  cool; s0=$(state)
  # shellcheck disable=SC2086
  "$bin" -m "$MODEL" -p 512 -n 128 -r 5 $flags -o json > "$OUT/$name.json" 2> "$OUT/$name.log"
  s1=$(state)
  echo "$name flags=[$flags] start: $s0 | end: $s1" | tee -a "$OUT/cells.txt"
done
