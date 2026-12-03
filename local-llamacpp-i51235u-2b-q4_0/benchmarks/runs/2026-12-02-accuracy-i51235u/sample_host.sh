#!/bin/bash
# One line per second: time, GPU actual MHz, package °C, mean CPU MHz, MemAvailable MiB, swap used MiB.
# Started 2026-12-02 22:1x after BFCL, to record host state through the embed2 and GSM8K cells.
out=${1:-gpu-host.log}
pkg=$(grep -l x86_pkg_temp /sys/class/thermal/thermal_zone*/type | head -1 | xargs dirname)
while :; do
  g=$(cat /sys/class/drm/card0/gt_act_freq_mhz)
  t=$(( $(cat $pkg/temp) / 1000 ))
  c=$(awk '{s+=$1;n++} END{printf "%d", s/n/1000}' /sys/devices/system/cpu/cpu*/cpufreq/scaling_cur_freq)
  read ma su < <(awk '/MemAvailable/{a=$2} /SwapTotal/{st=$2} /SwapFree/{sf=$2} END{printf "%d %d", a/1024, (st-sf)/1024}' /proc/meminfo)
  echo "$(date +%FT%T) gpu=$g pkg=$t cpu=$c memavail=$ma swap=$su"
  sleep 1
done >> "$out"
