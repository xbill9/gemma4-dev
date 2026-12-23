#!/usr/bin/env bash
# nvdriver disable_cuda_p2 A/B, one boot of 7.4.0-rc7-xbill-hsw-nova+.
# Arms: nvidia_rs with disable_cuda_p2=1, then nvidia_rs at default (=0), same boot.
# Each arm: spec_ab.py from 2026-12-22-nvdriver-3050oem (none / q4x-n2 / q4x-n2-again)
# plus a 1 Hz nvidia-smi log of pstate and clocks for the whole arm.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
RIG=$(cd "$HERE/../../.." && pwd)
SPEC=$RIG/benchmarks/runs/2026-12-22-nvdriver-3050oem/spec_ab.py
KO=$HOME/nvdriver/kernel-open/nvidia_rs.ko
NV580=$HOME/nvidia-run/580.178.04
export PATH=$NV580:$PATH LD_LIBRARY_PATH=$HOME/nvidia-run/580lib
BDF=0000:01:00.0

[[ $(uname -r) == 7.4.0-rc7-xbill-hsw-nova+ ]] || { echo "boot the nova kernel first" >&2; exit 1; }

# efifb sits at the start of BAR1 and blocks GPU drivers that do not evict it.
if [[ -e /sys/bus/platform/drivers/efi-framebuffer/efi-framebuffer.0 ]]; then
  echo efi-framebuffer.0 | sudo tee /sys/bus/platform/drivers/efi-framebuffer/unbind >/dev/null
fi

load() {  # load <disable_cuda_p2>
  sudo bash "$HOME/nvdriver/tools/bind_dev_nodes.sh" --unbind 2>/dev/null || true
  # nvidia_rs pins itself while it owns the GPU's DMA: detach the GPU first, then unload.
  if [[ -e /sys/bus/pci/drivers/nvidia_rs/$BDF ]]; then
    echo $BDF | sudo tee /sys/bus/pci/drivers/nvidia_rs/unbind >/dev/null
  fi
  if [[ -d /sys/module/nvidia_rs ]]; then sudo rmmod nvidia_rs; fi
  if [[ -e /sys/bus/pci/drivers/nova-core/$BDF ]]; then
    echo $BDF | sudo tee /sys/bus/pci/drivers/nova-core/unbind >/dev/null
  fi
  sudo modprobe -r nova_core 2>/dev/null || true
  sudo insmod "$KO" runtime_engines=1 'pci_target=*' disable_cuda_p2="$1"
  sudo bash "$HOME/nvdriver/tools/bind_dev_nodes.sh" --bind
  nvidia-smi >/dev/null   # first open boots GSP-RM
  [[ $(cat /sys/module/nvidia_rs/parameters/disable_cuda_p2) == "$( [[ $1 == 1 ]] && echo Y || echo N)" ]]
}

arm() {  # arm <name> <disable_cuda_p2>
  local out=$HERE/$1
  mkdir -p "$out"
  load "$2"
  { uname -r; lspci -k -s 01:00.0 | grep 'in use'; git -C "$HOME/nvdriver" log -1 --format='nvdriver %h'
    git -C "$HOME/llama.cpp" log -1 --format='llama.cpp %h'
    echo "disable_cuda_p2=$(cat /sys/module/nvidia_rs/parameters/disable_cuda_p2)"
    nvidia-smi --query-gpu=name,driver_version,pstate,clocks.max.sm,clocks.max.mem,power.limit --format=csv
  } > "$out/env.txt" 2>&1
  nvidia-smi --query-gpu=timestamp,pstate,clocks.sm,clocks.mem,power.draw,temperature.gpu \
    --format=csv -l 1 > "$out/clocks.csv" 2>&1 &
  local mon=$!
  python3 -u "$SPEC" "$RIG" "$out" > "$out/run.out" 2>&1
  kill $mon; wait $mon 2>/dev/null || true
  python3 "$RIG/benchmarks/runs/2026-12-22-nvdriver-3050oem/summarize.py" "$out" > "$out/summary.txt"
  sudo dmesg | grep -iwE 'xid|fault' > "$out/dmesg-errors.txt" || true
}

# Arms to run, as name:disable_cuda_p2 (default: both, in this order).
for a in "${@:-p2off:1 default:0}"; do
  for x in $a; do arm "${x%%:*}" "${x##*:}"; done
done
echo done
