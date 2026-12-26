#!/bin/bash
# Switch the RTX 3050 between nvdriver (nvidia_rs) and NVIDIA's stock 615.78.08 module, same boot.
#   sudo bash switch.sh stock|rs
# The stock module is built against ~/linux-nova into ~/nvidia-run/615-nova-build and loaded with
# insmod: nothing is installed, nothing loads at boot. nvidia_rs gets disable_cuda_p2=$P2 (default 0, like stock).
set -e
U=/home/xbill; B=$U/nvidia-run/615-nova-build; GPU=0000:01:00.0
down() {
  if lsmod | grep -q '^nvidia_rs'; then
    bash $U/nvdriver/tools/bind_dev_nodes.sh --unbind >/dev/null 2>&1 || true
    [ -e /sys/bus/pci/drivers/nvidia_rs/$GPU ] && echo $GPU > /sys/bus/pci/drivers/nvidia_rs/unbind
    for i in $(seq 30); do rmmod nvidia_rs 2>/dev/null && break; sleep 2; done
    ! lsmod | grep -q '^nvidia_rs' || { echo "nvidia_rs still loaded"; exit 1; }
  fi
  if lsmod | grep -q '^nvidia '; then
    for i in $(seq 30); do rmmod nvidia_uvm 2>/dev/null || true; lsmod | grep -q '^nvidia_uvm' || break; sleep 2; done
    for i in $(seq 30); do rmmod nvidia 2>/dev/null && break; sleep 2; done
    ! lsmod | grep -q '^nvidia ' || { echo "nvidia still loaded"; lsmod | grep '^nvidia'; exit 1; }
    rm -f /dev/nvidia0 /dev/nvidiactl /dev/nvidia-uvm /dev/nvidia-uvm-tools
  fi
}
case "$1" in
  stock)
    down
    insmod $B/nvidia.ko NVreg_RestrictProfilingToAdminUsers=0
    insmod $B/nvidia-uvm.ko
    /usr/bin/nvidia-modprobe -c 0 -u
    ;;
  rs)
    down
    insmod $U/nvdriver/kernel-open/nvidia_rs.ko runtime_engines=1 'pci_target=*' disable_cuda_p2=${P2:-0}
    bash $U/nvdriver/tools/bind_dev_nodes.sh --bind >/dev/null
    ;;
  *) echo "usage: $0 stock|rs"; exit 2 ;;
esac
lspci -k -s $GPU | grep 'in use'
