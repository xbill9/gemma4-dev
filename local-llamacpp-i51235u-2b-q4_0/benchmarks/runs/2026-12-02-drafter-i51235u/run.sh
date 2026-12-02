#!/bin/bash
# Drafter sweep on the Iris Xe iGPU (i5-1235U): no drafter, the exact Q4_0 E2B drafter at 1 / 2 / 3 drafted
# tokens, then no drafter again (spec_ab.py), then the table. Nothing else may serve on :8099.
set -eu
cd "$(dirname "$0")"
R=$HOME/gemma4-dev/local-llamacpp-i51235u-2b-q4_0
if pgrep -x llama-server >/dev/null; then echo "a llama-server is running; stop it first" >&2; exit 1; fi
( vulkaninfo --summary 2>/dev/null | grep -E 'deviceName|driverInfo' | head -2
  $(grep ^LLAMA_SERVER_BIN= $R/tpu.env | cut -d= -f2) --version 2>&1 | tail -2 ) | tee host.txt
echo "governor $(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor)" | tee -a host.txt
# The rig serves without a drafter, so the path is SPEC_DRAFT_PATH, not SPEC_DRAFT_MODEL.
D=$(grep ^SPEC_DRAFT_PATH= $R/tpu.env | cut -d= -f2)
echo "$(grep ^SPEC_DRAFT_SHA256= $R/tpu.env | cut -d= -f2)  $D" | sha256sum -c - | tee -a host.txt
python3 spec_ab.py $R "$D" e2b > e2b.log 2>&1
python3 summarize.py e2b | tee e2b/summary.txt
echo DONE
