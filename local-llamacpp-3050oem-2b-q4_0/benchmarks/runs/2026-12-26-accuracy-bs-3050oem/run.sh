#!/bin/bash
# Answer quality with --backend-sampling, as the rig serves: make serve (-c 131072 --parallel 1, exact Q4_0
# drafter at 2), one request at a time, GSM8K (1,319, 2048 tokens) and BFCL simple (400), prompt cache at the
# server default. Arms in order: bs (BACKEND_SAMPLING=1, the new setting), nobs (0). Stock 615.78.08 driver.
set -u
cd "$(dirname "$0")"; HERE=$PWD; RIG=$HERE/../../..; J=$RIG/../jev-tpu-v5e1
{ uname -r; nvidia-smi --query-gpu=name,driver_version --format=csv,noheader; git -C ~/llama.cpp log -1 --format='llama.cpp %h'; } > env.txt
for arm in ${ARMS:-bs nobs}; do
  [ $arm = bs ] && b=1 || b=0
  (cd $RIG && make -s serve BACKEND_SAMPLING=$b >> $HERE/server-$arm.log 2>&1 &)
  for i in $(seq 180); do curl -sf 127.0.0.1:8080/health >/dev/null && break; sleep 1; done
  tr '\0' ' ' < /proc/$(pgrep -f 'llama-server.*--port 8080' | head -1)/cmdline > cmdline-$arm.txt
  for t in ${TASKS:-bfcl_simple gsm8k}; do
    [ -s $HERE/$t-$arm.jsonl ] && { echo "$arm $t already done"; continue; }
    (cd $J && JEV_GEN_MAX_TOKENS=2048 python3 gen_eval.py run http://127.0.0.1:8080 google/gemma-4-E2B-it $t $HERE/$t-$arm.jsonl --concurrency 1) >> $HERE/$t-$arm.log 2>&1
    echo "$arm $t rc=$? $(tail -1 $HERE/$t-$arm.log)"
  done
  curl -fsS 127.0.0.1:8080/metrics > metrics-after-$arm.prom
  pkill -INT -f 'llama-server.*--port 8080'; sleep 5
done
