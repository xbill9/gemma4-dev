#!/bin/bash
# Why prompt reads drop from ~100 t/s to ~11 t/s after question 11 on this iGPU (BFCL and GSM8K
# cells of 2026-12-02-accuracy-i51235u). Two fresh servers, `make serve` flags, no drafter, the first
# 40 GSM8K questions each: CACHE_RAM=512 (as served) and CACHE_RAM=0 (host prompt cache off).
# host.log: once a second, GPU MHz, package C, MemAvailable, swap used, llama-server major faults.
set -u
cd "$(dirname "$0")"; HERE=$PWD; RIG=$(cd ../../.. && pwd); J=$(cd "$RIG/../benchmarks/gen-eval" && pwd)
state() { echo "$(date -Is) $*" | tee -a "$HERE/state.log"; }
pkg() { for h in /sys/class/hwmon/hwmon*; do [[ $(cat "$h/name") == coretemp ]] && echo $(( $(cat "$h/temp1_input") / 1000 )); done; }
stop_srv() { pkill -x llama-server 2>/dev/null; for _ in $(seq 30); do pgrep -x llama-server >/dev/null || return 0; sleep 1; done; }
( while :; do p=$(pgrep -x llama-server | head -1); mf=$([ -n "$p" ] && awk '{print $12}' /proc/$p/stat 2>/dev/null || echo -); rss=$([ -n "$p" ] && awk '/VmRSS/{print int($2/1024)}' /proc/$p/status 2>/dev/null || echo -)
  echo "$(date +%FT%T) gpu=$(cat /sys/class/drm/card0/gt_act_freq_mhz) pkg=$(pkg) $(awk '/MemAvailable/{a=$2}/SwapTotal/{t=$2}/SwapFree/{f=$2}END{printf "memavail=%d swap=%d", a/1024,(t-f)/1024}' /proc/meminfo) majflt=$mf rss=$rss"; sleep 1; done >> "$HERE/host.log" ) &
LOGGER=$!
for arm in cache512 cache0; do
  stop_srv; while (( $(pkg) > 50 )); do sleep 5; done
  (cd "$RIG" && setsid make -s serve SPEC_DRAFT_MODEL= CACHE_RAM=${arm#cache} > "$HERE/server-$arm.log" 2>&1 < /dev/null &)
  for _ in $(seq 300); do curl -fsS http://127.0.0.1:8080/health >/dev/null 2>&1 && break; sleep 1; done
  state "START $arm pkg=$(pkg)C"
  (cd "$J" && GEN_EVAL_MAX_TOKENS=2048 python3 gen_eval.py run http://127.0.0.1:8080 google/gemma-4-E2B-it gsm8k "$HERE/gsm8k-$arm.jsonl" --concurrency 1 --limit 40) >> "$HERE/gsm8k-$arm.log" 2>&1
  state "END $arm rc=$? $(tail -1 "$HERE/gsm8k-$arm.log")"
done
stop_srv; kill $LOGGER; state DONE
