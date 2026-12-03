#!/bin/bash
# Answer quality on the Iris Xe iGPU (i5-1235U) as the rig serves: `make serve` flags (-c 8192
# --parallel 1, Vulkan, -ngl 99, -fa 0), one request at a time (gen_eval.py --concurrency 1),
# prompt cache at the server default (on). Adapted from local-llamacpp-r57530u-2b-q4_0/benchmarks/
# runs/2026-12-01-accuracy-r57530u/run.sh with the sensors changed (coretemp, i915).
# Order: BFCL simple (400) without the drafter (the serving setting) and with the exact Q4_0
# drafter at 2 tokens, then GSM8K (1,319, GEN_EVAL_MAX_TOKENS=2048) without the drafter.
# Each cell is committed when it finishes; a finished jsonl is skipped, an interrupted one resumes.
set -u
cd "$(dirname "$0")"; HERE=$PWD
RIG=$(cd ../../.. && pwd); ROOT=$(cd "$RIG/.." && pwd)
J=$ROOT/benchmarks/gen-eval
REL=local-llamacpp-i51235u-2b-q4_0/benchmarks/runs/2026-12-02-accuracy-i51235u
DRAFT=$(grep ^SPEC_DRAFT_PATH= "$RIG/tpu.env" | cut -d= -f2)
state() { echo "$(date -Is) $*" | tee -a "$HERE/state.log"; }
pkg() { for h in /sys/class/hwmon/hwmon*; do [[ $(cat "$h/name") == coretemp ]] && echo $(( $(cat "$h/temp1_input") / 1000 )); done; }
stop_srv() { pkill -x llama-server 2>/dev/null; for _ in $(seq 30); do pgrep -x llama-server >/dev/null || return 0; sleep 1; done; }
serve() {
  local log=$1; shift
  stop_srv
  while (( $(pkg) > 50 )); do sleep 5; done
  (cd "$RIG" && setsid make -s serve "$@" > "$log" 2>&1 < /dev/null &)
  for _ in $(seq 300); do
    curl -fsS http://127.0.0.1:8080/health >/dev/null 2>&1 && { state "server up $(basename "$log") memavail=$(awk '/MemAvailable/{print int($2/1024)}' /proc/meminfo)MiB"; return 0; }
    sleep 1
  done
  state "server TIMEOUT $(basename "$log")"; return 1
}
commit_push() {
  ( cd "$ROOT" && git add "$REL" && \
    git commit -q -m "$1" -m "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>" -- "$REL" && \
    git pull --rebase --no-autostash -q && git push -q ) \
    && state "PUSHED: $(git -C "$ROOT" log --oneline -1 | cut -c1-80)" || state "COMMIT/PUSH FAILED"
}
cell() {  # task arm
  local t=$1 arm=$2 out="$HERE/$1-$2.jsonl"
  if [ -s "$out" ] && ! grep -q '"error": "' "$out"; then state "SKIP $t $arm (done)"; return; fi
  [ -s "$out" ] && { mv "$out" "$out.partial"; state "REDO errored rows of $t $arm"; }
  state "START $t $arm pkg=$(pkg)C gpu=$(cat /sys/class/drm/card0/gt_act_freq_mhz)MHz"
  (cd "$J" && GEN_EVAL_MAX_TOKENS=2048 python3 gen_eval.py run http://127.0.0.1:8080 google/gemma-4-E2B-it "$t" "$out" --concurrency 1 --resume) >> "$HERE/$t-$arm.log" 2>&1
  state "END $t $arm rc=$? pkg=$(pkg)C $(tail -1 "$HERE/$t-$arm.log")"
  curl -fsS http://127.0.0.1:8080/metrics > "$HERE/metrics-after-$t-$arm.prom" || true
  commit_push "local-llamacpp-i51235u-2b-q4_0: $t on the Iris Xe iGPU, arm $arm"
}
state "governor $(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor)"
serve "$HERE/server-none.log" SPEC_DRAFT_MODEL= && cell bfcl_simple none
serve "$HERE/server-q4x-n2.log" SPEC_DRAFT_MODEL="$DRAFT" SPEC_DRAFT_N_MAX=2 && cell bfcl_simple q4x-n2
# EmbeddingGemma 2 parity for the embed2 rig on this host, between BFCL and GSM8K so no
# timed run shares the GPU with it.
stop_srv
E=$ROOT/local-llamacpp-i51235u-embed2/benchmarks/runs/2026-12-02-parity-i51235u
state "embed2 parity start"; "$E/prep_and_run.sh" > "$E/prep.out" 2>&1; state "embed2 parity rc=$?"
serve "$HERE/server-none-gsm8k.log" SPEC_DRAFT_MODEL= && cell gsm8k none
stop_srv
state DONE
