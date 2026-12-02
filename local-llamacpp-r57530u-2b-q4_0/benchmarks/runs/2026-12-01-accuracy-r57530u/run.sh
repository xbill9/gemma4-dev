#!/bin/bash
# Answer quality on the Radeon iGPU as the rig serves: `make serve` flags (-c 8192 --parallel 1,
# Vulkan, -ngl 99), one request at a time (gen_eval.py --concurrency 1), prompt cache at the
# server default (on). BFCL simple (400) and GSM8K (1,319, GEN_EVAL_MAX_TOKENS=2048, as the 3050
# and G6 runs). Arms: the exact Q4_0 drafter at SPEC_DRAFT_N_MAX from tpu.env, then no drafter.
# Each arm is committed when it finishes. A task whose final jsonl exists is skipped; an interrupted
# one resumes from its .partial file (gen_eval.py --resume). Run under systemd-inhibit so the laptop cannot sleep.
set -u
cd "$(dirname "$0")"; HERE=$PWD
RIG=$(cd ../../.. && pwd); ROOT=$(cd "$RIG/.." && pwd)
J=$ROOT/benchmarks/gen-eval
REL=local-llamacpp-r57530u-2b-q4_0/benchmarks/runs/2026-12-01-accuracy-r57530u
N=$(grep ^SPEC_DRAFT_N_MAX= "$RIG/tpu.env" | cut -d= -f2)
state() { echo "$(date -Is) $*" | tee -a "$HERE/state.log"; }
tctl() { for h in /sys/class/hwmon/hwmon*; do [[ $(cat "$h/name") == k10temp ]] && echo $(( $(cat "$h/temp1_input") / 1000 )); done; }
gpumem() { (cd "$RIG" && make -s gpu-mem); }
stop_srv() { pkill -x llama-server 2>/dev/null; for _ in $(seq 30); do pgrep -x llama-server >/dev/null || return 0; sleep 1; done; }
serve() {
  local log=$1; shift
  stop_srv
  while (( $(tctl) > 65 )); do sleep 5; done
  (cd "$RIG" && setsid make -s serve "$@" > "$log" 2>&1 < /dev/null &)
  for _ in $(seq 300); do
    curl -fsS http://127.0.0.1:8080/health >/dev/null 2>&1 && { state "server up $(basename "$log"): $(gpumem)"; return 0; }
    sleep 1
  done
  state "server TIMEOUT $(basename "$log")"; return 1
}
commit_push() {
  ( cd "$ROOT" && git add "$REL" && \
    git commit -q -m "$1" -m "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>" -- "$REL" && \
    git -c rebase.autoStash=true pull --rebase -q && git push -q ) \
    && state "PUSHED: $(git -C "$ROOT" log --oneline -1 | cut -c1-80)" || state "COMMIT/PUSH FAILED"
}

for arm in "q4x-n$N" none; do
  if [ "$arm" = none ]; then extra=(SPEC_DRAFT_MODEL=); else extra=(SPEC_DRAFT_N_MAX="$N"); fi
  serve "$HERE/server-$arm.log" "${extra[@]}" || continue
  for t in bfcl_simple gsm8k; do
    out="$HERE/$t-$arm.jsonl"
    if [ -s "$out" ]; then
      if ! grep -q '"error": "' "$out"; then state "SKIP $t $arm (done)"; continue; fi
      mv "$out" "$out.partial"; state "REDO errored rows of $t $arm"
    fi
    state "START $t $arm tctl=$(tctl)"
    (cd "$J" && GEN_EVAL_MAX_TOKENS=2048 python3 gen_eval.py run http://127.0.0.1:8080 google/gemma-4-E2B-it $t "$HERE/$t-$arm.jsonl" --concurrency 1 --resume) >> "$HERE/$t-$arm.log" 2>&1
    state "END $t $arm rc=$? tctl=$(tctl) $(tail -1 "$HERE/$t-$arm.log")"
  done
  curl -fsS http://127.0.0.1:8080/metrics > "$HERE/metrics-after-$arm.prom" || true
  state "after $arm: $(gpumem)"
  commit_push "local-llamacpp-r57530u-2b-q4_0: GSM8K/BFCL on the Radeon iGPU, arm $arm"
done
stop_srv
state DONE
