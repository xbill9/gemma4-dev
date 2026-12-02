#!/usr/bin/env bash
# The ROCm arm on the Ryzen 5 7530U's Radeon iGPU (gfx90c, unsupported by ROCm): llama.cpp 7182ef71e
# built with HIP for gfx900 (Debian ROCm 6.4), run with HSA_OVERRIDE_GFX_VERSION=9.0.0.
#
# 1. llama-bench, the same cells as first light, Vulkan and ROCm on the same day, interleaved:
#    vk, rocm, rocm fa0, vk again, rocm again. Each cell waits for Tctl <= COOL_C.
# 2. Serving: `make serve BACKEND=rocm`, one chat request, amdgpu memory before and while serving.
# 3. BFCL simple (400) through the ROCm server without and with the drafter, paired against the
#    Vulkan arms of ../2026-12-01-accuracy-r57530u with gen_compare.py.
# Usage: run.sh   (writes into this directory)
set -uo pipefail
cd "$(dirname "$0")"; HERE=$PWD
RIG=$(cd ../../.. && pwd); ROOT=$(cd "$RIG/.." && pwd)
J=$ROOT/benchmarks/gen-eval
ACC=$RIG/benchmarks/runs/2026-12-01-accuracy-r57530u
VK=/home/xbill/llama.cpp-7182ef7/build-vulkan/bin/llama-bench
RB=/home/xbill/llama.cpp-7182ef7/build-rocm/bin/llama-bench
MODEL=/home/xbill/models/gemma-4-E2B-it-qat-q4_0-exact-v2/gemma-4-E2B-it-q4_0-exact.gguf
COOL_C=${COOL_C:-65}
mkdir -p results serve

hwmon() { local h; for h in /sys/class/hwmon/hwmon*; do if [[ $(cat "$h/name") == "$1" ]]; then echo "$h"; return 0; fi; done; return 1; }
K10=$(hwmon k10temp); AMDGPU=$(hwmon amdgpu)
sensors() {
  printf 'Tctl=%sC gpu=%sC sclk=%sMHz apu=%sW' $(( $(cat "$K10/temp1_input") / 1000 )) $(( $(cat "$AMDGPU/temp1_input") / 1000 )) \
    $(( $(cat "$AMDGPU/freq1_input") / 1000000 )) "$(awk '{printf "%.1f", $1/1e6}' "$AMDGPU/power1_input")"
}
cool() { while (( $(cat "$K10/temp1_input") / 1000 > COOL_C )); do sleep 5; done; }
state() { echo "$(date -Is) $*" | tee -a "$HERE/state.log"; }
gpumem() { (cd "$RIG" && make -s gpu-mem); }

# ARMS="q4x-n2" SKIP_BENCH=1 run.sh re-runs one serving arm without the host check and llama-bench.
if [ -z "${SKIP_BENCH:-}" ]; then
{ echo "## host"; uname -r; rocminfo 2>/dev/null | grep -m2 -E 'Name: +gfx|Marketing Name: +AMD Radeon'
  dpkg -l hipcc libamdhip64-6 librocblas4 libhipblas2 2>/dev/null | awk '/^ii/{print $2, $3}'
  HSA_OVERRIDE_GFX_VERSION=9.0.0 "$RB" --list-devices 2>&1 | tail -3
  "$VK" --list-devices 2>&1 | tail -2
  echo "## ROCm build without HSA_OVERRIDE_GFX_VERSION (kernels are gfx900, the GPU reports gfx90c)"
  env -u HSA_OVERRIDE_GFX_VERSION timeout 300 "$RB" -m "$MODEL" -p 64 -n 16 -r 1 -ngl 99 -fa 1 2>&1 | grep -E 'ROCm error|invalid device'
  echo "exit status: ${PIPESTATUS[0]}"; } > host.txt

# ── 1. llama-bench ────────────────────────────────────────────────────────────
CELLS=(
  "vk-fa1-f16|$VK|-ngl 99 -fa 1 -ctk f16 -ctv f16 -t 6"
  "rocm-fa1-f16|$RB|-ngl 99 -fa 1 -ctk f16 -ctv f16 -t 6"
  "rocm-fa0-f16|$RB|-ngl 99 -fa 0 -ctk f16 -ctv f16 -t 6"
  "vk-fa1-f16-rep|$VK|-ngl 99 -fa 1 -ctk f16 -ctv f16 -t 6"
  "rocm-fa1-f16-rep|$RB|-ngl 99 -fa 1 -ctk f16 -ctv f16 -t 6"
)
for c in "${CELLS[@]}"; do
  IFS='|' read -r name bin flags <<<"$c"
  cool; s0=$(sensors)
  # shellcheck disable=SC2086
  HSA_OVERRIDE_GFX_VERSION=9.0.0 "$bin" -m "$MODEL" -p 512 -n 128 -r 5 $flags -o json > "results/$name.json" 2> "results/$name.log"
  rc=$?; s1=$(sensors)
  state "bench $name rc=$rc flags=[$flags] start: $s0 | end: $s1"
done
fi

# ── 2 and 3. serving and BFCL ────────────────────────────────────────────────
stop_srv() { pkill -x llama-server 2>/dev/null; for _ in $(seq 30); do pgrep -x llama-server >/dev/null || return 0; sleep 1; done; }
serve() {
  local log=$1; shift
  stop_srv; cool
  state "before $(basename "$log"): $(gpumem)"
  (cd "$RIG" && setsid make -s serve BACKEND=rocm "$@" > "$log" 2>&1 < /dev/null &)
  for _ in $(seq 300); do
    curl -fsS http://127.0.0.1:8080/health >/dev/null 2>&1 && { state "server up $(basename "$log"): $(gpumem)"; return 0; }
    sleep 1
  done
  state "server TIMEOUT $(basename "$log")"; return 1
}
for arm in ${ARMS:-none q4x-n2}; do
  if [ "$arm" = none ]; then extra=(SPEC_DRAFT_MODEL=); else extra=(SPEC_DRAFT_N_MAX=2); fi
  serve "$HERE/serve/server-rocm-$arm.log" "${extra[@]}" || continue
  (cd "$RIG" && make -s query) > "serve/chat-rocm-$arm.json" 2>&1
  state "query $arm: $(python3 -c "import json,sys;d=json.load(open('serve/chat-rocm-$arm.json'));print(round(d['timings']['predicted_per_second'],2),'tok/s |',d['choices'][0]['message']['content'][:80])" 2>&1)"
  state "START bfcl_simple $arm $(sensors)"
  (cd "$J" && GEN_EVAL_MAX_TOKENS=2048 python3 gen_eval.py run http://127.0.0.1:8080 google/gemma-4-E2B-it bfcl_simple "$HERE/bfcl_simple-rocm-$arm.jsonl" --concurrency 1) > "bfcl_simple-rocm-$arm.log" 2>&1
  state "END bfcl_simple $arm rc=$? $(tail -1 "bfcl_simple-rocm-$arm.log")"
  state "after $arm: $(gpumem)"
  python3 "$J/gen_compare.py" "$ACC/bfcl_simple-$arm.jsonl" "$HERE/bfcl_simple-rocm-$arm.jsonl" "vulkan-$arm" "rocm-$arm" | tee -a compare.txt
done
stop_srv
state DONE
