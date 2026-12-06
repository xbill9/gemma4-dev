#!/usr/bin/env bash
# Parity: EmbeddingGemma 2 on llama.cpp (Iris Xe iGPU of the i5-1340P via Vulkan, and the CPU-only build)
# against sentence-transformers fp32 on the CPU. Paths come from the rig's tpu.env.
#
#   ./run.sh                     # every arm below, into results/
#   ARMS="f32-vk" ./run.sh       # a subset
#
# ref.py must have written ref.npy first (see REPORT.md, "Reproduce").
set -u
cd "$(dirname "$0")"
set -a; . ../../../tpu.env; set +a
PORT=8092                     # off the rig's serving port, so a live server is not disturbed
mkdir -p results
# Idle MemAvailable, ten seconds with no server up.
for _ in $(seq 10); do awk '/MemAvailable/{print int($2/1024)}' /proc/meminfo; sleep 1; done > results/mem-idle.txt

serve_and_compare() {  # label bin gguf ctx idx extra-args...
  local label=$1 bin=$2 gguf=$3 ctx=$4 idx=$5; shift 5
  "$bin" -m "$gguf" --host 127.0.0.1 --port $PORT --embeddings --pooling "$POOLING" \
    -c "$ctx" -b "$ctx" -ub "$ctx" --parallel 1 -t "$THREADS" "$@" > "results/server-$label.log" 2>&1 &
  local pid=$!
  # MemAvailable once a second for as long as this server lives (results/mem-<label>.txt).
  (while kill -0 $pid 2>/dev/null; do echo "$(date +%T) $(awk '/MemAvailable/{print int($2/1024)}' /proc/meminfo)"; sleep 1; done) > "results/mem-$label.txt" &
  for _ in $(seq 120); do curl -sf localhost:$PORT/health >/dev/null && break; sleep 1; done
  IDX=$idx python3 cmp.py "$label" $PORT > "results/cmp-$label.txt" 2>&1
  cat "results/cmp-$label.txt"
  kill $pid 2>/dev/null; wait $pid 2>/dev/null
  mv -f "$label.npy" results/ 2>/dev/null
  true
}

VK=$LLAMA_SERVER_BIN
CPU=$LLAMA_SERVER_CPU_BIN
F32=$MODEL_PATH
BF16=$MODEL_PATH_BF16
ALL=0,1,2,3,4,5,6,7,8
SHORT=0,1,2,3,4,6,7,8         # everything but the 6,898-token text: fits -c 2048 without flash attention

for arm in ${ARMS:-f32-vk f32-cpu bf16-vk bf16-cpu f32-vk-kvf32 f32-vk-short-fa1 f32-vk-short-fa0 f32-vk-fa0}; do
  case $arm in
    f32-vk)           serve_and_compare $arm "$VK"  "$F32"  8192 $ALL   -ngl 99 -fa on ;;
    f32-cpu)          serve_and_compare $arm "$CPU" "$F32"  8192 $ALL ;;
    bf16-vk)          serve_and_compare $arm "$VK"  "$BF16" 8192 $ALL   -ngl 99 -fa on ;;
    bf16-cpu)         serve_and_compare $arm "$CPU" "$BF16" 8192 $ALL ;;
    f32-vk-kvf32)     serve_and_compare $arm "$VK"  "$F32"  8192 $ALL   -ngl 99 -fa on -ctk f32 -ctv f32 ;;
    f32-vk-short-fa1) serve_and_compare $arm "$VK"  "$F32"  2048 $SHORT -ngl 99 -fa on ;;
    # -fa off at -c 8192 exhausts GPU memory on the 6,898-token text (see REPORT.md); 2048 is the arm that fits.
    f32-vk-short-fa0) serve_and_compare $arm "$VK"  "$F32"  2048 $SHORT -ngl 99 -fa off ;;
    # Last on purpose: on the Radeon sibling this setting ran the GPU out of memory and killed the server.
    f32-vk-fa0)       serve_and_compare $arm "$VK"  "$F32"  8192 $ALL   -ngl 99 -fa off ;;
    *) echo "unknown arm $arm"; exit 1 ;;
  esac
done
