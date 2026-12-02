#!/usr/bin/env bash
# EmbeddingGemma 2 on the iGPU through llama.cpp's ROCm/HIP backend, against the same
# sentence-transformers fp32 reference as 2026-12-01-parity-r57530u (ref.npy copied from
# there, same SHA-256), with a same-day Vulkan arm as the control for timing.
#
#   ./run.sh                     # every arm below, into results/
#   ARMS="f32-hip" ./run.sh      # a subset
#
# gfx90c has no kernels in Debian's rocBLAS, so the HIP build is gfx900 code and every HIP
# arm runs with HSA_OVERRIDE_GFX_VERSION (tpu.env: ROCM_GFX_OVERRIDE).
set -u
cd "$(dirname "$0")"
set -a; . ../../../tpu.env; set +a
PORT=8092                     # off the rig's serving port, so a live server is not disturbed
mkdir -p results

serve_and_compare() {  # label "VAR=val ..." bin gguf ctx idx extra-args...
  local label=$1 envs=$2 bin=$3 gguf=$4 ctx=$5 idx=$6; shift 6
  # shellcheck disable=SC2086  # envs is a list of VAR=value words
  env $envs "$bin" -m "$gguf" --host 127.0.0.1 --port $PORT --embeddings --pooling "$POOLING" \
    -c "$ctx" -b "$ctx" -ub "$ctx" --parallel 1 -t "$THREADS" "$@" > "results/server-$label.log" 2>&1 &
  local pid=$!
  local up=0
  for _ in $(seq 180); do
    curl -sf localhost:$PORT/health >/dev/null && { up=1; break; }
    kill -0 $pid 2>/dev/null || break
    sleep 1
  done
  if [ $up = 1 ]; then
    IDX=$idx python3 cmp.py "$label" $PORT > "results/cmp-$label.txt" 2>&1
  else
    { echo "== $label"; echo "server did not come up; tail of its log:"; tail -15 "results/server-$label.log"; } > "results/cmp-$label.txt"
  fi
  cat "results/cmp-$label.txt"
  python3 -c "import glob,os;d=os.path.dirname(sorted(glob.glob('/sys/class/drm/card*/device/mem_info_vram_used'))[0]);v=[int(open(os.path.join(d,f)).read()) for f in ('mem_info_vram_used','mem_info_gtt_used')];print(f'gpu-mem at end of $label: VRAM {v[0]/2**20:.0f} MiB  GTT {v[1]/2**20:.0f} MiB')" | tee -a "results/cmp-$label.txt"
  kill $pid 2>/dev/null; wait $pid 2>/dev/null
  mv -f "$label.npy" results/ 2>/dev/null
  true
}

VK=$LLAMA_SERVER_BIN
HIP=$LLAMA_SERVER_HIP_BIN
F32=$MODEL_PATH
BF16=$MODEL_PATH_BF16
ALL=0,1,2,3,4,5,6,7,8
SHORT=0,1,2,3,4,6,7,8         # everything but the 6,898-token text: fits -c 2048 without flash attention
OV="HSA_OVERRIDE_GFX_VERSION=$ROCM_GFX_OVERRIDE"
# GGML_CUDA_ENABLE_UNIFIED_MEMORY=1 makes ggml allocate with hipMallocManaged, so buffers can
# live in system RAM as well as the 2 GiB carve-out.
UMA="$OV GGML_CUDA_ENABLE_UNIFIED_MEMORY=1"

for arm in ${ARMS:-f32-vk f32-hip f32-hip-uma bf16-hip f32-hip-short-fa1 f32-hip-short-fa0}; do
  case $arm in
    f32-vk)            serve_and_compare $arm ""     "$VK"  "$F32"  8192 $ALL   -ngl 99 -fa on ;;
    f32-hip)           serve_and_compare $arm "$OV"  "$HIP" "$F32"  8192 $ALL   -ngl 99 -fa on ;;
    f32-hip-uma)       serve_and_compare $arm "$UMA" "$HIP" "$F32"  8192 $ALL   -ngl 99 -fa on ;;
    bf16-hip)          serve_and_compare $arm "$OV"  "$HIP" "$BF16" 8192 $ALL   -ngl 99 -fa on ;;
    # Vulkan cannot do this (REPORT.md of 2026-12-01: out of GPU memory at -fa off -c 8192).
    f32-hip-fa0)       serve_and_compare $arm "$OV"  "$HIP" "$F32"  8192 $ALL   -ngl 99 -fa off ;;
    f32-hip-short-fa1) serve_and_compare $arm "$OV"  "$HIP" "$F32"  2048 $SHORT -ngl 99 -fa on ;;
    f32-hip-short-fa0) serve_and_compare $arm "$OV"  "$HIP" "$F32"  2048 $SHORT -ngl 99 -fa off ;;
    *) echo "unknown arm $arm"; exit 1 ;;
  esac
done
