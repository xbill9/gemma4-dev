#!/bin/bash
# Everything the parity run needs on this host, then the run, logged to prep.log:
# the CPU-only llama-server, both GGUF
# conversions with the serving commit's converter, file and tensor hashes, the
# sentence-transformers fp32 reference, the server's footprint, then run.sh.
set -u
cd "$(dirname "$0")"; HERE=$PWD; RIG=$(cd ../../.. && pwd)
set -a; . "$RIG/tpu.env"; set +a
log() { echo "$(date -Is) $*" | tee -a "$HERE/prep.log"; }
log "governor $(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor) platform_profile $(cat /sys/firmware/acpi/platform_profile)"
cmake --build "$LLAMA_CPP_DIR/build-cpu" --config Release -j4 --target llama-server >> prep.log 2>&1; log "build-cpu llama-server rc=$?"
[ -s "$MODEL_PATH" ] && [ -s "$MODEL_PATH_BF16" ] || (cd "$RIG" && make gguf >> "$HERE/prep.log" 2>&1); log "gguf rc=$?"
(cd "$RIG" && make verify 2>&1) | tee -a prep.log
PYTHONPATH=$LLAMA_CPP_DIR/gguf-py python3 tensor_sha.py "$MODEL_PATH" "$MODEL_PATH_BF16" 2>&1 | tee tensor-sha.txt | tee -a prep.log
log "expected tensor sha f32 $MODEL_TENSOR_SHA256 bf16 $MODEL_TENSOR_SHA256_BF16"
[ -s ref.npy ] || HF_HUB_OFFLINE=1 python3 ref.py "$MODEL_SNAPSHOT_DIR" 2>&1 | tee ref.txt | tee -a prep.log
log "ref rc=$?"
# The served setting's footprint: memory available before and while serving one long input.
(cd "$RIG" && setsid make -s serve > "$HERE/serve.log" 2>&1 < /dev/null &)
for _ in $(seq 120); do curl -sf "$ENDPOINT/health" >/dev/null && break; sleep 1; done
log "serving memavail=$(awk '/MemAvailable/{print int($2/1024)}' /proc/meminfo)MiB $(cd "$RIG" && make -s embed)"
pkill -f -- "--port $PORT" ; sleep 3
log "parity run start"
./run.sh > run.out 2>&1; log "parity run rc=$?"
