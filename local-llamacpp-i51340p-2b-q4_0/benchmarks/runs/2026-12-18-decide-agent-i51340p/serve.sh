#!/bin/bash
# ./serve.sh igpu|cpu LOG [extra llama-server args]   Gemma 4 E2B exact Q4_0 on the i5-1340P, port 8080.
# Flash attention off on the Iris Xe: it was slower here, and gave wrong embeddings in the 2026-12-06 run.
M=$HOME/models/gemma-4-E2B-it-qat-q4_0-exact-v2/gemma-4-E2B-it-q4_0-exact.gguf
B=$HOME/llama.cpp-7182ef7; W=$1; L=$2; shift 2
pkill -x llama-server; while pgrep -x llama-server >/dev/null; do sleep 1; done
if [ "$W" = igpu ]; then A="$B/build-vulkan/bin/llama-server -ngl 99 -fa off -t 4"; else A="$B/build-cpu/bin/llama-server -fa on -t 8"; fi
setsid $A -m "$M" --host 127.0.0.1 --port 8080 -c "${CTX:-16384}" --parallel 1 --reasoning off --jinja --metrics "$@" > "$L" 2>&1 < /dev/null &
for _ in $(seq 120); do curl -sf localhost:8080/health >/dev/null && exit 0; sleep 1; done; exit 1
