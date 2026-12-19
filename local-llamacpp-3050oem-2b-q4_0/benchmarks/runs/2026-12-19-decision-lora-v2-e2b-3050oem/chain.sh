#!/bin/bash
# Train on the QAT base, convert, then score plain E2B (no adapter) and the adapter on llama-server, same flags.
# Commits and pushes at the end. usage: chain.sh [train flags]
cd "$(dirname "$0")"
W=~/decision-lora; B=/android/qlora/models/e2b-qat-unquantized
G=~/models/gemma-4-E2B-it-qat-q4_0-exact-v2/gemma-4-E2B-it-q4_0-exact.gguf
log() { echo "$(date '+%F %T') $*" >> driver.log; }
log "train start: $*"
python3 -u train_decision.py $B $W/v2/train.jsonl $W/v2/adapter "$@" > train.log 2>&1 || { log "train failed"; exit 1; }
cp $W/v2/adapter/train-log.jsonl .
log "train done"
python3 ~/llama.cpp/convert_lora_to_gguf.py $W/v2/adapter --base $B --outfile $W/v2/lora.gguf --outtype f16 > convert.log 2>&1 || { log "convert failed"; exit 1; }
sha256sum $W/v2/lora.gguf $W/v2/adapter/adapter_model.safetensors $G > sha256.txt
for arm in base lora; do  # base was read before training; reruns skip ids already read
  x=(); [ $arm = lora ] && x=(--lora $W/v2/lora.gguf)
  ~/llama.cpp/build/bin/llama-server -m $G --host 127.0.0.1 --port 8093 -ngl 99 -c 16384 -fa 1 -t 6 --parallel 1 "${x[@]}" > server-$arm.log 2>&1 &
  p=$!
  for i in $(seq 120); do curl -sf 127.0.0.1:8093/health > /dev/null && break; sleep 1; done
  log "server $arm up: $(nvidia-smi --query-gpu=memory.used --format=csv,noheader)"
  python3 -u read_letters.py http://127.0.0.1:8093 $arm >> driver.log 2>&1 || log "reads $arm failed"
  kill $p; wait $p 2>/dev/null
done
python3 analyze.py > analysis.txt 2>&1 || log "analysis failed"
log "chain done"
cd ~/gemma4-dev && git add local-llamacpp-3050oem-2b-q4_0/benchmarks/runs/2026-12-19-decision-lora-v2-e2b-3050oem && git commit -qm "second decision LoRA on E2B: training log, readouts and analysis (auto-commit at run end)

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>" && git pull -q --rebase --no-autostash && git push -q
cd ~/gemma4-dev/local-llamacpp-3050oem-2b-q4_0/benchmarks/runs/2026-12-19-decision-lora-v2-e2b-3050oem && log "pushed $(git log -1 --format=%h)"
