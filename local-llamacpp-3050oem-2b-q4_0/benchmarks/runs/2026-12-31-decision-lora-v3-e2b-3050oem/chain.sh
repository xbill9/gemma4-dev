#!/bin/bash
# Third decision LoRA. 1) read the suite with the second run's step 500/1000/1500 checkpoints and plain E2B on today's
# driver; 2) pick the step with the most unseen-dataset answers right (ckpt.py); 3) train on the same data with half
# the learning rate (1e-4) for that many steps (cosine over the shorter run); 4) score base and adapter, analyse, push.
cd "$(dirname "$0")"
W=~/decision-lora; B=/android/qlora/models/e2b-qat-unquantized
G=~/models/gemma-4-E2B-it-qat-q4_0-exact-v2/gemma-4-E2B-it-q4_0-exact.gguf
log() { echo "$(date '+%F %T') $*" >> driver.log; }
serve() {  # serve ARM [lora.gguf]; then read sets
  local arm=$1 g=$2; shift 2; x=(); [ -n "$g" ] && x=(--lora $g)
  ~/llama.cpp/build/bin/llama-server -m $G --host 127.0.0.1 --port 8093 -ngl 99 -c 16384 -fa 1 -t 6 --parallel 1 "${x[@]}" > server-$arm.log 2>&1 &
  local p=$!
  for i in $(seq 120); do curl -sf 127.0.0.1:8093/health > /dev/null && break; sleep 1; done
  log "server $arm up: $(nvidia-smi --query-gpu=memory.used --format=csv,noheader)"
  python3 -u read_letters.py http://127.0.0.1:8093 $arm --set "$@" >> driver.log 2>&1 || log "reads $arm failed"
  kill $p; wait $p 2>/dev/null
}
log "start; driver $(nvidia-smi --query-gpu=driver_version --format=csv,noheader); llama.cpp $(git -C ~/llama.cpp log -1 --format=%h)"
serve base "" calib suite open tickets
for s in 500 1000 1500; do
  python3 ~/llama.cpp/convert_lora_to_gguf.py $W/v2/adapter/step-$s --base $B --outfile $W/v2/ck$s.gguf --outtype f16 > convert-ck$s.log 2>&1 || { log "convert ck$s failed"; exit 1; }
  serve ck$s $W/v2/ck$s.gguf suite
done
python3 ckpt.py > checkpoints.txt 2>&1 || { log "ckpt failed"; exit 1; }
S=$(awk '/^chosen/{print $2}' checkpoints.txt); log "chosen step $S"
mkdir -p $W/v3
log "train start: --lr 1e-4 --max-steps $S"
python3 -u train_decision.py $B $W/v2/train.jsonl $W/v3/adapter --lr 1e-4 --max-steps $S > train.log 2>&1 || { log "train failed"; exit 1; }
cp $W/v3/adapter/train-log.jsonl .
log "train done"
python3 ~/llama.cpp/convert_lora_to_gguf.py $W/v3/adapter --base $B --outfile $W/v3/lora.gguf --outtype f16 > convert.log 2>&1 || { log "convert failed"; exit 1; }
sha256sum $W/v2/train.jsonl $W/v2/calib.jsonl $W/v3/lora.gguf $W/v3/adapter/adapter_model.safetensors $G > sha256.txt
serve lora $W/v3/lora.gguf calib suite open tickets
python3 analyze.py > analysis.txt 2>&1 || log "analysis failed"
log "chain done"
cd ~/gemma4-dev && git add local-llamacpp-3050oem-2b-q4_0/benchmarks/runs/2026-12-31-decision-lora-v3-e2b-3050oem && git commit -qm "third decision LoRA on E2B: checkpoint reads, training log, readouts and analysis (auto-commit at run end)

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>" && git pull -q --rebase --no-autostash && git push -q
cd ~/gemma4-dev/local-llamacpp-3050oem-2b-q4_0/benchmarks/runs/2026-12-31-decision-lora-v3-e2b-3050oem && log "pushed $(git log -1 --format=%h)"
