#!/bin/bash
# Runs after ../2026-12-01-rag-e2b-3050oem finishes: card-sharing test (share.py), then the embed2 rig's
# reference check (parity.py), then commit and push.
set -u
HERE=$(cd "$(dirname "$0")" && pwd); ROOT=/home/xbill/gemma4-dev; REL=${HERE#$ROOT/}
RAG=$ROOT/local-llamacpp-3050oem-2b-q4_0/benchmarks/runs/2026-12-01-rag-e2b-3050oem
FL=$ROOT/local-llamacpp-3050oem-embed2/benchmarks/runs/2026-12-01-first-light-3050oem
STREF=/tmp/claude-1000/-home-xbill-gemma4-dev/3f365569-18a8-41d4-ab6f-5de1201a0ed4/scratchpad/stref
state() { echo "$(date '+%F %T') $(nvidia-smi --query-gpu=temperature.gpu,clocks.sm --format=csv,noheader) $*" | tee -a $HERE/driver.log; }
until grep -q " DONE$" $RAG/driver.log; do sleep 30; done; sleep 20
state "BEGIN share.py llama.cpp $(/home/xbill/llama.cpp/build/bin/llama-server --version 2>&1 | grep -o 'commit [0-9a-f]*')"
python3 $HERE/share.py $HERE > $HERE/share.out 2>&1; state "END share.py rc=$?"
cd /home/xbill/models/embed2 && sha256sum embeddinggemma-2-bf16.gguf > $FL/gguf.sha256
/home/xbill/llama.cpp/build/bin/llama-server -m /home/xbill/models/embed2/embeddinggemma-2-bf16.gguf --embeddings \
  --pooling mean -ngl 99 -c 8192 -b 8192 -ub 8192 --parallel 1 --port 8081 --host 127.0.0.1 > $FL/server.log 2>&1 &
for i in $(seq 120); do curl -sf localhost:8081/health >/dev/null && break; sleep 1; done
nvidia-smi --query-compute-apps=pid,used_memory --format=csv > $FL/memory.txt
PYTHONPATH=$STREF python3 $FL/parity.py /home/xbill/.cache/huggingface/hub/models--google--embeddinggemma-2/snapshots/f9972ac22e696a105c482202646979e33e4b5a1e \
  /usr/share/doc/NVIDIA_GLX-1.0/README.txt 2>&1 | grep -v -i -E "warn|Loading weights" > $FL/parity.txt
PYTHONPATH=$STREF python3 -c "import transformers,torch;print('transformers',transformers.__version__,'torch',torch.__version__)" >> $FL/parity.txt
pkill -x llama-server; state "parity done: $(tail -2 $FL/parity.txt | head -1)"
cd $ROOT && git add "$REL" local-llamacpp-3050oem-embed2 && \
  git -c user.name=xbill -c user.email=xbill9@gmail.com commit -q -m "3050oem: E2B + EmbeddingGemma 2 sharing the card; embed2 rig first light" \
    -m "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>" -- "$REL" local-llamacpp-3050oem-embed2 && \
  { git push -q 2>/dev/null || { git pull --no-rebase -q --no-edit && git push -q; }; } && state "PUSHED" || state "COMMIT/PUSH FAILED"
state "DONE"
