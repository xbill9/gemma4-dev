#!/bin/bash
# RAG study, Gemma 4 E2B + EmbeddingGemma 2 on one RTX 3050 OEM (see rag.py). Resumable; commits and pushes at the end.
set -u
HERE=$(cd "$(dirname "$0")" && pwd); ROOT=/home/xbill/gemma4-dev; REL=${HERE#$ROOT/}
state() { echo "$(date '+%F %T') $(nvidia-smi --query-gpu=temperature.gpu,clocks.sm --format=csv,noheader) $*" | tee -a $HERE/driver.log; }
commit_run() {
  ( cd $ROOT && git add "$REL" && \
    git -c user.name=xbill -c user.email=xbill9@gmail.com commit -q -m "$1" \
      -m "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>" -- "$REL" && \
    { git push -q 2>/dev/null || { git pull --no-rebase -q --no-edit && git push -q; }; } ) \
    && state "PUSHED: $(git -C $ROOT log --oneline -1 | cut -c1-80)" || state "COMMIT/PUSH FAILED (left committed locally)"
}
SETTINGS="e768-8 e768-16 e768-32 e128-8 e128-16 e128-32 bm25-8 bm25-16 bm25-32 e768s-8 e768s-16 e768s-32 bm25s-8 bm25s-16 bm25s-32 e768s-32-think full-16384"
state "BEGIN llama.cpp $(/home/xbill/llama.cpp/build/bin/llama-server --version 2>&1 | grep -o 'commit [0-9a-f]*') settings: $SETTINGS"
python3 $HERE/rag.py $HERE $SETTINGS >> $HERE/rag.out 2>&1
state "END rc=$? $(wc -l < $HERE/rag.jsonl) rows"
pkill -x llama-server; state "DONE"; commit_run "3050oem E2B + EmbeddingGemma 2 RAG: done"
