#!/bin/bash
# 12B + EmbeddingGemma 2 on one RTX 3050 OEM: fit, sharing and stress (share.py, writes pick.json), then 12B
# answers from retrieved passages at the picked setting (rag.py). Resumable; commits and pushes at the end.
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
state "BEGIN llama.cpp $(/home/xbill/llama.cpp/build/bin/llama-server --version 2>&1 | grep -o 'commit [0-9a-f]*')"
if ! grep -q '"part": "end"' $HERE/share.jsonl 2>/dev/null; then
  python3 $HERE/share.py $HERE > $HERE/share.out 2>&1; rc=$?; state "END share.py rc=$rc pick $(cat $HERE/pick.json 2>/dev/null)"
  commit_run "3050oem 12B + EmbeddingGemma 2: fit, sharing, stress"
  [ -f $HERE/pick.json ] || { state "no pick, stopping"; exit 1; }
fi
SETTINGS="e768s-8 e768s-16 e768s-32 bm25s-8 bm25s-16 bm25s-32"
state "rag settings: $SETTINGS"
python3 $HERE/rag.py $HERE $SETTINGS >> $HERE/rag.out 2>&1
state "END rag rc=$? $(wc -l < $HERE/rag.jsonl) rows"
pkill -x llama-server; state "DONE"; commit_run "3050oem 12B + EmbeddingGemma 2 RAG: done"
