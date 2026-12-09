#!/bin/bash
# E4B + EmbeddingGemma 2 on one RTX 3050 OEM: card sharing (share.py), then E4B whole-document and retrieval
# answers (rag.py). Resumable (rag.py skips finished rows); commits and pushes at the end.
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
  python3 $HERE/share.py $HERE > $HERE/share.out 2>&1; state "END share.py rc=$?"
  commit_run "3050oem E4B + EmbeddingGemma 2: card sharing"
fi
RAG_NO_EMBED=1 RAG_OUT=rag-noembed.jsonl RAG_DEPTHS='[16384]' python3 $HERE/rag.py $HERE full-16384 >> $HERE/rag.out 2>&1
state "END rag no-embedder rc=$? $(wc -l < $HERE/rag-noembed.jsonl) rows"
SETTINGS="full-16384 full-32768 full-64000 full-98304 full-126976 e768s-8 e768s-16 e768s-32 bm25s-8 bm25s-16 bm25s-32"
state "rag settings: $SETTINGS"
python3 $HERE/rag.py $HERE $SETTINGS >> $HERE/rag.out 2>&1
state "END rag rc=$? $(wc -l < $HERE/rag.jsonl) rows"
pkill -x llama-server; state "DONE"; commit_run "3050oem E4B + EmbeddingGemma 2 RAG: done"
