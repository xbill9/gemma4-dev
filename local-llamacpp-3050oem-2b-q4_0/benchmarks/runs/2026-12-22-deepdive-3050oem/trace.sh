#!/bin/bash
# nsys traces of plain decode (llama-bench tg64) and one drafter request, per driver, into ab/<n>-<drv>/.
#   bash trace.sh ARMDIR stock|rs
set -u
R=$(cd "$(dirname "$0")" && pwd); RIG=$R/../../..; O=$1; drv=$2
. <(grep -E '^(MODEL_PATH|OVERRIDE_TENSORS|SPEC_DRAFT_MODEL|LLAMA_SERVER_BIN)=' $RIG/tpu.env)
BENCH=$(dirname $LLAMA_SERVER_BIN)/llama-bench; NSYS=/usr/local/cuda/bin/nsys
sudo bash $R/switch.sh $drv > $O/trace-switch.txt 2>&1 || exit 1
if [ $drv = rs ]; then export PATH=$HOME/nvidia-run/580.178.04:/usr/bin:/bin:/usr/sbin:/sbin LD_LIBRARY_PATH=$HOME/nvidia-run/580lib; else export PATH=/usr/bin:/bin:/usr/sbin:/sbin; unset LD_LIBRARY_PATH; fi
cd $O
$NSYS profile -t cuda --cuda-graph-trace=node -o tg --force-overwrite true $BENCH -m $MODEL_PATH -ngl 99 -fa on -ot "$OVERRIDE_TENSORS" -p 0 -n 64 -r 1 > trace-tg.log 2>&1
$NSYS profile -t cuda --cuda-graph-trace=node -o spec --force-overwrite true $LLAMA_SERVER_BIN -m $MODEL_PATH --host 127.0.0.1 --port 8099 -ngl 99 -c 8192 -fa 1 --parallel 1 --reasoning off -ot "$OVERRIDE_TENSORS" -md $SPEC_DRAFT_MODEL --spec-type draft-mtp --spec-draft-n-max 2 -ngld 99 > spec-server.log 2>&1 &
for i in $(seq 120); do curl -sf 127.0.0.1:8099/health >/dev/null && break; sleep 1; done
curl -s 127.0.0.1:8099/v1/chat/completions -H 'Content-Type: application/json' -d '{"messages":[{"role":"user","content":"Hello"}],"max_tokens":8}' > /dev/null
curl -s 127.0.0.1:8099/v1/chat/completions -H 'Content-Type: application/json' -d '{"messages":[{"role":"user","content":"Explain how a refrigerator works to a ten-year-old."}],"max_tokens":256,"temperature":0,"cache_prompt":false}' > spec-reply.json
pkill -INT -f 'llama-server.*8099'; wait
ls -la tg.nsys-rep spec.nsys-rep
