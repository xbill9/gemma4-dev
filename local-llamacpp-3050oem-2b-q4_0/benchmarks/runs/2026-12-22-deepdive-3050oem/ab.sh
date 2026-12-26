#!/bin/bash
# Stock 615.78.08 against nvdriver, same boot and kernel, order stock rs stock rs.
#   bash ab.sh            writes ab/<n>-<driver>/
# Per arm: link state, lat2 x3, llama-bench tg128/pp512 and checks of 1-8 tokens, four serving arms
# (plain, plain + GPU token picking, drafter 2, drafter 2 + GPU token picking) via bs.py, clocks at 1 Hz;
# the first arm of each driver also takes nsys traces of plain decode and of one drafter request.
set -u
R=$(cd "$(dirname "$0")" && pwd); RIG=$R/../../..
. <(grep -E '^(MODEL_PATH|OVERRIDE_TENSORS|SPEC_DRAFT_MODEL|LLAMA_SERVER_BIN)=' $RIG/tpu.env)
BENCH=$(dirname $LLAMA_SERVER_BIN)/llama-bench
NSYS=/usr/local/cuda/bin/nsys
DRAFT="-md $SPEC_DRAFT_MODEL --spec-type draft-mtp --spec-draft-n-max 2 -ngld 99"
cool() { local t; while t=$(nvidia-smi --query-gpu=temperature.gpu --format=csv,noheader) && [ "$t" -gt 40 ]; do sleep 5; done; }
serve() {  # name extra...
  local name=$1; shift
  cool
  $LLAMA_SERVER_BIN -m $MODEL_PATH --host 127.0.0.1 --port 8099 -ngl 99 -c 8192 -fa 1 --parallel 1 --reasoning off -ot "$OVERRIDE_TENSORS" "$@" > $O/server-$name.log 2>&1 & local P=$!
  for i in $(seq 120); do curl -sf 127.0.0.1:8099/health >/dev/null && break; sleep 1; done
  python3 $R/bs.py $name >> $O/serve.jsonl
  kill $P; wait $P 2>/dev/null
}
n=0
for drv in stock rs stock rs; do
  n=$((n+1)); [ $n -lt ${START:-1} ] && continue; O=$R/ab/$n-$drv; rm -rf $O; mkdir -p $O
  sudo bash $R/switch.sh $drv > $O/switch.txt 2>&1 || { echo "switch to $drv failed"; cat $O/switch.txt; exit 1; }
  if [ $drv = rs ]; then export PATH=$HOME/nvidia-run/580.178.04:/usr/bin:/bin:/usr/sbin:/sbin LD_LIBRARY_PATH=$HOME/nvidia-run/580lib; else export PATH=/usr/bin:/bin:/usr/sbin:/sbin; unset LD_LIBRARY_PATH; fi
  { nvidia-smi --query-gpu=driver_version,pstate,clocks.mem,clocks.sm,pcie.link.gen.current,pcie.link.width.current --format=csv; sudo lspci -vv -s 01:00.0 | grep -E 'LnkSta:'; } > $O/env.txt 2>&1
  nvidia-smi --query-gpu=timestamp,pstate,clocks.sm,clocks.mem,power.draw,temperature.gpu,pcie.link.width.current --format=csv -l 1 > $O/clocks.csv 2>&1 & MON=$!
  cool; for i in 1 2 3; do $R/lat2; done > $O/lat2.jsonl 2>&1
  cool; $BENCH -m $MODEL_PATH -ngl 99 -fa on -ot "$OVERRIDE_TENSORS" -p 512 -n 128 -r 5 -o json > $O/bench.json 2>$O/bench.log
  cool; $BENCH -m $MODEL_PATH -ngl 99 -fa on -ot "$OVERRIDE_TENSORS" -p 1,2,3,4,5,8 -n 0 -d 256 -r 10 -o json > $O/verify.json 2>$O/verify.log
  serve plain
  serve plain-bs -bs
  serve draft $DRAFT
  serve draft-bs -bs $DRAFT
  if [ $n -le 2 ]; then
    cool; (cd $O && $NSYS profile -t cuda --cuda-graph-trace=node -o tg --force-overwrite true $BENCH -m $MODEL_PATH -ngl 99 -fa on -ot "$OVERRIDE_TENSORS" -p 0 -n 64 -r 1 > /dev/null 2>&1)
    cool; (cd $O && $NSYS profile -t cuda --cuda-graph-trace=node -o spec --force-overwrite true $LLAMA_SERVER_BIN -m $MODEL_PATH --host 127.0.0.1 --port 8099 -ngl 99 -c 8192 -fa 1 --parallel 1 --reasoning off -ot "$OVERRIDE_TENSORS" $DRAFT > spec-server.log 2>&1 &)
    for i in $(seq 120); do curl -sf 127.0.0.1:8099/health >/dev/null && break; sleep 1; done
    curl -s 127.0.0.1:8099/v1/chat/completions -H 'Content-Type: application/json' -d '{"messages":[{"role":"user","content":"Hello"}],"max_tokens":8}' > /dev/null
    curl -s 127.0.0.1:8099/v1/chat/completions -H 'Content-Type: application/json' -d '{"messages":[{"role":"user","content":"Explain how a refrigerator works to a ten-year-old."}],"max_tokens":256,"temperature":0,"cache_prompt":false}' > $O/spec-reply.json
    pkill -INT -f 'llama-server.*8099'; sleep 40
  fi
  kill $MON
  sudo dmesg | grep -iwE 'xid|fault' > $O/dmesg-errors.txt
  echo "arm $n $drv done $(date +%T)"
done
