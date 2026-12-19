#!/bin/bash
# 48 tickets on each device, one backend at a time so each gets its own prompt-cache reuse.
cd "$(dirname "$0")"; D=$PWD
for w in igpu cpu; do
  CTX=4096 ./serve.sh $w server-tickets-$w.log --swa-full --cache-ram 0 || exit 1
  for b in gemma_probs gemma_qf gemma; do
    (cd ~/decisions-api && GEMMA_WHERE="i5-1340P $w llama-server, Vulkan/CPU build 7182ef71e, --swa-full" python3 bench.py --backends $b | grep rows: | sed "s/^/$w $b /") >> $D/tickets-runs.txt
    sleep 2
  done
done
pkill -x llama-server; echo done >> tickets-runs.txt
