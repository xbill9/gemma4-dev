#!/bin/bash
# ./tickets2.sh igpu|cpu BACKEND...   48 tickets, one backend at a time, on an already chosen device.
cd "$(dirname "$0")"; D=$PWD; w=$1; shift
CTX=4096 ./serve.sh $w server-tickets2-$w.log --swa-full --cache-ram 0 || exit 1
for b in "$@"; do
  (cd ~/decisions-api && GEMMA_WHERE="i5-1340P $w llama-server, Vulkan/CPU build 7182ef71e, --swa-full" python3 bench.py --backends $b | grep rows: | sed "s/^/$w $b /") >> $D/tickets-runs.txt
  sleep 2
done
