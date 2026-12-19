#!/bin/bash
# 500 suite records (seed 1) in three answer formats, plain E2B; the tickets again with the current decide.py;
# then the tickets with the 3050's decision adapter and its own letter prompt, against plain E2B on that prompt.
cd "$(dirname "$0")"; D=$PWD; S=../2026-12-18-decide-agent-i51340p/serve.sh
L=~/gemma4-dev/local-llamacpp-3050oem-2b-q4_0/benchmarks/runs/2026-12-18-decision-lora-e2b-3050oem
F="--swa-full --cache-ram 0"
python3 suite_formats.py suite.jsonl 500 1 6000 || exit 1
for w in igpu cpu; do
  CTX=4096 $S $w $D/server-tickets-$w.log $F || exit 1
  (cd ~/decisions-api && GEMMA_WHERE="i5-1340P $w llama-server 7182ef71e --swa-full" python3 bench.py --backends gemma_jp_qf | grep rows: | sed "s/^/$w gemma_jp_qf /") >> tickets-runs.txt
done
for arm in base lora; do
  x=(); [ $arm = lora ] && x=(--lora $HOME/models/qlora/gemma-4-E2B-it-decision-lora-qat-f16.gguf)
  CTX=4096 $S igpu $D/server-letters-$arm.log $F "${x[@]}" || exit 1
  (cd $L && python3 read_letters.py http://127.0.0.1:8080 $arm --set tickets --out $D)
done
pkill -x llama-server; echo chain done
