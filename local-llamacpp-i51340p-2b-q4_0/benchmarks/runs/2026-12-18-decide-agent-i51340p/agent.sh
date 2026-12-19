#!/bin/bash
# 20 agent tasks (seeds 0-1): adapter and plain E2B on the iGPU, then the adapter on the CPU for comparison;
# and the tickets with the adapter off and on, from the same server.
cd "$(dirname "$0")"; D=$PWD
A="--lora $HOME/models/qlora/gemma-4-E2B-it-agent-lora-qat-f16.gguf --lora-init-without-apply --swa-full --cache-ram 0"
(while true; do echo "$(date +%T) $(awk '/MemAvailable/{print int($2/1024)}' /proc/meminfo)"; sleep 1; done) > mem-agent.txt & M=$!
CTX=16384 ./serve.sh igpu server-agent-igpu.log $A || exit 1
python3 -u adk_agent.py . e2b-lora-igpu 0 2 1 >> driver.log 2>&1
for s in 0 1; do (cd ~/decisions-api && GEMMA_LORA=$s GEMMA_WHERE="i5-1340P igpu, one server with the agent adapter loaded, scale $s" python3 bench.py --backends gemma_jp_qf | grep rows: | sed "s/^/igpu-lora$s gemma_jp_qf /") >> tickets-runs.txt; done
python3 -u adk_agent.py . e2b-igpu 0 2 0 >> driver.log 2>&1
CTX=16384 ./serve.sh cpu server-agent-cpu.log $A || exit 1
python3 -u adk_agent.py . e2b-lora-cpu 0 2 1 >> driver.log 2>&1
kill $M
# the one ticket arm still missing on the CPU
./tickets2.sh cpu gemma
pkill -x llama-server; echo "$(date +%T) chain done" >> driver.log
