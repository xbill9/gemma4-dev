#!/bin/bash
# On yogagpu: the QAT-base adapter (from Hugging Face) and plain E2B, 500 test tasks each, through ADK on the
# GTX 1650 Ti. Commits and pushes the run when both arms end.
cd "$(dirname "$0")"
export CTX=131072
export COOL_C=50   # the laptop card idles at 41-46 C; each server start waits until it is at or below this
A=$HOME/models/qlora/gemma-4-E2B-it-agent-lora-qat-f16.gguf
LORA=$A python3 -u adk_agent.py . e2b-lora-qat-1650ti 0 50 >> driver.log 2>&1
python3 -u adk_agent.py . e2b-1650ti 0 50 >> driver.log 2>&1
pkill -x llama-server
echo "$(date '+%F %T') chain done" >> driver.log
cd ~/gemma4-dev && git add local-llamacpp-1650ti-2b-q4_0/benchmarks/runs/2026-12-14-qlora-agent-1650ti \
  && git commit -q -m "qlora agent on the 1650 Ti: adapter and plain E2B, 500 ADK tasks each (auto-commit at run end)" \
  && git pull -q --rebase --no-autostash && git push -q && echo "pushed $(git log --oneline -1)" >> local-llamacpp-1650ti-2b-q4_0/benchmarks/runs/2026-12-14-qlora-agent-1650ti/driver.log
