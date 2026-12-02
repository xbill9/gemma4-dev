#!/bin/bash
# Resume served-fresh sessions 42-49 (see driver.log 2026-12-02), then commit.
HERE=$(cd "$(dirname "$0")" && pwd); ROOT=/home/xbill/gemma4-dev; REL=${HERE#$ROOT/}
echo "$(date '+%F %T') START served-fresh resume" >> $HERE/driver.log
python3 $HERE/agent.py $HERE served-fresh >> $HERE/agent.out 2>&1
pkill -x llama-server
echo "$(date '+%F %T') END served-fresh rc=$? $(grep -c '"arm": "served-fresh"' $HERE/tasks.jsonl) trials" >> $HERE/driver.log
cd $ROOT && git add "$REL" && git commit -q -m "1650ti E2B agent: served-fresh sessions 42-49 resumed" -m "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>" -- "$REL" && { git push -q || { git pull --no-rebase -q --no-edit && git push -q; }; }
echo "$(date '+%F %T') DONE resume" >> $HERE/driver.log
