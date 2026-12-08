#!/bin/bash
# Wait for whisper.py, then the main run. nohup bash chain.sh > driver.log 2>&1 &
cd "$(dirname "$0")"
# whisper.py ran first, by hand
echo "$(date '+%F %T') whisper done: $(wc -l < whisper.jsonl) rows"
python3 run.py .
echo "$(date '+%F %T') run DONE"
