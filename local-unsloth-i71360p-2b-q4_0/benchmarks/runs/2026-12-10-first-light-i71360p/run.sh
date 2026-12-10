#!/bin/bash
# Three passes of a 4/8/12/16-thread sweep at 64 tokens on the code prompt (order
# rotated per pass), the thread count with the best median decode speed, then
# three passes of both prompts at 256 tokens at that count. Greedy, thinking off,
# one process per cell. Unsloth prints banners on stdout: keep only JSON lines.
set -u
cd "$(dirname "$0")"
RIG=../../..
run() { python3 $RIG/first_light.py "$@" 2>>stderr.log | grep '^{'; }
for order in "4 8 12 16" "16 12 8 4" "8 16 4 12"; do
  for t in $order; do run --threads $t --max-new 64 --prompt code | tee -a threads.jsonl; done
done
python3 - <<'PY' > best-threads.txt
import json, statistics as s, collections
d = collections.defaultdict(list)
for l in open("threads.jsonl"):
    r = json.loads(l); d[r["threads"]].append(r["decode_tok_s"])
print(max(d, key=lambda t: s.median(d[t])))
PY
BEST=$(cat best-threads.txt)
for p in 1 2 3; do run --threads "$BEST" --max-new 256 --prompt both | tee -a results.jsonl; done
