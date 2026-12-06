#!/usr/bin/env bash
# Flash attention on and off at -c 8192 on the Iris Xe, prefixes of the long text. See lengths.py.
set -u
cd "$(dirname "$0")"
set -a; . ../../../tpu.env; set +a
PORT=8092
for arm in fa1 fa0; do
  fa=on; [ $arm = fa0 ] && fa=off
  "$LLAMA_SERVER_BIN" -m "$MODEL_PATH" --host 127.0.0.1 --port $PORT --embeddings --pooling "$POOLING" \
    -c 8192 -b 8192 -ub 8192 --parallel 1 -t "$THREADS" -ngl 99 -fa $fa > "results/server-lengths-$arm.log" 2>&1 &
  pid=$!
  for _ in $(seq 120); do curl -sf localhost:$PORT/health >/dev/null && break; sleep 1; done
  python3 lengths.py $arm $PORT
  kill $pid; wait $pid 2>/dev/null
done
python3 lengths_cmp.py fa1 fa0 | tee results/lengths-fa1-vs-fa0.txt
