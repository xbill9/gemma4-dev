#!/usr/bin/env bash
# smoke.sh <label> <outdir> <server-bin> [extra server args...]
# Starts llama-server, sends two greedy 256-token prompts with the prompt cache off,
# prints tok/s, peak RSS, the first 160 characters of each reply, then stops it.
set -u
label=$1; out=$2; bin=$3; shift 3
M=/home/xbill/models/gemma-4-E2B-it-qat-q4_0-exact-v2/gemma-4-E2B-it-q4_0-exact.gguf
mkdir -p "$out"
"$bin" -m "$M" --host 127.0.0.1 --port 8080 -ngl 99 -c 8192 -t 4 --parallel 1 \
  --cache-ram 512 --reasoning off "$@" > "$out/server-$label.log" 2>&1 &
P=$!
for _ in $(seq 900); do
  curl -fs localhost:8080/health >/dev/null && break
  kill -0 $P 2>/dev/null || { echo "$label: server exited during load"; tail -5 "$out/server-$label.log"; exit 1; }
  sleep 1
done
for p in "Write a Python function that returns the n-th Fibonacci number, with a docstring." \
         "Tell a short story about a lighthouse keeper."; do
  curl -fsS --max-time 600 localhost:8080/v1/chat/completions -H 'Content-Type: application/json' \
    -d "{\"messages\":[{\"role\":\"user\",\"content\":\"$p\"}],\"max_tokens\":256,\"temperature\":0,\"cache_prompt\":false}" \
    | tee -a "$out/replies-$label.jsonl" \
    | python3 -c "import json,sys;r=json.load(sys.stdin);t=r['timings'];print('$label', round(t['predicted_per_second'],2),'tok/s', t['predicted_n'],'tok, prompt', round(t['prompt_per_second'],1),'t/s'); print('  ', r['choices'][0]['message']['content'][:160].replace(chr(10),' '))"
  echo >> "$out/replies-$label.jsonl"
done
echo "$label rss_kib $(ps -o rss= -p $P)"
kill $P; wait $P 2>/dev/null
