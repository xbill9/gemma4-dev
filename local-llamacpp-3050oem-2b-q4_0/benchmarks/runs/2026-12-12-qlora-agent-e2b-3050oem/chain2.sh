#!/bin/bash
# After chain1: train one adapter per base (1 epoch on the 12B's right, tool-submitted runs, seeds 1000-1149),
# convert each to GGUF, score each on the 500 test tasks (seeds 0-49) through ADK over the exact Q4_0 E2B.
cd "$(dirname "$0")"
until grep -q "chain1 done" driver.log; do sleep 30; done
W=/android/qlora
python3 -c "
import json
r=[json.loads(l) for l in open('tasks.jsonl')]
t=[x for x in r if x['arm']=='12b' and x['session']>=1000 and x['right'] and x.get('via')=='tool']
open('$W/train-12b.jsonl','w').writelines(json.dumps(x)+'\n' for x in t)
print(len(t),'training rows')" >> driver.log 2>&1
for b in qat bf16; do
  base=$W/models/e2b-qat-unquantized; [ $b = bf16 ] && base=$W/models/e2b-bf16
  echo "$(date '+%F %T') train $b" >> driver.log
  python3 -u train_qlora.py $base $W/train-12b.jsonl $W/adapter-$b --epochs 1 > train-$b.log 2>&1 || { echo "train $b failed" >> driver.log; continue; }
  cp $W/adapter-$b/train-log.jsonl train-log-$b.jsonl
  python3 ~/llama.cpp/convert_lora_to_gguf.py $W/adapter-$b --base $base --outfile $W/lora-$b.gguf --outtype f16 > convert-$b.log 2>&1
  sha256sum $W/lora-$b.gguf >> adapter-sha256.txt
  LORA=$W/lora-$b.gguf python3 -u adk_agent.py . e2b-lora-$b 0 50 >> driver.log 2>&1
done
echo "$(date '+%F %T') chain2 done" >> driver.log
