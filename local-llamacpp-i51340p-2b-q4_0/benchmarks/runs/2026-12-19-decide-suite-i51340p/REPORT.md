# E2B decision formats on public data, and the 3050's decision adapter, on the i5-1340P Iris Xe

2026-12-19, host `pika`, server and model as in `../2026-12-18-decide-agent-i51340p`. `./chain.sh`, then `summary.py`.

- 499 records of the 3,880-record Nimble suite (seed 1, at most 6,000 characters), plain E2B. *write* = JSON
  generated under a schema, *read* = value probabilities inside that JSON, *labels* = one A/B/C label.
- *read* needs options of several tokens handled: `decide.py` walks the option's tokens (before 2026-12-19 it compared
  only whole single-token options; the 48 tickets have only those and their answers are unchanged).
- *letters* = the tickets with the prompt of `2026-12-18-decision-lora-e2b-3050oem`, plain and with its adapter
  (sha256 `3dfa5b6c...`), read on the iGPU. On the 3050 the same reads gave 30/48 plain and 31/48 with the adapter.

```
suite records 499 unique 495 errors 0
suite write: right 324 of 499 = 64.9%
suite read: right 319 of 499 = 63.9%
suite labels: right 339 of 499 = 67.9%
suite read same answer as write 478 of 499
suite only read right 6, only write right 11, McNemar p 0.332
suite only labels right 62, only write right 47, McNemar p 0.18
suite only labels right 65, only read right 45, McNemar p 0.0696
suite read confidence 0-0.7: right 59 of 129 = 46%
suite read confidence 0.7-0.9: right 74 of 131 = 56%
suite read confidence 0.9-0.99: right 136 of 186 = 73%
suite read confidence 0.99-1: right 50 of 53 = 94%
suite read ECE 0.186
suite labels confidence 0-0.7: right 46 of 109 = 42%
suite labels confidence 0.7-0.9: right 54 of 100 = 54%
suite labels confidence 0.9-0.99: right 128 of 165 = 78%
suite labels confidence 0.99-1: right 111 of 125 = 89%
suite labels ECE 0.180
suite type choice: n 250 write 161 read 159 labels 176
suite type noul: n 161 write 117 read 112 labels 120
suite type score: n 88 write 46 read 48 labels 43
suite sub aegis2: n 24 write 18 read 14 labels 17
suite sub boolq: n 23 write 14 read 14 labels 19
suite sub civil_comments: n 38 write 37 read 36 labels 33
suite sub helpsteer2: n 26 write 13 read 13 labels 12
suite sub massive-de-DE: n 48 write 30 read 30 labels 39
suite sub massive-en-US: n 38 write 27 read 27 labels 28
suite sub multinli: n 43 write 31 read 29 labels 28
suite sub paws: n 28 write 12 read 12 labels 18
suite sub pubmedqa: n 41 write 18 read 19 labels 25
suite sub squad2: n 48 write 36 read 36 labels 33
suite sub summeval-consistency: n 29 write 19 read 19 labels 20
suite sub summeval-relevance: n 33 write 14 read 16 labels 11
suite sub vitaminc-dev: n 80 write 55 read 54 labels 56
letters base: all three 31/48, answers 124/144, {'dept': 41, 'wants_refund': 47, 'urgency': 36}, median s per ticket 1.32, conf>=0.7 123/141, conf<0.7 1/3
letters lora: all three 30/48, answers 124/144, {'dept': 43, 'wants_refund': 46, 'urgency': 35}, median s per ticket 2.19, conf>=0.7 110/116, conf<0.7 14/28
```

Tickets with the current code against 2026-12-18:

| run | dept | refund | urgency | all three | answers right | median s | same as write | conf>=0.7 right | conf<0.7 right | conf AUC | all-three vs write: only it / only ref, p |
|---|---|---|---|---|---|---|---|---|---|---|---|
| write | 41/48 | 48/48 | 37/48 | 33/48 | 126/144 | 2.452 | 144/144 | – | – | – | 0 / 0, p=1.00 |
| read 12-18 | 41/48 | 48/48 | 37/48 | 33/48 | 126/144 | 0.515 | 144/144 | 123/139 | 3/5 | 0.877 | 0 / 0, p=1.00 |
| read now | 41/48 | 48/48 | 37/48 | 33/48 | 126/144 | 0.574 | 144/144 | 123/139 | 3/5 | 0.877 | 0 / 0, p=1.00 |
| cpu read now | 41/48 | 48/48 | 37/48 | 33/48 | 126/144 | 0.926 | 144/144 | 124/140 | 2/4 | 0.883 | 0 / 0, p=1.00 |
