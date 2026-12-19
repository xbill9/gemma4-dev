# Gemma 4 E2B on the i5-1340P Iris Xe: decisions by probability, and the QLoRA agent

2026-12-18, host `pika` (8 GB, platform profile `performance`), llama.cpp `7182ef71e` (`build-vulkan`, `build-cpu`),
exact Q4_0 E2B, flash attention off on the iGPU, CPU arms `-t 8` with it on (thread count not swept for these tasks).
Tickets and code: `~/decisions-api` (48 tickets, 3 questions; per-ticket rows in its `results/`, paths in
`tickets-runs.txt`). One run per arm.

#### Tickets

| run | dept | refund | urgency | all three | answers right | median s | same as write, original prompt | conf>=0.7 right | conf<0.7 right | conf AUC | all-three vs write, original prompt: only it / only ref, p |
|---|---|---|---|---|---|---|---|---|---|---|---|
| write, original prompt | 43/48 | 46/48 | 39/48 | 36/48 | 128/144 | 3.299 | 144/144 | – | – | – | 0 / 0, p=1.00 |
| read, original prompt | 42/48 | 46/48 | 38/48 | 35/48 | 126/144 | 1.439 | 142/144 | 120/133 | 6/11 | 0.900 | 0 / 1, p=1.00 |
| write, questions first | 41/48 | 48/48 | 37/48 | 33/48 | 126/144 | 2.452 | 132/144 | – | – | – | 0 / 3, p=0.25 |
| read, questions first | 41/48 | 48/48 | 37/48 | 33/48 | 126/144 | 0.515 | 132/144 | 123/139 | 3/5 | 0.877 | 0 / 3, p=0.25 |
| read, A/B/C labels | 40/48 | 42/48 | 30/48 | 25/48 | 112/144 | 0.565 | 116/144 | 95/112 | 17/32 | 0.796 | 2 / 13, p=0.01 |
| adapter off | 41/48 | 48/48 | 37/48 | 33/48 | 126/144 | 0.576 | 132/144 | 123/139 | 3/5 | 0.877 | 0 / 3, p=0.25 |
| adapter on | 42/48 | 47/48 | 38/48 | 33/48 | 127/144 | 1.179 | 133/144 | 124/138 | 3/6 | 0.858 | 0 / 3, p=0.25 |
| CPU write, original | 43/48 | 46/48 | 39/48 | 36/48 | 128/144 | 5.532 | 144/144 | – | – | – | 0 / 0, p=1.00 |
| CPU read, original | 42/48 | 46/48 | 39/48 | 36/48 | 127/144 | 4.255 | 143/144 | 120/132 | 7/12 | 0.885 | 0 / 0, p=1.00 |
| CPU write, questions first | 41/48 | 48/48 | 37/48 | 33/48 | 126/144 | 2.346 | 132/144 | – | – | – | 0 / 3, p=0.25 |
| CPU read, questions first | 41/48 | 48/48 | 37/48 | 33/48 | 126/144 | 0.955 | 132/144 | 124/140 | 2/4 | 0.883 | 0 / 3, p=0.25 |
| CPU read, A/B/C labels | 40/48 | 43/48 | 29/48 | 25/48 | 112/144 | 0.838 | 116/144 | 98/115 | 14/29 | 0.799 | 2 / 13, p=0.01 |

- *write* = schema-constrained JSON. *read* = the same JSON supplied up to each value, one forward pass per value,
  softmax over the allowed values. *questions first* puts the fixed questions ahead of the ticket, so they are cached.
- The A/B/C label format was tried first; the in-JSON read was designed after seeing its score, on the same 48 tickets.
- `--swa-full` is required for the speed: without it llama-server re-read the whole prompt for every question.
- Reference (hosted, 2026-12-16, `decisions-api/README.md`): gemini-decision-1 29/48 all three, 196 ms;
  gemini-decision-2 39/48, 143 ms.
- One machine, one labeller, 48 tickets: gaps of a few tickets are not resolved.

#### iGPU against CPU probabilities (`probs_check.py`, 24 tickets, A/B/C format)

```
igpu-cache median s 0.52 median tokens evaluated 41.5
igpu-nocache median s 3.18 median tokens evaluated 822.5
cpu-cache median s 0.83 median tokens evaluated 41.5
cpu-nocache median s 11.4 median tokens evaluated 822.5
igpu-cache vs igpu-nocache dept: max |dp| 0.000 median 0.000 answers differ 0/24
igpu-cache vs igpu-nocache wants_refund: max |dp| 0.048 median 0.003 answers differ 0/24
igpu-cache vs igpu-nocache urgency: max |dp| 0.035 median 0.009 answers differ 1/24
cpu-cache vs cpu-nocache dept: max |dp| 0.084 median 0.001 answers differ 0/24
cpu-cache vs cpu-nocache wants_refund: max |dp| 0.032 median 0.007 answers differ 0/24
cpu-cache vs cpu-nocache urgency: max |dp| 0.101 median 0.010 answers differ 1/24
igpu-nocache vs cpu-nocache dept: max |dp| 0.065 median 0.001 answers differ 0/24
igpu-nocache vs cpu-nocache wants_refund: max |dp| 0.284 median 0.008 answers differ 1/24
igpu-nocache vs cpu-nocache urgency: max |dp| 0.099 median 0.015 answers differ 1/24
igpu-cache vs cpu-cache dept: max |dp| 0.030 median 0.001 answers differ 0/24
igpu-cache vs cpu-cache wants_refund: max |dp| 0.240 median 0.004 answers differ 1/24
igpu-cache vs cpu-cache urgency: max |dp| 0.078 median 0.013 answers differ 1/24
ticket 1 refund {'igpu-cache': 0.608, 'igpu-nocache': 0.655, 'cpu-cache': 0.368, 'cpu-nocache': 0.371}
```

Picks differ on 2 of 72 answers between devices with the cache on; the largest difference is one near-even ticket.

#### Agent: the 2026-12-12 adapter, 20 tasks (seeds 0-1)

```
e2b-lora-igpu: right 19/20, errors 0, no answer 0, median 32.8 s (min 18.9, max 47.8), total 10.2 min, median calls 7.0, longest prompt 5755
e2b-igpu: right 5/20, errors 0, no answer 8, median 28.7 s (min 9.8, max 154.6), total 15.0 min, median calls 7.0, longest prompt 8470
e2b-lora-cpu: right 19/20, errors 0, no answer 0, median 65.8 s (min 36.2, max 104.7), total 21.0 min, median calls 7.0, longest prompt 5755
iGPU vs CPU, adapter: same answer 20 same tool calls 20 of 20
e2b-lora-igpu (0, 9) pager truth 2245 got 7393 None calls 8
e2b-lora-cpu (0, 9) pager truth 2245 got 7393 None calls 8
MemAvailable MiB: min 1591 median 1708.0
```

- One server holds both: the adapter is loaded with `--lora-init-without-apply` and switched per request.
- The workspaces use kernel-parameters.txt as filler (no NVIDIA README on this host), so scores are not paired with
  the 3050 (480/500) or 1650 Ti (473/500). No drafter here.
- No i915 fence timeouts in the kernel log.

#### Reproduce

`./tickets.sh`, `./tickets2.sh igpu|cpu gemma_jp_qf gemma_jp`, `./agent.sh`, then `agent_summary.py`, and
`decisions-api/compare_local.py` for the ticket table.
