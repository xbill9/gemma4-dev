Runs: `gemini-decision-1` x6; `gemini-decision-2` x6

| | `gemini-decision-1` | `gemini-decision-2` |
|---|---|---|
| dept correct (every run) | 46/48 | 44/48 |
| wants_refund correct (every run) | 47/48 | 48/48 |
| urgency correct (every run) | 31/48 | 42/48 |
| all_three correct (every run) | 29/48 | 39/48 |
| tickets whose answer changed between runs | 0 | 0 |
| median latency, all runs pooled | 196 ms | 143 ms |
| p90 latency, all runs pooled | 268 ms | 183 ms |
| per-run median latency range | 176–230 ms | 128–179 ms |
| input tokens per run | 17,950 | 16,941 |
| errors | 0 | 0 |
| wants_refund confidence > 0.99 | 0/288 (max 0.9900) | 186/288 (max 0.9961) |

Confidence split at 0.7, all runs pooled (correct/n):

| question | `gemini-decision-1` ≥0.7 | `gemini-decision-1` <0.7 | `gemini-decision-2` ≥0.7 | `gemini-decision-2` <0.7 |
|---|---|---|---|---|
| dept | 246/252 | 30/36 | 240/246 | 24/42 |
| wants_refund | 276/276 | 6/12 | 288/288 | 0/0 |
| urgency | 138/138 | 48/150 | 114/114 | 138/174 |

Paired per ticket (majority answer per model), `gemini-decision-1` vs `gemini-decision-2`, exact McNemar:

| question | only A right | only B right | p (two-sided) | tickets only A right | tickets only B right |
|---|---|---|---|---|---|
| dept | 2 | 0 | 0.5 | [44, 46] | [] |
| wants_refund | 0 | 1 | 1 | [] | [42] |
| urgency | 0 | 11 | 0.0009766 | [] | [0, 3, 4, 5, 11, 13, 25, 29, 36, 38, 45] |
| all_three | 1 | 11 | 0.006348 | [44] | [0, 3, 4, 5, 11, 13, 25, 29, 36, 38, 45] |
