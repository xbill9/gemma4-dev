# E2B on the i5-1340P Iris Xe: llama.cpp 7182ef7 against 18e1bd7

2026-12-20, host `pika` (730QFG, 8 GB), profile `performance`, kernel 7.4.0-rc7, Mesa 26.3.2, Chrome open. Exact Q4_0 E2B
(sha256 `419db9a6…`). `18e1bd7` is b13548; `7182ef7` is b11699.

- `run.sh` / `summary.txt`: llama-bench pp512 and tg128, 3 repetitions, old and new alternating on the GPU (two passes each),
  then flash attention on, then the CPU builds at 8 and 16 threads (one pass each). Swap traffic per cell is recorded and is not zero.
- `ratios.txt`: GPU prompt 387.3 to 1165.7 tok/s (3.01x), reply 18.5 to 19.6. CPU, 8 threads: prompt 82.6 to 370.2 (4.48x), reply 18.9 to 20.4.
- `longprompt_abc.txt`: three ~2k-token prompts with a planted code through llama-server, arms mirrored. Median GPU new 798.9 tok/s,
  GPU old 203.3, CPU new (8 threads) 173.5; 6/6 codes right in every arm. `longprompt.txt` is a single pass, old build first (4.89x).
- `chat.txt`: factual, JSON schema, tool call and prose requests on the new build. `ui.txt`: one question through the web UI.
