# The exact Q4_0 drafter on the i5-1340P Iris Xe

2026-12-20, llama.cpp `18e1bd7` (Vulkan, flash attention off), same host and target model. Six prompts, greedy, 96 tokens, thinking off,
arms in the order 0,1,2,3,3,2,1,0 drafted tokens (`spec_ab.py`, `summary.txt`, replies in `results.jsonl`).
No drafter 17.14 tok/s; 0.94x / 0.91x / 0.91x at 1 / 2 / 3 drafted tokens. Code gains (1.31x at 3), story, explain and summary lose.
The no-drafter passes ran at 17.85 (first) and 16.43 (last). Story and summary text differ with the drafter; quality was not scored.
