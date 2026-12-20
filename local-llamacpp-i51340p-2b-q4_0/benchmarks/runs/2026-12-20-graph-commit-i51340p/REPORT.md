# llama.cpp 6cb3e672e (PR #31356) on the i5-1340P Iris Xe

2026-12-20, same host and model as `2026-12-20-build-18e1bd7-i51340p`. Vulkan builds of the commit and of its parent `6b9c0cf`,
llama-bench pp512 / tg64, 3 repetitions, order before, after, after, before (`run.py`, `summary.txt`).
Prompt 345.92 to 897.36 tok/s (2.59x); reply 15.40 and 16.11. The commit makes the layers that reuse an earlier layer's
KV cache run only for the output token of a prompt. The remaining gain to 18e1bd7 is not attributed.
