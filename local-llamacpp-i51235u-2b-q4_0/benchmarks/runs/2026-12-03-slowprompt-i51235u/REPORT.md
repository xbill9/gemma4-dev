# 2026-12-03 slow prompt reads — local-llamacpp-i51235u-2b-q4_0

Through `llama-server` the BFCL and GSM8K cells of `2026-12-02-accuracy-i51235u` read prompts at
57–162 t/s for their first 11–12 questions and at about 11–23 t/s for every question after,
with a median 6.2–6.3 s between a request being picked up and its slot starting (0.3 s before).
This run asks what changes. Two fresh servers, `make serve` flags (Vulkan, `-ngl 99 -fa 0 -c 8192
--parallel 1`), no drafter, the first 40 GSM8K questions each through `gen_eval.py`: `CACHE_RAM=512`
(as served) and `CACHE_RAM=0` (llama-server's host prompt cache off). `host.log` records, once a
second, the GPU clock, package temperature, memory, swap and llama-server's major page faults.
Governor `powersave`. `summary.py` → `summary.txt`.

#### Result

| arm | right | s / question | prompt t/s, median | fast prompts (> 50 t/s) | request-to-slot wait, median |
| :-- | --: | --: | --: | :-- | --: |
| `CACHE_RAM=512` | 35 / 40 | 38.2 | 11.7 | questions 1–5 (64–111 t/s) | 5.90 s from question 12 |
| `CACHE_RAM=0` | 35 / 40 | 33.4 | 12.5 | none | 0.00 s |

- **With the host prompt cache on, the slow state began at question 6 this time** (the
  accuracy cells: question 12 and 13), and the ~6 s wait before each request began with it.
- **With the cache off there is no wait, and prompts read slowly from the first question.**
  So the cache accounts for the wait, and something else for the slow reads.
- Cache off took 0.875x the time per question, with the same right and wrong answers and
  identical reply text on 40 of 40.
- **The GPU itself reads short prompts fast**: `llama-bench` the same hour, same binary and file,
  `-ngl 99 -fa 0`: pp100 264.86 ± 0.62 t/s, pp512 355.11 ± 0.99 (`llama-bench-pp.txt`). Through
  the server, 100-token prompts read at about 12 t/s, about 22x slower.
- Ruled out: **paging** (llama-server took 42–136 major faults over each whole run), **GPU clock**
  (1,200 MHz while busy, as in the GSM8K cell's hourly record) and **heat** (the cache-off server
  started at 54 °C and was slow from the start; the cache-on server started at 82 °C and was fast
  for five questions).

The cause of the slow reads inside `llama-server` is unmeasured. Generation speed is unaffected
in every run.

#### Not measured

A longer cache-off run, `-ub`/`-b` or `--swa-full` against the slow reads, a newer llama.cpp, and
whether the 13th-gen sibling (`local-llamacpp-i51335u-2b-q4_0`) shows the same.
