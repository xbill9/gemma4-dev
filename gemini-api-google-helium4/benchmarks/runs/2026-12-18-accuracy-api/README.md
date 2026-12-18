# 2026-12-18 — Gemini 4 Helium, GSM8K and BFCL simple, lowest thinking level

The settings of the 2026-11-14 seven-model run (`gemini-api-google-*/benchmarks/runs/2026-11-14-accuracy-api`)
and the 2026-11-19 Neon run: same endpoint, `gen_eval.py`, questions, token limits (GSM8K 2,048, BFCL 512),
temperature 0, concurrency 8, timeout and retries; `reasoning_effort: none`. At that level Helium thought on 368
of 1,319 GSM8K problems. Helium ran alone. `compare.py` writes `compare.txt`.

| | GSM8K | BFCL simple | Both tasks | Thinking per GSM8K problem |
| :--- | ---: | ---: | ---: | ---: |
| Gemini 4 Helium | 1,295 / 1,319, 0.9818 | 386 / 400, 0.9650 | $2.55 | 46.0 (368 of 1,319) |

Paired against the other models: GSM8K above Gemma 4 31B, 26B and Flash-Lite, level with 3.8 Flash and the four
other Gemini 4 models; BFCL above Flash-Lite, level with everything else. Both tasks cost $2.55, against $5.02 for
Hydrogen at the same list price and $10.06 for Neon. Median 4.52 s per GSM8K request with the connection to itself,
so not comparable with the 11-14 times.
