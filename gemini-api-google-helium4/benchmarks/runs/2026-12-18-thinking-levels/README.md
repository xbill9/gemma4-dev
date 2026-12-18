# 2026-12-18 — Gemini 4 Helium at five thinking levels, AIME 2025 I

The 15 problems, prompt and 32,768-token limit of `docs/gemini-high-vs-low`, at `minimal`, `low`, `medium`,
`high` and `xhigh` (Helium also accepts `none`). `run.sh` drives `budget_run.py` with a $20 stop; `derived.py`
writes `derived.txt`.

| Level | Right | Thinking mean | Median s | Cost | Per right answer |
| :--- | ---: | ---: | ---: | ---: | ---: |
| minimal | 11 / 15 | 1,211 | 9.3 | $0.2732 | $0.0248 |
| low | 14 / 15 | 1,638 | 9.7 | $0.2821 | $0.0202 |
| medium | 15 / 15 | 3,260 | 13.8 | $0.4693 | $0.0313 |
| high | 15 / 15 | 5,014 | 21.9 | $0.6652 | $0.0443 |
| xhigh | 15 / 15 | 12,002 | 89.1 | $1.3834 | $0.0922 |

Medium is the lowest level that solved every problem; xhigh cost 4.90x low. Low missed I-14; minimal missed
I-07, I-09, I-14 and I-15. Neon solved all 15 at low for $0.7768 (2026-11-19).
