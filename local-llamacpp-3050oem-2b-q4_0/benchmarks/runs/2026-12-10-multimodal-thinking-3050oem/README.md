# Thinking on images, RTX 3050 OEM, full size

Gemma 4 E2B, E4B and 12B on all 500 ChartQA and 500 AI2D questions of the 2026-12-08 multimodal study,
280-token images, drafter as served, same binary (llama.cpp 7182ef71e), flags and question sample.

Two settings per model:
- `<model>-img280-freefull`: thinking off, free-text reply up to 4,096 tokens (no letter grammar), the control
- `<model>-img280-thinkfull`: thinking on, up to 4,096 tokens

Script: `../2026-12-10-multimodal-arms-3050oem/arms.py`, arm `full`. Results in `results-full.jsonl`, server
logs `server-*.log`, progress in `run.log`. The pilot (25 + 25 per model) is in the arms run directory.

    MM_DATA=<data> python3 ../2026-12-10-multimodal-arms-3050oem/arms.py . full
