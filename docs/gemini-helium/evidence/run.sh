#!/bin/bash
# Gemini 4 Helium on all 30 AIME 2025 problems, 2026-12-18, with Hydrogen and Neon at their lowest setting
# started at the same moment so the three models' times compare. The settings of docs/gemini-which-model:
# temperature 0, 32,768-token limit, Helium's high setting high (Google's default level). Lowest setting: none for
# Helium; low for Hydrogen and Neon. On 2026-12-18 the endpoint maps none to MINIMAL and answers 400 "Thinking level
# MINIMAL is not supported for this model" for Hydrogen, Carbon, Argon and Neon; on 2026-11-19 it accepted none
# and ran it as low.
# AIME 2025 I (offset 0) and II (offset 15) run one after the other, each under a $15 stop that checks every
# wave of 3 problems before sending it.
set -u
cd "$(dirname "$0")"; HERE=$PWD
J=$(cd ../../../benchmarks/gen-eval && pwd)
export GEN_EVAL_CHAT_URL=https://generativelanguage.googleapis.com/v1beta/openai/chat/completions
export GEN_EVAL_API_KEY_FILE=~/gemini.key GEN_EVAL_RETRIES=3 GEN_EVAL_TIMEOUT_S=1200 GEN_EVAL_HARD_MAX_TOKENS=32768
(cd "$J" && python3 budget_run.py "$HERE/models.json" aime2025 "$HERE/aime1" --budget 15 --offset 0 --limit 15 --wave 3 --per-wave-cap) > "$HERE/aime1.log" 2>&1
(cd "$J" && python3 budget_run.py "$HERE/models.json" aime2025 "$HERE/aime2" --budget 15 --offset 15 --limit 15 --wave 3 --per-wave-cap) > "$HERE/aime2.log" 2>&1
