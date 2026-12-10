# local-unsloth-i71360p-2b-q4_0

Gemma 4 E2B (Google's bf16 export of the QAT Q4_0 weights) through Unsloth's `FastModel`
on the CPU of a Lenovo Yoga 9 14IRP8 (i7-1360P). Sister of `local-llamacpp-i71360p-2b-q4_0`.
See `CLAUDE.md`.

    pip install --no-deps unsloth==2026.12.6 unsloth_zoo==2026.12.5
    python3 first_light.py --threads 4 --max-new 64 --prompt code
