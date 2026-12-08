"""12B second pass. Its image tokens use non-causal attention inside the language model, so a whole image chunk
must fit one micro-batch (-ub), and a chunk runs past its token budget (a 280-budget image failed at -ub 280 and
served at -ub 1024, drafter on or off). Per budget, -ub = the next power of two above it; step the context
down until the largest image and audio clip are served. Then E4B between 98,304 and 131,072 at 1,120 tokens.

    python3 fit12b.py OUT_DIR >> fit.out
"""
from fit import trial, stop_all
for tokens, ub in ((280, 512), (560, 1024), (1120, 2048)):
    for ctx in (81920, 65536, 49152, 32768, 24576, 16384, 8192):
        r = trial("12B", ctx, True, tokens, ub)
        if r["loaded"] and r.get("image", {}).get("ok") and r.get("audio", {}).get("ok"):
            break
for ctx in (114688, 106496):
    r = trial("E4B", ctx, True, 1120)
    if r["loaded"] and r.get("image", {}).get("ok") and r.get("audio", {}).get("ok"):
        break
stop_all()
print("DONE fit12b", flush=True)
