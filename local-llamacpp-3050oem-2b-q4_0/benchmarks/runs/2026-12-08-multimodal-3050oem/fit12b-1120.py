"""12B at 1,120 image tokens: -ub 2048 loads at no context with the drafter. Try -ub 1280 with the drafter,
then -ub 1280 and 2048 without it. python3 fit12b-1120.py >> fit.out"""
import json, os, time
from common import *
import fit
for drafter in (True, False):
    for ub in (1280, 2048):
        if drafter and ub == 2048:
            continue
        for ctx in (16384, 8192):
            stop_all()
            cmd = server_cmd("12B", ctx, True, 1120, ub)
            if not drafter:
                i = cmd.index("-md"); del cmd[i:i + 8]
            tag = f"12B-{ctx}-mm-1120-ub{ub}-{'draft' if drafter else 'nodraft'}"
            p = launch(cmd, f"server-fit-{tag}.log")
            rec = {"model": "12B", "ctx": ctx, "mmproj": True, "image_tokens": 1120, "ub": ub, "drafter": drafter, "loaded": p is not None}
            if p:
                rec["mib_loaded"] = gpu_mib()
                for name, msg in (("image", image_msg(f"{DATA}/chartqa/0.png", "What is this chart about? One sentence.")),
                                  ("audio", audio_msg(f"{DATA}/libri/{fit.longest['id']}.wav"))):
                    try:
                        d, w = ask(msg, 96)
                        rec[name] = {"ok": True, "prompt_n": d["usage"]["prompt_tokens"], "read_ms": round(d["timings"]["prompt_ms"])}
                    except Exception as x:
                        rec[name] = {"ok": False, "error": repr(x)[:120]}
                rec["mib_after"] = gpu_mib()
            rec["t"] = time.strftime("%F %T")
            fit.res.write(json.dumps(rec) + "\n"); fit.res.flush(); print(json.dumps(rec), flush=True)
            if rec.get("image", {}).get("ok") and rec.get("audio", {}).get("ok"):
                break
stop_all()
print("DONE fit12b-1120", flush=True)
