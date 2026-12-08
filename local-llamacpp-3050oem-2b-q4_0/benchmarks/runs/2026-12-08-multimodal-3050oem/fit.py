"""What loads on the 8 GB card with each model's vision/audio file, and what it costs.

    python3 fit.py OUT_DIR > fit.out

Per model: text only as served (control), then as served + projector; on a failed load, step the context
down. Each loaded server answers the largest inputs this study sends: a ChartQA image at 1,120 image tokens
and the longest LibriSpeech test-clean clip under 30 s. Memory is read after those requests.
"""
import json, os, sys, urllib.error
from common import *

OUT = sys.argv[1] if len(sys.argv) > 1 else "."
res = open(os.path.join(OUT, "fit.jsonl"), "a")
rows = [json.loads(l) for l in open(f"{DATA}/libri/all.jsonl")]
longest = max((r for r in rows if r["sec"] <= 30), key=lambda r: r["sec"])
STEPS = {"E2B": [131072, 65536, 32768], "E4B": [131072, 98304, 65536, 32768, 16384], "12B": [81920, 65536, 49152, 32768, 16384]}


def trial(model, ctx, mm, tokens=None, ub=None):
    stop_all()
    tag = f"{model}-{ctx}-{'mm' if mm else 'text'}-{tokens or 'def'}-ub{ub or 'def'}"
    p = launch(server_cmd(model, ctx, mm, tokens, ub), os.path.join(OUT, f"server-fit-{tag}.log"))
    rec = {"model": model, "ctx": ctx, "mmproj": mm, "image_tokens": tokens, "ub": ub, "loaded": p is not None}
    if p:
        rec["mib_loaded"] = gpu_mib()
        if mm:
            for name, msg in (("image", image_msg(f"{DATA}/chartqa/0.png", "What is this chart about? One sentence.")),
                              ("audio", audio_msg(f"{DATA}/libri/{longest['id']}.wav"))):
                try:
                    d, w = ask(msg, 96)
                    rec[name] = {"ok": True, "prompt_n": d["usage"]["prompt_tokens"], "read_ms": round(d["timings"]["prompt_ms"]), "wall_s": round(w, 2),
                                 "reply": d["choices"][0]["message"]["content"][:160]}
                except Exception as x:
                    body = x.read().decode()[:300] if isinstance(x, urllib.error.HTTPError) else ""
                    rec[name] = {"ok": False, "error": repr(x)[:200], "body": body, "alive": p.poll() is None}
        else:
            d, w = ask([{"role": "user", "content": "Say hello."}], 16)
        rec["mib_after"] = gpu_mib() if p.poll() is None else None
    else:
        tail = open(os.path.join(OUT, f"server-fit-{tag}.log")).read().splitlines()[-4:]
        rec["log_tail"] = tail
    rec["t"] = time.strftime("%F %T")
    res.write(json.dumps(rec) + "\n"); res.flush(); print(json.dumps(rec), flush=True)
    return rec


if __name__ == "__main__":
  for model in ("E2B", "E4B", "12B"):
    trial(model, None, False)
    for ctx in STEPS[model]:
        r = trial(model, ctx, True, 1120)
        if r["loaded"] and r.get("image", {}).get("ok") and r.get("audio", {}).get("ok"):
            break
  stop_all()
  print("DONE", flush=True)
