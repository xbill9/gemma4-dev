"""Gemma 4 E2B, E4B and 12B reading images and audio on the 8 GB RTX 3050 OEM, llama.cpp 7182ef71e,
Google's QAT vision/audio files, each model's serving flags, thinking off, temperature 0, prompt cache off.

    python3 run.py OUT_DIR        (resumable: skips rows already in results.jsonl)

Questions, fixed by seed 0:
  chartqa  500 of the ChartQA test set (250 human-written, 250 machine-made); relaxed accuracy: a number within
           5% of the answer, otherwise an exact match ignoring case
  ai2d     500 of the AI2D test set, four options as A-D; the reply is held to one letter by the server's grammar
           (root ::= [ABCD]), right when it is the answer. Free-form replies ran past 16 and 128 tokens on E2B
           with images (results-ai2d-16tokens.jsonl, results-ai2d-128tokens.jsonl)
  libri    every LibriSpeech test-clean clip of 30 s or less (2,611), Google's ASR prompt; scored by wer.py
Settings (fit.jsonl measured what loads; image budget = --image-min-tokens = --image-max-tokens):
  E2B  -c 131072, drafter        images at 70, 280, 1120 tokens; audio
  E4B  -c 106496, drafter        images at 70, 280, 1120 (1,120-token images fail at 114,688); audio
  12B  -c 49152, -ub 512, drafter, images at 70, 280; audio
       -c 16384, -ub 1280, no drafter, images at 1120 (with the drafter no context serves them)
  blind: each model as served without its vision/audio file, the same image questions with no image
"""
import json, os, random, re, sys, time
from common import *

OUT = sys.argv[1]
RES = os.path.join(OUT, "results.jsonl")
done = set()
if os.path.exists(RES):
    for l in open(RES):
        r = json.loads(l); done.add((r["setting"], r["set"], r["id"]))
res = open(RES, "a")
rng = random.Random(0)
cq = [json.loads(l) for l in open(f"{DATA}/chartqa/all.jsonl")]
CHART = rng.sample([r for r in cq if r["src"] == "human"], 250) + rng.sample([r for r in cq if r["src"] == "machine"], 250)
AI2D = rng.sample([json.loads(l) for l in open(f"{DATA}/ai2d/all.jsonl")], 500)
LIBRI = [r for r in (json.loads(l) for l in open(f"{DATA}/libri/all.jsonl")) if r["sec"] <= 30]


def chart_prompt(r):
    return r["q"] + "\nAnswer the question using a single word or phrase."


def ai2d_prompt(r):
    return r["q"] + "\n" + "\n".join(f"{'ABCD'[i]}. {o}" for i, o in enumerate(r["opts"])) + \
        "\nAnswer with the option's letter from the given choices directly."


def relaxed(pred, golds):
    p = pred.replace("*", "").strip().strip(".").replace(",", "").replace("%", "").replace("$", "").strip()
    for g in golds:
        g2 = g.strip().replace(",", "").replace("%", "").replace("$", "")
        try:
            gv, pv = float(g2), float(p)
            if (gv == 0 and pv == 0) or (gv != 0 and abs(pv - gv) / abs(gv) <= 0.05):
                return True
        except ValueError:
            if p.lower() == g.strip().lower():
                return True
    return False


def ai2d_pick(pred, r):
    """The option the reply chose: a bare letter, else 'answer is X' / 'X.' / '(X)' at the start, else the only
    option text it quotes. None when it names none or several."""
    s = pred.replace("*", "").strip()
    m = re.fullmatch(r"\(?([A-D])[.):]?", s) or re.search(r"[Aa]nswer(?: is)?:?\s*\(?([A-D])\b", s) \
        or re.match(r"\(?([A-D])[.):]\s", s)
    if m:
        return m.group(1)
    hits = {"ABCD"[i] for i, o in enumerate(r["opts"]) if len(o) > 1 and re.search(r"\b" + re.escape(o.lower()) + r"\b", s.lower())}
    return hits.pop() if len(hits) == 1 else None


def ai2d_right(pred, r):
    return ai2d_pick(pred, r) == "ABCD"[int(r["a"])]


SETTINGS = [  # name, model, ctx, mmproj, image tokens, ub, drafter, sets
    ("E2B-blind", "E2B", None, False, None, None, True, ["chartqa", "ai2d"]),
    ("E2B-img70", "E2B", 131072, True, 70, None, True, ["chartqa", "ai2d"]),
    ("E2B-img280", "E2B", 131072, True, 280, None, True, ["chartqa", "ai2d", "libri"]),
    ("E2B-img1120", "E2B", 131072, True, 1120, None, True, ["chartqa", "ai2d"]),
    ("E4B-blind", "E4B", None, False, None, None, True, ["chartqa", "ai2d"]),
    ("E4B-img70", "E4B", 106496, True, 70, None, True, ["chartqa", "ai2d"]),
    ("E4B-img280", "E4B", 106496, True, 280, None, True, ["chartqa", "ai2d", "libri"]),
    ("E4B-img1120", "E4B", 106496, True, 1120, None, True, ["chartqa", "ai2d"]),
    ("12B-blind", "12B", None, False, None, None, True, ["chartqa", "ai2d"]),
    ("12B-img70", "12B", 49152, True, 70, 512, True, ["chartqa", "ai2d"]),
    ("12B-img280", "12B", 49152, True, 280, 512, True, ["chartqa", "ai2d", "libri"]),
    ("12B-img1120", "12B", 16384, True, 1120, 1280, False, ["chartqa", "ai2d"]),
    # 12B-img280 libri ran out of CUDA memory on its 4th clip (ctx 49152, -ub 512); audio rerun here
    ("12B-audio", "12B", 16384, True, 280, 2048, False, ["libri"]),
]
only = os.environ.get("MM_ONLY")
for name, model, ctx, mm, tok, ub, drafter, sets in SETTINGS:
    if only and name not in only.split(","):
        continue
    todo = [(s, r) for s in sets for r in {"chartqa": CHART, "ai2d": AI2D, "libri": LIBRI}[s] if (name, s, r["id"]) not in done]
    if not todo:
        continue
    stop_all()
    cmd = server_cmd(model, ctx, mm, tok, ub)
    if not drafter:
        i = cmd.index("-md"); del cmd[i:i + 8]
    if not launch(cmd, os.path.join(OUT, f"server-{name}.log")):
        print(f"{name}: server did not start", flush=True); continue
    print(f"{time.strftime('%T')} {name}: {len(todo)} to do, card {gpu_mib()} MiB", flush=True)
    for n, (s, r) in enumerate(todo):
        if s == "chartqa":
            img = f"{DATA}/chartqa/{r['id']}.png"
            msg = image_msg(img, chart_prompt(r)) if mm else [{"role": "user", "content": chart_prompt(r)}]
            mt = 32
        elif s == "ai2d":
            img = f"{DATA}/ai2d/{r['id']}.png"
            msg = image_msg(img, ai2d_prompt(r)) if mm else [{"role": "user", "content": ai2d_prompt(r)}]
            mt = 4  # free-form replies ran long: cut at 16 and 128 tokens (results-ai2d-{16,128}tokens.jsonl)
        else:
            msg, mt = audio_msg(f"{DATA}/libri/{r['id']}.wav"), 440
        try:
            d, w = ask(msg, mt, grammar="root ::= [ABCD]" if s == "ai2d" else None)
            reply = d["choices"][0]["message"]["content"] or ""
            rec = {"prompt_n": d["usage"]["prompt_tokens"], "completion_n": d["usage"]["completion_tokens"],
                   "prompt_ms": d["timings"]["prompt_ms"], "predicted_ms": d["timings"]["predicted_ms"],
                   "finish": d["choices"][0]["finish_reason"], "reply": reply, "wall_s": round(w, 4)}
            if s == "chartqa":
                rec["right"] = relaxed(reply, r["a"])
            elif s == "ai2d":
                rec["right"] = ai2d_right(reply, r)
            else:
                rec["ref"], rec["sec"] = r["text"], r["sec"]
        except Exception as x:
            rec = {"error": repr(x)[:300]}
        rec.update({"setting": name, "model": model, "set": s, "id": r["id"], "image_tokens": tok, "ctx": ctx,
                    "drafter": drafter, "mib": gpu_mib(), "t": time.strftime("%F %T")})
        res.write(json.dumps(rec) + "\n"); res.flush()
        if n % 250 == 0:
            print(f"{time.strftime('%T')} {name} {s} {n}/{len(todo)} {rec.get('reply', rec.get('error'))[:60]!r}", flush=True)
stop_all()
print("DONE", flush=True)
