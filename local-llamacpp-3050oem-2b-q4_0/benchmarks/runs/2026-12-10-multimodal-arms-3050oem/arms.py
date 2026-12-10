"""Two arms on top of 2026-12-08-multimodal-3050oem, same card, binary, models, flags and questions.

  drafter  E2B/E4B/12B at 280-token images with the drafter off (the 12B: images only, as served);
           the 12B on audio with the drafter on, to see whether it fits (it ran without in the study).
  think    pilot: thinking on, drafter as served, 25 ChartQA + 25 AI2D at 280-token images per model
           (seed 1 out of the study's 500 + 500), and the 12B's 26 looping clips. AI2D replies are free text
           (a grammar would constrain the thinking too) and parsed with the study's ai2d_pick.

  freetext the thinking pilot's control: the same 50 questions per model with thinking off, held to no letter
           and allowed the same 4,096 tokens, so thinking is compared against a reply in the same form.

  full     the thinking study at full size: all 500 ChartQA and 500 AI2D questions per model at 280-token
           images, thinking on (4,096 tokens) and its free-text control with thinking off (4,096 tokens),
           drafter as served. Order: E2B, E4B, then the 12B, control before thinking for each.

  MM_DATA=<data> python3 arms.py <outdir> [drafter|think|freetext|full]
"""
import json, os, random, re, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "../2026-12-08-multimodal-3050oem"))
from common import *

OUT, ARM = sys.argv[1], sys.argv[2]
RES = os.path.join(OUT, f"results-{ARM}.jsonl")
done = set()
if os.path.exists(RES):
    for l in open(RES):
        r = json.loads(l)
        if not r.get("error"):
            done.add((r["setting"], r["set"], r["id"]))
res = open(RES, "a")
rng = random.Random(0)  # the study's sample, rebuilt exactly as run.py does
cq = [json.loads(l) for l in open(f"{DATA}/chartqa/all.jsonl")]
CHART = rng.sample([r for r in cq if r["src"] == "human"], 250) + rng.sample([r for r in cq if r["src"] == "machine"], 250)
AI2D = rng.sample([json.loads(l) for l in open(f"{DATA}/ai2d/all.jsonl")], 500)
LIBRI = [r for r in (json.loads(l) for l in open(f"{DATA}/libri/all.jsonl")) if r["sec"] <= 30]
p1 = random.Random(1)
CHART25, AI2D25 = p1.sample(CHART, 25), p1.sample(AI2D, 25)
LOOPS = set(json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "loop_ids.json"))))
LOOP26 = [r for r in LIBRI if r["id"] in LOOPS]


def chart_prompt(r):
    return r["q"] + "\nAnswer the question using a single word or phrase."


def ai2d_prompt(r):
    return r["q"] + "\n" + "\n".join(f"{'ABCD'[i]}. {o}" for i, o in enumerate(r["opts"])) + \
        "\nAnswer with the option's letter from the given choices directly."


# name, model, ctx, image tokens, ub, drafter, thinking, sets
DRAFTER = [
    ("E2B-img280-nodraft", "E2B", 131072, 280, None, False, False, {"chartqa": CHART, "ai2d": AI2D, "libri": LIBRI}),
    ("E4B-img280-nodraft", "E4B", 106496, 280, None, False, False, {"chartqa": CHART, "ai2d": AI2D, "libri": LIBRI}),
    ("12B-img280-nodraft", "12B", 49152, 280, 512, False, False, {"chartqa": CHART, "ai2d": AI2D}),
    ("12B-audio-draft", "12B", 16384, 280, 2048, True, False, {"libri": LIBRI}),
]
THINK = [
    ("E2B-img280-think", "E2B", 131072, 280, None, True, True, {"chartqa": CHART25, "ai2d": AI2D25}),
    ("E4B-img280-think", "E4B", 106496, 280, None, True, True, {"chartqa": CHART25, "ai2d": AI2D25}),
    ("12B-img280-think", "12B", 49152, 280, 512, True, True, {"chartqa": CHART25, "ai2d": AI2D25}),
    ("12B-audio-think", "12B", 16384, 280, 2048, False, True, {"libri": LOOP26}),
]
FULL = []
for n, m, c, tk, u, d, _, s in THINK[:3]:
    both = {"chartqa": CHART, "ai2d": AI2D}
    FULL += [(n.replace("-think", "-freefull"), m, c, tk, u, d, False, both), (n.replace("-think", "-thinkfull"), m, c, tk, u, d, True, both)]
FREE = [(n.replace("-think", "-free"), m, c, tk, u, d, False, s) for n, m, c, tk, u, d, _, s in THINK[:3]]


def ask2(messages, max_tokens, grammar, think):
    t = time.time()
    body = {"messages": messages, "temperature": 0, "max_tokens": max_tokens, "cache_prompt": False,
            "chat_template_kwargs": {"enable_thinking": think}}
    if grammar:
        body["grammar"] = grammar
    d = post(body)
    return d, time.time() - t


for name, model, ctx, tok, ub, drafter, think, sets in {"drafter": DRAFTER, "think": THINK, "freetext": FREE, "full": FULL}[ARM]:
    todo = [(s, r) for s, rs in sets.items() for r in rs if (name, s, r["id"]) not in done]
    if not todo:
        continue
    stop_all()
    cmd = server_cmd(model, ctx, True, tok, ub)
    if not drafter and "-md" in cmd:
        i = cmd.index("-md"); del cmd[i:i + 8]
    if think:
        cmd[cmd.index("--reasoning") + 1] = "on"
    if not launch(cmd, os.path.join(OUT, f"server-{name}.log")):
        print(f"{name}: server did not start", flush=True)
        res.write(json.dumps({"setting": name, "model": model, "error": "server did not start", "t": time.strftime("%F %T")}) + "\n"); res.flush()
        continue
    print(f"{time.strftime('%T')} {name}: {len(todo)} to do, card {gpu_mib()} MiB", flush=True)
    bad = 0
    long = think or ARM in ("freetext", "full")
    for n, (s, r) in enumerate(todo):
        if s == "chartqa":
            msg, mt, gr = image_msg(f"{DATA}/chartqa/{r['id']}.png", chart_prompt(r)), (4096 if long else 32), None
        elif s == "ai2d":
            msg, mt, gr = image_msg(f"{DATA}/ai2d/{r['id']}.png", ai2d_prompt(r)), (4096 if long else 4), (None if long else "root ::= [ABCD]")
        else:
            msg, mt, gr = audio_msg(f"{DATA}/libri/{r['id']}.wav"), (2048 if think else 440), None
        try:
            d, w = ask2(msg, mt, gr, think)
            m = d["choices"][0]["message"]
            rec = {"prompt_n": d["usage"]["prompt_tokens"], "completion_n": d["usage"]["completion_tokens"],
                   "prompt_ms": d["timings"]["prompt_ms"], "predicted_ms": d["timings"]["predicted_ms"],
                   "draft_n": d["timings"].get("draft_n"), "draft_n_accepted": d["timings"].get("draft_n_accepted"),
                   "finish": d["choices"][0]["finish_reason"], "reply": m.get("content") or "",
                   "reasoning": m.get("reasoning_content") or "", "wall_s": round(w, 4)}
            if s == "libri":
                rec["ref"], rec["sec"] = r["text"], r["sec"]
            bad = 0
        except Exception as x:
            rec = {"error": repr(x)[:300]}; bad += 1
        rec.update({"setting": name, "model": model, "set": s, "id": r["id"], "image_tokens": tok, "ctx": ctx, "ub": ub,
                    "drafter": drafter, "thinking": think, "mib": gpu_mib(), "t": time.strftime("%F %T")})
        res.write(json.dumps(rec) + "\n"); res.flush()
        if n % 250 == 0 or long:
            print(f"{time.strftime('%T')} {name} {s} {n}/{len(todo)} {rec.get('completion_n')} tok {rec.get('wall_s')} s "
                  f"{(rec.get('reply') or rec.get('error') or '')[:50]!r}", flush=True)
        if bad >= 5:
            print(f"{name}: 5 errors in a row, stopping this setting", flush=True); break
stop_all()
print("DONE", flush=True)
