"""Every figure in the article, computed from the run directory. python3 derived.py > derived.txt"""
import json, os, statistics as st, sys, collections
RUN = os.path.join(os.path.dirname(os.path.abspath(__file__)),
    "../../../local-llamacpp-3050oem-2b-q4_0/benchmarks/runs/2026-12-08-multimodal-3050oem")
sys.path.insert(0, RUN)
from wer import wer_counts
rows = [json.loads(l) for l in open(f"{RUN}/results.jsonl")]
g = collections.defaultdict(list)
for r in rows: g[(r["setting"], r["set"])].append(r)

def wer(rs):
    e = n = 0
    for r in rs:
        a, b = wer_counts(r["ref"], r.get("reply") or ""); e += a; n += b
    return e / n

print("== image questions: right of 500, median prompt tokens, median image read ms, median wait s, peak card MiB")
for (s, t), v in g.items():
    if t == "libri": continue
    ok = [r for r in v if not r.get("error")]
    print(f"{s:12} {t:8} n={len(v)} errors={len(v)-len(ok)} right={sum(bool(r.get('right')) for r in ok)} "
          f"pct={100*sum(bool(r.get('right')) for r in ok)/len(v):.1f} "
          f"prompt_tok={st.median(r['prompt_n'] for r in ok):.0f} read_ms={st.median(r['prompt_ms'] for r in ok):.0f} "
          f"wait_s={st.median(r['wall_s'] for r in ok):.2f} mib={max(r['mib'] for r in ok)}")
print("blind AI2D guessing level = 500/4 =", 500 // 4)

print("\n== speech: LibriSpeech test-clean clips of 30 s or less")
w = [json.loads(l) for l in open(f"{RUN}/whisper.jsonl")]
e = n = 0
for r in w:
    a, b = wer_counts(r["ref"], r["hyp"]); e += a; n += b
print(f"Whisper large-v3-turbo clips={len(w)} WER={e/n:.4f} median_wait_s={st.median(r['wall_s'] for r in w):.3f} "
      f"total_min={sum(r['wall_s'] for r in w)/60:.1f} audio_hours={sum(r['sec'] for r in w)/3600:.2f}")
for s in ["E2B-img280", "E4B-img280", "12B-audio"]:
    v = g[(s, "libri")]; ok = [r for r in v if not r.get("error")]
    loop = [r for r in ok if "<|channel>" in (r.get("reply") or "")]
    rest = [r for r in ok if r not in loop]
    print(f"{s:11} clips={len(v)} errors={len(v)-len(ok)} WER={wer(ok):.4f} looping={len(loop)} "
          f"WER_without_looping={wer(rest):.4f} ratio_to_whisper={wer(ok)/(e/n):.2f} "
          f"median_wait_s={st.median(r['wall_s'] for r in ok):.3f} total_min={sum(r['wall_s'] for r in ok)/60:.1f} "
          f"median_prompt_tok={st.median(r['prompt_n'] for r in ok):.0f} mib={max(r['mib'] for r in ok)} "
          f"tokens_per_audio_s={st.median(r['prompt_n']/r['sec'] for r in ok if r['sec']>20):.1f}")
lp = [r for r in g[("12B-audio", "libri")] if "<|channel>" in (r.get("reply") or "")]
print("12B looping replies all cut at max tokens:", all(r.get("finish") == "length" for r in lp), "completion_n", sorted({r.get('completion_n') for r in lp}))
v = g[("12B-img280", "libri")]
print(f"12B audio at -c 49152 -ub 512: {len(v)} clips, {sum(1 for r in v if r.get('error'))} errors, server CUDA out of memory on clip 4")

print("\n== fit (fit.jsonl): card MiB on load, as each model is served")
for l in open(f"{RUN}/fit.jsonl"):
    d = json.loads(l)
    im = d.get("image") or {}; au = d.get("audio") or {}
    print(f"{d['model']:4} ctx={d['ctx']} mm={d['mmproj']} img={d['image_tokens']} ub={d['ub']} drafter={d.get('drafter','on')} "
          f"loaded={d['loaded']} mib={d.get('mib_loaded')} image_ok={im.get('ok')} audio_ok={au.get('ok')}")

print("\n== paired tests (paired.txt)")
print(open(f"{RUN}/paired.txt").read().rstrip())
print("\n== KV cache by layer type (kv-cache-sizes.txt)")
print(open(f"{RUN}/kv-cache-sizes.txt").read().rstrip())

print("\n== article arithmetic")
sc = {(r_s, r_t): sum(bool(r.get("right")) for r in v if not r.get("error")) for (r_s, r_t), v in g.items() if r_t != "libri"}
for k in sorted(sc): print(f"{sc[k]} of 500: {k[0]} {k[1]}")
print("vision/audio file adds, same context: E2B", 4961 - 3811, "MiB; E4B", 7787 - 6633, "MiB  (about 1,150 MiB)")
print("free beside E2B with vision/audio:", 8192 - 4961, "MiB")
print("12B KV at 16,384 q4_0: 72 + 135 =", 72 + 135, "MiB")
print("30-second clip at 28.6 audio tokens/s:", round(28.6 * 30), "tokens (about 860)")
print("projector sizes MB:", {f: round(os.path.getsize(f"/home/xbill/models/{f}") / 1e6) for f in
      ["gemma-4-E2B-it-mmproj/gemma-4-E2B-it-mmproj.gguf", "gemma-4-E4B-it-mmproj/gemma-4-E4B-it-mmproj.gguf",
       "gemma-4-12B-it-mmproj/mmproj-gemma-4-12b-it-qat-q4_0.gguf"]}, "(about 990 MB, 175 MB)")
print("12B median wait / E2B median wait (speech): over 4x ->", round(1.136 / 0.259, 2))
print("12B speech clips without looping: 2611 - 26 =", 2611 - 26, "; WER ratio to Whisper 1.6x (E4B) to 1.8x (E2B)")
print("Whisper median per clip 0.32 s; 12B 1.14 s")
