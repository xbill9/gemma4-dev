"""Reference transcriber on the same card: openai/whisper-large-v3-turbo, transformers, fp16, greedy, English.
LibriSpeech test-clean clips of 30 s or less (Gemma 4's audio limit), one clip at a time, so times compare
with the one-request-at-a-time Gemma runs. HF_HOME=<scratch> python3 whisper.py OUT_DIR
"""
import json, os, sys, time, torch, soundfile as sf
from transformers import WhisperForConditionalGeneration, WhisperProcessor
OUT, DATA = sys.argv[1], os.environ.get("MM_DATA", "/tmp/claude-1000/s/895422695577/scratchpad/data")
M, REV = "openai/whisper-large-v3-turbo", os.environ.get("WHISPER_REV")
proc = WhisperProcessor.from_pretrained(M, revision=REV)
model = WhisperForConditionalGeneration.from_pretrained(M, revision=REV, torch_dtype=torch.float16).to("cuda").eval()
rows = [json.loads(l) for l in open(f"{DATA}/libri/all.jsonl")]
rows = [r for r in rows if r["sec"] <= 30]
out = open(os.path.join(OUT, "whisper.jsonl"), "w")
torch.cuda.reset_peak_memory_stats()
for i, r in enumerate(rows):
    a, sr = sf.read(f"{DATA}/libri/{r['id']}.wav")
    t = time.time()
    feats = proc(a, sampling_rate=sr, return_tensors="pt").input_features.to("cuda", torch.float16)
    with torch.no_grad():
        ids = model.generate(feats, language="en", task="transcribe", max_new_tokens=440)
    torch.cuda.synchronize()
    hyp = proc.batch_decode(ids, skip_special_tokens=True)[0].strip()
    out.write(json.dumps({"id": r["id"], "sec": r["sec"], "ref": r["text"], "hyp": hyp, "wall_s": round(time.time() - t, 4)}) + "\n")
    if i % 500 == 0:
        print(i, hyp[:80], flush=True)
print("peak torch MiB", round(torch.cuda.max_memory_allocated() / 2**20), "torch", torch.__version__, "transformers",
      __import__("transformers").__version__, "model", M, "revision", REV, flush=True)
