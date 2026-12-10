---
title: "On an 8 GB GPU, Gemma 4 E2B Keeps Up With the 12B on Charts"
published: false
description: "Gemma 4 E2B answered as many ChartQA questions as the 12B on an 8 GB RTX 3050, 290 of 500 against 285 at 280 image tokens. Size pays on diagrams, where the 12B leads 408 to 218, and E2B and E4B transcribe speech at 1.6 to 1.8x Whisper's error rate."
tags: gemma, llm, vision, speech
cover_image: https://raw.githubusercontent.com/xbill9/gemma4-dev/main/docs/gemma4-multimodal-3050/devto-cover.81ec51f8.jpg
---

With thinking off, Gemma 4 E2B answered as many chart questions as the 12B on an 8 GB RTX 3050: 290 of 500 ChartQA questions against 285, no difference beyond chance, at 0.40 s a question and with 3,231 MiB of the card left free. Size pays only on diagrams, where the 12B leads 408 to 218 of 500. E2B and E4B also transcribe speech, at 1.6 to 1.8 times Whisper's error rate.

Each model runs in llama.cpp with Google's vision and audio file beside it, and each answered 500 chart questions, 500 diagram questions and 2,611 speech clips with no failed request. On charts the image is what counts: without it all three got 15 to 23 right, and 280 image tokens are enough, with four times as many adding nothing beyond chance.

On diagrams the 12B answered 408 of 500 AI2D questions with 1,120-token images, against 348 for E4B and 218 for E2B. On speech E4B transcribed LibriSpeech at a word error rate of 0.0311 and E2B at 0.0357, against 0.0198 for Whisper large-v3-turbo; the 12B reached 0.0231 on 2,585 clips and looped on the other 26.

This article provides a step by step guide to giving Gemma 4 eyes and ears on an 8 GB card with llama.cpp: which files to load, what fits beside each model, how to send an image and a clip, and how well each model reads charts, diagrams and speech.

https://github.com/xbill9/gemma4-dev/tree/main/docs/gemma4-multimodal-3050

---

#### The Findings

**All three models see and hear on 8 GB.** E2B with its vision and audio file takes 4,961 MiB at its full 131,072-token context. E4B fits at 106,496 tokens, 7,355 MiB. The 12B fits at 49,152 tokens with 280-token images and at 16,384 with 1,120-token images or audio.

**Charts need the image, and 280 image tokens are enough.** ChartQA, right of 500, at 70, 280 and 1,120 image tokens: E2B 235, 290, 290; E4B 219, 295, 305; the 12B 177, 285, 290. Going from 70 to 280 tokens gains every model 55 to 108 answers; going from 280 to 1,120 gains none of them anything beyond chance.

**On charts no model is ahead beyond chance.** At the same image size, E2B, E4B and the 12B differ by 5 to 15 of 500 ChartQA questions; the test cannot rule out a gap of up to 38.

**On diagrams size pays.** AI2D, right of 500 with 1,120-token images: the 12B 408, E4B 348, E2B 218. E4B beats E2B and the 12B beats E4B at both 280 and 1,120 tokens. Only the 12B gains from the larger image: 382 at 280 tokens, 408 at 1,120.

**Many diagram questions can be answered without the picture.** With no image E2B answered 239 of 500, E4B 298 and the 12B 323, against 125 for guessing. The best image setting adds 17 to 85 answers on top of that.

**E2B and E4B transcribe speech at 1.6 to 1.8 times Whisper's error rate.** Word error rate on 2,611 LibriSpeech clips: Whisper large-v3-turbo 0.0198, E4B 0.0311, E2B 0.0357. E2B takes 0.26 s a clip at the median, E4B 0.39 s, Whisper 0.32 s.

**The 12B transcribes closest to Whisper and sometimes loops.** On 2,585 clips its error rate is 0.0231. On the other 26 it repeated an empty thinking marker until it hit the 440-token limit, with thinking off, which puts it at 0.0775 overall. It takes 1.14 s a clip at the median.

**A bigger image costs time.** A 1,120-token image takes 1.4 to 1.7 seconds to read on any of the three, against 0.3 to 0.6 seconds at 280 tokens.

**The drafter speeds up speech and leaves answers alone.** With it, E2B transcribes all 2,611 clips in 12.9 minutes against 16.1 without, and E4B in 19.5 against 27.9, at the same word error rate. On charts and diagrams no score moves beyond chance and the time per question moves by 0.05 s at most.

---

#### What Was Measured

- **Card:** one NVIDIA GeForce RTX 3050 OEM, 8,192 MiB, driver 615.78.08, in one desktop.
- **Engine:** llama.cpp `7182ef71e`, one request at a time, temperature 0, thinking off, prompt cache off.
- **Models:** Gemma 4 E2B, E4B and 12B as exact Q4_0 repacks of Google's QAT weights, each with its MTP drafter as served, except the 12B at 1,120-token images and audio, which runs without it.
- **Vision and audio files:** from Google's QAT GGUF repositories. E2B's and E4B's are about 990 MB each; the 12B's is 175 MB.
- **Charts:** 500 ChartQA test questions, 250 human-written and 250 machine-made, fixed by seed 0. A reply is right when it is within 5% of a numeric answer, otherwise an exact match ignoring case.
- **Diagrams:** 500 AI2D test questions with four options, fixed by seed 0. The reply is held to one letter by the server's grammar.
- **Speech:** every LibriSpeech test-clean clip of 30 seconds or less, 2,611 clips and 5.32 hours, with Google's transcription prompt from the model card. Word error rate uses Whisper's English text normalizer on both sides.
- **Image size:** 70, 280 and 1,120 image tokens, set with `--image-min-tokens` and `--image-max-tokens` to the same value. No image is the blind setting: the same questions to each model served without its vision file.

---

#### At This Point You Should Have…

- An NVIDIA card with 8 GB and a CUDA build of llama.cpp.
- A Gemma 4 E2B, E4B or 12B GGUF and the matching vision and audio GGUF from Google's QAT repository.
- Python 3 for the test scripts in the repository.

---

#### Step 1 — Load the Vision and Audio File

The vision and audio file goes beside the model with `--mmproj`, and the image size is fixed with two flags. E2B as measured:

```bash
llama-server -m gemma-4-E2B-it-q4_0-exact.gguf -ngl 99 -c 131072 -ctk f16 -ctv f16 -fa 1 \
  --reasoning off -md gemma-4-E2B-it-qat-assistant-q4_0-exact.gguf --spec-type draft-mtp -ngld all \
  --spec-draft-n-max 2 --mmproj gemma-4-E2B-it-mmproj.gguf \
  --image-min-tokens 280 --image-max-tokens 280
```

E2B's file carries a vision encoder of 16 layers and an audio encoder of 12. The 12B's file has no encoder layers: it cuts the image into 48-pixel squares and the sound into 640-sample frames and hands those to the model itself.

🔎 Tip: at the same context, E2B's and E4B's vision and audio file adds about 1,150 MiB on the card. The 12B needs a larger batch for images (Step 3).

---

#### Step 2 — What Fits on 8 GB

Card memory on load, from `nvidia-smi`, as each model is served:

| Model | Text only | With vision and audio | Context with vision and audio |
|---|---|---|---|
| E2B | 3,811 MiB | 4,961 MiB | 131,072 |
| E4B | 6,633 MiB | 7,355 MiB | 106,496 |
| 12B, 280-token images | 7,823 MiB | 7,831 MiB | 49,152 |
| 12B, 1,120-token images or audio | 7,823 MiB | 7,469 to 7,745 MiB | 16,384, no drafter |

E4B at 131,072 tokens loads at 7,787 MiB and audio works, but a 1,120-token image then runs out of memory; 106,496 tokens serves both. The 12B serves text at 81,920 tokens; with the vision file at 65,536 or more it does not load.

---

#### Step 3 — The 12B Reads an Image All at Once

The 12B reads the tokens of one image together, so the batch has to hold the whole image. llama.cpp stops with this when it does not:

```
GGML_ASSERT((cparams.causal_attn || cparams.n_ubatch >= n_tokens_all) && "non-causal attention requires n_ubatch >= n_tokens") failed
```

An image set to 280 tokens arrives a little larger than 280, so the batch must be larger again: `-ub 512` for 280-token images and `-ub 1280` for 1,120. With the drafter loaded, no context size served 1,120-token images; without it, 16,384 tokens does.

Audio on the 12B also needed the smaller setting. At 49,152 tokens with `-ub 512` the server ran out of card memory on the fourth clip; at 16,384 tokens with `-ub 2048` and no drafter it transcribed all 2,611.

🔎 Tip: the 12B's KV cache is small. At 16,384 tokens with the q4_0 cache it is 207 MiB, and only 72 MiB of it grows with context. The batch for the image and the drafter are what run out.

---

#### Step 4 — Send an Image and a Clip

Both go through the OpenAI-style chat endpoint as base64. The image goes before the question, the clip after the instruction, as the model card lays out:

```python
image = {"role": "user", "content": [
    {"type": "image_url", "image_url": {"url": "data:image/png;base64," + png_b64}},
    {"type": "text", "text": question}]}

clip = {"role": "user", "content": [
    {"type": "text", "text": ASR_PROMPT},
    {"type": "input_audio", "input_audio": {"data": wav_b64, "format": "wav"}}]}
```

For a multiple-choice answer, the server's grammar holds the reply to one letter:

```python
body = {"messages": [image], "temperature": 0, "max_tokens": 4,
        "grammar": "root ::= [ABCD]",
        "chat_template_kwargs": {"enable_thinking": False}}
```

🔎 Tip: llama.cpp warns that audio input is in experimental stage. Every clip here worked on E2B and E4B at their served settings.

---

#### Step 5 — Charts: ChartQA, Right of 500

| Image tokens | E2B | E4B | 12B |
|---|---|---|---|
| No image | 23 | 15 | 18 |
| 70 | 235 | 219 | 177 |
| 280 | 290 | 295 | 285 |
| 1,120 | 290 | 305 | 290 |

The image is what answers a chart question: every model gains 159 to 212 answers from a 70-token image over none. From 70 to 280 tokens E2B gains 55, E4B 76 and the 12B 108, each well beyond chance. From 280 to 1,120 tokens no change is beyond chance. Between models at the same image size, no difference is beyond chance either.

---

#### Step 6 — Diagrams: AI2D, Right of 500

| Image tokens | E2B | E4B | 12B |
|---|---|---|---|
| No image | 239 | 298 | 323 |
| 70 | 256 | 333 | 359 |
| 280 | 235 | 346 | 382 |
| 1,120 | 218 | 348 | 408 |

Diagrams reward size. E4B is ahead of E2B by 111 at 280 tokens and 130 at 1,120, and the 12B ahead of E4B by 36 and 60, all beyond chance. The 12B is the one model that gains from 1,120 tokens over 280. E2B's changes with image size are all within chance.

The no-image row is high because many AI2D questions name their answer in the text. A 70-token image still adds 35 answers on E4B and 36 on the 12B, beyond chance.

---

#### Step 7 — Time per Question

Median seconds from request to reply:

| Image tokens | E2B | E4B | 12B |
|---|---|---|---|
| No image | 0.07 to 0.10 | 0.11 to 0.18 | 0.24 to 0.52 |
| 70 | 0.17 to 0.18 | 0.23 to 0.24 | 0.39 to 0.43 |
| 280 | 0.40 to 0.41 | 0.51 to 0.53 | 0.70 to 0.73 |
| 1,120 | 1.58 to 1.60 | 1.86 to 1.87 | 1.70 to 1.80 |

Each range spans ChartQA and AI2D. Reading the image is most of the time: 1,188 to 1,211 prompt tokens at 1,120 against 332 to 354 at 280. The 12B's 1,120 row runs without the drafter; at 280 tokens the drafter moves its time by 0.03 to 0.05 s, so the image size accounts for nearly all of the step.

---

#### Step 8 — Speech: LibriSpeech Word Error Rate

| Model | Word error rate | Median per clip | All 2,611 clips |
|---|---|---|---|
| Whisper large-v3-turbo | 0.0198 | 0.32 s | 15.0 min |
| E4B | 0.0311 | 0.39 s | 19.5 min |
| E2B | 0.0357 | 0.26 s | 12.9 min |
| 12B, 2,585 clips | 0.0231 | | |
| 12B, all clips | 0.0775 | 1.14 s | 63.3 min |

Gemma 4 reads about 28.6 audio tokens per second of speech, so a 30-second clip takes about 860 tokens of context. E2B is the fastest of the four per clip.

The 12B's 26 looping replies each ran to the 440-token limit with a repeated empty thinking marker in place of the words. E2B and E4B produced none. With thinking on, 21 of those 26 clips finish, at a word error rate of 0.0246 on the 21; the other 5 still run to the limit.

---

#### Step 9 — The Drafter and Thinking

The drafter is a small model that proposes the next tokens for the main model to check. With it off, at 280-token images:

| | E2B | E4B | 12B |
|---|---|---|---|
| ChartQA, off / on | 293 / 290 | 295 / 295 | 286 / 285 |
| AI2D, off / on | 235 / 235 | 346 / 346 | 382 / 382 |
| Speech error rate, off / on | 0.0360 / 0.0357 | 0.0311 / 0.0311 | |
| All 2,611 clips, off / on | 16.1 / 12.9 min | 27.9 / 19.5 min | |
| Card, off / on | 4,893 / 5,087 MiB | 7,309 / 7,483 MiB | 7,437 / 7,887 MiB |

Chart and diagram replies are 2 to 5 tokens, too short for the drafter to help. A transcript is long enough: generation runs at 197 tokens a second with it on E2B against 114, and 132 against 61 on E4B. The 12B with the drafter does not load at the 16,384-token audio setting; it runs out of card memory at startup.

Thinking was tried on a sample: 25 ChartQA and 25 AI2D questions per model at 280-token images, up to 4,096 tokens a reply. Thinking-on replies are free text, so they are compared with thinking off in free text too:

| Right of 25, thinking on / off | E2B | E4B | 12B |
|---|---|---|---|
| ChartQA | 15 / 14 | 16 / 15 | 18 / 12 |
| AI2D | 20 / 11 | 22 / 19 | 18 / 22 |
| Median per question, on | 2.5 to 2.9 s | 3.1 to 4.1 s | 8.0 to 8.3 s |

E2B on diagrams and the 12B on charts gain the most, but on 25 questions neither clears chance once the six comparisons are corrected (Holm p 0.07 and 0.16). The 12B thought to the 4,096-token limit without answering on 7 of its 50 questions, which is its loss on diagrams. At these rates thinking on all 1,000 questions takes about 1.0 h on E2B, 1.1 h on E4B and 5.6 h on the 12B.

---

#### Compare and Contrast

**E2B** is the small one that sees well. It fits with its vision and audio at its full context in 4,961 MiB, leaves 3,231 MiB free, is within chance of the larger two on charts and transcribes in 0.26 s a clip. On diagrams it falls to 218 to 256 of 500.

**E4B** is the all-rounder. Its chart score is within chance of the best, it is second on diagrams, has the lowest Gemma word error rate over all clips, 0.0311, and fits at 106,496 tokens.

**The 12B** is the diagram reader. It reaches 408 of 500 on AI2D, but on 8 GB it gives up context for images: 49,152 tokens at 280-token images and 16,384 without the drafter at 1,120. It transcribes closest to Whisper when it does not loop, at over four times E2B's time per clip.

**Whisper large-v3-turbo** remains the speech reference: 0.0198 at 0.32 s a clip.

---

#### So, Which One?

- For charts, screenshots and tables: **E2B with 280-token images**. It scores with the larger two at 0.40 s a question and leaves the most room on the card.
- For diagrams and pictures that need reasoning: **the 12B with 1,120-token images** at 16,384 tokens.
- For one model that does all three well: **E4B** at 280 tokens.
- For transcription alone: **Whisper**. For transcription inside a Gemma conversation: **E4B** or **E2B**.

---

#### Summary

The goal of this article was to find out what Gemma 4 E2B, E4B and 12B can see and hear on one 8 GB card with llama.cpp. The key to the solution was Google's vision and audio files for each model, fixed image sizes, and the same 500 chart questions, 500 diagram questions and 2,611 speech clips for every setting. The results were:

- 🟢 All three models read images and audio on an 8 GB RTX 3050, with no failed request at their served settings.
- 🟢 On charts, 280 image tokens are enough, and E2B scores with E4B and the 12B.
- 🟢 On diagrams the 12B leads with 408 of 500 at 1,120 image tokens.
- 🟢 E2B and E4B transcribe speech at 1.6 to 1.8 times Whisper's word error rate.
- ⚠️ The 12B fits only with a smaller context: 49,152 tokens at 280-token images, 16,384 at 1,120 or for audio.
- ⚠️ Many AI2D questions are answerable without the image: 239 to 323 of 500 with none.
- ❌ The 12B looped on 26 clips out of 2,611, which raises its word error rate from 0.0231 to 0.0775.

Scope: one RTX 3050 OEM with 8 GB in one desktop, llama.cpp `7182ef71e`, Gemma 4 E2B, E4B and 12B as exact Q4_0 repacks of Google's QAT weights with Google's vision and audio files, 2026-12-08. One run each at temperature 0 with thinking off, the drafter on where it fits; the drafter off was run at 280-token images, and thinking on was tried on 25 ChartQA and 25 AI2D questions per model and the 12B's 26 looping clips only, so its effect on accuracy is untested at full size. 500 ChartQA and 500 AI2D test questions fixed by seed 0, and the 2,611 LibriSpeech test-clean clips of 30 seconds or less; other datasets, photographs, video, other languages and clips over 30 seconds are untested. Audio on E2B and E4B was run with 280-token image settings. Paired tests (exact McNemar) take the question as the unit and are corrected for 26 comparisons (Holm). Speech is compared clip by clip on word errors (sign test, Holm over 5): E4B beats E2B, the 12B beats E4B on the 2,585 clips where it does not loop, and Whisper beats all three.

The strategy for giving Gemma 4 eyes and ears on a small GPU was validated with an incremental step by step approach.

---

#### References

- [gemma4-dev on GitHub](https://github.com/xbill9/gemma4-dev)
- [This article's evidence: scripts and outputs](https://github.com/xbill9/gemma4-dev/tree/main/docs/gemma4-multimodal-3050/evidence)
- [The run](https://github.com/xbill9/gemma4-dev/tree/main/local-llamacpp-3050oem-2b-q4_0/benchmarks/runs/2026-12-08-multimodal-3050oem)
- [Gemma 4 E2B on Hugging Face](https://huggingface.co/google/gemma-4-E2B-it)
- [Gemma 4 12B QAT GGUF on Hugging Face](https://huggingface.co/google/gemma-4-12B-it-qat-q4_0-gguf)
- [ChartQA on Hugging Face](https://huggingface.co/datasets/HuggingFaceM4/ChartQA)
- [AI2D on Hugging Face](https://huggingface.co/datasets/lmms-lab/ai2d)
- [LibriSpeech on Hugging Face](https://huggingface.co/datasets/openslr/librispeech_asr)
- [Whisper large-v3-turbo on Hugging Face](https://huggingface.co/openai/whisper-large-v3-turbo)
- [llama.cpp](https://github.com/ggml-org/llama.cpp)

Hope you enjoyed it!
