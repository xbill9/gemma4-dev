---
title: "With Thinking On, Gemma 4 E2B Reads Diagrams Like E4B on an 8 GB GPU"
published: false
description: "With thinking on, Gemma 4 E2B answered 348 of 500 AI2D diagram questions on an 8 GB RTX 3050, against 235 with it off and level with E4B's 346. The 12B gains on charts, 318 against 285, but on diagrams it thought until the limit on 106 questions."
tags: gemma, llm, vision, reasoning
cover_image: https://raw.githubusercontent.com/xbill9/gemma4-dev/main/docs/gemma4-thinking-images-3050/devto-cover.483990d8.jpg
---

With thinking on, Gemma 4 E2B answered 348 of 500 AI2D diagram questions on an 8 GB RTX 3050, against 235 with thinking off. That puts the smallest Gemma 4 level with E4B without thinking, 346, at 3.12 s a question at the median.

Thinking helps each model where it was weakest. E4B gains 36 on diagrams, 382 against 346. The 12B gains 33 on charts, 318 against 285. On charts E2B and E4B move by 8 to 12 answers, within chance.

The 12B pays for thinking on diagrams. On 106 of its 500 AI2D questions it was still thinking at the 4,096-token limit and gave no answer, so it scores 344 against 382 with thinking off. On the 394 it finished it got 344 right, against 333 on the same questions with thinking off.

This article provides a step by step guide to turning on Gemma 4's thinking for images in llama.cpp on an 8 GB card: the server and request settings, how to read the answer out of a free-text reply, and what thinking does to each model's chart and diagram scores, time per question and failures.

https://github.com/xbill9/gemma4-dev/tree/main/docs/gemma4-thinking-images-3050

---

#### The Findings

**Thinking lifts E2B on diagrams by 113 answers.** AI2D, right of 500 at 280-token images: 348 with thinking on, 235 with it off. Thinking gets 155 questions right that the letter-only answer missed and loses 42.

**E2B with thinking reads diagrams as well as E4B without it.** 348 against 346, with 51 questions only E2B got and 49 only E4B got. The 12B without thinking stays ahead of both at 382.

**E4B with thinking reaches the 12B without it.** E4B answers 382 AI2D questions with thinking on, the same count as the 12B with it off.

**On charts thinking pays only for the 12B.** ChartQA, right of 500: E2B 302 against 290, E4B 303 against 295, both within chance; the 12B 318 against 285.

**With thinking on, the three models are still within chance of each other on charts.** E2B 302, E4B 303, the 12B 318. The 12B's lead over E2B, 54 questions against 38, has a chance probability of 0.12.

**The 12B loops on diagrams.** It ran to the 4,096-token limit on 106 AI2D questions and 25 ChartQA questions, with an empty answer on all but one. In 72 of the 106 its reasoning repeats one line 10 or more times. E2B hit the limit 3 times, E4B never.

**Thinking costs time.** The median question takes 2.28 to 3.12 s on E2B, 3.05 to 4.36 s on E4B and 8.09 to 10.43 s on the 12B, against 0.40 to 0.73 s with thinking off. All 1,000 questions took 0.94 hours on E2B, 1.20 on E4B and 5.51 on the 12B.

---

#### What Was Measured

- **Card:** one NVIDIA GeForce RTX 3050 OEM, 8,192 MiB, in one desktop.
- **Engine:** llama.cpp `7182ef71e`, one request at a time, temperature 0, prompt cache off.
- **Models:** Gemma 4 E2B, E4B and 12B as exact Q4_0 repacks of Google's QAT weights, each with its MTP drafter and Google's vision file, at 280-token images.
- **Questions:** the 500 ChartQA and 500 AI2D test questions of the earlier multimodal study, fixed by seed 0. ChartQA is right when a number is within 5% of the answer, otherwise an exact match ignoring case.
- **Thinking on:** server started with `--reasoning on`, each request with `enable_thinking` true, up to 4,096 tokens a reply. The AI2D letter is read from the free-text answer.
- **Thinking off:** the published study's answers, AI2D held to one letter by the server's grammar. The same questions were also asked with thinking off and the reply left as free text up to 4,096 tokens.

---

#### At This Point You Should Have…

- An NVIDIA card with 8 GB and a CUDA build of llama.cpp.
- A Gemma 4 E2B, E4B or 12B GGUF and the matching vision file from Google's QAT repository.
- The serving setup from the earlier article, [On an 8 GB GPU, Gemma 4 E2B Keeps Up With the 12B on Charts](https://dev.to/gde/on-an-8-gb-gpu-gemma-4-e2b-keeps-up-with-the-12b-on-charts-3gh4).

---

#### Step 1 — Turn Thinking On

The server needs `--reasoning on`; everything else is as served. E2B:

```bash
llama-server -m gemma-4-E2B-it-q4_0-exact.gguf -ngl 99 -c 131072 -ctk f16 -ctv f16 -fa 1 \
  --reasoning on -md gemma-4-E2B-it-qat-assistant-q4_0-exact.gguf --spec-type draft-mtp -ngld all \
  --spec-draft-n-max 2 --mmproj gemma-4-E2B-it-mmproj.gguf \
  --image-min-tokens 280 --image-max-tokens 280
```

Each request asks for it, and gets room to think:

```python
body = {"messages": [image], "temperature": 0, "max_tokens": 4096,
        "chat_template_kwargs": {"enable_thinking": True}}
```

The thinking comes back in `reasoning_content` and the answer in `content`. With thinking on the card peaked at 5,041 MiB on E2B, 7,437 on E4B and 7,873 on the 12B.

---

#### Step 2 — Read the Answer From Free Text

A one-letter grammar would hold the thinking to one letter too, so with thinking on the AI2D reply is free text. The letter is read the same way for every model: a bare letter, `answer is X`, `X.` at the start, or the one option it quotes.

With thinking on this reads all but 11 of E2B's finished answers, none missing on E4B and 29 on the 12B.

🔎 Tip: keep the grammar when thinking is off. E2B in free text without thinking named no single option on 206 of 500 AI2D questions and scored 199 against 235 with the letter held. E4B and the 12B score the same either way.

---

#### Step 3 — Charts: ChartQA, Right of 500

| Thinking | E2B | E4B | 12B |
|---|---|---|---|
| Off | 290 | 295 | 285 |
| On | 302 | 303 | 318 |

Only the 12B's gain is beyond chance: 49 questions only thinking got right and 16 only the plain answer got. For E2B the split is 69 and 57, for E4B 61 and 53.

---

#### Step 4 — Diagrams: AI2D, Right of 500

| Thinking | E2B | E4B | 12B |
|---|---|---|---|
| Off | 235 | 346 | 382 |
| On | 348 | 382 | 344 |

E2B gains 113 and E4B 36, both beyond chance. The 12B loses 38: 34 questions only thinking got right, 72 only the plain answer got.

With thinking on, E4B leads E2B by 34 and the 12B by 38, and E2B and the 12B are level, 348 against 344.

---

#### Step 5 — The 12B Thinks Until the Limit

On 106 AI2D questions the 12B was still reasoning when it reached 4,096 tokens. Most of those runs circle back to the same check. One food-web question ends:

```text
*   Wait, let me look at the arrow from Mayflies to Stoneflies again. Is it possible it's pointing UP?
*   No, the arrowhead is definitely at the bottom.
*   Let me re-read the question. "Mayflies are prey for what animal?"
*   Maybe the question is "Mayflies are prey
```

Thinking off answered 49 of those 106 correctly. On the 394 questions the 12B finished, thinking got 344 right against 333 with thinking off, so the loss comes from the questions it never answered.

On ChartQA the same happened 25 times, and thinking off got 6 of those right.

🔎 Tip: llama.cpp's `--reasoning-budget` caps the thinking tokens. Every run here thought without a cap, so whether a cap rescues the 12B's diagram score is untested.

---

#### Step 6 — Time per Question

Median seconds from request to reply, thinking on, across ChartQA and AI2D:

| Model | Thinking on | Thinking off | Median reply tokens on | All 1,000 on |
|---|---|---|---|---|
| E2B | 2.28 to 3.12 | 0.40 to 0.41 | 366 to 476 | 0.94 h |
| E4B | 3.05 to 4.36 | 0.51 to 0.53 | 334 to 456 | 1.20 h |
| 12B | 8.09 to 10.43 | 0.70 to 0.73 | 446 to 554 | 5.51 h |

The replies are about the same length on every model; the 12B is slower because it generates 57 to 60 tokens a second against 171 to 190 on E2B.

---

#### Compare and Contrast

**E2B** gains the most. Thinking takes it from last on diagrams to level with E4B without thinking, and it loops almost never: 3 times in 1,000 questions. The price is 3.12 s a diagram question against 0.41.

**E4B** with thinking is the best diagram reader here, 382 of 500, matching the 12B without thinking at 4.36 s a question. On charts thinking moves it by 8, within chance.

**The 12B** gains on charts, 318 of 500, the best chart score in either study at 280-token images. On diagrams thinking costs it 38 answers through the 106 questions it never finished, and each question takes 8 to 10 s.

---

#### So, Which One?

- For diagrams and pictures that need reasoning on the smallest footprint: **E2B with thinking on**, 348 of 500 at about 3 s a question in 5,041 MiB.
- For the best diagram score: **E4B with thinking on**, or **the 12B with thinking off**, both 382 of 500. The 12B answers in 0.70 s; E4B takes 4.36 s.
- For charts: **thinking off on any of the three**, or **the 12B with thinking on** if 8 s a question is acceptable.
- Avoid **the 12B with thinking on for diagrams** without a cap on its thinking.

---

#### Summary

The goal of this article was to find out what thinking does for Gemma 4 E2B, E4B and 12B reading charts and diagrams on one 8 GB card with llama.cpp. The key to the solution was the same 500 chart and 500 diagram questions with thinking on and off, room for 4,096 tokens, and one way of reading the answer for every model. The results were:

- 🟢 Thinking lifts E2B on diagrams from 235 to 348 of 500, level with E4B without thinking.
- 🟢 Thinking lifts E4B on diagrams from 346 to 382, level with the 12B without thinking.
- 🟢 Thinking lifts the 12B on charts from 285 to 318.
- ⚠️ On charts thinking moves E2B and E4B by 8 to 12 answers, within chance.
- ⚠️ A question takes 2.28 to 10.43 s with thinking on, against 0.40 to 0.73 s with it off.
- ❌ The 12B thought until the 4,096-token limit on 106 diagram questions and 25 chart questions, and its diagram score falls from 382 to 344.

Scope: one RTX 3050 OEM with 8 GB in one desktop, llama.cpp `7182ef71e`, Gemma 4 E2B, E4B and 12B as exact Q4_0 repacks of Google's QAT weights with their MTP drafters and Google's vision files, 280-token images, 2026-12-10. One run each at temperature 0. 500 ChartQA and 500 AI2D test questions fixed by seed 0; other image sizes, other datasets, photographs, speech with thinking and caps on thinking are untested. Thinking-on AI2D answers are read from free text, thinking-off answers are held to one letter; free text without thinking scores the same as the letter on E4B and the 12B and lower on E2B. Paired tests (exact McNemar) take the question as the unit and are corrected within each set of six comparisons (Holm).

The strategy for turning on Gemma 4's thinking for images on a small GPU was validated with an incremental step by step approach.

---

#### References

- [gemma4-dev on GitHub](https://github.com/xbill9/gemma4-dev)
- [This article's evidence: scripts and outputs](https://github.com/xbill9/gemma4-dev/tree/main/docs/gemma4-thinking-images-3050/evidence)
- [The run](https://github.com/xbill9/gemma4-dev/tree/main/local-llamacpp-3050oem-2b-q4_0/benchmarks/runs/2026-12-10-multimodal-thinking-3050oem)
- [The earlier study: On an 8 GB GPU, Gemma 4 E2B Keeps Up With the 12B on Charts](https://dev.to/gde/on-an-8-gb-gpu-gemma-4-e2b-keeps-up-with-the-12b-on-charts-3gh4)
- [Gemma 4 E2B on Hugging Face](https://huggingface.co/google/gemma-4-E2B-it)
- [Gemma 4 12B QAT GGUF on Hugging Face](https://huggingface.co/google/gemma-4-12B-it-qat-q4_0-gguf)
- [ChartQA on Hugging Face](https://huggingface.co/datasets/HuggingFaceM4/ChartQA)
- [AI2D on Hugging Face](https://huggingface.co/datasets/lmms-lab/ai2d)
- [llama.cpp](https://github.com/ggml-org/llama.cpp)

Hope you enjoyed it!
