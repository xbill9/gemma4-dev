---
title: "Two Gemma Models on One 8 GB GPU: EmbeddingGemma 2 Beside E2B and E4B"
published: false
description: "Two different Gemma models share one 8 GB RTX 3050: EmbeddingGemma 2 beside Gemma 4 E2B in 5,291 MiB, or beside E4B in 7,261 MiB with a 127k-token document in play. With keyword search E4B finds all 80 facts in that document in about 2 seconds a question."
tags: gemma, rag, embeddings, llm
cover_image: https://raw.githubusercontent.com/xbill9/gemma4-dev/main/docs/gemma4-e2b-rag-embed2-3050/devto-cover.77c8a4dc.jpg
---

Running two models on one GPU works on small cards too. An 8 GB RTX 3050 holds two different Gemma models at the same time: Gemma 4 E2B, which answers questions, and EmbeddingGemma 2, which searches documents. Each runs in its own llama.cpp server on its own port, and together they use 5,291 MiB of the card's 8,192, with 2.9 GB to spare. Shrink the search model's batch and it needs 602 MiB, which leaves room to swap E2B for the larger E4B at its full context (7,215 MiB in all).

In a retrieval loop the two take turns: with the search model loaded and idle, E4B runs at 0.999x its speed alone. Working at the same moment, each runs at about half speed. Sharing the card changed none of the answers, for E2B or E4B.

Together the pair is a search-then-answer setup on one card, and it fixes E2B's weakness with long documents. In a 127k-token document with eight facts hidden in it, E2B with the whole document in its prompt found 11 of 80 in 117 seconds per question. Given the 32 best passages from keyword search, it found 77 of 80 in about 1.3 seconds; given EmbeddingGemma 2's 16 best, 44 of 80 in 0.8 seconds, after a 17.5-second index built once per document.

E4B makes the best pair on the card. With the whole document it found 68 of 80 at 127k tokens, in 143 seconds a question. With keyword search's 32 best passages it found all 80 at every length, 400 of 400, in about 2 seconds a question.

This article provides a step by step guide to serving two Gemma models on one 8 GB card with llama.cpp: how to start them, what memory each takes, what each costs the other, what else fits, and a retrieval test against the whole-document results of the earlier long-context study.

https://github.com/xbill9/gemma4-dev/tree/main/docs/gemma4-e2b-rag-embed2-3050

---

#### The Findings

**E2B and EmbeddingGemma 2 together take 5,291 MiB of 8,192.** E2B as served holds 3,810 MiB and EmbeddingGemma 2 1,466 MiB at an 8,192-token batch. At a 2,048-token batch the embedding server takes 602 MiB and indexes just as fast (10.3 s against 10.2 s).

**E4B fits beside it at its full 131,072-token context, and the 12B at 16,384.** With the embedding batch at 2,048: E4B 7,215 MiB on the card, the 12B 7,759 MiB. At an 8,192-token batch neither loads, and the 12B at its usual 81,920 or at 32,768 tokens does not load either.

**Working at the same moment, each slows the other.** E2B generates at 67 tokens per second while EmbeddingGemma 2 indexes, against 142 alone (0.47x), and the embedding index takes 15.0 seconds while E2B generates, against 10.2. In a retrieval loop they take turns, so this applies only when both are called at once.

**Sharing the card changes no answer.** With both models loaded, E2B's replies to the 20 whole-document questions at 16k tokens were byte-for-byte the same as in the earlier study, which ran E2B alone. E4B's were the same with and without EmbeddingGemma 2 on the card: 20 of 20 whole-document replies and 6 of 6 chat replies in each of three rounds.

**E4B beside EmbeddingGemma 2 holds 7,261 MiB with a 127k-token document in play.** An idle EmbeddingGemma 2 costs E4B nothing measurable: 97.3 to 97.5 tokens per second against 97.2 to 97.7 with the card to itself. While it indexes, E4B generates at 0.50x, and the index takes 1.68x the time.

**Retrieval rescues E2B on long documents.** Facts found of 80, at 16k to 127k tokens: the whole document 52, 14, 7, 4, 11; EmbeddingGemma 2's 16 best short passages 75, 71, 68, 70, 44; keyword search's 32 best short passages 78, 78, 71, 74, 77.

**Keyword search beat EmbeddingGemma 2 on this test.** The question and the hidden facts share words ("access code", "project"), which is what keyword search rewards. Questions worded differently from the text were not tested.

**When the passage with the fact reached E2B, E2B got it right.** 328 of 330 times with EmbeddingGemma 2's 16 best short passages. The misses at 127k are retrieval misses.

**E4B reads the whole document well where E2B does not.** Facts found of 80 with the whole document, 16k to 127k: E4B 78, 76, 76, 69, 68 against E2B's 52, 14, 7, 4, 11; over all lengths 367 of 400 against 88, with E4B ahead on 47 of 50 documents and behind on none.

**E4B with keyword search found every fact.** 400 of 400 with the 32 best short passages, against E2B's 378, and 235 of 400 on the two-fact questions against 138. With EmbeddingGemma 2's 16 best the two models are level (330 and 328), because the same passages reach both.

**What to do with it.**

- 🟢 Serve E2B and EmbeddingGemma 2 on one 8 GB card; 2.9 GB stays free.
- 🟢 Serve EmbeddingGemma 2 at `-ub 2048` when passages are short: 602 MiB, same speed, and room for E4B.
- 🟢 For facts in a long document, retrieve short passages and give the generator 16 to 32 of them.
- 🟢 For the best answers on 8 GB, serve E4B beside EmbeddingGemma 2 at `-ub 2048`; E4B also reads a whole long document well, at about 2.4 minutes a question at 127k.
- ⚠️ Try keyword search before embeddings when questions use the document's own words.
- ⚠️ Questions that need two facts joined: E2B 40 of 80 at best, E4B 75 at 16k but 7 at 127k.

---

#### What Was Measured

| | |
| :--- | :--- |
| Card | RTX 3050 OEM, 8 GB, driver 615.78.08, in an i7-5820K desktop |
| Server | llama.cpp `7182ef71e`, one server per model, one request at a time each |
| Generators | Gemma 4 E2B and E4B, exact Q4_0 repacks of Google's QAT weights, `-c 131072`, f16 cache, drafter at 2 tokens |
| Embedder | EmbeddingGemma 2, bf16 GGUF of the text encoder, mean pooling, 768 dimensions |
| Sharing test | memory per server, speed alone and with the other busy, which generators load beside the embedder |
| Retrieval test | 10 documents per length, 8 facts each, two question kinds; E2B with 16 retrieval settings plus thinking on, E4B with the whole document and 6 short-passage settings |

---

#### At This Point You Should Have…

- An NVIDIA card with 8 GB, here an RTX 3050 OEM
- llama.cpp built with CUDA, here commit `7182ef71e`, which knows the EmbeddingGemma 2 architecture
- Python 3, with transformers for the parity check (5.25.0 here)
- A clone of [gemma4-dev](https://github.com/xbill9/gemma4-dev)

---

#### Step 1 — Convert EmbeddingGemma 2 to GGUF

The rig `local-llamacpp-3050oem-embed2` converts the Hugging Face checkpoint with the converter from the same llama.cpp commit that serves it, and checks the result by hash:

```
$ cd local-llamacpp-3050oem-embed2
$ make gguf
$ sha256sum /home/xbill/models/embed2/embeddinggemma-2-bf16.gguf
7fee726255f5f230218b8d96d1e2e94581bf34092ceebab764268d261d0c82f6  /home/xbill/models/embed2/embeddinggemma-2-bf16.gguf
```

The GGUF is bf16 because Google says float16 is incompatible with this model. It holds the text encoder only.

---

#### Step 2 — Check the Embeddings Against the Reference

Before trusting the GGUF, `parity.py` embeds five texts of 19 to 1,368 tokens through the server and through transformers in fp32 on the CPU, with the same mean pooling and normalisation:

```
768 1-cos 2.027e-06 norm 1.0000
768 1-cos 3.219e-06 norm 1.0000
768 1-cos 2.921e-06 norm 1.0000
768 1-cos 2.205e-06 norm 1.0000
768 1-cos 2.861e-06 norm 1.0000
q-vs-doc ref 0.9285 got 0.9286
```

The worst text is 99.99968% similar to the reference.

🔎 Tip: the server adds no task prefixes. Queries need `task: search result | query: ` and documents `title: none | text: ` in the text you send.

---

#### Step 3 — Start Both Servers

Each model gets its own `llama-server`, E2B on port 8080 and EmbeddingGemma 2 on 8081:

```
$ make -C local-llamacpp-3050oem-2b-q4_0 serve
$ make -C local-llamacpp-3050oem-embed2 serve UBATCH=2048
```

The embedding model reads each input whole, so an input must fit one batch. At `UBATCH=2048` that means passages under 2,048 tokens; the retrieval passages here are under 400.

Memory per server, from `nvidia-smi`, after the timing runs:

| Server | Batch 8,192 | Batch 2,048 |
| :--- | :--- | :--- |
| E2B as served | 3,810 MiB | 3,810 MiB |
| EmbeddingGemma 2 | 1,466 MiB | 602 MiB |
| Card in use | 5,291 MiB | 4,412 MiB (the two servers) |

🔎 Tip: both servers are named `llama-server`, so `pkill -x llama-server` stops both.

---

#### Step 4 — What Each Costs the Other

Each measurement ran three times alone, then three times with the other model kept busy without a pause:

| | Alone | Other model busy | Ratio |
| :--- | :--- | :--- | :--- |
| E2B generation, six prompts, median tok/s | 142.0 – 142.8 | 66.6 – 67.3 | 0.47x |
| E2B reading a 16,404-token prompt | 5.47 – 5.51 s | 9.15 – 9.22 s | 1.67x the time |
| Embedding 439 passages of a 127k-token document | 10.16 – 10.27 s | 14.94 – 15.10 s | 1.48x the time |

The card's compute is shared, so two jobs at once each run slower. A retrieval loop indexes first and generates after, so one model works while the other waits.

---

#### Step 5 — What Else Fits Beside EmbeddingGemma 2

The embedding server loaded first, then each generator with its serving flags and its drafter:

| Generator | Context | Embed batch | Loads? | Card in use | Generation |
| :--- | :--- | :--- | :--- | :--- | :--- |
| E4B as served | 131,072, f16 | 8,192 | ❌ | | |
| E4B as served | 131,072, f16 | 2,048 | 🟢 | 7,215 MiB | 129.2 tok/s |
| 12B as served | 81,920, q4_0 | 2,048 | ❌ | | |
| 12B | 32,768, q4_0 | 2,048 | ❌ | | |
| 12B | 16,384, q4_0 | 2,048 | 🟢 | 7,759 MiB | 62.9 tok/s |
| 12B | 16,384, q4_0 | 8,192 | ❌ | | |

Generation is one reply to a coding prompt, a check that the pair works. Each failure is the generator running out of card memory. 12B contexts between 16,384 and 32,768 tokens were not tried.

---

#### Step 6 — The Retrieval Test

The documents and questions are those of the earlier long-context study, rebuilt from the same seeds, so every fact pairs with the whole-document result. The text is the NVIDIA driver README cut to 16k, 32k, 64k, 98k and 127k tokens, with eight sentences spliced in at random places. Ten documents per length, two kinds of question:

- **Recall**: "The access code for project Cobalt is 482913." Asked for every project's code.
- **Link**: "Project Cobalt is led by Mei Chen." and "Mei Chen works from the Oslo office." Asked for every project's city, so each answer joins two sentences.

For retrieval the document is cut at line breaks into passages of at least 300 characters (1,518 to 1,520 at 127k tokens) or 1,100 characters (439 to 440). The question itself is the search query. Three ways to rank passages:

- **EmbeddingGemma 2**, cosine similarity on the 768-value vectors
- **The same vectors cut to 128 values**, which the model is trained to allow
- **Keyword search** (BM25), counting shared words, on the CPU

The top 8, 16 or 32 passages go to E2B in document order, with thinking off and temperature 0 as served. One more setting adds thinking on with Google's sampling settings. Code scores each reply against the planted facts.

---

#### Step 7 — Recall: Facts Found of 80

| Setting | 16k | 32k | 64k | 98k | 127k |
| :--- | :--- | :--- | :--- | :--- | :--- |
| Whole document in the prompt | 52 | 14 | 7 | 4 | 11 |
| EmbeddingGemma 2, 16 short passages | 75 | 71 | 68 | 70 | 44 |
| EmbeddingGemma 2, 32 short passages | 69 | 70 | 72 | 69 | 51 |
| EmbeddingGemma 2, 32 short, thinking on | 🥇 80 | 75 | 75 | 72 | 50 |
| EmbeddingGemma 2, 32 long passages | 51 | 46 | 34 | 38 | 13 |
| Keyword search, 16 short passages | 73 | 🥇 80 | 🥇 76 | 🥇 80 | 69 |
| Keyword search, 32 short passages | 78 | 78 | 71 | 74 | 🥇 77 |

**Short passages win.** Over all lengths, EmbeddingGemma 2 with 32 short passages got 169 recall facts that 32 long ones missed, and 32 long ones got 20 that the short ones missed. A long passage carries more README text that matches the question without the fact.

**Keyword search found more than EmbeddingGemma 2.** With 32 short passages each, over all lengths, keyword search alone got 58 recall facts right and EmbeddingGemma 2 alone 11. Here the question says "access code" and "project" and so does every fact sentence.

**Thinking on adds a little.** 25 recall facts gained against 4 lost, with 32 short passages, at 4.8 to 5.8 seconds per answer against 1.3 to 1.6.

**The misses are retrieval misses.** Of the facts whose sentence reached E2B, it answered 328 of 330 right with 16 short passages and 331 of 360 with 32. At 127k EmbeddingGemma 2's 32 best short passages held 52 of the 80 fact sentences; keyword search's held all 80.

---

#### Step 8 — Link: Facts Found of 80

| Setting | 16k | 32k | 64k | 98k | 127k |
| :--- | :--- | :--- | :--- | :--- | :--- |
| Whole document in the prompt | 21 | 14 | 1 | 11 | 3 |
| EmbeddingGemma 2, 32 short passages | 15 | 8 | 9 | 12 | 5 |
| EmbeddingGemma 2, 32 short, thinking on | 22 | 10 | 13 | 15 | 6 |
| Keyword search, 32 short passages | 🥇 37 | 🥇 40 | 🥇 37 | 🥇 19 | 🥇 5 |

Joining two sentences stays hard. EmbeddingGemma 2 with 16 short passages found 25 of 400 over all lengths, against 50 for the whole document. The project sentence and the office sentence share no words except the person's name, which the question does not contain, so one ranking with the question rarely brings both. At 127k keyword search's 32 passages held 70 of the 160 sentences needed.

---

#### Step 9 — Time per Question

Median seconds, with the indexing done once per document:

| Setting | 16k | 64k | 127k |
| :--- | :--- | :--- | :--- |
| Whole document in the prompt | 6.2 | 39.6 | 117.2 |
| EmbeddingGemma 2 index, short passages (once) | 2.3 | 8.9 | 17.5 |
| Answer from 16 short passages | 1.0 | 1.0 | 0.8 |
| Answer from 32 short passages | 1.5 | 1.5 | 1.3 |

At 127k the first question costs 18.3 seconds with EmbeddingGemma 2 and 16 passages, 6.4x faster than the whole document, and every later question on the same document 0.8 seconds. The keyword ranking runs on the CPU and was not timed.

The card held 5,301 MiB on every one of 1,620 E2B requests, with both servers up throughout.

---

#### Step 10 — E4B Beside EmbeddingGemma 2

E4B ran beside EmbeddingGemma 2 at `-ub 2048` with the same documents, questions and scorer, so every E4B answer pairs with an E2B answer:

```
$ make -C local-llamacpp-3050oem-embed2 serve UBATCH=2048
$ make -C local-llamacpp-3050oem-4b-q4_0 serve
```

What each costs the other, three runs per cell:

| | E4B alone | EmbeddingGemma 2 idle | EmbeddingGemma 2 indexing |
| :--- | :--- | :--- | :--- |
| Card in use | 6,624 MiB | 7,215 MiB | 7,261 MiB answering at 127k |
| E4B generation, median tok/s | 97.2 – 97.7 | 97.3 – 97.5 (0.999x) | 48.2 – 48.8 (0.50x) |
| E4B reading a 16,404-token prompt | 8.77 – 8.82 s | 8.80 – 8.87 s | 14.56 – 14.59 s (1.65x the time) |

The index of 439 passages took 10.0 to 10.2 seconds with E4B idle and 16.6 to 16.9 while it generated.

Facts found of 80, E4B, with E2B on the same documents in brackets:

| Setting | 16k | 32k | 64k | 98k | 127k |
| :--- | :--- | :--- | :--- | :--- | :--- |
| Recall, whole document | 78 [52] | 76 [14] | 76 [7] | 69 [4] | 68 [11] |
| Recall, EmbeddingGemma 2, 16 short | 75 [75] | 72 [71] | 69 [68] | 70 [70] | 44 [44] |
| Recall, keyword search, 32 short | 🥇 80 [78] | 🥇 80 [78] | 🥇 80 [71] | 🥇 80 [74] | 🥇 80 [77] |
| Link, whole document | 60 [21] | 56 [14] | 44 [1] | 42 [11] | 🥇 23 [3] |
| Link, keyword search, 32 short | 🥇 75 [37] | 🥇 65 [40] | 🥇 56 [37] | 32 [19] | 7 [5] |

**E4B's lead holds after correction.** Compared document by document, sign test, Holm over 28 tests: with the whole document E4B was ahead on 47 recall documents and behind on none, and with keyword search's 32 passages ahead on 11 and behind on none. With EmbeddingGemma 2's 16 passages the two models were level.

**Each E4B answer costs more time.** Median seconds at 127k: the whole document 143.3 against E2B's 117.2, keyword search's 32 passages 2.1 against 1.3.

---

#### Compare and Contrast

| | Whole document | EmbeddingGemma 2, 16 short | Keyword search, 32 short |
| :--- | :--- | :--- | :--- |
| Recall at 127k, of 80 | 11 | 44 | 🥇 77 |
| Recall, all lengths, of 400 | 88 | 328 | 🥇 378 |
| Link, all lengths, of 400 | 50 | 25 | 🥇 138 |
| Answer time at 127k | 117.2 s | 🥇 0.8 s | 1.3 s |
| Index time at 127k, once | none | 17.5 s on the GPU | not timed, CPU |
| Extra card memory | none | 602 – 1,466 MiB | none |

The same three with E4B as the generator:

| | Whole document | EmbeddingGemma 2, 16 short | Keyword search, 32 short |
| :--- | :--- | :--- | :--- |
| Recall at 127k, of 80 | 68 | 44 | 🥇 80 |
| Recall, all lengths, of 400 | 367 | 330 | 🥇 400 |
| Link, all lengths, of 400 | 225 | 26 | 🥇 235 |
| Answer time at 127k | 143.3 s | 🥇 1.4 s | 2.1 s |

**Pros and cons**

- **Whole document.** 🟢 Nothing to build; with E4B, 68 of 80 at 127k. ❌ With E2B, 11 of 80; with either, two minutes or more a question at 127k.
- **EmbeddingGemma 2.** 🟢 Built to match by meaning, fits beside E2B or E4B, and answers in under a second. ⚠️ Behind keyword search when the question shares the document's words, untested when it does not.
- **Keyword search.** 🟢 Best on every count here, no GPU memory. ⚠️ Finds only passages that share the question's words.

---

#### So, Which One?

**One 8 GB card: serve E2B and EmbeddingGemma 2 together.** They take 5,291 MiB and change no answer.

**For the best answers on 8 GB: E4B beside EmbeddingGemma 2 at `-ub 2048`.** 7,261 MiB with a 127k-token document in play; with keyword search's 32 passages it found 400 of 400.

**For a long document: retrieve short passages and give the generator 16 to 32 of them.** Keyword search when the question uses the document's words, EmbeddingGemma 2 when it describes what it wants in other words.

**For speed: E2B.** 142 tokens per second against E4B's 97, 1.3 seconds a retrieved answer against 2.1, and 2.9 GB of the card left free.

---

#### Summary

The goal of this article was to run two different Gemma models on one 8 GB card, a Gemma 4 generator and EmbeddingGemma 2, and to find out what retrieval does for E2B and E4B on long documents. The key to the solution was the same documents, facts and scorer as the earlier long-context study, so every retrieved answer pairs with a whole-document answer. The results were:

- 🟢 E2B and EmbeddingGemma 2 fit together in 5,291 MiB of 8,192.
- 🟢 E4B fits beside EmbeddingGemma 2 at its full context, 7,261 MiB with a 127k-token document in play; the 12B only at 16,384 tokens.
- 🟢 An idle EmbeddingGemma 2 costs E4B nothing measurable; sharing changed no answer.
- ⚠️ Each runs at about half speed while the other is busy.
- 🟢 E2B's recall at 127k rose from 11 of 80 to 77 with retrieval, with each answer 90x faster.
- 🟢 E4B found 68 of 80 at 127k with the whole document, and 400 of 400 with keyword search.
- ⚠️ Keyword search beat EmbeddingGemma 2 on these questions, which share the facts' wording.
- ❌ Joining two facts stays weak at 127k with any setting: 23 of 80 at best.

Scope: one RTX 3050 OEM with 8 GB in one desktop, llama.cpp `7182ef71e`, Gemma 4 E2B as an exact Q4_0 repack of Google's QAT weights and EmbeddingGemma 2 as bf16, 2026-12-01; E4B the same way, 2026-12-04. One document, the NVIDIA driver README, with synthetic facts whose wording overlaps the question; questions worded differently from the text, real documents and other passage sizes are untested. 10 documents per length and question kind, one run each, one seed per trial with thinking on. The generators beside EmbeddingGemma 2 were checked with one reply each. The E2B run made 80 paired tests against the whole document and 6 between settings, and the E4B run 28 against E2B, each set corrected for its number (Holm); the differences named hold after it. At 16k only three settings beat the whole document beyond chance, and three with long passages or 128-value vectors fell behind it; from 32k on none fell behind.

The strategy for running two models on one small GPU was validated with an incremental step by step approach.

---

#### References

- [gemma4-dev on GitHub](https://github.com/xbill9/gemma4-dev)
- [This article's evidence: scripts and outputs](https://github.com/xbill9/gemma4-dev/tree/main/docs/gemma4-e2b-rag-embed2-3050/evidence)
- [The retrieval run](https://github.com/xbill9/gemma4-dev/tree/main/local-llamacpp-3050oem-2b-q4_0/benchmarks/runs/2026-12-01-rag-e2b-3050oem)
- [The sharing run](https://github.com/xbill9/gemma4-dev/tree/main/local-llamacpp-3050oem-2b-q4_0/benchmarks/runs/2026-12-01-sharing-e2b-embed2-3050oem)
- [The E4B run](https://github.com/xbill9/gemma4-dev/tree/main/local-llamacpp-3050oem-4b-q4_0/benchmarks/runs/2026-12-04-sharing-rag-e4b-embed2-3050oem)
- [The EmbeddingGemma 2 rig](https://github.com/xbill9/gemma4-dev/tree/main/local-llamacpp-3050oem-embed2)
- [Benchmarking Gemma 4 E2B with Long Contexts](https://dev.to/gde/benchmarking-gemma-4-e2b-with-long-contexts-1jb9)
- [EmbeddingGemma 2 on Hugging Face](https://huggingface.co/google/embeddinggemma-2)
- [llama.cpp](https://github.com/ggml-org/llama.cpp)

Hope you enjoyed it!
