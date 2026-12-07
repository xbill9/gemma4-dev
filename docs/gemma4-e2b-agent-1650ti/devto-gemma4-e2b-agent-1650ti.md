---
title: "Agents on Constrained Deployments: Gemma 4 E2B on a 4 GB GTX 1650 Ti"
published: false
description: "Gemma 4 E2B on a 4 GB laptop GTX 1650 Ti answered the same tool-calling tasks as on an 8 GB RTX 3050, level in five of six settings. Thinking on with a new conversation per task reached 322 of 500, against 323 on the 3050, at 2.03x the time."
tags: gemma, llm, agents, ai
cover_image: https://raw.githubusercontent.com/xbill9/gemma4-dev/main/docs/gemma4-e2b-agent-1650ti/devto-cover.a545de6c.jpg
---

Gemma 4 E2B on a 4 GB laptop GTX 1650 Ti answers the same tool-calling tasks it answers on an 8 GB RTX 3050. As served, with its drafter and thinking off, it answered 89 of 500 lookup tasks against the 3050's 83. Five of the six settings were level between the cards; with no drafter the 1650 Ti answered 64 against 107.

The setting that matters is the same on both cards: thinking on, with a new conversation per task, answered 322 of 500 here and 323 on the 3050. It took 5.16 hours for the 500 tasks, 2.03 times the 3050's time, and the card used 2,326 MiB.

For an E2B agent on a 4 GB card, turn thinking on and start a new conversation per task. One run of each setting, 50 sessions of 10 tasks.

This article provides a step by step test of Gemma 4 E2B as a tool-calling agent on a 4 GB laptop GPU: the 4-bit QAT build on a GTX 1650 Ti Max-Q through llama.cpp, run on the same workspaces and questions as an RTX 3050 study. The model searched a workspace of text files with four tools to answer questions about services, in six server settings, 3,000 tasks in all.

https://github.com/xbill9/gemma4-dev/tree/main/docs/gemma4-e2b-agent-1650ti

---

#### The Findings

**The 4 GB card gives the same answers as the 3050.** Five of six settings level, session by session, including as served and the best setting: 322 of 500 against 323. With no drafter the 1650 Ti fell behind, 64 against 107.

**Thinking on and a new conversation per task are the two levers.** Thinking on lifted E2B from 91 to 189 of 500 (p = 9.85e-5). A new conversation per task lifted it from 89 to 173 as served, and from 189 to 322 with thinking on. All three hold after correction.

**The drafter and Google's sampling settings change no answers.** 89 with the drafter against 64 without, and 91 with Google's sampling against 64 at temperature 0, both level.

**The 1650 Ti takes 2.0 to 5.7 times the 3050's time.** It reads new text at 187 to 299 tokens per second against the 3050's 2,410 to 3,529, and agent requests are mostly reading. The whole study took 18.2 hours against 6.0.

**What to do with it.**

- 🟢 E2B fits a 4 GB card as an agent server, in 2,326 to 2,518 MiB, and answers as it does on an 8 GB card.
- ⚠️ Turn thinking on and start a new conversation per task: 322 of 500.
- ❌ Even then it misses 178 of 500 tasks and spends 57.6 seconds per right answer.

---

#### What Was Measured

| | |
| :--- | :--- |
| Model | Gemma 4 E2B, exact Q4_0 repack of Google's QAT weights, with Google's QAT drafter as exact Q4_0 |
| Card | GTX 1650 Ti with Max-Q Design, 4 GB, driver 620.73.04, in a laptop with an i7-10750H and 15,658 MiB of RAM |
| Against | RTX 3050 OEM, 8 GB, driver 615.78.08, the same tasks, 2026-11-26 to 27 |
| Server | llama.cpp `7182ef7`, one request at a time, 131,072 tokens of context, f16 cache |
| Tools | `list_files`, `read_file`, `search`, `submit_answer` |
| Tasks | 50 sessions of 10 questions, the same 500 for every setting on both cards |
| Settings | 6, listed in Step 2 |

---

#### At This Point You Should Have…

- An NVIDIA card with 4 GB, here a laptop GTX 1650 Ti
- llama.cpp built with CUDA, here commit `7182ef7`
- Python 3
- A clone of [gemma4-dev](https://github.com/xbill9/gemma4-dev)

---

#### Step 1 — The Test

Each session builds a workspace of plain-text files from a fixed seed: a deploy manifest naming 12 services with their config file and owner, one config file per service with a `listen_port` line, an on-call roster with pager numbers, one log per service with a single `ERROR` line, and six notes files. Lines of filler from the NVIDIA driver README surround every fact, so reading one file adds about a thousand tokens to the conversation.

The filler comes from the 3050 host's copy of the README, kept with the run, so the 50 workspaces on the 1650 Ti are byte for byte the 3050's.

The model gets four tools through the OpenAI `tools` field:

- `list_files(dir)` lists a directory
- `read_file(path, start_line)` returns up to 60 lines
- `search(text)` returns up to 15 matching lines with file and line number
- `submit_answer(answer)` records the answer

Ten questions per session, four kinds:

| Kind | Question | Path to the answer |
| :--- | :--- | :--- |
| port | What port does service S listen on? | manifest, then config |
| pager | What is the pager number of the owner of service S? | manifest, then roster |
| error | What error code is in the log of service S? | log |
| owner | What port does the service owned by P listen on? | manifest, then config |

The system prompt tells the model to use the tools, submit just the answer, and not guess. A task allows 12 tool calls. Scoring is by code: the digits of the submitted answer, or the last number of 3 to 6 digits in a reply with no tool call, must equal the stored answer.

---

#### Step 2 — Six Settings

| Setting | Drafter | Sampling | Thinking | Conversation |
| :--- | :--- | :--- | :--- | :--- |
| **As served** | 1 token | temperature 0 | off | one per session |
| No drafter | none | temperature 0 | off | one per session |
| Google's sampling | none | temperature 1.0, top-k 64, top-p 0.95 | off | one per session |
| Thinking on | none | temperature 1.0, top-k 64, top-p 0.95 | on | one per session |
| As served, new conversation | 1 token | temperature 0 | off | one per task |
| Thinking on, new conversation | none | temperature 1.0, top-k 64, top-p 0.95 | on | one per task |

"As served" is how E2B serves on each card. The 1650 Ti drafts 1 token and keeps the per-layer embedding table in system RAM; the 3050 drafts 2 and keeps the table on the card. In one conversation per session, every tool result stays in context for the next question, as in a coding-assistant session; with one per task, each question starts from the system prompt on the same workspace. Replies are capped at 1,024 tokens, and 8,192 with thinking on.

No session came near the 131,072-token context: the longest conversation on the 1650 Ti held 71,267 tokens, with no drafter.

---

#### Step 3 — Answers on Both Cards

Tasks answered right, of 500, the same tasks on both cards:

| Setting | 1650 Ti | 3050 | Sessions ahead / behind on the 1650 Ti | p |
| :--- | ---: | ---: | :--- | ---: |
| As served | 89 | 83 | +19 / −20 | 1 |
| No drafter | 64 | 107 | +11 / −22 | 0.0801 |
| Google's sampling | 91 | 77 | +15 / −14 | 1 |
| Thinking on | 189 | 204 | +15 / −27 | 0.0884 |
| As served, new conversation | 173 | 186 | +9 / −19 | 0.0872 |
| Thinking on, new conversation | 🥇 322 | 🥇 323 | +21 / −21 | 1 |

The comparison is session by session: total right per session on each card, with an exact sign test over the sessions where the cards differ. None of the six gaps holds on that test after correction for the 11 tests in this article.

The sign test counts sessions ahead and behind and ignores by how much. A Wilcoxon signed-rank test on the per-session differences, which weighs the size, agrees on five settings and puts the 1650 Ti behind with no drafter: p = 0.0208 after correction. Resampling the 50 sessions puts its shortfall at 17 to 70 tasks in 95% of draws.

The cards agree on totals more than on single tasks. As served, the same task ended right on one card and not the other 92 times in 500: 49 times on the 1650 Ti only and 43 on the 3050 only. Greedy text depends on the card and the drafter length, so after the first few replies the two conversations differ.

---

#### Step 4 — How the Misses Look

How each task ended on the 1650 Ti, of 500:

| | Right | Wrong number | Gave up in prose | Out of tool calls |
| :--- | ---: | ---: | ---: | ---: |
| As served | 89 | 150 | 228 | 33 |
| No drafter | 64 | 176 | 213 | 47 |
| Google's sampling | 91 | 122 | 278 | 9 |
| Thinking on | 189 | 158 | 151 | 2 |
| As served, new conversation | 173 | 124 | 73 | 130 |
| Thinking on, new conversation | 322 | 125 | 23 | 30 |

**With thinking off, E2B gives up.** The most common reply with no answer, as served, opens with *"I have searched the available files and found no information"*. The 3050 run gave up on 217 tasks as served against 228 here.

**A new conversation turns giving up into searching.** As served in a new conversation, E2B gave up in prose on 73 tasks against 228, and ran out of its 12 tool calls on 130.

**Thinking on submits through the tool.** With thinking on and a new conversation per task, 426 of 500 answers went through `submit_answer`, against 27 as served.

---

#### Step 5 — One Conversation or a New One per Task

| Setting | One conversation | New conversation per task | Sessions ahead / behind | p | After correction |
| :--- | ---: | ---: | :--- | ---: | :--- |
| As served | 89 | 🥇 173 | new +38 / −6 | 9.43e-7 | holds |
| Thinking on | 189 | 🥇 322 | new +41 / −4 | 9.33e-9 | holds |

On the 3050 the same comparisons gave 83 against 186 and 204 against 323. As served in one conversation, the median conversation held 29,079 tokens by the last question of a session on the 1650 Ti, and E2B answered 2 of 50 last questions.

Right answers by kind, of 150 port, 150 pager, 100 error and 100 owner questions:

| | Port | Pager | Error | Owner |
| :--- | ---: | ---: | ---: | ---: |
| As served | 19 | 6 | 38 | 26 |
| Thinking on | 37 | 62 | 49 | 41 |
| As served, new conversation | 4 | 19 | 85 | 65 |
| Thinking on, new conversation | 52 | 103 | 89 | 78 |

Port and pager questions need the manifest, then a second file. As served E2B answered 25 of those 300 on the 1650 Ti, and 99 with thinking on in one conversation; the 3050 answered 10 and 110.

---

#### Step 6 — The Drafter, Sampling and Thinking

| Comparison | Right | Sessions ahead / behind | p | After correction |
| :--- | :--- | :--- | ---: | :--- |
| No drafter vs drafter | 64 vs 89 | +15 / −20 | 0.5 | level |
| Google's sampling vs temperature 0 | 91 vs 64 | +24 / −15 | 0.2 | level |
| Thinking on vs off | 189 vs 91 | +37 / −10 | 9.85e-5 | holds |

Thinking on and off are compared both with Google's sampling settings. With thinking on, E2B thought in 1,536 of 1,647 requests in one conversation and in all 3,484 with a new conversation per task.

All 11 tests in the article are paired by session and corrected with Holm: the six between cards in Step 3, the two in Step 5 and the three here.

---

#### Step 7 — Time and Memory

Wall clock for the 500 tasks:

| Setting | 1650 Ti | 3050 | 1650 Ti / 3050 | Seconds per right answer, 1650 Ti |
| :--- | ---: | ---: | ---: | ---: |
| As served | 161.7 min | 33.2 min | 4.87 | 109.0 |
| No drafter | 187.8 min | 40.4 min | 4.65 | 176.1 |
| Google's sampling | 67.8 min | 17.0 min | 4.00 | 🥇 44.7 |
| Thinking on | 195.8 min | 85.6 min | 2.29 | 62.2 |
| As served, new conversation | 169.6 min | 29.8 min | 5.69 | 58.8 |
| Thinking on, new conversation | 309.3 min | 152.1 min | 🥇 2.03 | 57.6 |

**Reading sets the pace.** Agent replies are short, a median of 20 tokens as served, and each request re-reads the tool results added since the last one. The 1650 Ti read new text at a median of 193 tokens per second as served against the 3050's 2,410, 12.5 times slower; it generated at 78.9 tokens per second against 154.5.

**Thinking narrows the gap.** With thinking on, replies grow to a median of 161 to 183 tokens, generation takes a larger share of each request, and the 1650 Ti's time falls to 2.03 to 2.29 times the 3050's.

**The drafter pays less here.** It lifted generation 1.24 times on the 1650 Ti against 1.62 on the 3050, with 0.841 of drafted tokens accepted.

| | 1650 Ti | 3050 |
| :--- | ---: | ---: |
| Card memory at server start, as served | 2,518 MiB | 3,802 MiB |
| Card memory at server start, no drafter | 2,326 MiB | 3,610 MiB |
| Card power, median while serving | 🥇 39.7 W | 92.8 W |
| All six settings | 18.2 hours | 6.0 hours |

---

#### 🔎 Tip: Compare Two Cards by Sessions, Not Transcripts

The same greedy setting on two cards writes different text. As served, the first request of a task had the same length on both cards in 51 of 500 tasks, so the conversations differ from early on, and 92 tasks ended right on one card only. Totals per session are what stay level. Pair the cards by session, test the sessions that differ, and read single transcripts only as examples.

---

#### Compare and Contrast

| | 1650 Ti, 4 GB | 3050, 8 GB |
| :--- | :--- | :--- |
| Right, as served | 89 of 500 | 83 |
| Right, best setting | 322, thinking on, new conversation | 323, the same setting |
| Time for 500 tasks, best setting | 309.3 min | 🥇 152.1 min |
| Seconds per right answer, best setting | 57.6 | 🥇 28.2 |
| Reading new text, as served | 193 tok/s | 🥇 2,410 tok/s |
| Card memory, as served | 🥇 2,518 MiB | 3,802 MiB |

**Pros and cons**

- **1650 Ti.** 🟢 Same answers as the 3050 in five of six settings, including the best, with the full context in 2,518 MiB of a 4 GB laptop card. ❌ 2.0 to 5.7 times the 3050's time; the best setting took 5.16 hours for 500 tasks.
- **3050.** 🟢 Reads new text 11.8 to 13.3 times faster, so tool results cost little. ❌ Needs a desktop with an 8 GB card for the same answers.

---

#### So, Which One?

**An E2B agent on a 4 GB card: thinking on, Google's sampling settings, a new conversation per task.** It answered 322 of 500, the same as on the 3050, at 57.6 seconds per right answer.

**With thinking off, the 1650 Ti answers 64 to 173 of 500.** Short replies are fast to generate, but each request re-reads the tool results at under 300 tokens per second.

**E2B as an agent: still misses 178 of 500 at its best.** On an 8 GB card, [the 3050 study](https://dev.to/gde/gemma-4-as-an-agent-on-an-8-gb-gpu-e2b-e4b-or-12b-4l8) found Gemma 4 12B answering 485 of 500 as served.

---

#### Summary

The goal of this article was to find whether Gemma 4 E2B works as a tool-calling agent on a 4 GB laptop card as it does on an 8 GB desktop card. The key to the solution was the same 500 tasks on byte-identical workspaces on both cards, scored by code from what the model submitted and compared session by session. The results were:

- 🟢 The 1650 Ti answered level with the 3050 in five of six settings: 89 against 83 as served.
- ⚠️ With no drafter it trailed, 64 against 107.
- 🟢 Thinking on with a new conversation per task answered 322 of 500, against 323 on the 3050.
- ⚠️ Thinking on lifted E2B from 91 to 189 (p = 9.85e-5); a new conversation per task from 89 to 173 as served.
- 🟢 The drafter and Google's sampling changed no answers.
- ❌ The 1650 Ti took 2.03 to 5.69 times the 3050's time, reading new text 11.8 to 13.3 times slower.
- 🟢 E2B serves the full 131,072-token context in 2,326 to 2,518 MiB, at a median of 39.7 W.

Scope: one GTX 1650 Ti Max-Q with 4 GB in one laptop against one RTX 3050 OEM with 8 GB in one desktop, llama.cpp `7182ef7` on both, Gemma 4 E2B as exact Q4_0 repacks of Google's QAT weights, one request at a time, 2026-12-01 to 02 on the 1650 Ti. Each card ran its own serving setting: the drafter at 1 token with the per-layer table in system RAM on the 1650 Ti, and at 2 tokens with the table on the card on the 3050. One kind of workspace, generated text files with one fact per line, four tools and four question kinds; real repositories, longer tool outputs and other tool sets are untested. 50 sessions per setting, one run each, one seed per task for the sampled settings. Sessions 42 to 49 of the new-conversation setting as served ran on 2026-12-02, after the other five settings, on the same server settings. The article reports 11 paired tests; corrected for that number (Holm), thinking on and a new conversation per task hold, and the six differences between cards are level on the sign test; a Wilcoxon signed-rank test puts the no-drafter setting behind on the 1650 Ti (evidence/stat_audit.txt). "Level" means no gap beyond chance.

The strategy for testing a small model as an agent on a constrained GPU was validated with an incremental step by step approach.

---

#### References

- [gemma4-dev on GitHub](https://github.com/xbill9/gemma4-dev)
- [This article's evidence: scripts and outputs](https://github.com/xbill9/gemma4-dev/tree/main/docs/gemma4-e2b-agent-1650ti/evidence)
- [The 1650 Ti run](https://github.com/xbill9/gemma4-dev/tree/main/local-llamacpp-1650ti-2b-q4_0/benchmarks/runs/2026-12-01-agent-e2b-1650ti)
- [The 3050 run](https://github.com/xbill9/gemma4-dev/tree/main/local-llamacpp-3050oem-2b-q4_0/benchmarks/runs/2026-11-26-agent-e2b-3050oem)
- [Gemma 4 as an Agent on an 8 GB GPU: E2B, E4B or 12B?](https://dev.to/gde/gemma-4-as-an-agent-on-an-8-gb-gpu-e2b-e4b-or-12b-4l8)
- [Benchmarking Gemma 4 E2B with Long Contexts](https://dev.to/gde/benchmarking-gemma-4-e2b-with-long-contexts-1jb9)
- [Exact Q4_0 repack of Gemma 4 E2B QAT](https://huggingface.co/xbill9/gemma-4-E2B-it-qat-q4_0-exact-gguf)
- [llama.cpp](https://github.com/ggml-org/llama.cpp)

Hope you enjoyed it!
