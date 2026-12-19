---
title: "A Local Decision Model on the Intel Xe GPU You Already Have"
published: false
description: "Gemma 4 E2B answers three fixed-choice questions about a support ticket in half a second on a laptop's Intel Iris Xe GPU, by reading the probabilities of the allowed answers through llama.cpp. The answers match the ones it writes as JSON, 4.8x sooner, and the same server runs a tool-using agent with a LoRA adapter switched on per request."
tags: gemma, llm, vulkan, agents
cover_image: https://raw.githubusercontent.com/xbill9/gemma4-dev/main/docs/gemma4-e2b-decisions-iris-xe/devto-cover.94169177.jpg
---

Gemma 4 E2B can sort a support ticket in half a second on the Intel Iris Xe GPU inside a Core i5-1340P laptop: which team owns it, whether the customer wants a refund, and how urgent it is. It runs locally in llama.cpp, with no discrete graphics card and no cloud call.

The speed comes from reading the answer instead of writing it. The allowed answers are known in advance, so the model only has to say how likely each one is. On 48 labelled tickets this gives the same answer as generated JSON on all 144 questions, in 0.51 s a ticket against 2.45 s.

The same running server also works as a tool-using agent. With a 48 MB LoRA adapter switched on for those requests, E2B gets 19 of 20 agent tasks right, against 5 of 20 without it.

This article provides a step by step guide to running Gemma 4 E2B as a decision model on an Intel laptop GPU: serving it, reading probabilities, checking them against the CPU and against public data, and adding two adapters.

https://github.com/xbill9/decisions-api

---

#### The Findings

**Reading the answer is 4.8x faster than writing it.** 0.51 s a ticket at the median against 2.45 s, with the same prompt and the same 144 answers. The laptop's CPU takes 0.96 s.

**The GPU earns its place by reading.** Writing the JSON takes 2.45 s on the GPU and 2.35 s on the CPU. Reading probabilities takes 0.51 s and 0.96 s.

**Accuracy holds up on public data.** On 499 records from a public test suite, reading scores 319 and writing scores 324, within chance.

**Plain E2B is too sure of itself.** When it gives an answer 70% or more on the tickets, it is right 88% of the time, and it is below 70% on only 5 of 144 answers. An adapter trained for decisions raises that 88% to 95% and marks 28 answers as unsure, with the same overall accuracy.

**One server does two jobs.** The agent adapter is loaded next to the model and switched per request: off for decisions, on for agent tasks.

---

#### What Was Measured

- **Laptop:** Samsung Galaxy Book3 360, Core i5-1340P, Iris Xe (RPL-P), 8 GB of memory shared by CPU and GPU, `performance` power profile.
- **Serving:** llama.cpp `7182ef71e`, Vulkan build for the GPU and a CPU-only build, one request at a time, temperature 0.
- **Model:** an exact Q4_0 repack of Google's QAT weights for Gemma 4 E2B, a 2.6 GB file.
- **Tickets:** 48 hand-labelled support tickets, three questions each: `dept` (six teams), `wants_refund` (yes or no), `urgency` (three levels).
- **Public data:** 499 records drawn at random from the 3,880-record Nimble suite, which covers yes/no, multiple-choice and 1 to 5 rating questions from 13 datasets.
- **Agent:** Google ADK with four tools, 20 lookup tasks in a generated workspace of text files.

---

#### At This Point You Should Have…

- A laptop with an Intel Iris Xe GPU and the Mesa Vulkan driver
- A llama.cpp build with Vulkan
- The E2B GGUF, [xbill9/gemma-4-E2B-it-qat-q4_0-exact-gguf](https://huggingface.co/xbill9/gemma-4-E2B-it-qat-q4_0-exact-gguf)
- Python 3 with `httpx`, and a clone of [decisions-api](https://github.com/xbill9/decisions-api)
- For the agent: `google-adk`, `litellm` and the [agent adapter](https://huggingface.co/xbill9/gemma-4-E2B-it-qat-agent-lora)

---

#### Step 1 — Serve E2B on the Iris Xe

```bash
llama-server -m gemma-4-E2B-it-q4_0-exact.gguf -ngl 99 -fa off -t 4 -c 4096 \
  --parallel 1 --reasoning off --jinja --swa-full --cache-ram 0 --host 127.0.0.1 --port 8080
```

Two settings matter here:

- **`-fa off`** turns flash attention off. E2B is faster without it on this GPU at every power profile.
- **`--swa-full`** keeps the whole sliding-window cache, so the server can reuse a prompt it has already read. On 24 tickets, three reads take 0.52 s with that reuse and 3.18 s when every prompt is read in full.

---

#### Step 2 — Read the Answer Instead of Writing It

Asked for JSON, E2B writes this:

```json
{
  "dept": "billing",
  "wants_refund": true,
  "urgency": 1
}
```

Everything except the three values is known before the model starts. So the client supplies the text up to each value and asks the server for one token, with the probabilities of the candidates:

```python
r = httpx.post("http://127.0.0.1:8080/completion", json={
    "prompt": prompt + '{\n  "dept": "',
    "n_predict": 1, "n_probs": 200, "temperature": 0, "cache_prompt": True})
```

The client keeps only the allowed values, scales their probabilities to add up to 1, and takes the largest. It writes that value into the prompt and moves on to the next question.

Two tickets, as returned:

```text
I was charged twice for order #4471. Please refund the duplicate charge.
  dept          billing 1.000  shipping 0.000  technical 0.000  account 0.000  returns 0.000  other 0.000
  wants_refund  yes 1.000  no 0.000
  urgency       0 0.011  1 0.968  2 0.020
  0.53 s, 49 tokens read
Can you send me a PDF invoice for my March payment? Our accountant needs it.
  dept          billing 0.996  shipping 0.000  technical 0.001  account 0.000  returns 0.000  other 0.002
  wants_refund  yes 0.001  no 0.999
  urgency       0 0.961  1 0.032  2 0.007
  0.51 s, 48 tokens read
```

🔎 Tip: put the questions before the ticket. They never change, so they stay in the server's cache, and only the ticket and a few tokens per question are read each time.

🔎 Tip: an option can be more than one token. "entailment" starts with the token "ent", so a lookup for the whole word finds nothing. `decide.py` splits every option with the server's `/tokenize` endpoint and multiplies the probabilities along its tokens.

---

#### Step 3 — Score the Tickets

```bash
python3 bench.py --backends gemma_jp_qf    # read the values
python3 bench.py --backends gemma_qf       # write the JSON, same prompt
```

| 48 tickets | All three right | Answers right, of 144 | Median, GPU | Median, CPU |
|---|---|---|---|---|
| 🥇 Read, questions first | 33 | 126 | 0.51 s | 0.96 s |
| Write, questions first | 33 | 126 | 2.45 s | 2.35 s |
| Read, ticket first | 35 | 126 | 1.44 s | 4.26 s |
| Write, ticket first | 36 | 128 | 3.30 s | 5.53 s |

Reading and writing with the questions first agree on all 144 answers. A repeat of the first row the next day gave the same answers at a 0.57 s median. The three-ticket gap between the two prompt orders is within chance on 48 tickets.

Google's hosted Gemini Decisions API ran on the same tickets on 2026-12-16: `gemini-decision-1` had all three right on 29 at a 196 ms median, and `gemini-decision-2` on 39 at 143 ms. E2B on the laptop sits between the two on this set, and the tickets stay on the machine.

---

#### Step 4 — Check the GPU Against the CPU

Half of the tickets, read on both devices with an A/B/C label prompt: 70 of 72 answers are the same. The two that differ are close calls, such as a refund question at 0.61 on the GPU and 0.37 on the CPU. The median difference in probability is 0.013 or less on each question.

---

#### Step 5 — Check It on Public Data

The tickets are one small set with one person's labels. The Nimble suite adds longer texts and other kinds of question. 499 records, three ways to ask:

| Format | Right, of 499 | |
|---|---|---|
| Write the JSON | 324 | 64.9% |
| Read the value in the JSON | 319 | 63.9% |
| Read an A/B/C label | 339 | 67.9% |

Reading and writing give the same answer on 478 of 499 records, and the 5-record gap is within chance (exact McNemar, p = 0.33).

The label format asks for a letter and reads that. It is ahead here by 20 records over reading the JSON, which is also within chance (p = 0.07). On the tickets the same label prompt gets only 25 of 48 fully right, against 33 for the JSON. The better format depends on the task, so test both on your own labelled examples.

---

#### Step 6 — Can You Trust the Probability?

A probability is useful when it tells you which answers to send to a person. On the 499 records, reading the JSON value:

| Stated probability | Right |
|---|---|
| Below 0.7 | 59 of 129, 46% |
| 0.7 to 0.9 | 74 of 131, 56% |
| 0.9 to 0.99 | 136 of 186, 73% |
| Above 0.99 | 50 of 53, 94% |

The order is right: higher means safer. The values run too high, since an answer at 0.9 is right far less than 90% of the time.

[A QLoRA adapter trained for decisions](https://huggingface.co/xbill9/gemma-4-E2B-it-qat-decision-lora) helps with this. It was trained on an RTX 3050 on 10,000 rows of openly licensed decision data, uses its own letter prompt, and runs on the Iris Xe with `--lora`:

| 48 tickets, letter prompt | All three right | Right at 0.7 or above | Right below 0.7 | Median |
|---|---|---|---|---|
| Plain E2B | 31 | 123 of 141, 87% | 1 of 3 | 1.32 s |
| E2B + decision adapter | 30 | 110 of 116, 95% | 14 of 28, 50% | 2.19 s |

Accuracy is level, 124 of 144 answers for both. The adapter moves the doubtful answers below the line: a person checks 28 answers out of 144, and the rest are 95% right.

---

#### Step 7 — Add an Agent to the Same Server

The agent adapter comes from [a separate QLoRA run](https://dev.to/gde/qlora-on-an-8-gb-gpu-gemma-4-e2b-beats-the-12b-it-learned-from-as-an-adk-agent-ja1), where E2B learned a four-tool lookup task from Gemma 4 12B's successful runs. The server loads it without applying it:

```bash
llama-server ... -c 16384 --lora gemma-4-E2B-it-agent-lora-qat-f16.gguf --lora-init-without-apply
```

Each request then chooses its strength, `"lora": [{"id": 0, "scale": 1.0}]` for the agent and `0.0` for decisions. In ADK it goes through LiteLLM:

```python
LiteLlm(model="openai/gemma", api_base="http://127.0.0.1:8080/v1", api_key="none",
        extra_body={"lora": [{"id": 0, "scale": 1.0}]})
```

| 20 agent tasks | Right | Median per task |
|---|---|---|
| 🥇 E2B + agent adapter, GPU | 19 | 32.8 s |
| E2B + agent adapter, CPU | 19 | 65.8 s |
| Plain E2B, GPU | 5 | 28.7 s |

The GPU and CPU runs made the same tool calls and gave the same answer on all 20 tasks.

On the same server, the tickets with the adapter at 0 give the same 144 answers as before, at 0.58 s. With it at 1 they still get 33 of 48 fully right, at 1.18 s, so decisions run faster with it off.

---

#### Compare and Contrast

**Reading probabilities** is the fast path for any question with a fixed list of answers: 0.51 s for three questions, plus a number to act on.

**Writing JSON** gives the same quality at 2.45 s. It is the choice when a field has no fixed list, such as a name or a summary.

**The GPU** is 1.86x the CPU's speed at reading probabilities and 2.01x on the agent. On written JSON with the questions first the two are level.

**The decision adapter** keeps the accuracy and gives a more useful probability, at 1.66x the time of the same prompt without it.

---

#### So, Which One?

- For routing, triage and yes/no checks on a laptop: **read the probabilities on the GPU**, questions first, `--swa-full` on.
- To decide what a person should review: **the decision adapter**, with a cut-off chosen on your own labelled examples.
- For tool-using tasks with no one waiting: **the agent adapter**, about half a minute a task.
- For the best accuracy on these tickets: **`gemini-decision-2`** in the cloud.

---

#### Summary

The goal of this article was to run Gemma 4 E2B as a local decision model on an Intel laptop GPU. The key to the solution was reading the probabilities of the allowed answers inside the JSON the model would write, with the questions held in the server's cache. The results were:

- 🟢 Three decisions per ticket in 0.51 s on an Iris Xe, 4.8x faster than writing the same JSON.
- 🟢 The same 144 answers as written JSON on the tickets, and 319 against 324 right on 499 public records.
- 🟢 One server handles decisions and a tool-using agent, 19 of 20 tasks right, with the adapter switched per request.
- 🟢 A decision adapter lifts confident answers from 87% to 95% right.
- ⚠️ Plain E2B's probabilities run too high, so set the cut-off on labelled data.
- ⚠️ The best answer format changes with the task.
- ❌ Without prompt reuse the same three reads take 3.18 s.

Scope: one Samsung Galaxy Book3 360 (730QFG) with a Core i5-1340P and 8 GB, Debian sid, Mesa Vulkan driver, llama.cpp `7182ef71e`, Gemma 4 E2B as an exact Q4_0 repack of the QAT weights, 2026-12-18 and 2026-12-19, one run per setting at temperature 0. The 48 tickets were labelled by one person, and the JSON and A/B/C formats were compared on those same tickets before the public records were run. The public sample leaves out the three records over 6,000 characters. CPU threads were set to 8 and not swept. The 20 agent tasks are a small sample, on workspaces generated with different filler text from the RTX 3050 runs of the same adapter. Gemini figures come from six runs per model on 2026-12-16. Several requests at once, battery power, and other Intel GPUs were not measured.

The strategy for running Gemma 4 E2B as a local decision model was validated with an incremental step by step approach.

---

#### References

- [decisions-api on GitHub: tickets, questions and `decide.py`](https://github.com/xbill9/decisions-api)
- [gemma4-dev on GitHub](https://github.com/xbill9/gemma4-dev)
- [The ticket and agent run](https://github.com/xbill9/gemma4-dev/tree/main/local-llamacpp-i51340p-2b-q4_0/benchmarks/runs/2026-12-18-decide-agent-i51340p)
- [The public-data and decision-adapter run](https://github.com/xbill9/gemma4-dev/tree/main/local-llamacpp-i51340p-2b-q4_0/benchmarks/runs/2026-12-19-decide-suite-i51340p)
- [The decision adapter on Hugging Face](https://huggingface.co/xbill9/gemma-4-E2B-it-qat-decision-lora)
- [How the decision adapter was trained](https://github.com/xbill9/gemma4-dev/tree/main/local-llamacpp-3050oem-2b-q4_0/benchmarks/runs/2026-12-18-decision-lora-e2b-3050oem)
- [This article's evidence](https://github.com/xbill9/gemma4-dev/tree/main/docs/gemma4-e2b-decisions-iris-xe/evidence)
- [QLoRA on an 8 GB GPU: how the agent adapter was trained](https://dev.to/gde/qlora-on-an-8-gb-gpu-gemma-4-e2b-beats-the-12b-it-learned-from-as-an-adk-agent-ja1)
- [The agent adapter on Hugging Face](https://huggingface.co/xbill9/gemma-4-E2B-it-qat-agent-lora)
- [Gemini Decision 2 vs Gemini Decision 1](https://dev.to/gde/gemini-decision-2-vs-gemini-decision-1-same-price-sharper-answers-124j)
- [EmbeddingGemma 2 on the same laptop: the i5-1340P rig](https://github.com/xbill9/gemma4-dev/tree/main/local-llamacpp-i51340p-embed2)
- [llama.cpp](https://github.com/ggml-org/llama.cpp)

Hope you enjoyed it!
