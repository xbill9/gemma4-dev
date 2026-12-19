---
title: "QLoRA on an 8 GB GPU: Gemma 4 E2B Beats the 12B It Learned From as an ADK Agent"
published: false
description: "A QLoRA adapter trained on one 8 GB RTX 3050 takes Gemma 4 E2B from 177 to 480 of 500 agent tasks under Google ADK, ahead of the 12B whose runs it learned from (422). Trained on the QAT weights it beats the same adapter trained on the bf16 weights, 480 against 411. The same adapter on a 4 GB GTX 1650 Ti laptop scores 473 of 500."
tags: gemma, llm, finetuning, agents
cover_image: https://raw.githubusercontent.com/xbill9/gemma4-dev/main/docs/gemma4-qlora-agent-3050/devto-cover.36742216.jpg
---

A QLoRA adapter trained on one 8 GB RTX 3050 takes Gemma 4 E2B from 177 to 480 of 500 agent tasks run through Google's Agent Development Kit (ADK). The 12B whose successful runs it learned from answers 422 of the same 500.

The adapter adds 54 MiB to the card when served with llama.cpp over the exact Q4_0 file of E2B, and a task takes 3.39 s at the median against 10.07 s on the 12B. Training took 4.9 hours and peaked at 6,653 MiB.

The weights it is trained on matter. Trained on Google's QAT weights, the ones the served Q4_0 file is made from, the adapter scores 480. The same training on the bf16 weights scores 411, level with the 12B.

The same adapter file also runs on a 4 GB GTX 1650 Ti laptop GPU, where it answers 473 of 500, level with the 3050, at 16.74 s a task.

This article provides a step by step guide to fine-tuning Gemma 4 E2B as a tool-using agent on an 8 GB card: the agent in ADK, collecting a bigger model's runs, fitting QLoRA in 8 GB, serving the adapter with llama.cpp, and what it changes on each kind of question.

https://github.com/xbill9/gemma4-dev/tree/main/docs/gemma4-qlora-agent-3050

---

#### The Findings

**The adapter takes E2B from 177 to 480 of 500.** It gets 309 tasks right that plain E2B missed and misses 6 that plain E2B got.

**E2B with the adapter beats its teacher.** 480 against the 12B's 422: 64 tasks only the adapter got right, 6 only the 12B got. The 12B gave no answer on 78 tasks, 75 of them by reaching the 12-call limit. The adapter gave an answer on 499 of 500.

**Train on the weights you serve.** The adapter trained on the QAT weights beats the one trained on the bf16 weights, 480 against 411, with 77 tasks only the QAT one got and 8 only the bf16 one got. Both run over the same Q4_0 file.

**Multi-step lookups gain the most.** Finding the pager number of a service's owner needs the owner from the deploy manifest, then the pager from the roster: plain E2B gets 28 of 150, the 12B 104, E2B with the adapter 135. Ports go from 11 of 150 to 146.

**The adapter costs almost nothing to serve.** 3,865 MiB on the card against 3,811 without it, 3.39 s a task at the median against 2.71, and the whole 500 in 27.4 minutes against 95.0 on the 12B.

**The adapter carries over to a 4 GB laptop GPU.** On a GTX 1650 Ti it answers 473 of 500 against 480 on the 3050, and plain E2B 180 of 500 against 177 of 500; both pairs are within chance. Each task takes about 5 times as long, 16.74 s at the median.

---

#### What Was Measured

- **Card:** one NVIDIA GeForce RTX 3050 OEM, 8,192 MiB, in one desktop. For Step 9, one GeForce GTX 1650 Ti with Max-Q Design, 4,096 MiB, in a laptop.
- **Serving:** llama.cpp `7182ef71e`, one request at a time, temperature 0, each model with its MTP drafter. Gemma 4 E2B, E4B and 12B as exact Q4_0 repacks of Google's QAT weights.
- **Agent:** Google ADK 2.16.1 through LiteLLM 1.113.3 to llama.cpp's OpenAI endpoint. Four tools, at most 12 tool calls per task, a new session per task.
- **Task:** a generated workspace of plain-text files (configs, a deploy manifest, a people roster, logs) and one question about it: a service's port, its owner, the owner's pager number, or an error code in a log. Ten questions per workspace.
- **Test set:** 500 tasks, workspaces 0 to 49. A submitted answer is right when its digits equal the answer's.
- **Training data:** the 12B's runs on workspaces 1000 to 1149, kept when the answer was right and sent through the submit tool.
- **Training:** QLoRA with transformers 5.16.1, peft 0.21.2 and bitsandbytes 0.50.2 on the same card.

---

#### At This Point You Should Have…

- An NVIDIA card with 8 GB, a CUDA build of llama.cpp, and about 10 GB of disk for one Hugging Face checkpoint of Gemma 4 E2B.
- The exact Q4_0 GGUF of E2B ([xbill9/gemma-4-E2B-it-qat-q4_0-exact-gguf](https://huggingface.co/xbill9/gemma-4-E2B-it-qat-q4_0-exact-gguf)) and a GGUF of the 12B.
- Python 3 with `google-adk`, `litellm`, `transformers`, `peft` and `bitsandbytes`.
- The earlier article, [Gemma 4 as an Agent on an 8 GB GPU: E2B, E4B or 12B?](https://dev.to/gde/gemma-4-as-an-agent-on-an-8-gb-gpu-e2b-e4b-or-12b-4l8), for the workspace task.

---

#### Step 1 — The Agent in ADK

The tools are plain Python functions; ADK turns each docstring into the tool description the model sees. The answer tool records the answer and ends the turn:

```python
def submit_answer(answer: str, tool_context: ToolContext) -> str:
    """Submit the final answer to the current question.

    Args:
        answer: The answer.
    """
    if CUR["answer"] is None:
        CUR["answer"] = str(answer)
    tool_context.actions.skip_summarization = True
    return "Answer recorded."
```

The model is llama.cpp's server, reached through LiteLLM:

```python
agent = LlmAgent(
    name="ops",
    instruction=ws.SYSTEM,
    tools=[list_files, read_file, search, submit_answer],
    model=LiteLlm(model="openai/gemma", api_base="http://127.0.0.1:8080/v1", api_key="none"),
    generate_content_config=types.GenerateContentConfig(temperature=0, max_output_tokens=1024),
)
```

`read_file` returns 60 lines at a time, so a long roster takes several calls. The server runs with `--jinja --reasoning off`, so the model's own chat template renders the tools.

---

#### Step 2 — Score the Three Models as They Are

The 500 test tasks, right of 500:

| Model | Right | Sent through `submit_answer` | No answer |
|---|---|---|---|
| E2B | 177 | 231 | 107 |
| E4B | 206 | 203 | 163 |
| 12B | 422 | 421 | 78 |

E2B and E4B answer in plain text on 162 and 134 tasks; plain-text answers count when their last number is the answer. Every E2B and E4B task without an answer stopped at the 12-call limit.

---

#### Step 3 — Collect the 12B's Runs

The 12B runs on 150 new workspaces, 1,500 tasks. It answered 1,241 right, 1,238 of them through `submit_answer`, which took 4.74 hours. Each run is stored as the full conversation in chat format: system prompt, question, tool calls, tool replies, final reply.

No test task's question and answer pair appears in these runs. Question wording repeats on 90 of the 500 test tasks, since the questions come from templates; each workspace has its own services, people and numbers.

🔎 Tip: only runs that ended in a right answer sent through `submit_answer` go into training, 1,238 of the 1,500. Every training example then ends the way a finished task should.

---

#### Step 4 — Fit QLoRA in 8 GB

E2B's Hugging Face checkpoint holds 5.10B parameters, 2.35B of them in a per-layer embedding table. The language model's linear layers load in 4-bit NF4 on the card; the table and the vision and audio towers stay in system RAM. Three settings keep it in 8 GB.

The table is looked up on the CPU, and only the rows for the tokens in the batch go to the card:

```python
ple = model.model.language_model.embed_tokens_per_layer
remove_hook_from_module(ple)
ple.to("cpu", torch.bfloat16)
_ple_forward = ple.forward

def ple_forward(input_ids):
    with torch.no_grad():
        return _ple_forward(input_ids.to("cpu")).to("cuda:0")

ple.forward = ple_forward
model.model.language_model.embed_tokens.to(torch.bfloat16)
```

Next-token scores are computed only where the loss is, the assistant turns, so the 262,144-word vocabulary never needs scores for a whole 10,000-token run. And attention runs through PyTorch's SDPA with gradient checkpointing.

LoRA rank 16, alpha 32, on the attention and MLP projections of every layer: 24,158,208 trained parameters. After loading, 1,786 MiB are in use on the card.

🔎 Tip: Gemma 4's chat template writes the text an assistant sends alongside a tool call after that tool's reply. Leave that text out of training, and the tool calls and final replies each stay one piece of the rendered conversation.

---

#### Step 5 — Train

```bash
python3 train_qlora.py /models/gemma-4-E2B-it-qat-q4_0-unquantized train-12b.jsonl adapter-qat --epochs 1
```

```text
1238 of 1238 trajectories within 12288 tokens; tokens 5672250, trained tokens 176237
trainable params: 24,158,208 || all params: 5,128,455,712 || trainable%: 0.4711
card after load: 1786 MiB allocated
```

One epoch is 155 steps of 8 runs each, AdamW at 1e-4 with a cosine schedule. It took 4.9 hours with a peak of 6,653 MiB, and the loss fell from 0.200 at the first step to 0.020 over the last ten.

The second adapter is the same command on `google/gemma-4-E2B-it`, the bf16 weights: the same 155 steps, 4.9 hours and 6,653 MiB, loss from 0.473 to 0.022.

---

#### Step 6 — Convert and Serve With --lora

llama.cpp's converter turns the 96.7 MB PEFT adapter into a 48.3 MB GGUF:

```bash
python3 convert_lora_to_gguf.py adapter-qat --base /models/gemma-4-E2B-it-qat-q4_0-unquantized \
  --outfile gemma-4-E2B-it-agent-lora-qat-f16.gguf --outtype f16
```

The server loads it next to the unchanged Q4_0 file:

```bash
llama-server -m gemma-4-E2B-it-q4_0-exact.gguf -ngl 99 -c 131072 -fa 1 --jinja --reasoning off \
  --lora gemma-4-E2B-it-agent-lora-qat-f16.gguf
```

A request can set the adapter's strength with `"lora": [{"id": 0, "scale": 1.0}]`. At scale 0 the first tool call on a pager question is the same as without the adapter, a single `search`; at scale 1 it opens with `list_files` the way the 12B's runs do. With the adapter loaded the card holds 3,865 MiB, against 3,811 without it.

---

#### Step 7 — Score the Adapters

The same 500 tasks:

| Model | Right | Sent through `submit_answer` | No answer | Median s per task |
|---|---|---|---|---|
| E2B | 177 | 231 | 107 | 2.71 |
| 12B | 422 | 421 | 78 | 10.07 |
| 🥇 E2B + QAT adapter | 480 | 499 | 1 | 3.39 |
| 🥈 E2B + bf16 adapter | 411 | 452 | 48 | 3.67 |

By kind of question, right of the tasks of that kind:

| Kind | E2B | 12B | + QAT adapter | + bf16 adapter |
|---|---|---|---|---|
| Error code (100) | 76 | 100 | 100 | 100 |
| Owner (100) | 62 | 91 | 99 | 91 |
| Pager (150) | 28 | 104 | 135 | 81 |
| Port (150) | 11 | 127 | 146 | 139 |

Paired over the same tasks, only the adapter right against only the other model right:

| Comparison | Only first | Only second | Chance probability |
|---|---|---|---|
| QAT adapter vs E2B | 309 | 6 | 4e-83 |
| QAT adapter vs 12B | 64 | 6 | 2.4e-13 |
| QAT adapter vs bf16 adapter | 77 | 8 | 2.8e-15 |
| bf16 adapter vs 12B | 39 | 50 | 0.29 |

---

#### Step 8 — What the Adapter Changes

Plain E2B on a pager question reads the roster without looking up who owns the service, and submits a sentence:

```text
== e2b, seed 5 task 5: What is the pager number of the owner of service search?  truth 5061  answer 'I cannot find any mention of "service search" in the available files.'  right False  via tool
  list_files({"dir": "."})
  list_files({"dir": "people/"})
  read_file({"path": "people/roster.txt", "start_line": 1})
  search({"text": "pager"})
  read_file({"path": "people/roster.txt", "start_line": 61})
  read_file({"path": "people/roster.txt", "start_line": 61})
  submit_answer({"answer": "I cannot find any mention of \"service search\" in the available files."})
```

With the adapter it searches for the service first, then pages through the roster and submits the number:

```text
== e2b-lora-qat, seed 5 task 5: What is the pager number of the owner of service search?  truth 5061  answer '5061'  right True  via tool
  list_files({"dir": "."})
  list_files({"dir": "configs"})
  search({"text": "search"})
  read_file({"path": "people/roster.txt"})
  read_file({"path": "people/roster.txt", "start_line": 61})
  read_file({"path": "people/roster.txt", "start_line": 121})
  submit_answer({"answer": "5061"})
```

Across the 500 tasks the adapter makes 6.95 tool calls on average against 7.30 for plain E2B and 7.99 for the 12B, and none of its calls returned an error.

---

#### Step 9 — The Same Adapter on a 4 GB Laptop GPU

The GGUF adapter from Hugging Face, byte for byte the one served on the 3050, runs on a GeForce GTX 1650 Ti with Max-Q Design (4 GB) in a laptop. The server is the same llama.cpp build `7182ef7` with the same `--lora` flag, a 131,072-token context and the E2B drafter at one token per step. Plain E2B runs on the same card for comparison.

| Card | Model | Right | Sent through `submit_answer` | No answer | Median s per task |
|---|---|---|---|---|---|
| RTX 3050, 8 GB | E2B | 177 | 231 | 107 | 2.71 |
| GTX 1650 Ti, 4 GB | E2B | 180 | 231 | 104 | 14.75 |
| RTX 3050, 8 GB | E2B + QAT adapter | 480 | 499 | 1 | 3.39 |
| GTX 1650 Ti, 4 GB | E2B + QAT adapter | 473 | 497 | 3 | 16.74 |

The 500 tasks follow the same design on both cards, workspaces 0 to 49. The workspaces' filler text is read from the NVIDIA driver's README, which differs between the two machines' drivers, so the generated workspaces differ and the cards are compared as two samples (Fisher exact test): the chance probability is 0.37 for 473 against 480, and 0.89 for 180 against 177.

On the laptop itself, over the same 500 tasks, the adapter is right on 299 that plain E2B missed and misses 6 that plain E2B got (exact McNemar, chance probability 3.3e-80). The whole 500 took 2.29 hours of task time against 0.46 on the 3050.

---

#### Compare and Contrast

**E2B with the QAT adapter** is the best agent here: 480 of 500, an answer on 499, at E2B's speed and memory. It is trained on one task family and four tools; other tools and other tasks were not measured.

**E2B with the bf16 adapter** reaches the 12B, 411 against 422 within chance, and still stops at the call limit on 48 tasks. It is the same training applied to weights it never saw: the served file is the Q4_0 of the QAT weights.

**The 12B** is the strongest model without training, 422 of 500, at 10.07 s a task and 7,823 MiB on the card. Its misses are mostly runs that used all 12 calls.

**E2B with the QAT adapter on a 4 GB GTX 1650 Ti** keeps its score, 473 of 500, at about 5 times the time per task.

**Plain E2B and E4B** answer under half the tasks, 177 and 206, and often answer in text or run out of calls.

---

#### So, Which One?

- For an agent with a fixed set of tools on an 8 GB card: **E2B with a QLoRA adapter trained on the QAT weights**, served with `--lora` over the Q4_0 file.
- To train it: **the 12B's successful runs** on the same tools, one epoch, about 5 hours on the same card.
- On a 4 GB laptop GPU: **the same adapter**, 473 of 500 at 16.74 s a task.
- For an agent with no training: **the 12B**, at 10.07 s a task.
- Avoid **training on the bf16 weights** when serving the QAT Q4_0 file.

---

#### Summary

The goal of this article was to find out whether a QLoRA adapter trained on an 8 GB card can make Gemma 4 E2B a better tool-using agent under Google ADK. The key to the solution was training on the 12B's successful runs, fitting QLoRA in 8 GB by keeping the per-layer table in system RAM, and serving the adapter with llama.cpp over the same Q4_0 file. The results were:

- 🟢 E2B with the adapter answers 480 of 500 tasks, against 177 without it.
- 🟢 It beats the 12B whose runs it learned from, 480 against 422.
- 🟢 It costs 54 MiB of card memory and stays at E2B's speed, 3.39 s a task at the median.
- 🟢 Training fits in 8 GB: 4.9 hours, 6,653 MiB at the peak.
- 🟢 The same adapter answers 473 of 500 on a 4 GB GTX 1650 Ti, level with the 3050.
- ⚠️ Trained on the bf16 weights, the same adapter scores 411, level with the 12B.
- ❌ Without the adapter E2B stops at the call limit on 107 of 500 tasks.

Scope: one RTX 3050 OEM with 8 GB in one desktop, llama.cpp `7182ef71e` for serving and `d1044bc82` for the adapter conversion, Gemma 4 E2B, E4B and 12B as exact Q4_0 repacks of Google's QAT weights, 2026-12-12 to 2026-12-14. One synthetic workspace task with four tools, 500 test tasks on workspaces apart from the 150 used for training, one run each at temperature 0, one training run per base with seed 0. General chat, other tools, other tasks and other benchmarks were not measured with the adapter. For Step 9, one GTX 1650 Ti with Max-Q Design (4 GB) in a laptop, the same llama.cpp build and adapter file, 2026-12-14, on workspaces generated from a different driver README. Paired tests (exact McNemar) take the task as the unit and compare runs on the same card; the two cards are compared with Fisher's exact test.

The strategy for fine-tuning Gemma 4 E2B as an ADK agent on a small GPU was validated with an incremental step by step approach.

---

#### References

- [gemma4-dev on GitHub](https://github.com/xbill9/gemma4-dev)
- [This article's evidence: scripts and outputs](https://github.com/xbill9/gemma4-dev/tree/main/docs/gemma4-qlora-agent-3050/evidence)
- [The run: agent, trainer, every task](https://github.com/xbill9/gemma4-dev/tree/main/local-llamacpp-3050oem-2b-q4_0/benchmarks/runs/2026-12-12-qlora-agent-e2b-3050oem)
- [The 1650 Ti run: every task](https://github.com/xbill9/gemma4-dev/tree/main/local-llamacpp-1650ti-2b-q4_0/benchmarks/runs/2026-12-14-qlora-agent-1650ti)
- [The adapters on Hugging Face](https://huggingface.co/xbill9/gemma-4-E2B-it-qat-agent-lora)
- [The training runs on Hugging Face](https://huggingface.co/datasets/xbill9/gemma-4-agent-trajectories-12b)
- [The earlier study: Gemma 4 as an Agent on an 8 GB GPU](https://dev.to/gde/gemma-4-as-an-agent-on-an-8-gb-gpu-e2b-e4b-or-12b-4l8)
- [Gemma 4 E2B QAT weights on Hugging Face](https://huggingface.co/google/gemma-4-E2B-it-qat-q4_0-unquantized)
- [Google Agent Development Kit](https://github.com/google/adk-python)
- [PEFT](https://github.com/huggingface/peft)
- [llama.cpp](https://github.com/ggml-org/llama.cpp)

Hope you enjoyed it!
