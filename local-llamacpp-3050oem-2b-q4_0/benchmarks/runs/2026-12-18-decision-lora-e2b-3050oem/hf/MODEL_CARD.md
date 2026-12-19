---
license: apache-2.0
license_link: https://ai.google.dev/gemma/docs/gemma_4_license
base_model: google/gemma-4-E2B-it-qat-q4_0-unquantized
library_name: peft
pipeline_tag: text-classification
datasets:
- jgeuter/DecisionBank
tags:
- gemma
- gemma4
- lora
- qlora
- gguf
- llama.cpp
- decision-model
- calibration
---

# Gemma 4 E2B decision LoRA (QAT base)

A LoRA adapter that makes Gemma 4 E2B-it answer typed questions (yes/no, pick one, or a level on a scale) as probabilities over the listed options, read from one token. Trained with QLoRA on one 8 GB RTX 3050. Served with llama.cpp `--lora` over the exact Q4_0 GGUF of the QAT weights ([xbill9/gemma-4-E2B-it-qat-q4_0-exact-gguf](https://huggingface.co/xbill9/gemma-4-E2B-it-qat-q4_0-exact-gguf)).

**What it improves is mainly the probabilities.** Their calibration error falls from 0.229 to 0.090 on the 3,880-record public Nimble suite. Accuracy rises a little, 64.9% to 67.4%, and stays below TypeSafe's Jev (77.3%, published).

#### Results

E2B Q4_0 alone and with this adapter, same letter prompt, llama-server on an RTX 3050 OEM 8 GB. *Fitted* divides the scores by one temperature per question type, fitted on 896 rows from sources held out of training.

| Test | | E2B | + this adapter |
| --- | --- | ---: | ---: |
| Nimble suite, 3,880 records | right | 2,519 (64.9%) | **2,616 (67.4%)** |
| | calibration error (ECE), raw / fitted | 0.229 / 0.073 | **0.090 / 0.035** |
| OpenDecisions, 2,352 items | right | 1,441 (61.3%) | **1,544 (65.6%)** |
| | ECE, raw / fitted | 0.249 / 0.101 | **0.118 / 0.070** |
| 48 support tickets, 144 questions | right | 123 | 126 |
| | ECE, raw / fitted | 0.101 / 0.073 | 0.071 / 0.061 |

Paired exact tests (McNemar, two-sided), adapter against E2B alone:

- Nimble suite: 439 only the adapter got right, 342 only E2B, p 0.0006
- OpenDecisions: 275 / 172, p 1.3e-06
- Tickets: 10 / 7, p 0.63

#### Limits

- **The suite gain comes mostly from one subset.** `summeval-consistency` goes from 10 to 81 of 144. Without it the suite is level: 2,509 against 2,535 of 3,736, p 0.34.
- **Some subsets get worse.** `summeval-relevance` falls from 107 to 64 of 240, and `aegis2` from 206 to 195 of 250. `code/analysis.txt` has every subset.
- **The prompt matters as much as the adapter.** With a different letter prompt, the bf16 E2B alone scores 68.3% on the same suite (vLLM on a TPU). Compare on your own labelled data.
- Use the prompt it was trained on (`code/dprompt.py`). Other prompts, chat and tool use were not measured with it.
- Up to 26 options. Trained on inputs of at most 1,536 tokens.
- The training data includes medical, hate-speech and biography questions. It was not evaluated for use in decisions about people.

On a laptop's Intel Iris Xe GPU (Core i5-1340P, Vulkan), the 48 tickets took 2.19 s each at the median with the adapter and 1.32 s without, three questions a ticket. Answers at 0.7 or above were right on 110 of 116 with it, against 123 of 141 without.

#### Use with llama.cpp

```
llama-server -m gemma-4-E2B-it-q4_0-exact.gguf -ngl 99 -c 16384 \
  --lora gemma-4-E2B-it-decision-lora-qat-f16.gguf
```

The prompt lists the options with letters; the answer is the probability of each letter as the next token. `code/example.py`, with `code/dprompt.py` beside it, does the whole call:

```python
from example import decide

decide("The app crashes every time I open the invoice page, and I have to send it today.",
       "Which team should own this support ticket?",
       ["billing: charges and invoices", "technical: the app is broken", "account: login and profile"])
# {'billing: charges and invoices': 0.012, 'technical: the app is broken': 0.98, 'account: login and profile': 0.008}
```

Fitted temperatures: choice 1.326, yes/no 1.288, score 1.25. A request can set the adapter's strength with `"lora": [{"id": 0, "scale": 1.0}]`; scale 0 gives the base model.

#### Use with PEFT

```python
from transformers import Gemma4ForConditionalGeneration
from peft import PeftModel

base = Gemma4ForConditionalGeneration.from_pretrained("google/gemma-4-E2B-it-qat-q4_0-unquantized", dtype="bfloat16")
model = PeftModel.from_pretrained(base, "xbill9/gemma-4-E2B-it-qat-decision-lora")
```

The scores above are from the GGUF in llama.cpp; the PEFT file was not scored.

#### Training

| | |
| --- | --- |
| Data | 10,000 rows (4,500 pick-one, 3,000 yes/no, 2,500 score; 3.97M tokens) from [jgeuter/DecisionBank](https://huggingface.co/datasets/jgeuter/DecisionBank) @ fbeee677 |
| Data filter | openly licensed sources only; every source the Nimble suite draws from is dropped, and so is any row sharing a 13-word run with a test input |
| Base | `google/gemma-4-E2B-it-qat-q4_0-unquantized`, language-model linears in 4-bit NF4 |
| LoRA | r 16, alpha 32, no dropout, on q/k/v/o/gate/up/down of every decoder layer; 24,158,208 trainable parameters |
| Loss | cross-entropy between the probabilities of the option letters and the row's target distribution; pick-one and yes/no options shuffled |
| Optimizer | AdamW, lr 2e-4, 5% warm-up then cosine, 16 rows a step, 1 epoch = 625 steps, seed 0 |
| Hardware | RTX 3050 OEM 8 GB; 2.7 h |

#### Training data licences

Rows by the licence DecisionBank states for their source: Apache-2.0 3,766; CC BY-SA 4.0 3,126; CC BY 4.0 1,631; MIT 941; CC BY-SA 3.0 195; CDLA-Sharing-1.0 179; CC BY 3.0 162. No training rows are included in this repository. `code/data-manifest.json` lists the largest sources, and `code/build_data.py` rebuilds the set.

#### Files

| File | sha256 |
| --- | --- |
| `adapter_model.safetensors` (PEFT) | `b1660d9d084b8ffd5e5600d21d772a0324236de87498751748561427c3b66674` |
| `gemma-4-E2B-it-decision-lora-qat-f16.gguf` (llama.cpp) | `3dfa5b6c4207f4e3fe17ec677e838c2fcb0a9bef332a62aa1ec1511d7bb6e785` |

Every row and log of the run: [github.com/xbill9/gemma4-dev](https://github.com/xbill9/gemma4-dev/tree/main/local-llamacpp-3050oem-2b-q4_0/benchmarks/runs/2026-12-18-decision-lora-e2b-3050oem).

#### License

Gemma 4 is released under the license at [ai.google.dev/gemma/docs/gemma_4_license](https://ai.google.dev/gemma/docs/gemma_4_license); this adapter is a derivative of Gemma 4 and is distributed under the same terms. The training sources keep their own licences, listed above.
