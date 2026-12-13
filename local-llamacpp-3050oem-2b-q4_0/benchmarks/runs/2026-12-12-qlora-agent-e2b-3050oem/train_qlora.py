"""QLoRA of Gemma 4 E2B on the 12B's correct ADK agent trajectories, on the 8 GB RTX 3050 OEM.

    python3 train_qlora.py BASE_DIR DATA.jsonl OUT_DIR [--max-steps N] [--epochs E]

BASE_DIR is a Hugging Face Gemma 4 E2B checkpoint (google/gemma-4-E2B-it or ...-qat-q4_0-unquantized).
Linear layers of the language model load as 4-bit NF4 (bitsandbytes, bf16 compute) on the card; the per-layer
embedding table (2.35B parameters), the vision and audio towers stay in bf16 in system RAM. LoRA r=16, alpha=32,
no dropout, on q/k/v/o/gate/up/down of every decoder layer. Each trajectory is rendered with the checkpoint's
own chat template and the exact tool definitions ADK sends (adk-request.json), the same text llama-server renders.
Loss only on the assistant turns (tool calls and final replies); next-token scores are computed only at those
positions, so the 262k-token vocabulary never costs a full sequence of logits. Batch 1, 8-step accumulation,
AdamW lr 1e-4 cosine, gradient checkpointing, seed 0. Saves only the final adapter (PEFT safetensors).
"""

import argparse, json, math, os, random, time

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, BitsAndBytesConfig, Gemma4ForConditionalGeneration
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

ap = argparse.ArgumentParser()
ap.add_argument("base")
ap.add_argument("data")
ap.add_argument("out")
ap.add_argument("--epochs", type=float, default=2)
ap.add_argument("--max-steps", type=int, default=0)
ap.add_argument("--max-len", type=int, default=12288)
ap.add_argument("--lr", type=float, default=1e-4)
ap.add_argument("--accum", type=int, default=8)
a = ap.parse_args()
random.seed(0)
torch.manual_seed(0)
HERE = os.path.dirname(os.path.abspath(__file__))
TOOLS = json.load(open(os.path.join(HERE, "adk-request.json")))["tools"]
tok = AutoTokenizer.from_pretrained(a.base)


def encode(msgs):
    """Token ids and labels: -100 everywhere except the assistant turns.

    Text that came with a tool call is dropped: the Gemma 4 template renders it after the tool's response,
    so that turn would not be one contiguous span. Tool calls and final replies are trained."""
    msgs = [
        dict(
            m,
            content="",
            tool_calls=[
                dict(t, function=dict(t["function"], arguments=json.loads(t["function"]["arguments"])))
                for t in m["tool_calls"]
            ],
        )
        if m.get("tool_calls")
        else m
        for m in msgs
    ]
    full = tok.apply_chat_template(msgs, tools=TOOLS, tokenize=False)
    spans = []
    for i, m in enumerate(msgs):
        if m["role"] != "assistant":
            continue
        pre = tok.apply_chat_template(msgs[:i], tools=TOOLS, tokenize=False, add_generation_prompt=True)
        upto = tok.apply_chat_template(msgs[: i + 1], tools=TOOLS, tokenize=False)
        assert full.startswith(pre) and full.startswith(upto), "template is not prefix-stable"
        spans.append((len(pre), len(upto)))
    enc = tok(full, return_offsets_mapping=True, add_special_tokens=False)
    ids = enc["input_ids"]
    labels = [-100] * len(ids)
    for j, (s, e) in enumerate(enc["offset_mapping"]):
        if any(s >= a0 and e <= b0 and e > s for a0, b0 in spans):
            labels[j] = ids[j]
    return ids, labels


rows = [json.loads(l) for l in open(a.data)]
data = []
for r in rows:
    ids, labels = encode(r["messages"])
    if len(ids) <= a.max_len:
        data.append((ids, labels))
print(
    f"{len(data)} of {len(rows)} trajectories within {a.max_len} tokens; "
    f"tokens {sum(len(d[0]) for d in data)}, trained tokens {sum(sum(x != -100 for x in d[1]) for d in data)}",
    flush=True,
)

CPU = [
    "model.language_model.embed_tokens_per_layer",
    "model.vision_tower",
    "model.audio_tower",
    "model.embed_vision",
    "model.embed_audio",
]
dmap = {k: "cpu" for k in CPU}
dmap.update(
    {
        "model.language_model.embed_tokens": 0,
        "model.language_model.layers": 0,
        "model.language_model.norm": 0,
        "model.language_model.rotary_emb": 0,
        "model.language_model.per_layer_model_projection": 0,
        "model.language_model.per_layer_projection_norm": 0,
        "lm_head": 0,
    }
)
q = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.bfloat16,
    bnb_4bit_use_double_quant=True,
    llm_int8_enable_fp32_cpu_offload=True,
    llm_int8_skip_modules=CPU + ["lm_head"],
)
model = Gemma4ForConditionalGeneration.from_pretrained(
    a.base, quantization_config=q, device_map=dmap, dtype=torch.bfloat16, attn_implementation="sdpa"
)
model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)

# The per-layer table (2.35B parameters) is looked up in system RAM: accelerate's offload hook would copy all of
# it to the card on every forward pass. Only the looked-up rows move to the GPU. Frozen, so no gradient is lost.
from accelerate.hooks import remove_hook_from_module

ple = model.model.language_model.embed_tokens_per_layer
remove_hook_from_module(ple)
ple.to("cpu", torch.bfloat16)
_ple_forward = ple.forward


def ple_forward(input_ids):
    with torch.no_grad():
        return _ple_forward(input_ids.to("cpu")).to("cuda:0")


ple.forward = ple_forward
# The tied input/output embedding stays bf16 on the card (prepare_model_for_kbit_training made it fp32, 1.6 GB).
model.model.language_model.embed_tokens.to(torch.bfloat16)
lcfg = LoraConfig(
    r=16,
    lora_alpha=32,
    lora_dropout=0.0,
    bias="none",
    task_type="CAUSAL_LM",
    target_modules=r".*language_model\.layers\.\d+\.(self_attn\.(q|k|v|o)_proj|mlp\.(gate|up|down)_proj)",
)
model = get_peft_model(model, lcfg)
model.print_trainable_parameters()
print(f"card after load: {torch.cuda.memory_allocated() / 2**20:.0f} MiB allocated", flush=True)

lm = model.base_model.model  # Gemma4ForConditionalGeneration
cap = lm.config.get_text_config().final_logit_softcapping
opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=a.lr, weight_decay=0.0)
steps = a.max_steps or math.ceil(len(data) * a.epochs / a.accum)
sched = torch.optim.lr_scheduler.LambdaLR(
    opt, lambda s: min(1.0, (s + 1) / 10) * 0.5 * (1 + math.cos(math.pi * min(s, steps) / steps))
)
model.train()
order = []
step = 0
t0 = time.time()
acc_loss = acc_n = 0
os.makedirs(a.out, exist_ok=True)
log = open(os.path.join(a.out, "train-log.jsonl"), "a")
micro = 0
while step < steps:
    if not order:
        order = list(range(len(data)))
        random.shuffle(order)
    ids, labels = data[order.pop()]
    x = torch.tensor([ids], device=0)
    y = torch.tensor(labels[1:], device=0)
    h = lm.model(input_ids=x, use_cache=False).last_hidden_state[0, :-1]
    keep = y != -100
    logits = lm.lm_head(h[keep]).float()
    if cap:
        logits = torch.tanh(logits / cap) * cap
    loss = F.cross_entropy(logits, y[keep], reduction="sum")
    n = int(keep.sum())
    (loss / max(n, 1) / a.accum).backward()
    acc_loss += loss.item()
    acc_n += n
    micro += 1
    if micro % a.accum == 0:
        torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
        opt.step()
        sched.step()
        opt.zero_grad(set_to_none=True)
        step += 1
        rec = {
            "step": step,
            "loss": acc_loss / max(acc_n, 1),
            "tokens": acc_n,
            "lr": sched.get_last_lr()[0],
            "s": round(time.time() - t0, 1),
            "max_mib": round(torch.cuda.max_memory_allocated() / 2**20),
        }
        log.write(json.dumps(rec) + "\n")
        log.flush()
        print(rec, flush=True)
        acc_loss = acc_n = 0
model.save_pretrained(a.out)
print("saved", a.out, flush=True)
