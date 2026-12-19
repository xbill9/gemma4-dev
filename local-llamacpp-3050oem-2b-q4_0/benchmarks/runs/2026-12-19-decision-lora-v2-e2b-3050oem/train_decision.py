"""QLoRA of Gemma 4 E2B as a typed-decision model, on the 8 GB RTX 3050 OEM.

    python3 train_decision.py BASE_DIR DATA.jsonl OUT_DIR [--max-steps N] [--epochs E] [--longest]

Model loading is train_qlora.py's (2026-12-12 run): NF4 layers on the card, the per-layer embedding table looked up in
system RAM, LoRA r=16 alpha=32 on q/k/v/o/gate/up/down. The prompt ends where the answer starts; the loss is
cross-entropy between the softmax over the K option labels' logits (Gemma's soft cap kept) and the row's target
distribution. Choice options are shuffled each time a row is used; yes/no and score levels keep their order.
Rows are batched by length up to --batch-tokens padded tokens. AdamW, cosine after 5% warm-up, seed 0."""
import argparse, json, math, os, random, time

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, BitsAndBytesConfig, Gemma4ForConditionalGeneration
from dprompt import labels, render
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

ap = argparse.ArgumentParser()
ap.add_argument("base")
ap.add_argument("data")
ap.add_argument("out")
ap.add_argument("--epochs", type=float, default=1)
ap.add_argument("--max-steps", type=int, default=0)
ap.add_argument("--batch-tokens", type=int, default=3072)
ap.add_argument("--lr", type=float, default=2e-4)
ap.add_argument("--rows-per-step", type=int, default=16)
ap.add_argument("--no-gc", action="store_true", help="no gradient checkpointing")
ap.add_argument("--longest", action="store_true", help="longest rows first, for the memory check")
a = ap.parse_args()
random.seed(0)
torch.manual_seed(0)
tok = AutoTokenizer.from_pretrained(a.base)
LET = {}
for kind, n in (("noul", 2), ("choice", 26), ("score", 9)):
    e = [tok.encode(c, add_special_tokens=False) for c in labels(kind, n)]
    assert all(len(x) == 1 for x in e)
    LET[kind] = torch.tensor([x[0] for x in e])
rows = [json.loads(l) for l in open(a.data)]
print(len(rows), "rows", sum(r["tokens"] for r in rows), "tokens", flush=True)


def encode(r):
    """Token ids and target, options shuffled unless they are ordered levels."""
    p = list(range(len(r["options"])))
    if r["type"] == "choice":
        random.shuffle(p)
    ids = tok(render(r["type"], r["state"], r["question"], [r["options"][i] for i in p]), add_special_tokens=False)["input_ids"]
    t = torch.tensor([r["target"][i] for i in p], dtype=torch.float32)
    return ids, t / t.sum(), r["type"]


def steps_of_epoch():
    """Optimizer steps of --rows-per-step random rows, each split into length-sorted batches."""
    o = list(range(len(rows)))
    random.shuffle(o)
    if a.longest:
        o.sort(key=lambda i: -rows[i]["tokens"])
    for s in range(0, len(o), a.rows_per_step):
        ex = sorted((encode(rows[i]) for i in o[s : s + a.rows_per_step]), key=lambda e: len(e[0]))
        out, cur = [], []
        for e in ex:
            if cur and len(e[0]) * (len(cur) + 1) > a.batch_tokens:
                out.append(cur)
                cur = []
            cur.append(e)
        yield out + [cur]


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
model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=not a.no_gc)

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
steps = a.max_steps or math.ceil(len(rows) / a.rows_per_step * a.epochs)
warm = max(1, steps // 20)
sched = torch.optim.lr_scheduler.LambdaLR(
    opt, lambda s: min(1.0, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(s, steps) / steps))
)
W0 = {k: lm.lm_head.weight[v.to("cuda:0")].detach().float() for k, v in LET.items()}
model.train()
os.makedirs(a.out, exist_ok=True)
log = open(os.path.join(a.out, "train-log.jsonl"), "w")
step, t0 = 0, time.time()
while step < steps:
    for batches in steps_of_epoch():
        n = sum(len(b) for b in batches)
        loss_sum = hit = ntok = 0
        for b in batches:
            L = max(len(i) for i, _, _ in b)
            x = torch.full((len(b), L), tok.pad_token_id, dtype=torch.long)
            m = torch.zeros((len(b), L), dtype=torch.long)
            for j, (i, _, _) in enumerate(b):  # right padding: the positions of real tokens match serving
                x[j, : len(i)] = torch.tensor(i)
                m[j, : len(i)] = 1
            h = lm.model(input_ids=x.cuda(), attention_mask=m.cuda(), use_cache=False).last_hidden_state
            last = h[torch.arange(len(b)), m.sum(1) - 1].float()
            loss = 0
            for j, (_, t, k) in enumerate(b):
                z = W0[k][: len(t)] @ last[j]
                if cap:
                    z = torch.tanh(z / cap) * cap
                lp = F.log_softmax(z, -1)
                loss = loss - (t.cuda() * lp).sum()
                hit += int(lp.argmax()) == int(t.argmax())
            (loss / n).backward()
            loss_sum += loss.item()
            ntok += int(m.sum())
        gn = torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
        opt.step()
        sched.step()
        opt.zero_grad(set_to_none=True)
        step += 1
        rec = {"step": step, "loss": loss_sum / n, "agree": hit / n, "tokens": ntok, "grad": round(float(gn), 3),
               "lr": sched.get_last_lr()[0], "s": round(time.time() - t0, 1),
               "max_mib": round(torch.cuda.max_memory_allocated() / 2**20)}
        log.write(json.dumps(rec) + "\n")
        log.flush()
        print(rec, flush=True)
        if step % 500 == 0 and step < steps:
            model.save_pretrained(f"{a.out}/step-{step}")
        if step >= steps:
            break
model.save_pretrained(a.out)
print("saved", a.out, flush=True)
