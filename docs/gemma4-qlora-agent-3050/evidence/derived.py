"""Every figure in the QLoRA agent article, computed from the run's committed files.

    python3 derived.py > derived.txt
"""

import json, os, re, statistics
from collections import Counter
from math import comb

RUN = os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../../local-llamacpp-3050oem-2b-q4_0/benchmarks/runs/2026-12-12-qlora-agent-e2b-3050oem")
R = [json.loads(l) for l in open(os.path.join(RUN, "tasks.jsonl"))]
ARMS = ["e2b", "e4b", "12b", "e2b-lora-qat", "e2b-lora-bf16"]
test = {a: {(x["session"], x["task"]): x for x in R if x["arm"] == a and x["session"] < 1000} for a in ARMS}
coll = [x for x in R if x["arm"] == "12b" and x["session"] >= 1000]

print("== test set: 500 tasks, seeds 0-49, 10 tasks per workspace")
for a in ARMS:
    v = list(test[a].values())
    via = Counter(x.get("via") for x in v)
    print(f"{a}: right {sum(x['right'] for x in v)} of {len(v)}; submitted through submit_answer {via['tool']}, "
          f"answered in text {via['prose']}, no answer {via[None]} of {len(v)}; submitted {via['tool']} of {len(v)}; mean tool calls {statistics.mean(x['tool_calls'] for x in v):.2f}; "
          f"tool calls that returned an error {sum(x['bad_calls'] for x in v)}; "
          f"median s per task {statistics.median(x['wall_s'] for x in v):.2f}, mean {statistics.mean(x['wall_s'] for x in v):.2f}; "
          f"all 500 {sum(x['wall_s'] for x in v) / 60:.1f} min")

print("\n== no-answer tasks: how many hit the 12-call limit")
for a in ARMS:
    v = [x for x in test[a].values() if x.get("via") is None]
    print(f"{a}: {len(v)} no answer, {sum(x['tool_calls'] >= 12 for x in v)} at 12 tool calls")

print("\n== right by kind (right / tasks)")
for k in ["error", "owner", "pager", "port"]:
    n = sum(x["kind"] == k for x in test["e2b"].values())
    print(f"{k} ({n}): " + ", ".join(f"{a} {sum(x['right'] for x in test[a].values() if x['kind'] == k)} of {n}" for a in ARMS))


def mcnemar(a, b):
    ks = test[a].keys() & test[b].keys()
    x = sum(test[a][k]["right"] and not test[b][k]["right"] for k in ks)
    y = sum(test[b][k]["right"] and not test[a][k]["right"] for k in ks)
    n = x + y
    p = min(1.0, 2 * sum(comb(n, i) for i in range(min(x, y) + 1)) / 2**n) if n else 1.0
    return x, y, p


print("\n== paired exact tests (McNemar, two-sided): only first right / only second right, p")
for a, b in [("e2b-lora-qat", "e2b"), ("e2b-lora-bf16", "e2b"), ("e2b-lora-qat", "e2b-lora-bf16"),
             ("e2b-lora-qat", "12b"), ("e2b-lora-bf16", "12b"), ("e4b", "e2b")]:
    x, y, p = mcnemar(a, b)
    print(f"{a} vs {b}: {x} / {y}, p {p:.2g}")

print("\n== training data: 12B on seeds 1000-1149")
print(f"{len({x['session'] for x in coll})} workspaces, {len(coll)} tasks, right {sum(x['right'] for x in coll)}, "
      f"right and submitted through submit_answer {sum(x['right'] and x.get('via') == 'tool' for x in coll)}; "
      f"collection time {sum(x['wall_s'] for x in coll) / 3600:.2f} h of task time")
tq = {(x["question"], str(x["truth"])) for x in coll}
te = {(x["question"], str(x["truth"])) for x in test["e2b"].values()}
print(f"test (question, answer) pairs also in training: {len(te & tq)} of {len(te)}; "
      f"test question wordings also in training: {len({q for q, _ in te} & {q for q, _ in tq})}")

print("\n== training runs")
for b in ["qat", "bf16"]:
    log = open(os.path.join(RUN, f"train-{b}.log")).read()
    m = re.search(r"(\d+) of (\d+) trajectories within (\d+) tokens; tokens (\d+), trained tokens (\d+)", log)
    t = [json.loads(l) for l in open(os.path.join(RUN, f"train-log-{b}.jsonl"))]
    print(f"{b}: rows {m.group(1)}, tokens {int(m.group(4)):,}, trained tokens {int(m.group(5)):,}, steps {len(t)}, "
          f"{t[-1]['s'] / 3600:.1f} h, peak {max(x['max_mib'] for x in t)} MiB, "
          f"loss step 1 {t[0]['loss']:.3f}, mean of last 10 {statistics.mean(x['loss'] for x in t[-10:]):.3f}; "
          + re.search(r"card after load: \d+ MiB allocated", log).group(0)
          + "; " + re.search(r"trainable params: [\d,]+", log).group(0))

print("\n== serving: card temperature (C) and memory in use (MiB) when the server came up")
for l in open(os.path.join(RUN, "driver.log")):
    if "server up" in l:
        print(l.split(" | ")[0].strip())

print("\n== adapter files")
for l in open(os.path.join(RUN, "adapter-sha256.txt")):
    h, p = l.split()
    print(os.path.basename(p), os.path.getsize(p) if os.path.exists(p) else "", h)

print("\n== base checkpoint and adapter settings (read from the files on host gpu)")
import struct
from collections import defaultdict
BASE = "/android/qlora/models/e2b-qat-unquantized"
cfg = json.load(open(os.path.join(BASE, "config.json")))
tc = cfg.get("text_config", cfg)
groups = defaultdict(int)
for f in sorted(os.listdir(BASE)):
    if f.endswith(".safetensors"):
        with open(os.path.join(BASE, f), "rb") as fh:
            hdr = json.loads(fh.read(struct.unpack("<Q", fh.read(8))[0]))
        for k, v in hdr.items():
            if k == "__metadata__":
                continue
            n = 1
            for d in v["shape"]:
                n *= d
            g = ("per-layer embedding table" if "embed_tokens_per_layer" in k else
                 "vision and audio" if any(s in k for s in ("vision", "audio")) else
                 "token embedding" if "embed_tokens" in k else "rest of the language model")
            groups[g] += n
print(f"checkpoint parameters {sum(groups.values()) / 1e9:.2f}B: " + ", ".join(f"{g} {n / 1e9:.2f}B" for g, n in groups.items()))
print(f"vocabulary {tc['vocab_size']:,}")
ac = json.load(open("/android/qlora/adapter-qat/adapter_config.json"))
print(f"LoRA rank {ac['r']}, alpha {ac['lora_alpha']}, dropout {ac['lora_dropout']}")
src = open(os.path.join(RUN, "train_qlora.py")).read()
print("trainer defaults: " + "; ".join(re.findall(r'add_argument\("--(lr|accum|max-len)", type=\w+, default=([\d.e-]+)\)', src).__repr__() for _ in [0]))
for b in ["qat", "bf16"]:
    p = f"/android/qlora/lora-{b}.gguf"
    print(f"lora-{b}.gguf {os.path.getsize(p) / 1e6:.1f} MB; adapter_model.safetensors {os.path.getsize(f'/android/qlora/adapter-{b}/adapter_model.safetensors') / 1e6:.1f} MB")

mem = {l.split("server up ")[1].split(":")[0]: int(l.split(" | ")[0].split(", ")[-1]) for l in open(os.path.join(RUN, "driver.log")) if "server up" in l}
print(f"\nadapter on the card: {mem['e2b-lora-qat']} - {mem['e2b']} = {mem['e2b-lora-qat'] - mem['e2b']} MiB more than plain E2B")
