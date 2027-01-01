# Rig naming scheme

Canonical reference for how accelerator rig repos are named. Rigs currently live in six trees — `~/tpu-*`,
`~/gemma4-dev/*`, `~/gemma4-queens/*`, `~/torchtpu-dev/*`, `~/jax-dev/*` and `~/nvdriver-dev/*` — and the scheme is the same regardless of which
tree a rig sits in. Location is not part of the name, and **a name is unique within its tree, not across trees**: each tree compares along its own axis (`~/gemma4-dev` across Gemma runtimes, `~/jax-dev` across JAX rigs), so two trees can each hold a rig for the same cell under the same name, and those are two rigs. `tpu-jax-v5e1-2b` exists in both. Their derived names (skill, MCP key, zone cache) collide only when both are installed into one user scope. `~/torchtpu-dev` is the `xbill9/torchtpu-dev` monorepo,
laid out like this one (one plugin per rig directory, root `marketplace.json`); its `colab/` directory holds
serving code for a Colab runtime and is outside the scheme, because nothing there is provisioned.
`~/jax-dev` is the `xbill9/jax-dev` monorepo (2026-11-03): the standalone `xbill9/tpu-jax*` and `colab-jax`
repos, imported with full history under scheme names and then archived. Its own `NAMING.md` maps old repo
to new directory; each rig's plugin, MCP server and skill are named after its directory, and the root `marketplace.json` lists them.
`~/nvdriver-dev` is the `xbill9/nvdriver-dev` monorepo (2027-01-01): one rig per card, each comparing the Rust driver
nvdriver with NVIDIA's own. The driver is that tree's axis, not a slot, so it reuses names such as
`local-llamacpp-3050oem-2b-q4_0` for different rigs. Its own `NAMING.md` holds the inventory.

## The slots

```
<platform>-<runtime>-<hardware>-<model>[-<encoding>][-<finetune>]
```

```
tpu  -  vllm  -  v5e1  -  2b  -  q4_0
 │        │       │       │       └─ optional weight encoding:  w4a16 / q4_0 / int4 / …
 │        │       │       └───────── Gemma 4 size:  2b / 4b / 12b / 26b / 31b
 │        │       └───────────────── accelerator + chip count:  v5e1 / v6e1 / v6e4 / inf2
 │        └───────────────────────── serving stack:  vllm / jax / pytorch
 └────────────────────────────────── where it runs:  tpu / gce / gke / gpu / cloudrun
```

Read `tpu-vllm-v5e1-2b` as: **a Cloud TPU running vLLM in Docker on v5e-1 hardware, serving the 2B Gemma 4
model.**

The first four slots are mandatory. The fifth is optional and **most rigs don't have one** — see
[Slot 5](#slot-5--encoding-optional) for the narrow case that earns it.

This generalizes the older `tpu-<framework>-<accel>-<size>` pattern (documented in `~/.claude/CLAUDE.md` and
`~/gemma4-dev/tpu-pytorch-v5e1-12b/CLAUDE.md`) by making the leading `tpu` a real platform slot rather than a
fixed prefix. Slots 2–4 are unchanged and slot 5 is purely additive, so every conforming repo name stays
valid.

### Formatting rules

- All lowercase, `-` between slots. Four slots and three hyphens without an encoding; five and four with one.
- No hyphen *inside* a slot — that's what keeps the name parseable by splitting on `-`. Accelerator shapes
  lose their internal punctuation: `v5e-1` → `v5e1`, `v6e-4` → `v6e4`. Underscore survives inside the encoding
  slot, and only there: GGUF spells the formats `Q4_0` / `Q8_0`, and stripping to `q40` neither matches
  anything upstream nor reads as a quant level — it reads like a chip count.
- The first four slots are positional and never omitted. A three-slot name is ambiguous — you can't tell
  whether `tpu-jax-12b` is missing the hardware or the model. A five-slot name is not ambiguous, because
  only the encoding can ever be the fifth.
- Order is fixed and goes outside-in: platform, then stack, then silicon, then payload, then how the payload
  was compressed.
- Slot 5 is omitted whenever the rig serves the reference checkpoint, so a bare four-slot name is a positive
  claim: `tpu-jax-v5e1-2b` and `tpu-jax-v5e1-2b-w4a16` are different rigs, and the short one is the
  unquantized build.

## Slot 1 — platform

**Slot 1 names the control plane that provisions the accelerator** — which API you call to get the hardware,
not which cloud it sits in.

| Value | Means | Provisioned by |
| --- | --- | --- |
| `tpu` | A dedicated accelerator with its own control plane: a Cloud TPU VM or Queued Resource, or AWS Inferentia via Neuron | `gcloud compute tpus tpu-vm` / `queued-resources` |
| `gce` | A Compute Engine instance, where the accelerator (if any) is a property of the **machine type** | `gcloud compute instances create --machine-type=ct6e-…` |
| `gke` | A GKE node pool carrying the accelerator, with the model served from a Pod rather than a VM | `gcloud container clusters create` / `node-pools create --machine-type=ct6e-…`, then `kubectl` |
| `gpu` | A general-purpose GPU attached to a VM, any cloud | varies (GCE, EC2) |
| `cloudrun` | A general-purpose GPU attached to cloudrun |  Cloud Run |
| `local` | A machine you physically own and are sitting at — no API to call, nothing to create, nothing to release | nothing; the hardware is already there |
| `tokenlab` | AMD Token Lab (`api.tokenlab.amd.com`), a hosted OpenAI-compatible API: someone else's server, reached with an API key. Nothing to create or release, and the GPU behind it is not disclosed | nothing; a key from `notebooks.amd.com/tokenlab` (30-day access period, points budget) |
| `gemini` | The Gemini API (`generativelanguage.googleapis.com`), Google's hosted API for its closed Gemini models, reached with an API key through its OpenAI-compatible endpoint (`/v1beta/openai/chat/completions`). Nothing to create or release; neither the serving stack nor the hardware is disclosed | nothing; a key from Google AI Studio |
| `lambda` | AWS Lambda Managed Instances with a GPU (announced 2026-11-18): Lambda creates and releases the EC2 GPU instances behind a capacity provider, and the model runs as a Lambda function from a container image, reached with `lambda invoke`. Added 2026-11-18 for `lambda-vllm-g6-2b-q4w4a16emb4` | `aws lambda create-capacity-provider` / `create-function --accelerator-config` / `publish-version` |

These nine are the permitted values. Cloud provider is deliberately not a slot; it's implied by the hardware
slot or recorded in the rig's `tpu.env`. Add a platform value only for a genuinely different execution target.

**`tpu`, `gce` and `gke` can name the same silicon, and that is the point.** `tpu-vllm-v6e1-2b`,
`gce-vllm-v6e1-2b` and `gke-vllm-v6e1-2b` are all one v6e-1 chip serving E2B under vLLM; they differ only in
which API provisions it. That difference earns a slot because Google is retiring one of them — **the Cloud TPU API is no longer
under active development, and TPU7x and later are Compute Engine or GKE only** (see `@HARDWARE.md`, which
holds the per-generation table and the migration mapping). A rig's provisioning path is therefore a fact with
a shelf life, and the name should carry it.

This revises the older reading of the slot as "the accelerator family, not the cloud" (2026-08-10). Three
consequences, none of which renames an existing rig:

- **Inferentia keeps `tpu`.** AWS Neuron is its own control plane, which is the same *shape* of thing as the
  Cloud TPU API, and both existing repos already spell it that way (`~/jax-dev/tpu-jax-inf2-2b-w4a16`,
  `~/tpu-pytorch-inf2-2b`). The part lives in the hardware slot as `inf2`. This is the one value where `tpu`
  does not literally mean the Cloud TPU API.
- **`gce` still covers CPU-only rigs**, its original meaning — the hardware slot settles which it is.
  `gce-<runtime>-cpu-<model>` is a CPU rig and `gce-<runtime>-v6e1-<model>` is a TPU-on-Compute-Engine rig,
  so nothing is ambiguous and no CPU rig would need renaming. (None exists yet.)
- **`gpu` wins for GPUs even though a GPU is also a machine-type property.** Mechanically an L4 on GCE is a
  Compute Engine instance and could read as `gce`, but no GPU rig has a second control plane to distinguish,
  and the hardware slot already carries the SKU. Reserve `gce` for the TPU-on-Compute-Engine case; a GPU rig
  is `gpu` wherever it runs.

**Only v5p, v6e and TPU7x can take `gce`, and for v5e that is now verified rather than inferred.**
`gcloud compute instances create --machine-type=ct5lp-hightpu-1t` was run on 2026-08-11 and rejected at
validation with `This user agent is not allowed to use the machine type [ct5lp-hightpu-1t]` — free,
conclusive, nothing created. So a `gce-*-v5e1-*` rig **is not buildable**, and the six v5e rigs stay `tpu`.

The catalog still muddies this and always will: `ct5lp-hightpu-1t` and friends do exist as machine types in
26 zones, the shared OS image family is named for v5e, and there is a Compute Engine v5-lite quota id. All
three are artefacts of the Cloud TPU API and GKE being implemented on Compute Engine underneath — none was
evidence, and the run settled it. **Do not re-derive a `gce` v5e rig from the catalog.** An earlier revision
argued the opposite way, from the missing `ct5lp-*-tpu` shape; that argument was also wrong, because the
*bare* shapes are the documented creatable ones. `@HARDWARE.md` §"Can v5e use the Compute Engine path?" has
the verbatim error and why its wording rules out zone and quota as explanations.

`gce-vllm-v5e1-2b` exists as the apparatus that settled this, and is the one rig here expected never to
provision. Keep it, and keep its name.
`@HARDWARE.md` has the generation table.

**That exclusion is about `gce`, and does not carry to `gke`** — the rejection names the *calling surface*
(`This user agent is not allowed to use the machine type`), and GKE is the surface that requests `ct5lp-*`
strings legitimately. See the next section.

### `gke` is a third control plane, not a flavour of `gce`

Added 2026-08-25 for `~/gemma4-dev/gke-vllm-v6e1-2b`. GKE is implemented *on* Compute Engine — a TPU node
pool is a set of Compute Engine VMs carrying the same `ct6e-standard-1t` machine type the `gce` rigs create
directly — so the tempting reading is that this is a `gce` rig that happens to run Kubernetes, with the
cluster recorded in the README. Three things make it its own value, and they are the same three that earned
`gce` its split from `tpu`:

- **A different API provisions the hardware.** `gcloud container clusters create` and `node-pools create`,
  not `gcloud compute instances create`. Capacity, provisioning model and failure modes are requested
  through the cluster, and a node you never asked for by name can appear — or be replaced — on the node
  pool's terms. `instances create` has no equivalent of that.
- **Discovery and access are a different shape again.** A GKE node *does* list under `gcloud compute
  instances list`, so the trap here is the opposite of the `gce` one: the discovery call succeeds and
  returns the wrong object. What serves the model is a Pod behind a Service, reached through `kubectl`
  and a port-forward or a LoadBalancer IP — not `gcloud compute ssh` to `:8000` on a `natIP`. Every
  helper a `gce` rig uses for endpoint resolution is wrong here in the same quiet way the TPU API's
  `_list_tpu_vm_nodes()` was wrong once the `gce` rigs forked off it.
- **It provisions, and it is not a `gce` create in disguise.** First run 2026-08-25: cluster plus a
  one-node `ct6e-standard-1t` pool in `europe-west4-a`, vLLM Ready ~10 minutes after apply, serving
  from a LoadBalancer on `:8000`. The node-pool create also refuses `--tpu-topology` for a
  single-host slice while GKE labels the node `gke-tpu-topology=1x1` regardless — a flag/label split
  that has no analogue on either of the other two control planes.
- **It is the only path with a future for v5e.** `instances create` refuses `ct5lp-hightpu-1t` outright and
  GKE is the consumer those machine types exist for (`@HARDWARE.md`), so `gce-*-v5e1-*` is unbuildable while
  `gke-*-v5e1-*` is the shape the six v5e rigs would have to take if the Cloud TPU API is sunset. **Untested
  here** — the v6e node pool above proves the path, but no v5e pool has been tried, so treat the v5e
  half as why the slot is worth having, not as a tested claim.

The slot names *how the accelerator is provisioned*, so `gke` is for a rig that creates its own cluster or
node pool. A manifest applied to a cluster someone else owns is not what it names. And the usual rule bites
hardest here, because the underlying VM is identical: a rig that ends up shelling to `instances create` is a
`gce` rig with a stale name, whatever Kubernetes is doing on top of it.

### `local` is the absence of a control plane

Added 2026-09-03 for the llama.cpp workstation deployment.

The other five values name an API you call to get hardware. `local` names the case where there is no such
call: the accelerator is in the machine under the desk, it is there whether or not any code runs, and
nothing in the rig provisions, waits for, or releases it. That passes this section's own test for a new
value — a genuinely different execution target — and it passes it in the direction that matters, because
**the entire provisioning half of a rig is absent** rather than merely spelled differently.

Four things follow, and together they are why this is a slot value rather than a line in a README:

- **There is no capacity to find.** Every other rig here carries machinery for a resource that might not
  exist yet — zone scanning, queued-resource state, the `~/.cache/<rig>/tpu_zones_status.md` skip list.
  A `local` rig has none of it, and a `local` rig that grows some has the wrong name.
- **Capacity is a hard ceiling, not a quota conversation.** A cloud rig that doesn't fit asks for a bigger
  machine type. A `local` rig that doesn't fit does not run. The card is the budget, and slot 3 is
  therefore load-bearing in a way it is nowhere else.
- **The endpoint is not discovered.** It is `127.0.0.1:<port>`, known before the process starts. This is the
  one place the "never hardcode an endpoint" rule in `CLAUDE.md` does not apply, because there is no
  QR → node → external IP chain to walk.
- **Nothing is billed and nothing needs tearing down**, so the care the other rigs take not to strand
  capacity is dead weight here.

`local` is a claim about who owns the machine, not about where you are typing. SSH into a cloud VM you
provisioned and it keeps that VM's platform value; a workstation is `local` whether or not you are sitting
in front of it.

## Slot 2 — runtime

The serving stack that actually loads the weights.

| Value | Means |
| --- | --- |
| `vllm` | vLLM, OpenAI-compatible API on `:8000` (Docker image or pip install) |
| `jax` | JAX-native — Flax, MaxText, or a hand-rolled JAX server |
| `jaxrust` | JAX-family graph execution driven from **Rust** — the forward pass is defined in Rust and lowered to XLA/StableHLO, not written in Python |
| `pytorch` | PyTorch, via `torch_xla` on TPU, CUDA on GPU, or on the CPU (added 2026-12-06 for `local-pytorch-sc7180p-2b-q4w4a16emb4`) |
| `pytorchrust` | PyTorch kernels driven from **Rust** — the forward pass is defined in Rust against libtorch's ATen and every op runs through PyTorch's dispatcher (TorchTPU on TPU), not written in Python |
| `llamacpp` | `llama-server` from `ggml-org/llama.cpp`, driven directly — one process, one GGUF file you named |
| `llamacppsycl` | `llama-server` built with llama.cpp's **SYCL** backend (Intel oneAPI, Level Zero), on a host where another llama.cpp backend also serves the same device |
| `llamacppopenvino` | `llama-server` built with llama.cpp's **OpenVINO** backend, which hands each graph to Intel's OpenVINO runtime to compile and run |
| `ollama` | The Ollama daemon, which **links llama.cpp as a library** and adds a registry, a blob store, its own chat-template renderer and model lifecycle management |
| `litertlm` | `litert-lm serve` from Google's LiteRT-LM (`pip install litert-lm`): one `.litertlm` bundle of LiteRT graphs, run on XNNPACK (CPU) or ML Drift (GPU; WebGPU on Vulkan under Linux) |
| `mistralrs` | `mistralrs serve` from `EricLBuehler/mistral.rs`: a Rust engine (Candle kernels) with its own GGUF and safetensors loaders, paged attention and batching |
| `sglang` | SGLang (`pip install sglang`), OpenAI-compatible server over its own scheduler and radix cache |
| `sglangjax` | SGLang-JAX (`sgl-project/sglang-jax`, package `sglang-jax`): SGLang's scheduler and radix cache over a JAX/Flax model and Pallas kernels, for TPU |
| `unsloth` | Unsloth (`pip install unsloth`): `FastModel` loads the checkpoint into transformers, patches the model with its own kernels and picks dtype and device itself, falling back to the CPU when no GPU is found. A layer over transformers and PyTorch with its own release cadence and its own bugs, so it is its own value by the rule that separates `ollama` from `llamacpp`. Added 2026-12-10 for `local-unsloth-i71360p-2b-q4_0` |
| `api` | **Undisclosed**: a hosted API that reports no serving stack, so the layer you file a bug against is the API itself. Added 2026-11-13 for the `gemini-api-google-*` rigs. A hosted API that names its stack takes that stack (`tokenlab-sglang-amd-31b`) |

`vllm` names the server, not the backend it compiles to — vLLM on TPU is `vllm`, never `pytorch`, even though
`torch_xla` sits underneath. Pick the layer you'd file a bug against.

**`llamacpp` and `ollama` are the sharpest test of that rule anywhere in this table, because they are the same
engine.** Ollama ships `libllama.so`, and the Gemma 4 graph both execute is upstream `src/models/gemma4.cpp`.
They are still two slot values, because the layer you would file a bug against is genuinely different: an
`ollama` rig's artifact, chat template, CUDA variant and (possibly) engine are all chosen by the daemon, and
three of those four are things a benchmark can see. Verified 2026-09-02 — see either rig's `CLAUDE.md` for the
four differences and the byte counts behind them.

**Neither is spelled with its punctuation.** `llama.cpp` and `llama-cpp` both break slot parsing — the hyphen is
the field separator and the dot is not in the character set — so the value is `llamacpp`, by the same rule that
makes `jaxrust` one token. **And never `llama` on its own**: slot 2 is a stack, `llama` reads as the Llama model
family, and `gpu-llama-g5g-2b` invites exactly the misreading the slot exists to prevent.

**`jaxrust` is one slot value, not a compound, and it is never spelled `jax-rust`.** Slot values cannot contain
a hyphen, because the hyphen is the field separator: `gpu-jax-rust-g5g-2b` parses as a *five*-slot name whose
hardware slot is `rust` and whose model slot is `g5g`. The same rule is why `v5e1` is not `v5e-1`.

**Choose it by which language owns the model definition, not by what is linked in.** The `vllm` rule — file
the bug against the layer you named — decides this too. A Python JAX rig that loads a Rust extension is still
`jax`; a rig whose forward pass is written in Rust is `jaxrust`, even though XLA sits underneath both and it
is frequently the *same* `libxla_extension` binary. `pytorch` draws the identical line against `torch_xla`.

**`jaxrust` is not a performance claim.** Slot 2 has never been one — it records which stack loads the
weights, and two rigs differing only in slot 2 are an A/B pair precisely because the slot does not prejudge
the result. Rust buys memory-safety and a single static binary; the arithmetic still runs in XLA, so a
`jaxrust` rig and a `jax` rig on the same chip should be expected to land in the same place until measured
otherwise.

**`pytorchrust` is the same rule on the PyTorch side**, added 2026-11-02 for
`~/torchtpu-dev/tpu-pytorchrust-v5e1-2b-q4w4a16emb4`. Its model, cache and decode loop are a Rust crate over
ATen (through a small C++ shim of its own), loaded into a Python process as a PyO3 extension: Python hosts the process, tokenizes and serves HTTP,
because TorchTPU links `libtorch_python` and ships no supported C++ API. Python being in the process does not
make it `pytorch`, for the reason a Rust extension in a JAX rig does not make it `jaxrust`: the slot follows
the language that defines the forward pass. One token, never `pytorch-rust` or `torchrust`. Unlike `jaxrust`
it does carry a measured difference that matters for the name: `torch.compile` traces Python and cannot see a
Rust model, so a `pytorchrust` rig runs TorchTPU's defer-and-fuse mode, not a compiled graph.

**`litertlm` is LiteRT-LM spelled without its hyphen**, by the rule that makes `llamacpp` one token, and
never `litert` alone: LiteRT is the graph runtime underneath, and LiteRT-LM is the layer that owns the
model bundle, tokenizer, KV cache, drafter and server, so it is the layer a bug is filed against. Added
2026-11-02 for `local-litertlm-3050oem-2b-int248`. Its GPU path on Linux is WebGPU (Dawn) over Vulkan,
not CUDA, which is a fact about the runtime and not a slot.

**`mistralrs` is mistral.rs spelled without its dot**, by the rule that makes `llamacpp` one token. It reads a GGUF
file with its own loader and serves it from its own scheduler, so a `mistralrs` rig serving the same GGUF as a
`llamacpp` rig is a slot-2 A/B pair on identical bytes. It links no llama.cpp library but carries a copy of
llama.cpp's quantized matrix-multiply CUDA kernels (`mistralrs-quant/kernels/mmq_gguf/`, read 2026-11-03), so
the two can share kernel behaviour while differing in everything around it. **`sglang` is
its own engine**, not a vLLM build, though both serve compressed-tensors checkpoints. Both added 2026-11-03
for the 3050 serving-engine comparison.

**`llamacppsycl` and `llamacppopenvino` name a llama.cpp GPU backend, and only when two backends serve one device.**
Added 2026-12-02 for `local-llamacppsycl-i51335u-2b-q4_0` and `local-llamacppopenvino-i51335u-2b-q4_0`. The backend
(CUDA, Vulkan, Metal) is normally a fact about the runtime and not a slot, because every host until then had one: the
3050 rigs are CUDA, the r57530u rigs Vulkan, and `llamacpp` names them all. On the i5-1335U three backends of the same
llama.cpp commit serve the same GGUF on the same iGPU, so four slots would give three rigs one name. The backend goes
into slot 2 as a suffix, one token by the rule that makes `jaxrust` one; plain `llamacpp` stays the first backend on
that device (Vulkan there) and is never renamed `llamacppvulkan`. The suffix also passes slot 2's own test: a SYCL or
OpenVINO bug is filed against a different component with its own toolchain (oneAPI, the OpenVINO runtime) and its own
kernels or graph compiler. Do not add a suffix to a rig whose device has one backend.

**`sglangjax` is one token, by the rule that makes `jaxrust` one**, and a separate value from `sglang` because it is a
separate package with its own model code: a Gemma 4 bug in one is not a bug in the other. Added 2026-11-08 for
`tpu-sglangjax-v5e1-2b`.

## Slot 3 — hardware

Accelerator generation plus chip count, punctuation stripped.

| Value | Means |
| --- | --- |
| `v5e1` | TPU v5e, 1 chip |
| `v5e4` | TPU v5e, 4 chips — one host (`v5litepod-4`, topology `2x2`) |
| `v5p1` | TPU v5p, 1 chip — only reachable via Compute Engine, see below |
| `v6e1` | TPU v6e (Trillium), 1 chip |
| `v6e4` | TPU v6e, 4 chips |
| `v6e8` | TPU v6e, 8 chips — one host on both control planes (`v6e-8` / `ct6e-standard-8t`) |
| `inf2` | AWS Inferentia2 |

For `gpu` platforms the slot depends on **who sells the machine**, and the split is
load-bearing rather than cosmetic:

- **On EC2 — the instance family.** `g5g`, `g4dn`, `g6`, `g6f`. This was a `g5g`-only carve-out
  until 2026-08-28; it is now the rule for every EC2 GPU rig. See below.
- **Everywhere else, `local` included — the GPU SKU.** `l4`, `a100`, `1650ti`: lowercase, no
  punctuation, consumer parts keeping their series digits and their suffix. This is what the five
  `gpu-vllm-l4-*` artifact rigs use and they are unaffected.

**Never the architecture or the compute capability.** `turing75` was weighed for the GTX 1650 Ti on
2026-09-03 and rejected. Compute capability 7.5 spans a 4 GB 1650 Ti and a 16 GB T4, so it drops the one
number that decides whether a checkpoint fits at all — and it is not even a single silicon capability: the
T4 is TU104 and has tensor cores, while the GTX 16-series is TU116/TU117 and has none. Naming this card
`turing75` would assert equivalence with the T4-based `g4dn` and `g5g` rigs in exactly the respect where it
differs. The architecture is a real fact; it belongs in `@HARDWARE.md`, which owns which numeric formats a
part natively supports. The name slot carries the part.

For `gce` use `cpu`.

**A hosted API that does not name its hardware takes the vendor, `amd`** (added 2026-11-13 for
`tokenlab-sglang-amd-31b`). Token Lab says only "served on AMD Instinct and Radeon", so a part name
would be a guess and slot 3 records what is known. If Token Lab later names the part, rename. The `gemini-api-google-*` rigs (added 2026-11-13) take `google` under the same rule: the
Gemini API names no part.

**A `local` rig with no accelerator names its CPU part** (added 2026-09-29), the way a local GPU
rig names its card: `i71360p`, lowercase, the vendor's model number with its punctuation and
brand prefix dropped. On a `local` rig the hardware is a fixed machine and capacity is a ceiling
(see "`local` is the absence of a control plane"), so slot 3 carries the part that sets it. The
case that forced it: `local-llamacpp-cpu-2b-q4_0` is pinned to an i7-10750H, and the same four
slots on an i7-1360P would have produced the same name for a different machine — the same
confusion that cost that rig a sweep on 2026-09-22. The four existing `local-*-cpu-*` rigs
keep their names; their `tpu.env` pins the host. `cpu` stays the value for `gce` CPU rigs.

**A `local` rig on an integrated GPU names the processor it is part of** (added 2026-12-01 for
`local-llamacpp-r57530u-2b-q4_0`). An iGPU has no part number of its own: AMD sells the one in a
Ryzen 5 7530U as "Radeon Graphics", the same string as in a dozen other APUs with different compute
units and clocks, so the only name that pins it is the APU's. The spelling follows `i71360p`: the
tier stays and the brand word goes, so Ryzen 5 7530U is **`r57530u`** (`r5` as `i7`). The same slot
value therefore names both arms on that machine, iGPU and CPU; which one a measurement used is
recorded in `tpu.env` (`N_GPU_LAYERS`) and in the run, never read off the name.

The value is always **`inf2`**, never bare `inf` — the generation is part of the part name, both existing
rigs already spell it that way (`~/jax-dev/tpu-jax-inf2-2b-w4a16`, `~/tpu-pytorch-inf2-2b`), and a family-only value would be
the one hardware slot that doesn't pin a generation. Later parts take `inf3`, `trn1`, and so on.

Note the trailing digit means something different here: in `v6e4` it's the chip count, in `inf2` it's the
generation (an Inferentia2 rig, not two chips). Chip count for these parts, when it matters, belongs in
`tpu.env`, not the name.

The older wording for this slot was "`ACCELERATOR_TYPE` with the dash dropped." That holds for most rigs but
breaks on v5e, where gcloud spells the type `v5litepod-1` — dropping the dash would give `v5litepod1`, and
every real directory says `v5e1`. **The rule is marketing generation + chip count**, normalizing gcloud's
`v5litepod` spelling back to `v5e`.

**v5p breaks it a second way, and the answer depends on which control plane you use.** v5p slice names in the
*Cloud TPU API* count TensorCores, and a v5p chip has **two** — so its 4-chip slice is `v5p-8` and `v5p-4`
does not exist. A `v5p4` directory against a `v5p-8` flag differs by a factor of two, on purpose. v5e's trap
was a name that looked wrong; that one is a name that looks right and asks for twice the hardware.

**Compute Engine changes the available sizes, not the naming rule.** CE publishes `ct5p-hightpu-1t-tpu`, a
genuine 1-chip v5p, so `v5p1` *is* a valid rig — `~/gemma4-dev/tpu-vllm-v5p1-2b` is one — even though the
same rig is unbuildable on the TPU API, whose floor is 4 chips. The slot still means chips; what changed is
which chip counts you can buy. Either way the rule is the same and this is its sharpest case: **the slot is
documentation, `tpu.env` is configuration, and no gcloud value is ever derived from the directory name.** Siblings currently disagree on the env value itself
(`tpu-vllm-v5e1-2b` sets `ACCELERATOR_TYPE=v5litepod-1`, `tpu-pytorch-v5e1-12b` sets `v5e-1`), which is
exactly why the name can't be derived mechanically from it.

Chip count is *topology*, not tensor-parallel size. `v5e1` and `v5p1` are one chip each so both set
`TENSOR_PARALLEL_SIZE=1`; they match there but are separate settings, and a multi-chip rig's TP is a choice
about sharding rather than a fact the name carries.

## Slot 4 — model

Gemma 4 parameter size, lowercase `b`. Verified mappings from rigs that exist today:

| Slot | `MODEL_NAME` |
| --- | --- |
| `2b` | `google/gemma-4-E2B-it` (QAT build: `google/gemma-4-E2B-it-qat-w4a16-ct` → slot 5 `w4a16`) |
| `4b` | `google/gemma-4-E4B-it` |
| `12b` | `google/gemma-4-12B-it` (QAT build: `google/gemma-4-12B-it-qat-w4a16-ct` → slot 5 `w4a16`) |
| `26b` | `gemma-4-26B-A4B-it-qat-q4_0-unquantized` (`~/jax-dev/tpu-jax-v6e1-26b-q4_0`) |
| `31b` | `google/gemma-4-31B-it-qat-w4a16-ct` (`~/jax-dev/tpu-jax-v6e1-31b-w4a16`) |
| `embed2` | `google/embeddinggemma-2` — **not a Gemma 4 size**: EmbeddingGemma 2 (740M, multimodal embedding model built on the Gemma 4 architecture, released 2026-10-06). Added 2026-10-09 for `gpu-vllm-mi300x-embed2`; the family name stands in for a size because a size alone would collide with the generators. A later embedding release takes its own number (`embed3`) |
| `flashlite35`, `flash38`, `hydrogen4`, `carbon4`, `argon4`, `neon4`, `helium4` | `gemini-3.5-flash-lite`, `gemini-3.8-flash`, `gemini-4-hydrogen`, `gemini-4-carbon`, `gemini-4-argon`, `gemini-4-neon`, `gemini-4-helium` (also listed as `gemini-helium`, the code the docs use) — **not Gemma**: closed Gemini models behind the Gemini API, added 2026-11-13 (`neon4` 2026-11-19, `helium4` 2026-12-18) so they can sit beside the Gemma rigs as comparison siblings. Family plus version, the `embed2` form, because no parameter count is published. Only valid with slot 1 `gemini`. A Gemma model on the Gemini API takes its usual size (`gemini-api-google-26b`, `gemini-api-google-31b`, added 2026-11-14) |

Use **`2b`**, not `e2b` — every existing directory does, even though the checkpoint is `E2B` and the
benchmark-artifact slug is `gemma4-e2b`. (`~/gemma4-dev/tpu-pytorch-v5e1-12b/CLAUDE.md` lists `e2b` as a size
example; no directory follows it.) The `E`-prefixed form belongs to `MODEL_NAME` and benchmark filenames, not
the repo name.

**`embed2` — the one value that is not a size**: `google/embeddinggemma-2`, EmbeddingGemma 2,
a Gemma 4-derived bidirectional *embedding* model. The slot is family plus version because no parameter count
names the checkpoint — one file loads as 271M parameters (text) to 744M (with vision and audio towers), and
which one is a serving flag. Not `270m`: that reads as Gemma 3 270M and changes with `--limit-mm-per-prompt`.
Not `emb2`: slot 5 already uses `emb` (`w8a8emb4` = int4 embedding tables). A successor is `embed3`; a quantized
build takes slot 5 as usual (`gpu-vllm-t4-embed2-int8`).

The model slot is **size only**. Quantization used to have nowhere to go and got folded in here or dropped;
it now has its own optional slot below. `2b` means the 2B family whether the weights are bf16 or 4-bit — the
compression is slot 5's job, and the exact checkpoint is still whatever `MODEL_NAME` says.

## Slot 5 — encoding (optional)

**The encoding of the weights on disk**, when it isn't the reference release. This is the only optional slot
and most rigs leave it off.

One category, strictly: how the tensors are stored. Not how they were produced, and not how they are served.

| Value | Means | Example `MODEL_NAME` / artifact |
| --- | --- | --- |
| *(omitted)* | The reference instruction-tuned release, full precision | `google/gemma-4-E2B-it` |
| `w4a16` | 4-bit weights, 16-bit activations, as Google's QAT releases store them: symmetric int4 per group of 32, each group's scale re-set to max\|w\| / 7.5, which moves every QAT value by about 6.7% | `google/gemma-4-E2B-it-qat-w4a16-ct` |
| `q4w4a16` | The same int4 W4A16 format holding the QAT Q4_0 grid exactly: each group's trained step recovered from `-qat-q4_0-unquantized`, no value moved | `xbill9/gemma-4-E2B-it-qat-q4_0-w4a16-ct` |
| `w8a8` | 8-bit integer weights per channel, taken from the QAT weights, and 8-bit activations quantized per token at run time (compressed-tensors W8A8, `int-quantized`) | `xbill9/gemma-4-E2B-it-qat-w8a8-int8` |
| `w8a8rtn` | The same int8 W8A8 format rounded to nearest from the bf16 release | `glenic/gemma-4-E2B-it-W8A8-INT8` |
| `w8a8emb4` | `w8a8`, with `embed_tokens` and an untied `lm_head` (and, where the model has them, the per-layer embeddings) stored int4 | `xbill9/gemma-4-12B-it-qat-w8a8-int8-emb4` |
| `q4w4a16emb4` | `q4w4a16`, with the vocabulary tables (`embed_tokens`, per-layer embeddings, an untied `lm_head`) also stored int4. `q4w4a16` alone leaves them bf16, which on E2B is most of the checkpoint | `xbill9/gemma-4-E2B-it-qat-q4_0-w4a16-ct-text-emb4` |
| `q4w4a16ple4` | `q4w4a16`, with only the per-layer embedding table int4 | `gemma-4-E2B-it-qat-q4_0-w4a16-ct-text-ple4` (local build) |
| `fp8emb4` | fp8 W8A8 from the QAT weights, with the vocabulary tables int4 | `gemma-4-E2B-it-qat-q4_0-fp8-text-emb4` (local build) |
| `fp8rtn` | fp8 W8A8 rounded from the bf16 release (`FP8-dynamic`) | `RedHatAI/gemma-4-26B-A4B-it-FP8-dynamic` |
| `q4_0`, `q8_0` | GGUF / llama.cpp block quant, named exactly as the file does | `gemma-4-E2B-it-Q4_0.gguf` |
| `int8`, `int4`, `fp8` | Numeric format, where nothing more specific applies. In the repack sweeps `fp8` is fp8 W8A8 from the QAT weights | `gemma-4-E2B-it-qat-q4_0-fp8-text` (local build) |
| `int248` | Google's LiteRT "Gemma-4 mobile quantization scheme": int2, int4 and int8 weight tensors mixed by role, each with one scale per output row (measured, `local-litertlm-3050oem-2b-int248/benchmarks/runs/2026-11-02-first-light-3050oem/encoding.txt`) | `litert-community/gemma-4-E2B-it-litert-lm` `gemma-4-E2B-it.litertlm` |
| `awq`, `gptq` | PTQ methods that define their own on-disk packing | |

**`qat` is not a value.** Quantization-aware training is a *training procedure*, not an encoding — a QAT
checkpoint can ship as w4a16, as int4, or dequantized back to bf16, so `qat` doesn't pin the artifact the way
every other value here does. Google's QAT release is `w4a16`; that it was trained quantization-aware is
recorded where provenance belongs, in `MODEL_NAME` (which literally spells `-qat-w4a16-ct`) and the rig's
README. This costs the discovery term — people search "Gemma QAT" — which is why the README has to say it.

**`ct` is not part of the value.** compressed-tensors is the container, not the encoding. It's the part that
can change while the tensors stay identical, it's the least likely thing to ever distinguish two rigs you'd
run side by side, and the hyphen in `w4a16-ct` would break slot parsing anyway.

There is deliberately **no `bf16` value.** Full precision is the omitted form, and a second spelling for it
would destroy the one thing the empty slot buys you — that a bare four-slot name positively means the
reference weights. `tpu-jax-v5e1-2b` is the bf16 rig.

Five rules:

- **Exactly one token, lowercase, no hyphen.** Upstream's `-qat-w4a16-ct` is three facts — procedure,
  encoding, container. The slot takes the encoding; `MODEL_NAME` carries the rest.
- **Name the encoding at the granularity the artifact does.** `w4a16` for the compressed-tensors releases,
  `q4_0`/`q8_0` for GGUF builds — a `q4_0` and a `q8_0` of the same model are two rigs and both need spelling
  out. Fall back to a bare numeric format (`int4`) only when the artifact offers nothing more specific.
- **Spell it whenever the weights aren't the reference build**, not only when a sibling forces it. The slot
  exists so the name stays a truthful claim about `MODEL_NAME`; a rig that quietly serves 4-bit weights under
  a bare `-2b` is the same stale-name problem as a retargeted accelerator.
- **Runtime parameters are not an encoding.** `kv_cache_dtype=fp8`, `--quantization`, `TENSOR_PARALLEL_SIZE`,
  `max_model_len` all live in `tpu.env`. An fp8 KV cache over bf16 weights is a runtime setting on unchanged
  tensors — that rig is not `-fp8`. `benchmarks/serving-report.schema.json` already draws this exact line:
  `model.quantization` and `model.kv_cache_dtype` are separate fields, and the slot tracks the first.
  Nor is tuning: `-it` is not an encoding, and neither is `pt`, `lora`, or a fine-tune name. Every rig here is
  instruction-tuned; a fine-tuned rig takes the trailing fine-tune token below, not this slot.
- **Two checkpoints in the same numeric format are different encodings when their stored values differ.**
  Google's `-qat-w4a16-ct` and the xbill9 `-qat-q4_0-w4a16-ct` repack are both symmetric int4 per group of 32,
  but Google's re-rounds every group and the repack keeps the trained grid, and the suite shows it (E2B +2.4
  points, E4B +1.3, 12B +0.6 for the repack on one v5e chip). So `w4a16` and `q4w4a16` are two tokens, as are
  `w8a8` and `w8a8rtn`, `fp8` and `fp8rtn`. The unmarked token keeps the meaning it had first; the new one
  names what its values are. Who published a checkpoint is still not part of the name.

The encoding is part of the directory name, so it flows into every derived name below — MCP server key, skill
stem, zone-status cache, plugin name. That is the point rather than a side effect: a `-w4a16` rig must not
share `~/.cache/<rig>/tpu_zones_status.md` or a `make skill-install` destination with its full-precision
sibling.

## Fine-tunes (optional trailing token)

Added 2026-12-07 for `local-llamacpp-sdm850-2b-q4_0-lazy64`, the first rig serving fine-tuned weights.

A rig whose weights are a fine-tune of an instruction-tuned Gemma 4 checkpoint appends **one lowercase token
after slot 5** naming the fine-tune. Slot 5 keeps naming the encoding: the lazy-capped64 GGUF is still every
matrix Q4_0 on the QAT grid, so it is `-q4_0-lazy64`, not `-lazy64` and not `-q4_0lazy64`. A full-precision
fine-tune omits slot 5 as usual (`-2b-lazy64`).

- **One token per published fine-tune**, read off `MODEL_NAME`: `lazy64` = `xbill9/gemma-4-E2B-it-lazy-capped64-q4_0-gguf`.
  Name what was trained, not how (`lora`, `qlora` and the training seed are not tokens). A fine-tune with a
  different recipe or data takes a different token (`lazy256` would be `xbill9/gemma-4-E2B-it-lazy-capped-q4_0-gguf`).
- `tpu.env` carries it as `FINETUNE`, beside `QUANTIZATION` for slot 5, and pins `MODEL_REVISION` and
  `MODEL_SHA256`.
- The unmarked rig keeps its meaning: `local-llamacpp-sdm850-2b-q4_0` serves the base weights and is not renamed.

## The name is a claim about `tpu.env`

The directory name is documentation; the rig's env file decides. `v5e1` is for humans — the string gcloud
wants is `v5litepod-1`, and it lives in `tpu.env` as `ACCELERATOR_TYPE`. Never copy a slot value into a CLI
flag.

Because the name is a claim, **retargeting a rig's accelerator or model makes the name stale until it's
renamed too**, and a rename is more than `mv`:

- Rename the **GitHub repo**, not just the local directory. Rigs under `~/gemma4-dev` no longer have their own
  repo — the whole tree is the `xbill9/gemma4-dev` monorepo, so for those a rename is just the directory plus
  the sweep below. Rigs in the other two trees still push individually and several have drifted:
  `~/tpu-pytorch-v6e1-2b` pushes to `xbill9/tpu-pytorch`, and `~/tpu-pytorch-inf2-2b` to
  `xbill9/tpu-pytorch-inf2`.
- In the monorepo, a rig's directory name is also its **plugin name** in the root
  `.claude-plugin/marketplace.json` and in its own `.claude-plugin/plugin.json`. Renaming the directory means
  renaming the plugin in both, or `/plugin marketplace add xbill9/gemma4-dev` serves a stale entry.
- The directory name is likewise the rig's **MCP server name** and the stem of its **skill name**. Three
  things derive from it, and each lands in a namespace shared with every sibling rig:

  | Derived name | Where it lands | Why it must be unique |
  | --- | --- | --- |
  | `<rig>` | MCP server key in `.mcp.json`, `.claude-plugin/plugin.json`, `.codex/config.toml` | Prefixes every tool as `mcp__<rig>__…`, so duplicates make a tool call ambiguous — and a user-scope entry shadows any project with no `.mcp.json` |
  | `<rig>-management` | `.claude/skills/`, `skills/`, `dist/<name>-skill.zip`, `~/.claude/skills/` | `make skill-install` does `rm -rf` on the destination, so a shared name means the last rig installed silently replaces the others |
  | `<rig>` | `~/.cache/<rig>/tpu_zones_status.md` | `find_tpu` skips zones it recorded as failed; rigs request different accelerator types, so one rig's failure is not evidence about another |

  All three are defaults, not locks — `MCP_SERVER_NAME`, `SKILL_NAME`, and `TPU_ZONES_STATUS_FILE` override
  them for a client or checkout already committed to a different name. Prefer fixing the client.
- Sweep the old name out of the repo: `grep -rn <old-name> --exclude-dir=.git --exclude-dir=dist`. Each rig is
  an independent fork, so the name is duplicated in docs, `.claude-plugin/` manifests, JSON-schema `$id`s, and
  hardcoded absolute `/home/xbill/<repo>/...` paths in test files.
- `~/gemma4-dev/tpu-pytorch-v5e1-12b/CLAUDE.md` carries the full per-file checklist plus the conventions for
  that rig's cloud resource ids.

## Benchmark artifact names

Benchmark files inside a rig use a **different, date-first scheme** — they name a measurement, not a rig, so
the rig-name rules above (fixed slot positions, a bounded hyphen count) do not apply:

```
benchmarks/reports/<date>-<model-short>-<hw-short>.json    2026-07-21-gemma4-e2b-v6e1.json
benchmarks/runs/<date>-<what>-<hw-short>/                  2026-07-25-vllm-sweep-v6e1/
```

| Part | Rule |
| --- | --- |
| `<date>` | ISO `YYYY-MM-DD`, the run date |
| `<model-short>` | family + checkpoint: `gemma4-e2b`, `gemma4-12b` — **`e2b`, not the `2b` of the model slot**. Append slot 5's token when the run measured a non-reference build: `gemma4-e2b-w4a16`, `gemma4-12b-q4_0`. EmbeddingGemma 2 is `embeddinggemma2` (`2026-10-07-embeddinggemma2-t4.json`) |
| `<hw-short>` | same value as the hardware slot: `v6e1`, `v5e1` |
| `<what>` | free-form run label, may itself contain hyphens: `vllm-sweep`, `kv-quant`, `real-http`, `jax-e2b` |

Three things that trip people up:

- **A report's `<hw-short>` is the hardware measured, not the rig it lives in.** All four rigs currently carry
  `2026-07-21-gemma4-e2b-v6e1.json`, including the v5e1 ones — the file records a v6e-1 run, and copies
  travelled with the forks. Never infer a rig's hardware from a benchmark filename sitting in it.
- **A report filename must equal its `run.id`** — see `benchmarks/serving-report.schema.json`, whose `run.id`
  description carries the same convention, and `benchmarks/README.md`, which indexes one file per
  (model, hardware) cell.
- **`<what>` is not the runtime slot.** `2026-07-25-vllm-sweep-v6e1` is a vLLM sweep that also lives in
  `pytorch` and `jax` rigs; it labels what was run, not what the rig is.
- **An encoding in `<model-short>` is likewise a claim about the weights measured, not the rig hosting the
  file.** A bare `gemma4-e2b` report sitting in a `-w4a16` rig measured the unquantized build unless the
  report's own `model.id` / `model.quantization` says otherwise — quantization is exactly the kind of
  difference a benchmark is run to expose, so never let the directory settle the question.

## Current inventory

**Conforming — all four mandatory slots:**

| Rig | Platform | Runtime | Hardware | Model | Variant |
| --- | --- | --- | --- | --- | --- |
| `~/gemma4-dev/gce-vllm-v6e1-2b` | **Compute Engine instance** (`ct6e-standard-1t`) | vLLM in Docker | v6e-1 | `gemma-4-E2B-it` | — — the A/B twin of `tpu-vllm-v6e1-2b`, see below |
| `~/gemma4-dev/gce-vllm-v6e8-2b` | **Compute Engine instance** (`ct6e-standard-8t`) | vLLM in Docker | v6e-8 | `gemma-4-E2B-it` | — — forked from `gce-vllm-v6e1-2b` and retargeted to eight chips 2026-08-19; the A/B twin of `tpu-vllm-v6e8-2b` |
| `~/gemma4-dev/gce-vllm-v6e8-31b` | **Compute Engine instance** (`ct6e-standard-8t`) | vLLM in Docker | v6e-8 | `gemma-4-31B-it` | — — forked from `gce-vllm-v6e8-2b` and retargeted from E2B to 31B 2026-08-25. **Bare four-slot name is the positive claim**: the reference bf16 release, not the `-qat-w4a16-ct` or `-q4_0-unquantized` export. Not an A/B twin of anything — nothing here serves 31B through the TPU API |
| `~/gemma4-dev/gke-vllm-v6e1-2b` | **GKE node pool** (`ct6e-standard-1t`) | vLLM in Docker | v6e-1 | `gemma-4-E2B-it` | — — third control plane for the chip `tpu-vllm-v6e1-2b` and `gce-vllm-v6e1-2b` already serve; **the name is a claim about work not yet done**, see below |
| `~/gemma4-dev/tpu-vllm-v5e1-2b` | TPU Queued Resource | vLLM in Docker | v5e-1 | `gemma-4-E2B-it` | — |
| `~/gemma4-dev/tpu-vllm-v5e1-2b-q4_0` | TPU Queued Resource | vLLM in Docker | v5e-1 | `gemma-4-E2B-it-qat-q4_0-unquantized` | `q4_0` |
| `~/gemma4-dev/tpu-vllm-v5e1-2b-w4a16` | TPU Queued Resource | vLLM in Docker | v5e-1 | `gemma-4-E2B-it-qat-w4a16-ct` | `w4a16` — the `-ct` container is not part of the slot |
| `~/gemma4-dev/tpu-vllm-v5e1-2b-w8a8` | TPU Queued Resource | vLLM in Docker, **patched image** | v5e-1 | `xbill9/gemma-4-E2B-it-qat-w8a8-int8` | `w8a8` — int8 W8A8 built from the QAT weights; `w8a8` rather than `int8`, which would also describe weight-only int8 |
| `~/gemma4-dev/tpu-vllm-v5e1-2b-q4w4a16emb4` | TPU Queued Resource | vLLM in Docker, **patched image** | v5e-1 | `xbill9/gemma-4-E2B-it-qat-q4_0-w4a16-ct-text-emb4` | `q4w4a16emb4` — the QAT W4A16 repack with its embedding tables and `lm_head` int4 too, text only. Created as `tpu-vllm-v5e1-2b-w4a16emb4` and renamed 2026-09-30 under slot 5's fifth rule, before it had provisioned |
| `~/gemma4-dev/tpu-vllm-v5e1-12b-w8a8emb4` | TPU Queued Resource | vLLM in Docker, **patched image** | v5e-1 | `xbill9/gemma-4-12B-it-qat-w8a8-int8-emb4` | `w8a8emb4` — 12B int8 W8A8 linears from the QAT weights with int4 vocabulary tables, text only; the largest model measured to serve on one v5e chip |
| `~/gemma4-dev/tpu-vllm-v5e1-embed2` | TPU Queued Resource | vLLM in Docker, **patched image**, pooling runner | v5e-1 | `google/embeddinggemma-2` | — — added 2026-10-07, forked from `tpu-vllm-v5e1-2b-w8a8`; slot 4 `embed2` as above. Serves through the torchax fallback (`tpu_inference` has no JAX `EmbeddingGemma2Model`); its patches make the encoder-only flash kernel accept GQA and match vLLM's sliding-window width. Not provisioned; nothing measured |
| `~/gemma4-dev/tpu-vllm-v5e4-2b-q4_0` | TPU Queued Resource | vLLM in Docker | v5e-4 | `google/gemma-4-E2B-it-qat-q4_0-unquantized` | `q4_0` — the four-chip sibling of `tpu-vllm-v5e1-2b-q4_0`, forked 2026-10-02 at TP=4 |
| `~/gemma4-dev/tpu-vllm-v5e4-2b-w4a16` | TPU Queued Resource | vLLM in Docker | v5e-4 | `google/gemma-4-E2B-it-qat-w4a16-ct` | `w4a16` — the four-chip sibling of `tpu-vllm-v5e1-2b-w4a16`, forked 2026-10-02 at TP=4 |
| `~/gemma4-dev/tpu-vllm-v5e4-2b-w8a8` | TPU Queued Resource | vLLM in Docker, **patched image** | v5e-4 | `xbill9/gemma-4-E2B-it-qat-w8a8-int8` | `w8a8` — the four-chip sibling of `tpu-vllm-v5e1-2b-w8a8`, forked 2026-10-02 at TP=4 |
| `~/gemma4-dev/tpu-vllm-v5e4-2b-q4w4a16emb4` | TPU Queued Resource | vLLM in Docker, **patched image** | v5e-4 | `xbill9/gemma-4-E2B-it-qat-q4_0-w4a16-ct-text-emb4` | `q4w4a16emb4` — the four-chip sibling of `tpu-vllm-v5e1-2b-q4w4a16emb4`, forked 2026-10-02 at TP=4 |
| `~/gemma4-dev/tpu-vllm-v5e4-12b-w8a8emb4` | TPU Queued Resource | vLLM in Docker, **patched image** | v5e-4 | `xbill9/gemma-4-12B-it-qat-w8a8-int8-emb4` | `w8a8emb4` — the four-chip sibling of `tpu-vllm-v5e1-12b-w8a8emb4`, forked 2026-10-02 at TP=4 |
| `~/gemma4-dev/tpu-vllm-v5p1-2b` | **GCE instance** (not the TPU API) | vLLM in Docker | v5p, 1 chip (`ct5p-hightpu-1t-tpu`) | `gemma-4-E2B-it` | — |
| `~/gemma4-dev/tpu-vllm-v6e1-2b` | TPU Queued Resource | vLLM in Docker | v6e-1 | `gemma-4-E2B-it` | — |
| `~/gemma4-dev/tpu-vllm-v6e8-2b` | TPU flex-start VM | vLLM in Docker | v6e-8 | `gemma-4-E2B-it` | — |
| `~/gemma4-dev/tpu-jax-v5e1-2b` | TPU | JAX | v5e-1 | 2B | — |
| `~/gemma4-dev/tpu-jax-v6e1-2b` | **GCE instance** (`ct6e-standard-1t`) | JAX | v6e-1 | `gemma-4-E2B-it-qat-w4a16-ct` | — — **slot 1 is a deliberate exception, see below** |
| `~/gemma4-dev/tpu-jax-v6e1-12b-w4a16` | TPU | JAX | v6e-1 | `gemma-4-12B-it-qat-w4a16-ct` | `w4a16` — **artifact rig**, see below |
| `~/gemma4-dev/tpu-jax-v6e1-26b-q4_0` | TPU | JAX | v6e-1 | `gemma-4-26B-A4B-it-qat-q4_0-unquantized` | `q4_0` — **artifact rig**, see below |
| `~/gemma4-dev/tpu-jax-v6e1-31b-w4a16` | TPU | JAX | v6e-1 | `gemma-4-31B-it-qat-w4a16-ct` | `w4a16` — **artifact rig**, see below |
| `~/gemma4-dev/gpu-vllm-g5g-2b` | **EC2 G5g** (Graviton2 host) | vLLM | g5g (Graviton2 + NVIDIA T4G, Turing) | `gemma-4-E2B-it` | — — hardware slot is the instance family, not the GPU SKU; carve-out below |
| `~/gemma4-dev/gpu-jax-g5g-2b` | **EC2 G5g** (Graviton2 host) | pure JAX | g5g (Graviton2 + NVIDIA T4G, Turing) | `gemma-4-E2B-it` | — — same carve-out as the vLLM sibling; serves the dense reference build, so no encoding slot |
| `~/gemma4-dev/gce-jaxrust-v6e1-2b` | **Compute Engine instance** (`ct6e-standard-1t`) | Rust-driven XLA (`rlx`) | v6e-1 | `gemma-4-E2B-it` | — — forked from `tpu-jax-v6e1-2b` 2026-08-28. **Slot 1 is `gce`, which resolves that rig's documented slot-1 exception rather than inheriting it** — it provisions only through Compute Engine, so the letter of the rule applies. Carries a Rust `rlx` engine under `rust/`; not an A/B twin of the `gpu` jaxrust rig (different chip *and* different backend) |
| `~/gemma4-dev/gpu-jaxrust-g5g-2b` | **EC2 G5g** (Graviton2 host) | Rust-driven XLA | g5g (Graviton2 + NVIDIA T4G, Turing) | `gemma-4-E2B-it` | — — forked from `gpu-jax-g5g-2b` 2026-08-28, same carve-out. **The name is a claim about work not yet done**: the engine is still the Python JAX one and the Rust runtime is unresolved, see below |
| `~/gemma4-dev/gpu-jax-g4dn-2b` | **EC2 G4dn** (x86_64 host) | pure JAX | g4dn (Intel/AMD + NVIDIA T4, Turing) | `gemma-4-E2B-it` | — — added 2026-08-28, forked from `gpu-jax-g5g-2b`. Hardware slot is the instance family per the EC2 rule below. Created as `gpu-jax-t4-2b` and renamed the same day |
| `~/gemma4-dev/gpu-jax-g6-2b` | **EC2 G6** (x86_64 host) | pure JAX | g6 (NVIDIA L4, Ada) | `gemma-4-E2B-it` | — — added 2026-08-28, forked from `gpu-jax-g5g-2b`. Family rather than SKU also keeps `g6` distinct from `g6f`, which is half an L4. Created as `gpu-jax-l4-2b` and renamed the same day |
| `~/gemma4-dev/gpu-vllm-g6-2b` | **EC2 G6** (x86_64 host) | vLLM | g6 (NVIDIA L4, Ada) | `gemma-4-E2B-it` | — — added 2026-08-28, forked from `gpu-vllm-g5g-2b`. **Slot 2 is the only slot that differs from `gpu-jax-g6-2b`**, which is what an A/B pair looks like — and it is the cleanest one in this tree, because both sides run stock (the T4G pair was not: its vLLM side used hand-reduced Triton tiles). Note this rig is the SAME SILICON as the five `gpu-vllm-l4-*` artifact rigs and the SAME RUNTIME, and still takes `g6` rather than `l4` under the EC2 rule below; do not read their numbers as its own |
| `~/gemma4-dev/gpu-vllm-g6-4b` | **EC2 G6** (x86_64 host) | vLLM | g6 (NVIDIA L4, Ada) | `gemma-4-E4B-it` | — — forked from `gpu-vllm-g6-2b` 2026-09-29 as the raw-EC2 counterpart of a sagemaker-gemma SageMaker run (vLLM 0.30.0, same settings). Nothing measured. Bare four-slot name: the reference bf16 release, which fits one L4 (15.08 GiB loaded on SageMaker) |
| `~/gemma4-dev/gpu-vllm-g6-2b-w4a16` | **EC2 G6** (x86_64 host) | vLLM | g6 (NVIDIA L4, Ada) | `gemma-4-E2B-it-qat-w4a16-ct` | `w4a16` — forked from `gpu-vllm-g6-2b` 2026-09-29 as the raw-EC2 counterpart of a sagemaker-gemma SageMaker run (vLLM 0.30.0, same settings). Nothing measured. **Slot 5 is the only slot that differs from `gpu-vllm-g6-2b`.** The xbill9 E2B repacks (`-qat-q4_0-w4a16-ct`, `-ct-text`) are `q4w4a16` under slot 5's fifth rule, so a run of one here measures that cell rather than this rig |
| `~/gemma4-dev/gpu-vllm-g6-4b-w4a16` | **EC2 G6** (x86_64 host) | vLLM | g6 (NVIDIA L4, Ada) | `gemma-4-E4B-it-qat-w4a16-ct` | `w4a16` — forked from `gpu-vllm-g6-2b` 2026-09-29 as the raw-EC2 counterpart of a sagemaker-gemma SageMaker run (vLLM 0.30.0, same settings). Nothing measured. Slot 5 is the only slot that differs from `gpu-vllm-g6-4b`; the xbill9 E4B repack is `q4w4a16`, a different cell, under slot 5's fifth rule |
| `~/gemma4-dev/gpu-vllm-g6-12b-w4a16` | **EC2 G6** (x86_64 host) | vLLM | g6 (NVIDIA L4, Ada) | `gemma-4-12B-it-qat-w4a16-ct` | `w4a16` — forked from `gpu-vllm-g6-2b` 2026-09-29 as the raw-EC2 counterpart of a sagemaker-gemma SageMaker run (vLLM 0.30.0, same settings). Nothing measured. **No bare `-12b` sibling exists or can:** 12B bf16 is 22.4 GiB and leaves no KV cache on one L4, and a bare name would claim those weights. The xbill9 12B repack is `q4w4a16`, a different cell, under slot 5's fifth rule |
| `~/gemma4-dev/gpu-vllm-g6-26b-q4w4a16` | **EC2 G6** (x86_64 host) | vLLM | g6 (NVIDIA L4, Ada) | `xbill9/gemma-4-26B-A4B-it-qat-q4_0-w4a16-ct` | `w4a16` — forked from `gpu-vllm-g6-2b` 2026-09-29 as the raw-EC2 counterpart of a sagemaker-gemma SageMaker run (vLLM 0.30.0, same settings). Nothing measured. **`MODEL_NAME` is not a Google release**: Google publishes no `-qat-w4a16-ct` for 26B, so this serves the W4A16 repack of `-qat-q4_0-unquantized`. Created as `gpu-vllm-g6-26b-w4a16` and renamed 2026-09-30 under slot 5's fifth rule: the repack keeps the QAT grid, so it is `q4w4a16`. No instance carried its `ManagedBy` tag at the rename |
| `~/gemma4-dev/gpu-vllm-g6-31b-w4a16` | **EC2 G6** (x86_64 host) | vLLM | g6 (NVIDIA L4, Ada) | `gemma-4-31B-it-qat-w4a16-ct` | `w4a16` — forked from `gpu-vllm-g6-2b` 2026-09-29 as the raw-EC2 counterpart of a sagemaker-gemma SageMaker run (vLLM 0.30.0, same settings). Nothing measured. Defaults to `g6.2xlarge` and reduced serving settings in `tpu.env` (memory 0.97, 4 sequences, 1,024-token context, image input off): at standard settings the 19.77 GiB of weights do not start on one L4. Those are runtime settings, so they stay out of the name |
| `~/gemma4-dev/gpu-vllm-g4dn-2b` | **EC2 G4dn** (x86_64 host) | vLLM | g4dn (Intel + NVIDIA T4, Turing) | `gemma-4-E2B-it` | — — added 2026-08-29, forked from `gpu-vllm-g6-2b` into a directory that was a stale copy of `gpu-jax-g4dn-2b`. **Slot 2 is the only slot that differs from `gpu-jax-g4dn-2b`** — an A/B pair — and slot 3 is the only slot that differs from `gpu-vllm-g5g-2b`, which is the pair that matters here: same Turing silicon, `aarch64` against `x86_64`. **That is the EC2-family rule earning its keep**, since `t4`-something for both would hide the only difference between them, and the difference is the finding: x86_64 pulls the amd64 manifest, which carries SM 7.5, so the aarch64 packaging gap vanishes while the Turing shared-memory ceiling does not |
| `~/gemma4-dev/gpu-vllm-g4dn-2b-w4a16` | **EC2 G4dn** (x86_64 host) | vLLM | g4dn (Intel + NVIDIA T4, Turing) | `xbill9/gemma-4-E2B-it-qat-q4_0-w4a16-ct-text-emb4` | `w4a16` — added 2026-09-30, forked from `gpu-vllm-g4dn-2b` as the raw-EC2 counterpart of sagemaker-gemma's SageMaker T4 endpoint (vLLM 0.30.0, fp16, context 8192, memory 0.90, vLLM's default `max_num_seqs`, us-east-2). **Slot 5 is the only slot that differs from the parent**, which stays on the bf16 reference build. Same patched-derived-image path as the parent, on `vllm/vllm-openai:v0.30.0`. `MODEL_NAME` is not a Google release: the xbill9 text-only W4A16 repack with int4 embeddings, the same encoding as `gpu-vllm-t4-2b-w4a16`. **First serve 2026-09-30** (`benchmarks/runs/2026-09-30-sagemaker-match-g4dn/`): serving 9.7 min after launch, decode 111.2 tok/s against 108.5 on the SageMaker T4, 40 of 40 answers identical |
| `~/gemma4-dev/gpu-pytorch-g5g-2b` | **EC2 G5g** (Graviton2 host) | PyTorch / `transformers` | g5g (Graviton2 + NVIDIA T4G, Turing) | `gemma-4-E2B-it` | — — added 2026-08-28, forked from `gpu-jax-g5g-2b`. Same `g5g` carve-out as its siblings; **slot 2 is the only slot that differs from the JAX rig**, which is exactly what NAMING.md says an A/B pair looks like |
| `~/gemma4-dev/gpu-pytorch-g4dn-2b` | **EC2 G4dn** (x86_64 host) | PyTorch / `transformers` | g4dn (Intel + NVIDIA T4, Turing) | `gemma-4-E2B-it` | — — added 2026-08-29, forked from `gpu-pytorch-g5g-2b` into a directory that was a stale copy of `gpu-jax-g4dn-2b`. **The fourth corner of the {jax, pytorch} x {g5g, g4dn} square**, so it differs from `gpu-pytorch-g5g-2b` in slot 3 only and from `gpu-jax-g4dn-2b` in slot 2 only. The latter pair is the point: identical hardware, so it is the cleanest runtime A/B in the tree — cleaner than the G5g pair, whose vLLM side used hand-reduced Triton tiles. The EC2-family rule earns its keep again here, since a `t4`-something slot would make this name collide with `gpu-pytorch-g5g-2b`'s silicon while hiding the host, and the host is what the two AMI lines differ on |
| `~/gemma4-dev/gpu-vllm-t4-2b` | **GCE VM with the GPU already attached** (`n1-standard-2`, `us-west2-b`) — nothing provisions it | vLLM, pip-installed | t4 (TU104 + Turing SM 7.5, 15360 MiB) | `gemma-4-E2B-it` | — — added 2026-09-17. **Slot 1 is `gpu` and NOT `local`, and this is the entry to read before re-opening that.** Nothing here provisions, waits for or releases the accelerator, which is the `local` section's own test — but the slot is decided by WHO OWNS THE MACHINE, and this is a Compute Engine VM: "SSH into a cloud VM you provisioned and it keeps that VM's platform value." So it is the **first `gpu` rig with no provisioning half**, a new combination rather than a new value, and it is not a precedent for calling a cloud VM `local`. **Slot 3 is `t4`, the SKU, and the EC2 family rule does not reach it** — that rule is explicitly "on EC2", where the family is what you provision and pays for the host architecture; this is Compute Engine, so the SKU applies as it does everywhere else. Do not "correct" it to `g4dn` (that is the EC2 sibling) and do not invent an `n1` slot. `t4` collides with nothing: the collision argument that helped earn the EC2 carve-out was about `t4g`, which AWS also sells as GPU-less Graviton2 CPU instances. **Slots 1 and 3 are the only slots that differ from `gpu-vllm-g4dn-2b`**, and slot 3 differs only in spelling, so the pair is a control-plane A/B on identical silicon — the same shape as `local-llamacpp-1650ti-2b-q4_0` against `gpu-llamacpp-g5g-2b-q4_0`. Serving flags carried verbatim from the twin to keep that comparable. **Nothing installed, nothing served, nothing measured** |
| `~/gemma4-dev/gpu-vllm-t4-2b-w4a16` | **GCE VM with the GPU already attached** — the same VM and T4 as `gpu-vllm-t4-2b` | vLLM, pip-installed | t4 | `xbill9/gemma-4-E2B-it-qat-q4_0-w4a16-ct-text-emb4` | `w4a16` — added 2026-09-29, forked from `gpu-vllm-t4-2b`, which had served 4-bit builds for eleven days under its bare `-2b` name — the stale-name case slot 5's third rule describes. **Slot 5 is the only slot that differs from it**, so the pair is an encoding A/B on one GPU; the parent is back on the bf16 reference. `MODEL_NAME` is not a Google release: Google's QAT weights repacked, text only, with the PLE table, `embed_tokens` and an untied `lm_head` int4 as well. **Slot 5 is still `w4a16`**: every packed tensor is int4 with 16-bit activations, and int4 embeddings do not change the encoding, only how much of the file it covers. **It carries its own build tools** (`repack/`), which is why it is a rig rather than a `MODEL_NAME` override as the E2B repacks are on `gpu-vllm-g6-2b-w4a16`. The two rigs share one GPU and port 8000 and each tracks only its own process, so only one serves at a time. **Under slot 5's fifth rule (2026-09-30) this checkpoint is `q4w4a16emb4`; the directory keeps `w4a16` because published articles link to it** (see "Names frozen by published links") |
| `~/gemma4-dev/gpu-vllm-t4-4b-q4w4a16emb4` | **GCE VM with the GPU already attached** — the same VM and T4 as `gpu-vllm-t4-2b` | vLLM, pip-installed | t4 | `xbill9/gemma-4-E4B-it-qat-q4_0-w4a16-ct-text-emb4` | `q4w4a16emb4` — forked 2026-09-30 from `gpu-vllm-t4-2b-w4a16` as its E4B parallel; model size is the only thing that differs. Slot 4 is `4b` for E4B, per the table above. Created as `gpu-vllm-t4-4b-w4a16` and renamed the same day under slot 5's fifth rule; the parent holds the same encoding but keeps `w4a16` because published articles link to it. Served and swept 2026-09-30 (`2026-09-30-emb4-sweep-e4b-t4`) |
| `~/gemma4-dev/gpu-vllm-t4-embed2` | **GCE VM with the GPU already attached** — the same VM and T4 as `gpu-vllm-t4-2b` | vLLM, pip-installed into its **own** `PYTHONUSERBASE`, pooling runner | t4 | `google/embeddinggemma-2` | — — added 2026-10-07, forked from `gpu-vllm-t4-2b`. **Slot 4 is `embed2`, not a size** (see slot 4). The reference bf16 release, so no encoding slot; it serves at float32, which is a runtime dtype and lives in `tpu.env`. **Served and measured 2026-10-07** (`2026-10-07-first-serve-t4`): 1−cos ≤ 7.0e-9 against sentence-transformers. Not an A/B twin of any generative rig |
| `~/gemma4-dev/gpu-vllm-mi300x-2b` | **DigitalOcean GPU droplet** (`gpu-mi300x1-192gb-devcloud`, via AMD Developer Cloud) | vLLM in Docker | mi300x (AMD Instinct MI300X VF, CDNA 3, gfx942) | `gemma-4-E2B-it` | — — added 2026-09-16, **the first AMD rig and the first on a DigitalOcean control plane**. Slot 1 is `gpu` under the existing definition — a general-purpose GPU attached to a VM, any cloud — so **no new platform value was added**, and the cloud stays out of the name as the scheme intends. **Slot 3 is the chip, not the size slug**, and that is not the EC2 rule being broken: the EC2 rule names the instance family because AWS sells families that mix hosts and chips, while `gpu-mi300x1-192gb-devcloud` already *is* the chip plus its count and memory, so the family form would only add the vendor's packaging. `mi300x` also leaves room for an `mi325x` or `mi355x` sibling to differ in exactly one slot. No encoding slot: these are reference bf16 weights |
| `~/gemma4-dev/gpu-vllm-mi300x-2b-q4w4a16` | DigitalOcean GPU droplet (via AMD Developer Cloud) | vLLM in Docker | mi300x | `xbill9/gemma-4-E2B-it-qat-q4_0-w4a16-ct-text` | `q4w4a16` — added 2026-10-02. The `-text` build carries the same encoding token as the multimodal repack: text-only is a property of which tensors are present, not of how they are stored, and the `-text` E2B scored what the full repack does on v5e |
| `~/gemma4-dev/gpu-vllm-mi300x-2b-q4w4a16emb4` | DigitalOcean GPU droplet (via AMD Developer Cloud) | vLLM in Docker | mi300x | `xbill9/gemma-4-E2B-it-qat-q4_0-w4a16-ct-text-emb4` | `q4w4a16emb4` — the QAT W4A16 repack with the vocabulary tables and an untied `lm_head` int4, text only. Added 2026-10-07, forked from `gpu-vllm-mi300x-2b-q4w4a16` for the E2B data-type sweep; slot 5 is the only slot that differs. Nothing measured |
| `~/gemma4-dev/gpu-vllm-mi300x-2b-q4w4a16ple4` | DigitalOcean GPU droplet (via AMD Developer Cloud) | vLLM in Docker | mi300x | `xbill9/gemma-4-E2B-it-qat-q4_0-w4a16-ct-text-ple4` | `q4w4a16ple4` — the QAT W4A16 repack with only the per-layer embedding table int4, text only. Added 2026-10-07, forked from `gpu-vllm-mi300x-2b-q4w4a16` for the E2B data-type sweep; slot 5 is the only slot that differs. Nothing measured |
| `~/gemma4-dev/gpu-vllm-mi300x-embed2` | DigitalOcean GPU droplet (via AMD Developer Cloud) | vLLM in Docker, pooling server | mi300x | `google/embeddinggemma-2` | — — added 2026-10-09, **the first rig whose model slot is not a Gemma 4 size** (slot 4 `embed2`, above). Carries no MCP server: `embed_run.py` drives one droplet directly, checks served vectors against a CPU sentence-transformers reference, times embeddings, and runs it beside 12B fp8 on the same card |
| `~/gemma4-dev/gpu-vllm-mi300x-2b-w8a8` | DigitalOcean GPU droplet (via AMD Developer Cloud) | vLLM in Docker | mi300x | `xbill9/gemma-4-E2B-it-qat-w8a8-int8` | `w8a8` — int8 W8A8 from the QAT weights, text only. Added 2026-10-07, forked from `gpu-vllm-mi300x-2b-q4w4a16` for the E2B data-type sweep; slot 5 is the only slot that differs. Nothing measured |
| `~/gemma4-dev/gpu-vllm-mi300x-2b-w8a8emb4` | DigitalOcean GPU droplet (via AMD Developer Cloud) | vLLM in Docker | mi300x | `xbill9/gemma-4-E2B-it-qat-w8a8-ct-text-emb4` | `w8a8emb4` — int8 W8A8 from the QAT weights with int4 vocabulary tables, text only. Added 2026-10-07, forked from `gpu-vllm-mi300x-2b-q4w4a16` for the E2B data-type sweep; slot 5 is the only slot that differs. Nothing measured |
| `~/gemma4-dev/gpu-vllm-mi300x-2b-fp8` | DigitalOcean GPU droplet (via AMD Developer Cloud) | vLLM in Docker | mi300x | `xbill9/gemma-4-E2B-it-qat-q4_0-fp8-text` | `fp8` — fp8 W8A8 (`e4m3fn` on disk) from the QAT weights, text only. Added 2026-10-07, forked from `gpu-vllm-mi300x-2b-q4w4a16` for the E2B data-type sweep; slot 5 is the only slot that differs. Nothing measured |
| `~/gemma4-dev/gpu-vllm-mi300x-2b-fp8emb4` | DigitalOcean GPU droplet (via AMD Developer Cloud) | vLLM in Docker | mi300x | `xbill9/gemma-4-E2B-it-qat-q4_0-fp8-text-emb4` | `fp8emb4` — fp8 W8A8 from the QAT weights with int4 vocabulary tables, text only. Added 2026-10-07, forked from `gpu-vllm-mi300x-2b-q4w4a16` for the E2B data-type sweep; slot 5 is the only slot that differs. Nothing measured |
| `~/gemma4-dev/gpu-vllm-mi300x-31b-q4w4a16` | DigitalOcean GPU droplet (via AMD Developer Cloud) | vLLM in Docker | mi300x | `xbill9/gemma-4-31B-it-qat-q4_0-w4a16-ct-text` | `q4w4a16` — added 2026-10-02 |
| `~/gemma4-dev/gpu-vllm-mi300x-31b` | DigitalOcean GPU droplet (via AMD Developer Cloud) | vLLM in Docker | mi300x | `gemma-4-31B-it` | — — added 2026-10-02. Bare four slots: reference bf16 weights, served text-only, which is a runtime setting (`LIMIT_MM_PER_PROMPT`) and so not an encoding |
| `~/gemma4-dev/tokenlab-sglang-amd-31b` | **AMD Token Lab** (hosted API, slot 1 `tokenlab`) | SGLang router, read from the model's `/v1/models` description and the `matched_stop` field in its replies | `amd` — not disclosed ("AMD Instinct and Radeon") | `Gemma-4-31B-IT` | — — added 2026-11-13, **the first rig on someone else's server**. Asked for as a vLLM rig; slot 2 is `sglang` because that is what the endpoint reports. No MCP server and nothing to provision: `tpu.env`, the key in `.env`, `chat_ui.py` (the v5e-1 vLLM chat page with the key held in the local proxy) and `ask.py`. **Not an A/B twin of `gpu-vllm-mi300x-31b`**: different runtime, undisclosed hardware, shared with every other Token Lab user (a per-model limit of 128 requests at once), so its timings include other people's load |
| `~/gemma4-dev/lambda-vllm-g6-2b-q4w4a16emb4` | **AWS Lambda Managed Instances** (slot 1 `lambda`) | vLLM 0.33.0, AWS's Lambda vLLM base image | g6 (NVIDIA L4, Ada; `g6.2xlarge` the only allowed type) | `gemma-4-E2B-it-qat-q4_0-w4a16-ct-text-emb4` | `q4w4a16emb4` — added 2026-11-18. **Slot 1 is the only slot that differs from `gpu-vllm-g6-2b-q4w4a16emb4`**: same checkpoint and revision, same vLLM version, same instance type. Lambda provisions the instance, not `ec2 run-instances`, which is what earns the slot. No MCP server: `tpu.env`, `lmi.py`, `image/Dockerfile` |
| `~/gemma4-dev/gemini-api-google-flashlite35` | **Gemini API** (hosted, slot 1 `gemini`) | not disclosed (slot 2 `api`) | not disclosed (slot 3 `google`) | `gemini-3.5-flash-lite` | — — added 2026-11-13, a closed Gemini model as a comparison sibling for the Gemma rigs. No MCP server, nothing to provision: `tpu.env` and the key in `~/gemini.key`. Shares a key and quota with the other four `gemini-api-google-*` rigs |
| `~/gemma4-dev/gemini-api-google-flash38` | **Gemini API** (hosted, slot 1 `gemini`) | not disclosed (slot 2 `api`) | not disclosed (slot 3 `google`) | `gemini-3.8-flash` | — — added 2026-11-13, a closed Gemini model as a comparison sibling for the Gemma rigs. No MCP server, nothing to provision: `tpu.env` and the key in `~/gemini.key`. Shares a key and quota with the other four `gemini-api-google-*` rigs |
| `~/gemma4-dev/gemini-api-google-hydrogen4` | **Gemini API** (hosted, slot 1 `gemini`) | not disclosed (slot 2 `api`) | not disclosed (slot 3 `google`) | `gemini-4-hydrogen` | — — added 2026-11-13, a closed Gemini model as a comparison sibling for the Gemma rigs. No MCP server, nothing to provision: `tpu.env` and the key in `~/gemini.key`. Shares a key and quota with the other four `gemini-api-google-*` rigs |
| `~/gemma4-dev/gemini-api-google-carbon4` | **Gemini API** (hosted, slot 1 `gemini`) | not disclosed (slot 2 `api`) | not disclosed (slot 3 `google`) | `gemini-4-carbon` | — — added 2026-11-13, a closed Gemini model as a comparison sibling for the Gemma rigs. No MCP server, nothing to provision: `tpu.env` and the key in `~/gemini.key`. Shares a key and quota with the other four `gemini-api-google-*` rigs |
| `~/gemma4-dev/gemini-api-google-argon4` | **Gemini API** (hosted, slot 1 `gemini`) | not disclosed (slot 2 `api`) | not disclosed (slot 3 `google`) | `gemini-4-argon` | — — added 2026-11-13, a closed Gemini model as a comparison sibling for the Gemma rigs. No MCP server, nothing to provision: `tpu.env` and the key in `~/gemini.key`. Shares a key and quota with the other four `gemini-api-google-*` rigs |
| `~/gemma4-dev/gemini-api-google-neon4` | **Gemini API** (hosted, slot 1 `gemini`) | not disclosed (slot 2 `api`) | not disclosed (slot 3 `google`) | `gemini-4-neon` | — — added 2026-11-19 (model announced 2026-11-18, paid tier only), a closed Gemini model as a comparison sibling for the Gemma rigs. No MCP server, nothing to provision: `tpu.env` and the key in `~/gemini.key`. Shares a key and quota with the other `gemini-api-google-*` rigs |
| `~/gemma4-dev/gemini-api-google-helium4` | **Gemini API** (hosted, slot 1 `gemini`) | not disclosed (slot 2 `api`) | not disclosed (slot 3 `google`) | `gemini-4-helium` | — — added 2026-12-18, a closed Gemini model as a comparison sibling for the Gemma rigs; $1.50 / $7.50 per 1M tokens. No MCP server, nothing to provision: `tpu.env` and the key in `~/gemini.key`. Shares a key and quota with the other `gemini-api-google-*` rigs |
| `~/gemma4-dev/gemini-api-google-26b` | **Gemini API** (hosted, slot 1 `gemini`) | not disclosed (slot 2 `api`) | not disclosed (slot 3 `google`) | `gemma-4-26b-a4b-it` | — — added 2026-11-14 so Gemma 4 runs through the same endpoint and settings as the five Gemini rigs. Free tier only. **Not an A/B twin of any self-hosted 26b rig**: Google does not say what serves it |
| `~/gemma4-dev/gemini-api-google-31b` | **Gemini API** (hosted, slot 1 `gemini`) | not disclosed (slot 2 `api`) | not disclosed (slot 3 `google`) | `gemma-4-31b-it` | — — added 2026-11-14 so Gemma 4 runs through the same endpoint and settings as the five Gemini rigs. Free tier only. **Not an A/B twin of any self-hosted 31b rig**: Google does not say what serves it |
| `~/gemma4-dev/tpu-jax-inf2-2b` | Inferentia (slot `tpu`) | pure JAX (`jax-neuronx`) | inf2 | `gemma-4-E2B-it` | — — added 2026-08-28. Slot 3 is unaffected by the EC2 rule: `inf2` is both the part name and the instance family, so both readings agree |
| `~/gemma4-dev/tpu-pytorch-trn1-2b` | Trainium (slot `tpu`) | PyTorch (`torch_neuronx`-traced image) | trn1 | `gemma-4-E2B-it` | — — added 2026-10-05, forked from `tpu-pytorch-inf2-2b`, **the first `trn1` value in slot 3**, which this file reserved for it ("Later parts take `inf3`, `trn1`"). Slot 1 stays `tpu` under the Inferentia rule: Neuron is the control plane for both parts. **Slot 3 is the only slot that differs from `tpu-pytorch-inf2-2b`**, and the pair serves the same image: the inf2-compiled `xbill9/gemma4-optb:slim` loads and serves on trn1 unchanged, because both chips carry two NeuronCore-v2 cores and 32 GiB. `trn1` is both the part and the instance family, so the EC2 rule and the part rule agree, as for `inf2` |
| `~/gemma4-dev/tpu-pytorch-trn1-2b-fp8` | Trainium (slot `tpu`) | PyTorch (`torch_neuronx`, native engine by hand) | trn1 | `xbill9/gemma-4-E2B-it-qat-q4_0-fp8-text` | `fp8` — added 2026-10-05, forked from `tpu-pytorch-trn1-2b` with the engine payload of `tpu-pytorch-inf2-2b-fp8`. **Slot 5 is the only slot that differs from `tpu-pytorch-trn1-2b`, and slot 3 the only one that differs from `tpu-pytorch-inf2-2b-fp8`.** No tool deploys the checkpoint: the tools launch the dense E2B image, and the checkpoint runs through `torch_generate.py` by hand. Nothing measured |
| `~/gemma4-dev/tpu-pytorch-trn1-2b-q4w4a16` | Trainium (slot `tpu`) | PyTorch (`torch_neuronx`, native engine by hand) | trn1 | `xbill9/gemma-4-E2B-it-qat-q4_0-w4a16-ct-text` | `q4w4a16` — added 2026-10-05, forked from `tpu-pytorch-trn1-2b` with the engine payload of `tpu-pytorch-inf2-2b-q4w4a16`. **Slot 5 is the only slot that differs from `tpu-pytorch-trn1-2b`, and slot 3 the only one that differs from `tpu-pytorch-inf2-2b-q4w4a16`.** No tool deploys the checkpoint: the tools launch the dense E2B image, and the checkpoint runs through `torch_generate.py` by hand. Nothing measured |
| `~/gemma4-dev/tpu-pytorch-trn1-2b-q4w4a16emb4` | Trainium (slot `tpu`) | PyTorch (`torch_neuronx`, native engine by hand) | trn1 | `xbill9/gemma-4-E2B-it-qat-q4_0-w4a16-ct-text-emb4` | `q4w4a16emb4` — added 2026-10-05, forked from `tpu-pytorch-trn1-2b` with the engine payload of `tpu-pytorch-inf2-2b-q4w4a16emb4`. **Slot 5 is the only slot that differs from `tpu-pytorch-trn1-2b`, and slot 3 the only one that differs from `tpu-pytorch-inf2-2b-q4w4a16emb4`.** No tool deploys the checkpoint: the tools launch the dense E2B image, and the checkpoint runs through `torch_generate.py` by hand. Nothing measured |
| `~/gemma4-dev/tpu-pytorch-trn1-2b-w8a8` | Trainium (slot `tpu`) | PyTorch (`torch_neuronx`, native engine by hand) | trn1 | `xbill9/gemma-4-E2B-it-qat-w8a8-int8` | `w8a8` — added 2026-10-05, forked from `tpu-pytorch-trn1-2b` with the engine payload of `tpu-pytorch-inf2-2b-w8a8`. **Slot 5 is the only slot that differs from `tpu-pytorch-trn1-2b`, and slot 3 the only one that differs from `tpu-pytorch-inf2-2b-w8a8`.** No tool deploys the checkpoint: the tools launch the dense E2B image, and the checkpoint runs through `torch_generate.py` by hand. Nothing measured |
| `~/gemma4-dev/tpu-vllm-trn1-2b` | Trainium (slot `tpu`) | vLLM-Neuron DLC in Docker (`0.16.0-neuronx-py312-sdk2.31.1`) | trn1 | `google/gemma-4-E2B-it` | — — added 2026-10-05, forked from `tpu-pytorch-trn1-2b`. **Slot 2 is the only slot that differs from it.** The 0.16 line is the newest vLLM-Neuron that still covers Trn1; no release has a Gemma-4 model class, and the same DLC served gibberish on inf2. Smoke-tested 2026-10-05: the server exits during configuration (Transformers 4.57.6 has no `gemma4` type; vLLM 0.16 stops at Gemma 3n) |
| `~/gemma4-dev/local-llamacpp-1650ti-2b-q4_0` | **Local workstation** — no control plane, nothing provisioned | `llama-server`, driven directly | 1650ti (TU117, sm_75, 4096 MiB) | `gemma-4-E2B-it-qat-q4_0-gguf` | `q4_0` — added 2026-09-03, **the first `local` rig**, and the slot-1 value was added for it. Not a fork of anything. **Slot 3 is `1650ti` and deliberately not `turing75`**: sm_75 is shared with the T4-based `g4dn`/`g5g` rigs, but the T4 is TU104 and has tensor cores while TU116/TU117 has none, so the architecture would assert an equivalence that does not hold — and it would drop the 4096 MiB figure, which is the binding constraint on a `local` rig where capacity is a ceiling rather than a quota conversation. **Slot 5 is the weakest claim in this table**: the artifact is 67.7% Q6_K and only 31.4% Q4_0, so `q4_0` is what `MODEL_NAME` calls the export, not a description of the tensors. **Slots 1 and 3 are the only slots that differ from `gpu-llamacpp-g5g-2b-q4_0`**, which serves the same artifact through the same runtime — so the pair is a local-vs-cloud A/B on identical weights, and the two rigs currently *disagree* on whether `per_layer_token_embd` occupies VRAM — **settled 2026-09-03 in this rig's favour by measurement**, and the sibling corrected. **First light 2026-09-03**, and a full sweep the same day: 73.75 tok/s single-stream decode, 1618 MiB of 4096, and end-to-end serving throughput capped at ~45-48 tok/s because prefill does not batch |
| `~/gemma4-dev/local-llamacpp-1650ti-4b-q4_0` | **Local workstation** — no control plane, nothing provisioned | `llama-server`, driven directly | 1650ti (TU117, sm_75, 4096 MiB) | `xbill9/gemma-4-E4B-it-qat-q4_0-exact-gguf` (exact Q4_0 rebuild of Google's E4B GGUF, SHA-256 `5462cc10…`) | `q4_0` — forked 2026-09-30 from `local-llamacpp-1650ti-2b-q4_0` as its E4B parallel; **slot 4 is the only slot that differs**. Slot 4 is `4b` for E4B (4.5B effective, 8.0B total), per the table above. **Slot 5 is a clean claim here**, unlike the E2B row: every weight matrix is Q4_0 (4.198 GB of Q4_0, 2 MB of F32 norms). **First light 2026-09-30**: 2848 MiB of 4096, tg128 ~39.8 tok/s, 1.06x Google's E4B file on decode. Shares port 8080 and the card with the E2B rig and does not fit beside it |
| `~/gemma4-dev/local-llamacpp-1650ti-12b-q4_0` | **Local workstation** — no control plane, nothing provisioned | `llama-server`, driven directly, CUDA build at `7182ef71e` | 1650ti (TU117, sm_75, 4096 MiB) | `xbill9/gemma-4-12B-it-qat-q4_0-exact-gguf` (SHA-256 `038337ee…`) | `q4_0` — forked 2026-10-21 from `local-llamacpp-3050oem-12b-q4_0`; **slot 3 is the only slot that differs**, same GGUF, drafter and llama.cpp commit, on a different host (laptop i7-10750H). Every weight matrix Q4_0. The 6.24 GiB of weights do not fit the card: 20 of 48 layers on it, the rest on the CPU (`N_GPU_LAYERS` in `tpu.env`). First light 2026-10-21: 7–10 tok/s with the exact Q4_0 12B drafter at 3 tokens, prompt reading about 60 tok/s, 32,768 context, 3,625 MiB. Too slow for interactive chat. Shares port 8080 and the card with the E2B and E4B rigs |
| `~/gemma4-dev/local-ollama-1650ti-2b-q4_0` | **Local workstation** — no control plane, nothing provisioned | Ollama daemon (links `libllama.so`) | 1650ti (TU117, sm_75, 4096 MiB) | `gemma4:e2b-it-qat` | `q4_0` — added 2026-09-04, the **second `local` rig**, forked from `local-llamacpp-1650ti-2b-q4_0`. **Slot 2 is the only slot that differs from it**, which makes the pair the sharpest `llamacpp`-vs-`ollama` test in the tree: same card, same weights, same engine, so everything measurable is a choice the daemon makes. **Slot 4 is `2b` even though `ollama show` says `4.6B`** — the model slot names the checkpoint (E2B), not the daemon's parameter count, exactly as in every other E2B rig. **Slot 5 is a claim about what Ollama says it packaged**, not about a file this rig can hash: the tag is Google's QAT GGUF re-containered with the embedded chat template stripped (3,349,514,112 B against Google's 3,349,516,256, different digest), confirmed here on x86_64 against `gpu-ollama-g5g-2b-q4_0`'s arm64 reading. **First light and two sweeps 2026-09-04**: end-to-end throughput ties the llama.cpp sibling within 1% in all ten context cells and decode is ~3% behind once corrected for chunk batching. The stock tag holds **2762 MiB of 4096 against the sibling's 1618**, because the daemon loads the 986 MB vision/audio projector unconditionally and `ollama ps` does not count it — so `MODEL_NAME` is `gemma4:e2b-it-qat-text`, the same blob with that layer dropped, at **1612 MiB**. **Slot 5 survives the change**: it is still Ollama's own re-containered artifact by digest, minus a layer, not Google's file substituted in. The projector also carried a **2048-token minimum per slot that applies to multimodal models only**, which is what stopped the stock tag holding 32 slots on this card; projector-free it reaches the sibling's exact geometry and the two agree within 4% through c=8 |
| `~/gemma4-dev/local-pytorch-1650ti-2b-q4w4a16` | **Local workstation** — no control plane, nothing provisioned | PyTorch / `transformers`, CUDA, with its own Triton int4 kernel | 1650ti (TU117, sm_75, 4096 MiB) | `xbill9/gemma-4-E2B-it-qat-q4_0-w4a16-ct-text` | `q4w4a16` — added 2026-10-23, **the first `local` PyTorch rig**. Slot 2 is `pytorch` per the runtime table (CUDA on GPU). Slot 5 is `q4w4a16` under slot 5's fifth rule: all 1,876,819,968 int4 codes equal Google's QAT grid (`benchmarks/runs/2026-10-23-first-light-1650ti/qat_check2.jsonl`). An experiment so far: no `server.py`, MCP server or skill. **First light 2026-10-23**: 18.1 tok/s, greedy reply token-identical to bf16, fp16 compute because Inductor skips bf16 on sm_75; the same day 89.8–90.6 tok/s decode at 2,793 MiB with the vocabulary tables int4 from `-text-emb4`, 1.10x llama.cpp on the same card. Shares the card with the `local-llamacpp-1650ti-*` and `local-ollama-1650ti-2b-q4_0` rigs |
| `~/gemma4-dev/local-pytorch-1650ti-4b-q4w4a16` | **Local workstation** — no control plane, nothing provisioned | PyTorch / `transformers`, CUDA, with its own Triton int4 kernel | 1650ti (TU117, sm_75, 4096 MiB) | `xbill9/gemma-4-E4B-it-qat-q4_0-w4a16-ct-text` | `q4w4a16` — added 2026-10-31, the E4B sister of `local-pytorch-1650ti-2b-q4w4a16`, slots as there. |
| `~/gemma4-dev/gpu-pytorch-g6-2b-q4w4a16` | **EC2 G6** (x86_64 host) | PyTorch / `transformers`, CUDA, the int4 engine of `local-pytorch-1650ti-2b-q4w4a16` | g6 (NVIDIA L4, Ada, sm_89) | `xbill9/gemma-4-E2B-it-qat-q4_0-w4a16-ct-text` | `q4w4a16` — added 2026-10-26: the 1650 Ti engine files byte-for-byte as the payload, with `gpu-pytorch-g6-2b`'s provisioning. Slot 3 is the EC2 instance family per the EC2 rule. First light 2026-10-26: 141.35 tok/s decode at short context, 51.41 at 131k |
| `~/gemma4-dev/local-pytorch-3050oem-2b-q4w4a16` | **Local workstation** — no control plane, nothing provisioned | PyTorch / `transformers`, CUDA, the int4 engine of `gpu-pytorch-g6-2b-q4w4a16` | 3050oem (GA106, Ampere, sm_86) | `xbill9/gemma-4-E2B-it-qat-q4_0-w4a16-ct-text` | `q4w4a16` — added 2026-10-31. First light: 127.03 tok/s decode at short context, 42.22 at 131k |
| `~/gemma4-dev/local-pytorch-3050oem-12b-q4w4a16` | **Local workstation** — no control plane, nothing provisioned | PyTorch / `transformers`, CUDA, the int4 engine widened to the 12B | 3050oem (GA106, Ampere, sm_86) | `xbill9/gemma-4-12B-it-qat-q4_0-w4a16-ct-text` | `q4w4a16` — added 2026-10-31. Does not serve: 27.5 tok/s decode, runs out of memory on a 4,096-token prompt and after 46 BFCL prompts at 4k cache |
| `~/gemma4-dev/gpu-llamacpp-g6-2b-q4_0` | **EC2 G6** (x86_64 host), instance from `gpu-pytorch-g6-2b-q4w4a16` | llama.cpp `77c4540ce`, CUDA 13.1 | g6 (NVIDIA L4, Ada, sm_89) | `xbill9/gemma-4-E2B-it-qat-q4_0-exact-gguf` | `q4_0` — added 2026-10-26, no MCP server: `tpu.env`, a Makefile run on the instance, measurements. The exact Q4_0 QAT drafter: 1.63x at 3 drafted tokens (1.58x at 2), against 1.40x on the 3050 and 1.18x on the 1650 Ti at the same acceptance |
| `~/gemma4-dev/gpu-llamacpp-g6-4b-q4_0` | **EC2 G6** (x86_64 host), instance from `gpu-pytorch-g6-2b-q4w4a16` | llama.cpp `77c4540ce`, CUDA 13.1 | g6 (NVIDIA L4, Ada, sm_89) | `xbill9/gemma-4-E4B-it-qat-q4_0-exact-gguf` | `q4_0` — added 2026-10-26, the E4B sister of `gpu-llamacpp-g6-2b-q4_0` on the same instance, no MCP server. The exact Q4_0 QAT drafter: 1.75x at 3 drafted tokens (1.65x at 2), against 1.72x on the 3050 and 1.49x on the 1650 Ti at the same acceptance |
| `~/gemma4-dev/gpu-vllm-g6-2b-q4w4a16emb4` | **EC2 G6** (x86_64 host), instance from `gpu-pytorch-g6-2b-q4w4a16` | vLLM 0.33.0, system python3 | g6 (NVIDIA L4, Ada, sm_89) | `xbill9/gemma-4-E2B-it-qat-q4_0-w4a16-ct-text-emb4` | `q4w4a16emb4` — added 2026-11-05, forked from `local-vllm-3050oem-2b-q4w4a16emb4` for the G6 serving-engine flight (slots 1 and 3 differ), no MCP server. Holds the flight driver (`flight/`). Nothing measured |
| `~/gemma4-dev/gpu-sglang-g6-2b-q4w4a16emb4` | **EC2 G6** (x86_64 host), instance from `gpu-pytorch-g6-2b-q4w4a16` | `sglang` 0.5.23 (cp313 wheel on python 3.14, two patches) | g6 (NVIDIA L4, Ada, sm_89) | the same checkpoint and revision as `gpu-vllm-g6-2b-q4w4a16emb4` | `q4w4a16emb4` — added 2026-11-05, forked from `local-sglang-3050oem-2b-q4w4a16emb4`, no MCP server. Nothing measured |
| `~/gemma4-dev/tpu-sglangjax-v5e1-2b` | Cloud TPU API, flex-start queued resource | `sglangjax` (sglang-jax `b3e3e16b2` + `patches/gemma4-e2b.diff`) | v5e1 (`v5litepod-1`) | `google/gemma-4-E2B-it` | — — added 2026-11-08, flight forked from `tpu-vllm-v5e1-2b-q4w4a16emb4/flight`, no MCP server. Reference bf16 weights, so no encoding slot |
| `~/gemma4-dev/gpu-mistralrs-g6-2b-q4_0` | **EC2 G6** (x86_64 host), instance from `gpu-pytorch-g6-2b-q4w4a16` | `mistralrs serve` (mistral.rs v0.9.5, CUDA + flash-attn, sm_89) | g6 (NVIDIA L4, Ada, sm_89) | `xbill9/gemma-4-E2B-it-qat-q4_0-exact-gguf` — the same file as `gpu-llamacpp-g6-2b-q4_0` | `q4_0` — added 2026-11-05, forked from `local-mistralrs-3050oem-2b-q4_0`, no MCP server. Nothing measured |
| `~/gemma4-dev/gpu-litertlm-g6-2b-int248` | **EC2 G6** (x86_64 host), instance from `gpu-pytorch-g6-2b-q4w4a16` | `litert-lm serve` 0.19.0 (WebGPU on Vulkan) | g6 (NVIDIA L4, Ada, sm_89) | `litert-community/gemma-4-E2B-it-litert-lm` `gemma-4-E2B-it.litertlm` | `int248` — added 2026-11-05, forked from `local-litertlm-3050oem-2b-int248`, no MCP server. Nothing measured |
| `~/gemma4-dev/gpu-litertlm-g6-2b-q4w4a16emb4` | **EC2 G6** (x86_64 host), instance from `gpu-pytorch-g6-2b-q4w4a16` | `litert-lm serve` 0.19.0 (WebGPU on Vulkan) | g6 (NVIDIA L4, Ada, sm_89) | the `.litertlm` built by `local-litertlm-3050oem-2b-q4w4a16emb4`, copied through S3 by hash | `q4w4a16emb4` — added 2026-11-05, the sister of `gpu-litertlm-g6-2b-int248`, slot 5 the only slot that differs. Nothing measured |
| `~/gemma4-dev/local-llamacpp-cpu-2b-q4_0` | **Local workstation** — no control plane, nothing provisioned | `llama-server`, driven directly, `GGML_CUDA=OFF` build | **`cpu`** — no accelerator (i7-10750H, 6C/12T, AVX2 — no AVX-VNNI, no AVX-512) | `gemma-4-E2B-it-qat-q4_0-gguf` | `q4_0` — retargeted 2026-09-15. **Until that date the directory was a byte-identical copy of `local-llamacpp-1650ti-2b-q4_0`**, `-ngl 99` and `nvidia-smi` included. **Slot 3 is the only slot that differs from that sibling**, so the pair is a CPU-vs-GPU A/B on identical weights through the identical runtime — but only once both are measured on the same host, and the 1650 Ti is not on the machine this rig was retargeted on. CPU only is **enforced rather than configured**: `-ngl 0` and an empty `CUDA_VISIBLE_DEVICES` are hardcoded and the serve tool refuses a GPU build. Serving as of 2026-09-16 and rebuilt on `f95b0d9` 2026-09-22. **The host CPU in this row was wrong until 2026-09-22** — it read i7-1360P with a hybrid 4P+8E topology; the machine is a homogeneous 6-core i7-10750H (Lenovo Yoga 9 15IMH5), and the 1650 Ti **is** on it, so the A/B pair is on one host. The 18-cell thread/affinity sweep was interpreted through the wrong die and is quarantined; `KV_CACHE_TYPE` and `FLASH_ATTENTION` remain UNMEASURED |
| `~/gemma4-dev/local-llamacpp-cpu-4b-q4_0` | **Local workstation** — no control plane, nothing provisioned | `llama-server`, driven directly, `GGML_CUDA=OFF` build | **`cpu`** — no accelerator | `xbill9/gemma-4-E4B-it-qat-q4_0-exact-gguf` | `q4_0` — forked 2026-09-30 from `local-llamacpp-cpu-2b-q4_0` as the CPU arm of the E4B pair; **slot 4 is the only slot that differs**, and against its GPU twin `local-llamacpp-1650ti-4b-q4_0` only slot 3 differs, exactly as for the E2B pair |
| `~/gemma4-dev/local-llamacpp-i71360p-2b-q4_0` | **Local workstation** — no control plane, nothing provisioned | `llama-server`, driven directly, CPU-only build at `fc07d781e` | **`i71360p`** — i7-1360P (4 P + 8 E cores, AVX2 + AVX-VNNI), Lenovo Yoga 9 14IRP8, no discrete GPU | `xbill9/gemma-4-E2B-it-qat-q4_0-exact-gguf` | `q4_0` — added 2026-09-29, **the first rig under the local-CPU-part rule in slot 3**; code forked from `local-llamacpp-cpu-2b-q4_0`, host facts and measurements its own. **Slot 5 is the strongest `q4_0` claim in this table**: every weight matrix is Q4_0 (all of the file but 1.1 MB of F32 norms), embeddings included, where Google's GGUF is 67.7% Q6_K. `MODEL_NAME` is not a Google release — the exact rebuild of Google's GGUF on the trained grid step — and slot 5 names the encoding, not who produced it. Not an A/B twin of `local-llamacpp-cpu-2b-q4_0`: slot 3 and the weights both differ |
| `~/gemma4-dev/local-llamacpp-i71360p-4b-q4_0` | **Local workstation** — no control plane, nothing provisioned | `llama-server`, driven directly, CPU-only build at `fc07d781e` (the E2B rig's worktree) | **`i71360p`** — same host as `local-llamacpp-i71360p-2b-q4_0` | `xbill9/gemma-4-E4B-it-qat-q4_0-exact-gguf` | `q4_0` — forked 2026-09-30 from `local-llamacpp-i71360p-2b-q4_0`; **slot 4 is the only slot that differs**. Every weight matrix Q4_0, embeddings included. Not an A/B twin of `local-llamacpp-cpu-4b-q4_0`: slot 3 names a different machine |
| `~/gemma4-dev/local-llamacpp-sdm850-2b-q4_0` | **Local workstation** — no control plane, nothing provisioned | `llama-server`, driven directly, CPU-only build at `23b0202a1` | **`sdm850`** — Qualcomm Snapdragon 850 (4 Kryo 385 Gold + 4 Silver, NEON, **no dot product**), Lenovo Yoga C630, aarch64, fanless, 7.3 GiB | `xbill9/gemma-4-E2B-it-qat-q4_0-exact-gguf` | `q4_0` — added 2026-10-11, **the first aarch64 `local` rig**; code forked from `local-llamacpp-cpu-2b-q4_0`, host facts and measurements its own. Slot 3 follows the local-CPU-part rule: the vendor part number, lowercase. **The device tree says `qcom,sdm845`** because mainline Linux describes the 850 with the 845's tree (the 850 is a higher-binned 845); the part Lenovo ships is the 850, so do not rename from that string. **First light 2026-10-11**: tg128 5.00 tok/s on the 4 Gold cores, 2.18 on all 8 (Silver stragglers), pp512 9.22 on all 8 |
| `~/gemma4-dev/local-llamacpp-sdm850-2b-q4_0-lazy64` | **Local workstation** — no control plane, nothing provisioned | `llama-server`, driven directly, the parent's CPU-only build at `23b0202a1` | **`sdm850`** — the same Yoga C630 as `local-llamacpp-sdm850-2b-q4_0` | `xbill9/gemma-4-E2B-it-lazy-capped64-q4_0-gguf` @ `5cec90f` (SHA-256 `750e7783…`) | `q4_0` + fine-tune `lazy64` — added 2026-12-07, forked from `local-llamacpp-sdm850-2b-q4_0`, **the first fine-tuned rig** (see "Fine-tunes"). Same binary and flags, only the weights differ; `PORT=8081` so both can be up. **First light 2026-12-07**: tg128 5.11 tok/s on 4 Gold, pp512 9.40 on all 8 — the base weights' speed (5.00 / 9.22) |
| `~/gemma4-dev/local-llamacpp-sc7180p-2b-q4_0` | **Local workstation** — no control plane, nothing provisioned | `llama-server`, driven directly, CPU-only build at `f2cc7282c` | **`sc7180p`** — Qualcomm Snapdragon 7c Gen 2 (2 Kryo 468 Gold + 6 Silver, NEON, **dot product**), Samsung Galaxy Book Go, aarch64, fanless, 3.4 GiB | `xbill9/gemma-4-E2B-it-qat-q4_0-exact-gguf` | `q4_0` — added 2026-10-11, forked from `local-llamacpp-sdm850-2b-q4_0`; **slot 3 is the only slot that differs**, so the pair is a with-vs-without dot product comparison on identical weights (different commits and RAM, so not a controlled A/B). Slot 3 follows the local-CPU-part rule: the vendor part number, lowercase. **The device tree says `qcom,sc7180`** because mainline Linux describes the 7c Gen 1 (SC7180) and Gen 2 (SC7180P) with one tree; the part Samsung ships is the Gen 2, so do not rename from that string. **First light 2026-10-11**: tg128 8.33 tok/s on the 2 Gold cores, 5.17 on all 8, pp512 46.68 on all 8; the dotprod Q4_0 repack holds 1.44 GB `RssAnon` and every cell swapped |
| `~/gemma4-dev/local-pytorch-sc7180p-2b-q4w4a16emb4` | **Local workstation** — no control plane, nothing provisioned | PyTorch / `transformers` on the CPU, `aten._weight_int4pack_mm_for_cpu` for every linear (Debian python3-torch 2.14.1) | **`sc7180p`** — the same Galaxy Book Go as `local-llamacpp-sc7180p-2b-q4_0` | `xbill9/gemma-4-E2B-it-qat-q4_0-w4a16-ct-text-emb4` | `q4w4a16emb4` — added 2026-12-06, the sister of `local-llamacpp-sc7180p-2b-q4_0`; **slots 2 and 5 differ**, both artifacts on the QAT Q4_0 grid. The first CPU `pytorch` rig. No server, MCP server or skill. First light 2026-12-06: 1.10 tok/s decode, 2.0 tok/s prefill on all 8 cores, 2.2 GiB peak RSS |
| `~/gemma4-dev/local-unsloth-i71360p-2b-q4_0` | **Local workstation** — no control plane, nothing provisioned | Unsloth 2026.12.6 `FastModel` on the CPU (no GPU found: Unsloth's CPU fallback), transformers 5.19.0, torch 2.14.1+cpu, bf16 emulated | **`i71360p`** — the same Yoga 9 14IRP8 as `local-llamacpp-i71360p-2b-q4_0` | `google/gemma-4-E2B-it-qat-q4_0-unquantized` (bf16) | `q4_0` — the bf16 export holds the QAT Q4_0 grid, as in `tpu-vllm-v5e1-2b-q4_0`. Added 2026-12-10, the sister of `local-llamacpp-i71360p-2b-q4_0`; **slot 2 differs**. No server, MCP server or skill |
| `~/gemma4-dev/local-llamacpp-r57530u-2b-q4_0` | **Local workstation** — no control plane, nothing provisioned | `llama-server`, driven directly, Vulkan build at `7182ef71e` (Mesa RADV) | **`r57530u`** — Radeon iGPU of a Ryzen 5 7530U (Barcelo, gfx90c, unified memory, 2 GiB carve-out), Lenovo Yoga 6 13ABR8 | `xbill9/gemma-4-E2B-it-qat-q4_0-exact-gguf` | `q4_0` — added 2026-12-01, **the first integrated-GPU rig** and the first slot-3 value under the iGPU rule. Not a fork; Makefile and bench layout follow `local-llamacpp-3050oem-2b-q4_0`, no MCP server. First light 2026-12-01: tg128 32.37 tok/s and pp512 348 t/s on the iGPU, 1.26x / 3.08x the CPU of the same APU; 1,616 of 2,048 MiB carve-out while serving. GSM8K 0.9014 and BFCL simple 0.9225 without the drafter, the 3050 rig's scores |
| `~/gemma4-dev/local-llamacpp-r57530u-embed2` | **Local workstation** — no control plane, nothing provisioned | `llama-server --embeddings`, driven directly, the same Vulkan build at `7182ef71e` | **`r57530u`** — the same iGPU and machine as the E2B rig above | `google/embeddinggemma-2` | *(none)* — F32 GGUF converted from the bf16 release, exact, so the reference weights. Added 2026-12-01, **the first embedding rig on an iGPU**; no MCP server. Parity 2026-12-01: 1−cos ≤ 2.0e-5 against sentence-transformers fp32 over 16–6,898 tokens, the residual from Vulkan flash attention on long inputs (≤ 5.2e-7 with it off below 2k tokens); about 1.36 GiB of carve-out plus 1.27 GiB GTT while serving |
| `~/gemma4-dev/local-llamacpp-3050oem-embed2` | **Local workstation** — no control plane, nothing provisioned | `llama-server --embeddings`, driven directly, the same CUDA build at `7182ef71e` as the 3050 generator rigs | `3050oem` — the same card as `local-llamacpp-3050oem-2b-q4_0`, which it shares | `google/embeddinggemma-2` | *(none)* — bf16 GGUF of the text encoder, the reference weights. Added 2026-12-01, **the first embedding rig that shares a card with a generator**; no MCP server, port 8081. Parity 2026-12-01: 1−cos ≤ 3.2e-6 against transformers fp32 over 19–1,368 tokens; 1,466 MiB at `-ub 8192`, 602 MiB at `-ub 2048`, 5,291 MiB with E2B as served beside it |
| `~/gemma4-dev/local-llamacpp-i51335u-2b-q4_0` | **Local workstation** — no control plane, nothing provisioned | `llama-server`, driven directly, Vulkan build at `7182ef71e` (Mesa ANV) | **`i51335u`** — Iris Xe iGPU of a Core i5-1335U (RPL-U, unified LPDDR5), Lenovo Yoga 7 14IRL8 | `xbill9/gemma-4-E2B-it-qat-q4_0-exact-gguf` | `q4_0` — added 2026-12-02, the second iGPU rig; sibling of `local-llamacpp-r57530u-2b-q4_0`, **slot 3 is the only slot that differs**. Slot 3 follows the iGPU rule and the `i71360p` spelling. First light 2026-12-02: pp512 359.8 t/s and tg128 20.65 tok/s on the iGPU, 3.66x / 0.79x the CPU of the same chip at `-t 12` |
| `~/gemma4-dev/local-llamacppsycl-i51335u-2b-q4_0` | **Local workstation** — no control plane, nothing provisioned | `llama-server`, driven directly, SYCL build at `7182ef71e` (oneAPI 2026.2.1, Level Zero) | **`i51335u`** — the same Iris Xe iGPU and machine as the Vulkan rig above | `xbill9/gemma-4-E2B-it-qat-q4_0-exact-gguf` | `q4_0` — added 2026-12-02, **slot 2 is the only slot that differs from the Vulkan rig**, and the first `llamacppsycl` value. Same GGUF, commit and worktree. First light 2026-12-02: pp512 216.67 t/s and tg128 14.91 tok/s, 0.60x / 0.72x Vulkan the same day |
| `~/gemma4-dev/local-llamacppopenvino-i51335u-2b-q4_0` | **Local workstation** — no control plane, nothing provisioned | `llama-server`, driven directly, OpenVINO build at `7182ef71e` (OpenVINO 2026.4.1, OpenCL) | **`i51335u`** — the same Iris Xe iGPU and machine as the Vulkan rig above | `xbill9/gemma-4-E2B-it-qat-q4_0-exact-gguf` | `q4_0` — added 2026-12-02, **slot 2 is the only slot that differs from the Vulkan rig**, and the first `llamacppopenvino` value. Needs three memory switches to load on the 5.6 GiB host (`tpu.env`). First light 2026-12-02: pp512 366.52 t/s and tg128 20.78 tok/s, level with Vulkan |
| `~/gemma4-dev/local-llamacpp-i51235u-2b-q4_0` | **Local workstation** — no control plane, nothing provisioned | `llama-server`, driven directly, Vulkan build at `7182ef71e` (Mesa ANV) | **`i51235u`** — Iris Xe iGPU of a Core i5-1235U (ADL-U, unified LPDDR4X-4267), Samsung Galaxy Book2 360 (730QED) | `xbill9/gemma-4-E2B-it-qat-q4_0-exact-gguf` | `q4_0` — added 2026-12-02; the 12th-gen sibling of `local-llamacpp-i51335u-2b-q4_0`, **slot 3 is the only slot that differs**. First light 2026-12-02: pp512 358.3 t/s and tg128 18.60 tok/s on the iGPU, 5.23x / 0.84x the CPU of the same chip at `-t 12` |
| `~/gemma4-dev/local-llamacpp-i51235u-embed2` | **Local workstation** — no control plane, nothing provisioned | `llama-server --embeddings`, Vulkan build at `7182ef71e` (Mesa ANV) | **`i51235u`** — the same Iris Xe iGPU as `local-llamacpp-i51235u-2b-q4_0` | `google/embeddinggemma-2` (F32 GGUF) | `embed2`, no slot 5 — added 2026-12-02, forked from `local-llamacpp-r57530u-embed2`, **slot 3 is the only slot that differs**. Serves with flash attention **off**: on, a 6,898-token input came back wrong (1−cos 0.27) with i915 fence timeouts; off, 1−cos ≤ 4.8e-7, level with the CPU |
| `~/gemma4-dev/local-llamacpp-i51340p-embed2` | **Local workstation** — no control plane, nothing provisioned | `llama-server --embeddings`, Vulkan build at `7182ef71e` (Mesa ANV) | **`i51340p`** — Iris Xe iGPU of a Core i5-1340P (RPL-P, unified LPDDR4X-4267), Samsung Galaxy Book3 360 (730QFG), the machine of `local-llamacpp-i51340p-2b-q4_0` | `google/embeddinggemma-2` (F32 GGUF) | `embed2`, no slot 5 — added 2026-12-06, forked from `local-llamacpp-i51235u-embed2`, **slot 3 is the only slot that differs**. Serves with flash attention **off**: on, a 6,898-token input came back wrong (1−cos 0.27) and corrupted the three texts after it, with i915 fence timeouts; off, 1−cos ≤ 4.8e-7, level with the CPU, holding about 4.3 GiB |
| `~/gemma4-dev/local-llamacpp-3050oem-2b-q4_0` | **Local workstation** — no control plane, nothing provisioned | `llama-server`, driven directly, CUDA build at `77c4540ce` | **`3050oem`** — RTX 3050 OEM (GA106, Ampere, sm_86, 8192 MiB), i7-5820K desktop | `xbill9/gemma-4-E2B-it-qat-q4_0-exact-gguf` | `q4_0` — forked 2026-10-13 from `local-llamacpp-1650ti-2b-q4_0`; **slot 3 is the only slot that differs**. **Slot 3 keeps the `oem` suffix** under the consumer-GPU rule (series digits plus suffix): the OEM part is a different configuration from the retail RTX 3050 8 GB, so bare `3050` would name another card. Not a controlled A/B with the 1650 Ti rig: different host and llama.cpp commit. First light 2026-10-13: tg128 116.14 tok/s, 1510 MiB |
| `~/gemma4-dev/local-llamacpp-3050oem-4b-q4_0` | **Local workstation** — no control plane, nothing provisioned | `llama-server`, driven directly, CUDA build at `77c4540ce` | **`3050oem`** — same card and host as the E2B rig | `xbill9/gemma-4-E4B-it-qat-q4_0-exact-gguf` | `q4_0` — forked 2026-10-13 from `local-llamacpp-3050oem-2b-q4_0`; **slot 4 is the only slot that differs**, and the two were measured on the same binary the same day, so the pair is a controlled E2B/E4B comparison. Every weight matrix Q4_0. First light 2026-10-13: 100.3 tok/s with Google's E4B drafter, 6,662 MiB |
| `~/gemma4-dev/local-llamacpp-3050oem-12b-q4_0` | **Local workstation** — no control plane, nothing provisioned | `llama-server`, driven directly, CUDA build at `7182ef71e` | **`3050oem`** — same card and host as the E2B and E4B rigs | `xbill9/gemma-4-12B-it-qat-q4_0-exact-gguf` | `q4_0` — forked 2026-10-16 from `local-llamacpp-3050oem-4b-q4_0`; **slot 4 is the only slot that differs**, on a newer llama.cpp commit. Every weight matrix Q4_0, `token_embd` included (Q6_K in Google's file). Text only. First light 2026-10-16: 56.4 tok/s with the exact Q4_0 12B drafter, 7,820 MiB at `-c 24576` |
| `~/gemma4-dev/local-llamacpp-3050oem-26b-q4_0` | **Local workstation** — no control plane, nothing provisioned | `llama-server`, driven directly, CUDA build at `7182ef71e` | **`3050oem`** — same card and host as the E2B, E4B and 12B rigs | `google/gemma-4-26B-A4B-it-qat-q4_0-gguf` (Google's file, unmodified) | `q4_0` — forked 2026-10-18 from `local-llamacpp-3050oem-12b-q4_0`; **slot 4 is the only slot that differs**, same binary. Every weight matrix Q4_0 except `token_embd` (Q6_K), the same claim as the E2B rigs serving Google's file. The experts of 21 of 30 layers are served from system RAM (`N_CPU_MOE` in `tpu.env`). First light 2026-10-18: 131,072 context with the exact Q4_0 26B drafter, 7,850 MiB |
| `~/gemma4-dev/local-llamacpp-3050oem-31b-q4_0` | **Local workstation** — no control plane, nothing provisioned | `llama-server`, driven directly, CUDA build at `7182ef71e` | **`3050oem`** — same card and host as the other 3050 rigs | `google/gemma-4-31B-it-qat-q4_0-gguf` (Google's file, unmodified) | `q4_0` — forked 2026-10-18 from `local-llamacpp-3050oem-26b-q4_0`; **slot 4 is the only slot that differs**, same binary. Every weight matrix Q4_0 except `token_embd` (Q6_K). 20 of 60 layers on the card, the rest on the CPU (`N_GPU_LAYERS` in `tpu.env`). First light 2026-10-18: about 4 tok/s with the exact Q4_0 31B drafter, 32,768 context, 7,734 MiB |
| `~/gemma4-dev/local-litertlm-3050oem-2b-int248` | **Local workstation** — no control plane, nothing provisioned | `litert-lm serve` (LiteRT-LM 0.19.0), GPU through WebGPU on Vulkan | **`3050oem`** — same card and host as the other 3050 rigs | `litert-community/gemma-4-E2B-it-litert-lm` `gemma-4-E2B-it.litertlm` (Google's file, SHA-256 `18193810…`) | `int248` — added 2026-11-02, **the first `litertlm` rig**, and slots 2 and 5 gained a value for it. Not a fork. Slot 5 is measured from the file's tensors: int2 for the wide MLPs of the 20 KV-shared layers and the shared embedding/output table, int4 for attention, the first 15 MLPs and the per-layer tables, int8 for the per-layer projections, one scale per row throughout. The same repo's `-gpu.litertlm` is a different encoding (no int2, no drafter) and would be another rig. No MCP server. First light 2026-11-02: 82.6 tok/s generation without the built-in drafter and 1.17x with it on six chat prompts, about 1.4 GB of the card |
| `~/gemma4-dev/local-vllm-3050oem-2b-q4w4a16emb4` | **Local workstation** — no control plane, nothing provisioned | `vllm serve` (vLLM 0.33.0 on the system torch 2.14.1, pin skipped), Marlin int4 | **`3050oem`** — same card and host as the other 3050 rigs | `xbill9/gemma-4-E2B-it-qat-q4_0-w4a16-ct-text-emb4` @ `db715f83` | `q4w4a16emb4` — added 2026-11-03, the first batching engine measured on this card. No MCP server |
| `~/gemma4-dev/local-mistralrs-3050oem-2b-q4_0` | **Local workstation** — no control plane, nothing provisioned | `mistralrs serve` (mistral.rs v0.9.5, built here with CUDA + flash-attn) | **`3050oem`** — same card and host as the other 3050 rigs | `xbill9/gemma-4-E2B-it-qat-q4_0-exact-gguf` — the same file as `local-llamacpp-3050oem-2b-q4_0` | `q4_0` — added 2026-11-03, **the first `mistralrs` rig**. No MCP server |
| `~/gemma4-dev/local-sglang-3050oem-2b-q4w4a16emb4` | **Local workstation** — no control plane, nothing provisioned | `sglang` 0.5.23 HTTP server (cp313 wheel installed on python 3.14, pins skipped) | **`3050oem`** — same card and host as the other 3050 rigs | the same checkpoint and revision as `local-vllm-3050oem-2b-q4w4a16emb4` | `q4w4a16emb4` — added 2026-11-04, **the first `sglang` rig**. No MCP server |
| `~/gemma4-dev/local-vllm-cpu-2b` | **Local workstation** — no control plane, nothing provisioned | vLLM, CPU backend | **`cpu`** — no accelerator | `gemma-4-E2B-it` | — — retargeted 2026-09-04. **Until that date the directory was a verbatim copy of `gpu-jax-g4dn-2b`**: 58 tracked files describing an AWS G4dn with a T4, carrying `jax_engine.py`, `boto3` and a skill named `gpu-jax-g4dn-2b-management` — so three of the four slots were claims nothing in it supported, and the skill name is the destructive kind (`make skill-install` `rm -rf`s its destination). **Slot 3 is `cpu` per the slot-3 rule for a host with no accelerator.** It has served nothing and the budget is **close rather than closed**: the w4a16 checkpoint is 8.32 GB (MEASURED), needing 10.46 GB against ~9.3 GB free on a 16.42 GB machine — short by ~1.2 GB of headroom, not of hardware. Three claims in the first version of the rig were assumptions written as measurements and all three ran pessimistic: there is **no fp32 upcast** on x86 (`CpuPlatform.supported_dtypes` returns bf16 unconditionally), **AVX2 is a first-class build target** in vLLM's CPU cmake, and **w4a16 saves 19% not 75%** because the checkpoint's `ignore` list holds the vision tower and embeddings at bf16. `start_vllm_server` still refuses while over budget — exceeding host RAM is *accepted* and paid for in swap, so an over-budget serve is indistinguishable from a loading one. **The reachable CPU baseline on this machine is `local-jax-cpu-2b`**, whose `PLE_BITS=4` takes the weights to 5.752 GB; vLLM has no equivalent lever |
| `~/gemma4-dev/gpu-vllm-l4-2b-w4a16` | NVIDIA L4 | vLLM | l4 | `gemma-4-E2B-it-qat-w4a16-ct` | `w4a16` — **artifact rig**, see below |
| `~/gemma4-dev/gpu-vllm-l4-4b-w4a16` | NVIDIA L4 | vLLM | l4 | `gemma-4-E4B-it-qat-w4a16-ct` | `w4a16` — **artifact rig**, see below |
| `~/gemma4-dev/gpu-vllm-l4-12b-w4a16` | NVIDIA L4 | vLLM | l4 | `gemma-4-12B-it-qat-w4a16-ct` | `w4a16` — **artifact rig**, see below |
| `~/gemma4-dev/gpu-vllm-l4-26b-w4a16` | NVIDIA L4 | vLLM | l4 | `gemma-4-26B-A4B-it-qat-w4a16-ct` **(no such Hub id — see the rig)** | `w4a16` — **artifact rig**, see below |
| `~/gemma4-dev/gpu-vllm-l4-31b-w4a16` | NVIDIA L4 | vLLM | l4 | `gemma-4-31B-it-qat-w4a16-ct` | `w4a16` — **artifact rig**, see below |
| `~/gemma4-dev/gce-vllm-v6e1-12b` | **Compute Engine instance** (`ct6e-standard-1t`) | vLLM | v6e-1 | `google/gemma-4-12B-it` | — — **artifact rig**, a repack-sweep cell from `jev-tpu-31b`, `jev-tpu`, see below |
| `~/gemma4-dev/gce-vllm-v6e1-12b-q4_0` | **Compute Engine instance** (`ct6e-standard-1t`) | vLLM | v6e-1 | `google/gemma-4-12B-it-qat-q4_0-unquantized` | `q4_0` — **artifact rig**, a repack-sweep cell from `jev-tpu-31b`, see below |
| `~/gemma4-dev/gce-vllm-v6e1-12b-w4a16` | **Compute Engine instance** (`ct6e-standard-1t`) | vLLM | v6e-1 | `google/gemma-4-12B-it-qat-w4a16-ct` | `w4a16` — **artifact rig**, a repack-sweep cell from `jev-tpu-31b`, see below |
| `~/gemma4-dev/gce-vllm-v6e1-26b-fp8rtn` | **Compute Engine instance** (`ct6e-standard-1t`) | vLLM | v6e-1 | `RedHatAI/gemma-4-26B-A4B-it-FP8-dynamic` | `fp8rtn` — **artifact rig**, a repack-sweep cell from `jev-tpu`, see below |
| `~/gemma4-dev/gce-vllm-v6e1-26b-q4w4a16` | **Compute Engine instance** (`ct6e-standard-1t`) | vLLM | v6e-1 | `/work/models/gemma-4-26B-A4B-it-qat-q4_0-w4a16-ct` | `q4w4a16` — **artifact rig**, a repack-sweep cell from `jev-tpu-31b`, see below |
| `~/gemma4-dev/gce-vllm-v6e1-2b-w4a16` | **Compute Engine instance** (`ct6e-standard-1t`) | vLLM | v6e-1 | `google/gemma-4-E2B-it-qat-w4a16-ct` | `w4a16` — **artifact rig**, a repack-sweep cell from `jev-tpu-31b`, see below |
| `~/gemma4-dev/gce-vllm-v6e1-31b-awq` | **Compute Engine instance** (`ct6e-standard-1t`) | vLLM | v6e-1 | `cyankiwi/gemma-4-31B-it-AWQ-4bit` | `awq` — **artifact rig**, a repack-sweep cell from `jev-tpu`, see below. One boot log: the checkpoint did not load on the stock image |
| `~/gemma4-dev/gce-vllm-v6e1-31b-q4w4a16` | **Compute Engine instance** (`ct6e-standard-1t`) | vLLM | v6e-1 | `/work/models/gemma-4-31B-it-qat-q4_0-w4a16-ct` | `q4w4a16` — **artifact rig**, a repack-sweep cell from `jev-tpu-31b`, see below |
| `~/gemma4-dev/gce-vllm-v6e1-31b-w4a16` | **Compute Engine instance** (`ct6e-standard-1t`) | vLLM | v6e-1 | `google/gemma-4-31B-it-qat-w4a16-ct` | `w4a16` — **artifact rig**, a repack-sweep cell from `jev-tpu-31b`, see below |
| `~/gemma4-dev/gce-vllm-v6e1-4b` | **Compute Engine instance** (`ct6e-standard-1t`) | vLLM | v6e-1 | `google/gemma-4-E4B-it` | — — **artifact rig**, a repack-sweep cell from `jev-tpu-31b`, `jev-tpu`, see below |
| `~/gemma4-dev/gce-vllm-v6e1-4b-w4a16` | **Compute Engine instance** (`ct6e-standard-1t`) | vLLM | v6e-1 | `google/gemma-4-E4B-it-qat-w4a16-ct` | `w4a16` — **artifact rig**, a repack-sweep cell from `jev-tpu-31b`, see below |
| `~/gemma4-dev/gce-vllm-v6e4-26b` | **Compute Engine instance** (`ct6e-standard-4t`) | vLLM | v6e-4 | `google/gemma-4-26B-A4B-it` | — — **artifact rig**, a repack-sweep cell from `jev-tpu-31b`, see below |
| `~/gemma4-dev/gce-vllm-v6e4-26b-q4w4a16` | **Compute Engine instance** (`ct6e-standard-4t`) | vLLM | v6e-4 | `/work/models/gemma-4-26B-A4B-it-qat-q4_0-w4a16-ct` | `q4w4a16` — **artifact rig**, a repack-sweep cell from `jev-tpu-31b`, see below |
| `~/gemma4-dev/gpu-vllm-l4-26b-q4w4a16` | NVIDIA L4, host not recorded | vLLM | l4 | `/work/models/gemma-4-26B-A4B-it-qat-q4_0-w4a16-ct` | `q4w4a16` — **artifact rig**, a repack-sweep cell from `jev-tpu-31b`, see below |
| `~/gemma4-dev/tpu-vllm-v5e1-12b-fp8` | TPU Queued Resource | vLLM | v5e-1 | `/work/models/gemma-4-12B-it-qat-q4_0-fp8-text` | `fp8` — **artifact rig**, a repack-sweep cell from `jev-tpu-v5e1`, see below |
| `~/gemma4-dev/tpu-vllm-v5e1-12b-q4w4a16` | TPU Queued Resource | vLLM | v5e-1 | `/work/models/gemma-4-12B-it-qat-q4_0-w4a16-ct` | `q4w4a16` — **artifact rig**, a repack-sweep cell from `jev-tpu-v5e1`, see below |
| `~/gemma4-dev/tpu-vllm-v5e1-12b-q4w4a16emb4` | TPU Queued Resource | vLLM | v5e-1 | `/work/models/gemma-4-12B-it-qat-q4_0-w4a16-ct-text-emb4` | `q4w4a16emb4` — **artifact rig**, a repack-sweep cell from `jev-tpu-v5e1`, see below |
| `~/gemma4-dev/tpu-vllm-v5e1-12b-w4a16` | TPU Queued Resource | vLLM | v5e-1 | `google/gemma-4-12B-it-qat-w4a16-ct` | `w4a16` — **artifact rig**, a repack-sweep cell from `jev-tpu-v5e1`, see below |
| `~/gemma4-dev/tpu-vllm-v5e1-12b-w8a8` | TPU Queued Resource | vLLM | v5e-1 | `/work/models/gemma-4-12B-it-qat-w8a8-int8` | `w8a8` — **artifact rig**, a repack-sweep cell from `jev-tpu-v5e1`, see below |
| `~/gemma4-dev/tpu-vllm-v5e1-12b-w8a8rtn` | TPU Queued Resource | vLLM | v5e-1 | `glenic/gemma-4-12B-it-W8A8-INT8` | `w8a8rtn` — **artifact rig**, a repack-sweep cell from `jev-tpu-v5e1`, see below. Served with its stored `lm_head`, byte-identical to the tied `embed_tokens`, removed (`jev-tpu-v5e1/strip_tied_head.py`); no served value changes |
| `~/gemma4-dev/tpu-vllm-v5e1-26b-q4w4a16` | TPU Queued Resource | vLLM | v5e-1 | `/work/models/gemma-4-26B-A4B-it-qat-q4_0-w4a16-ct` | `q4w4a16` — **artifact rig**, a repack-sweep cell from `jev-tpu-v5e1`, see below |
| `~/gemma4-dev/tpu-vllm-v5e1-26b-q4w4a16emb4` | TPU Queued Resource | vLLM | v5e-1 | `xbill9/gemma-4-26B-A4B-it-qat-q4_0-w4a16-ct-text-emb4` | `q4w4a16emb4` — **artifact rig**, a repack-sweep cell from `jev-tpu-v5e1`, see below |
| `~/gemma4-dev/tpu-vllm-v5e1-2b-fp8` | TPU Queued Resource | vLLM | v5e-1 | `/work/models/gemma-4-E2B-it-qat-q4_0-fp8-text` | `fp8` — **artifact rig**, a repack-sweep cell from `jev-tpu-v5e1`, see below |
| `~/gemma4-dev/tpu-vllm-v5e1-2b-fp8emb4` | TPU Queued Resource | vLLM | v5e-1 | `/work/models/gemma-4-E2B-it-qat-q4_0-fp8-text-emb4` | `fp8emb4` — **artifact rig**, a repack-sweep cell from `jev-tpu-v5e1`, see below |
| `~/gemma4-dev/tpu-vllm-v5e1-2b-q4w4a16` | TPU Queued Resource | vLLM | v5e-1 | `/work/models/gemma-4-E2B-it-qat-q4_0-w4a16-ct` | `q4w4a16` — **artifact rig**, a repack-sweep cell from `jev-tpu-v5e1`, see below |
| `~/gemma4-dev/tpu-vllm-v5e1-2b-q4w4a16ple4` | TPU Queued Resource | vLLM | v5e-1 | `/work/models/gemma-4-E2B-it-qat-q4_0-w4a16-ct-text-ple4` | `q4w4a16ple4` — **artifact rig**, a repack-sweep cell from `jev-tpu-v5e1`, see below |
| `~/gemma4-dev/tpu-vllm-v5e1-2b-w8a8emb4` | TPU Queued Resource | vLLM | v5e-1 | `/work/models/gemma-4-E2B-it-qat-w8a8-int8-emb4` | `w8a8emb4` — **artifact rig**, a repack-sweep cell from `jev-tpu-v5e1`, see below |
| `~/gemma4-dev/tpu-vllm-v5e1-2b-w8a8rtn` | TPU Queued Resource | vLLM | v5e-1 | `glenic/gemma-4-E2B-it-W8A8-INT8` | `w8a8rtn` — **artifact rig**, a repack-sweep cell from `jev-tpu-v5e1`, see below |
| `~/gemma4-dev/tpu-vllm-v5e1-4b-fp8` | TPU Queued Resource | vLLM | v5e-1 | `/work/models/gemma-4-E4B-it-qat-q4_0-fp8-text` | `fp8` — **artifact rig**, a repack-sweep cell from `jev-tpu-v5e1`, see below |
| `~/gemma4-dev/tpu-vllm-v5e1-4b-q4w4a16` | TPU Queued Resource | vLLM | v5e-1 | `/work/models/gemma-4-E4B-it-qat-q4_0-w4a16-ct` | `q4w4a16` — **artifact rig**, a repack-sweep cell from `jev-tpu-v5e1`, see below |
| `~/gemma4-dev/tpu-vllm-v5e1-4b-q4w4a16emb4` | TPU Queued Resource | vLLM | v5e-1 | `/work/models/gemma-4-E4B-it-qat-q4_0-w4a16-ct-text-emb4` | `q4w4a16emb4` — **artifact rig**, a repack-sweep cell from `jev-tpu-v5e1`, see below |
| `~/gemma4-dev/tpu-vllm-v5e1-4b-w4a16` | TPU Queued Resource | vLLM | v5e-1 | `google/gemma-4-E4B-it-qat-w4a16-ct` | `w4a16` — **artifact rig**, a repack-sweep cell from `jev-tpu-v5e1`, see below |
| `~/gemma4-dev/tpu-vllm-v5e1-4b-w8a8` | TPU Queued Resource | vLLM | v5e-1 | `/work/models/gemma-4-E4B-it-qat-w8a8-int8` | `w8a8` — **artifact rig**, a repack-sweep cell from `jev-tpu-v5e1`, see below |
| `~/gemma4-dev/tpu-vllm-v5e1-4b-w8a8emb4` | TPU Queued Resource | vLLM | v5e-1 | `/work/models/gemma-4-E4B-it-qat-w8a8-int8-emb4` | `w8a8emb4` — **artifact rig**, a repack-sweep cell from `jev-tpu-v5e1`, see below |
| `~/gemma4-dev/tpu-vllm-v5e1-4b-w8a8rtn` | TPU Queued Resource | vLLM | v5e-1 | `glenic/gemma-4-E4B-it-W8A8-INT8` | `w8a8rtn` — **artifact rig**, a repack-sweep cell from `jev-tpu-v5e1`, see below. Served with its stored `lm_head`, byte-identical to the tied `embed_tokens`, removed (`jev-tpu-v5e1/strip_tied_head.py`); no served value changes |
| `~/gemma4-dev/tpu-pytorch-v5e1-2b` | TPU | PyTorch / `torch_xla` | v5e-1 | 2B | — |
| `~/gemma4-dev/tpu-pytorch-v5e1-12b` | TPU | PyTorch / `torch_xla` | v5e-1 | `gemma-4-12B-it-qat-w4a16-ct` | **`w4a16` — name stale, see below** |
| `~/torchtpu-dev/tpu-pytorch-v5e1-12b-w4a16` | TPU | PyTorch / TorchTPU | v5e-1 | `gemma-4-12B-it-qat-w4a16-ct` | `w4a16` — the former `xbill9/tpu-pytorch-v5e1` repo, moved into `torchtpu-dev` and renamed 2026-10-21 |
| `~/torchtpu-dev/tpu-pytorch-v5e1-2b` | TPU | PyTorch / TorchTPU | v5e-1 | `gemma-4-E2B-it` | — — forked from `tpu-pytorch-v5e1-12b-w4a16` 2026-10-21; not provisioned. Unlike `~/gemma4-dev/tpu-pytorch-v5e1-2b`, which has no `tpu.env` and whose `server.py` defaults to `gemma-4-31B-it` on `v6e-8`, its `tpu.env` pins E2B on `v5e-1` |
| `~/torchtpu-dev/tpu-pytorch-v5e1-2b-w4a16` | TPU | PyTorch / TorchTPU | v5e-1 | `gemma-4-E2B-it-qat-w4a16-ct` | `w4a16` — forked from `tpu-pytorch-v5e1-12b-w4a16` 2026-10-21; not provisioned |
| `~/torchtpu-dev/tpu-pytorchrust-v5e1-2b-q4w4a16emb4` | TPU | Rust over ATen on TorchTPU (PyO3 extension) | v5e-1 | `xbill9/gemma-4-E2B-it-qat-q4_0-w4a16-ct-text-emb4` | `q4w4a16emb4` — added 2026-11-02, forked from `tpu-pytorch-v5e1-2b-w4a16`, **the first `pytorchrust` rig**, and the slot-2 value was added for it. Slots 2 and 5 differ from that sister. The engine came from Colab notebook 06 (`~/torchtpu-dev/colab/rust/`) and reads the linears from `-ct-text` and the int4 tables from `-ct-text-emb4`. **First served 2026-11-02** on a v5e-1 queued resource in us-west4-a, torch 2.14.1, Python 3.14, rustc nightly: about 12 tokens per second streamed at an 8,192-token context |
| `~/torchtpu-dev/tpu-pytorch-v6e1-12b-w4a16` | TPU | PyTorch / TorchTPU | v6e-1 | `gemma-4-12B-it-qat-w4a16-ct` | `w4a16` — forked from the v5e-1 rig 2026-10-21; not provisioned |
| `~/torchtpu-dev/tpu-pytorch-v5e4-12b-w4a16` | TPU | PyTorch / TorchTPU | v5e-4 | `gemma-4-12B-it-qat-w4a16-ct` | `w4a16` — forked from the v5e-1 rig 2026-10-21; not provisioned. `TENSOR_PARALLEL_SIZE=1`: the static-shape server has no sharding path, so it serves from one of the four chips |
| `~/jax-dev/tpu-jax-v6e1-2b-w4a16` | TPU | JAX | v6e-1 | `gemma-4-E2B-it-qat-w4a16-ct` | `w4a16` — the former `xbill9/tpu-jax`, moved 2026-11-03 |
| `~/jax-dev/tpu-jax-v6e1-2b-q4w4a16` | TPU | JAX | v6e-1 | `xbill9/gemma-4-E2B-it-qat-q4_0-w4a16-ct-text` | `q4w4a16` — added 2026-11-03, forked from `tpu-jax-v6e1-2b-w4a16`; slot 5 is the only slot that differs. Engine unchanged; the first jax-dev rig with a `tpu.env`. Header-checked against the loader, not yet run on a chip. Its `server.py` derives the queued-resource runtime, quota metric and machine type from `ACCELERATOR_TYPE` |
| `~/jax-dev/tpu-jax-v5e1-2b-q4w4a16` | TPU | JAX | v5e-1 | `xbill9/gemma-4-E2B-it-qat-q4_0-w4a16-ct-text` | `q4w4a16` — added 2026-11-03, the v5e-1 sibling of `tpu-jax-v6e1-2b-q4w4a16`; **slot 3 is the only slot that differs**, and the two differ in nothing but `tpu.env` (`ACCELERATOR_TYPE=v5litepod-1`, `us-west4-a`): one shared `server.py`, with the per-family values ported from `tpu-jax-v5e1-2b`. Not yet provisioned |
| `~/jax-dev/tpu-jax-v5e1-2b` | TPU | JAX | v5e-1 | `google/gemma-4-E2B-it` | — — added 2026-11-03, the bf16 baseline for the jax-dev `q4w4a16` rigs: same engine and `server.py` as `tpu-jax-v5e1-2b-q4w4a16`, served dense (`--quant-mode fp16`). **A different rig from `~/gemma4-dev/tpu-jax-v5e1-2b`**, which shares the name under the within-a-tree rule above. Not yet provisioned |
| `~/jax-dev/tpu-jaxrust-v5e1-2b` | TPU | Rust over PJRT: the forward pass in Rust, emitted as StableHLO, run through libtpu's PJRT plugin via a C shim, as a PyO3 module | v5e-1 | `google/gemma-4-E2B-it` | — — added 2026-11-03, slot 2 `jaxrust` with no third-party ML crate (unlike `gce-jaxrust-v6e1-2b`'s `rlx`). Slot 2 is the only slot that differs from `~/jax-dev/tpu-jax-v5e1-2b`. **First served 2026-11-03**: 150.7 tok/s decode against the JAX engine's 131.6 on the same chip, same logits argmax and top 10 (KL 1.3e-6), 7 of 8 128-token completions identical |
| `~/jax-dev/tpu-jax-v5e1-4b-w4a16` | TPU | JAX | v5e-1 | `gemma-4-E4B-it-qat-w4a16-ct` | `w4a16` — the former `xbill9/tpu-jax-4b`, moved 2026-11-03 |
| `~/jax-dev/tpu-jax-v6e1-12b-w4a16` | TPU | JAX | v6e-1 | `gemma-4-12B-it-qat-w4a16-ct` | `w4a16` — the former `xbill9/tpu-jax-12b`: the engine half of the artifact rig of the same name here |
| `~/jax-dev/tpu-jax-v6e1-26b-q4_0` | TPU | JAX | v6e-1 (target) | `gemma-4-26B-A4B-it-qat-q4_0-unquantized` | `q4_0` — the former `xbill9/tpu-jax-26b`: engine half of the artifact rig of the same name here |
| `~/jax-dev/tpu-jax-v6e1-31b-w4a16` | TPU | JAX | v6e-1 | `gemma-4-31B-it-qat-w4a16-ct` | `w4a16` — the former `xbill9/tpu-jax-31b`: engine half of the artifact rig of the same name here |
| `~/jax-dev/tpu-jax-inf2-2b-w4a16` | Inferentia (slot `tpu`) | pure JAX (`jax-neuronx`) | inf2 | `gemma-4-E2B-it-qat-w4a16-ct` | `w4a16` — the former `xbill9/tpu-jax-inf2`; separate from `tpu-jax-inf2-2b` here, which serves bf16 |
| `~/jax-dev/legacy/tpu-jax-v5e1-2b`, `legacy/tpu-jax-v6e1-2b` | TPU | JAX | v5e-1 / v6e-1 | 2B | frozen standalone predecessors of the rigs of the same name here |
| `~/tpu-pytorch-v6e1-2b` | TPU | PyTorch | v6e-1 | 2B | — |
| `~/tpu-pytorch-inf2-2b` | Inferentia (slot `tpu`) | PyTorch | inf2 | 2B | — |

### The one rig whose slot 1 does not follow the rule

`~/gemma4-dev/tpu-jax-v6e1-2b` provisions **only** through Compute Engine — it holds no
queued-resource tools at all — so by the letter of slot 1 it should be `gce-jax-v6e1-2b`, exactly as its
`gce-vllm-v6e1-2b` sibling is. The directory name was kept on 2026-08-18 by an explicit decision, with
the trade-off understood.

This is recorded rather than quietly tolerated, and it is **not a precedent**. The rule stands: a new
Compute-Engine-provisioned TPU rig takes `gce`. Do not cite this row as evidence that `tpu` may name a
Compute Engine rig, and do not "correct" that rig's `server.py` to match its name — the name is the
exception and the code is right. Its own `CLAUDE.md` says the same.

Adding slot 5 makes exactly one existing name stale: **`tpu-pytorch-v5e1-12b` serves 4-bit weights and should
be `tpu-pytorch-v5e1-12b-w4a16`.** It has no full-precision sibling, so nothing is broken today and the
old name is not a counter-example to keep — it is a rename owed. The cost is the full sweep under
[The name is a claim](#the-name-is-a-claim-about-tpuenv): directory, plugin name in both `marketplace.json`
files and its `plugin.json`, MCP server key in `.mcp.json` / `.codex/config.toml` /
`enabledMcpjsonServers`, skill stem under `.claude/skills/` + `skills/` + `dist/`, the `~/.cache/<rig>/` zone
file, and the hardcoded `/home/xbill/tpu-pytorch-v5e1-12b/…` paths in `ports/**/*_test.py`. Do it as its own
commit, not folded into unrelated work.

### Three rigs, one chip: the provisioning A/B

`tpu-vllm-v6e1-2b`, `gce-vllm-v6e1-2b` and `gke-vllm-v6e1-2b` are deliberately identical in slots 2–4 — same
runtime, same v6e-1 chip, same E2B checkpoint — and differ only in slot 1. They exist as a matched set so the
provisioning paths can be compared directly: same model, same hardware, same serving flags, three control
planes. Keep them in step. A change to one that isn't about provisioning (serving flags, `MAX_MODEL_LEN`,
benchmark harness) should land in all three, or the comparison stops being one.

**`gke-vllm-v6e1-2b` was named on 2026-08-25 before it was built, and the code caught up the same day.**
It was forked verbatim from `gce-vllm-v6e1-2b`, so for a few hours slot 1 was a claim about shell scripts
while `server.py` still shelled to `instances create` — the weaker of the two readings this scheme allows.
That gap is closed: the Compute Engine path was removed from the rig, `server.py` provisions
`gcloud container node-pools`, and the create → list → destroy round trip was verified through the MCP
tools. The name is a claim about `server.py` again.

Two things worth keeping from how it went, because both generalise to any future rig fork:

- **A fork inherits its parent's control plane in more places than the obvious one.** Removing it here meant
  `server.py`, the Makefile's `deploy-tpu*` targets, `startup_script_template.sh`, and the test that
  *asserted* the rig was off the old path while only checking one function.
- **The name being ahead of the code is recoverable; the name being wrong about the code is not.** Recording
  the gap in this file while it existed is what made it a task rather than a discrepancy someone would later
  find and "fix" by renaming the directory.

### Artifact rigs — a rig that serves nothing

The three `tpu-jax-v6e1-*` rows above hold **measurements and findings only**: no `server.py`, no MCP
server, no skill, no plugin manifest, no `tpu.env`. They exist so that results measured on hardware
no serving rig covers have a home that names that hardware, instead of being filed under a rig they
did not come from — the mistake `benchmarks/rollup.py` was written to expose.

Two consequences for naming:

- **The name is still a full four-or-five-slot name, and slot 5 still applies.** These rigs have no
  `MODEL_NAME` to be a claim about, so the encoding slot is a claim about the **weights measured**.
  Leaving it off would positively assert the reference build, which is false for all three — hence
  `-w4a16` and `-q4_0` rather than bare `-12b` / `-26b` / `-31b`.
- **None of the derived-name machinery applies**, because there is nothing to derive it for: no
  `.mcp.json` key, no `~/.cache/<rig>/tpu_zones_status.md`, no `make skill-install` destination. The
  one thing that *is* derived is discovery — `benchmarks/rollup.py` globs `*/benchmarks/`, so an
  artifact rig appears in `ROLLUP.md` and gets a generated `INDEX.md` like any other.

Do not scaffold an artifact rig into a full one to make it match its siblings. If a serving rig for
that size is ever built, the name is already correct for it.

Note that `v6e1` in `tpu-jax-v6e1-26b-q4_0` names the **target**, not a measurement — that port was
verified on CPU and has never run on a TPU. The rig's `CLAUDE.md` says so at the top. An artifact
rig's hardware slot is the weaker claim of the two whenever its `REPORT.md` marks its figures as
projections.

### The repack sweeps: one harness, many cells

`jev-tpu` (v6e-1), `jev-tpu-31b` (v6e-1, v6e-4 and one L4 run) and `jev-tpu-v5e1` (v5e-1) are **sweep
harnesses**, not rigs: each serves many checkpoints through one runtime on one chip and scores every one on
the same 3,880-record suite. "jev" names the label-reading method they share, not what they measure. Since
2026-09-30 **each scored arm lives in the rig named for its chip and exact checkpoint**, under
`benchmarks/runs/<date>-<run>-<arm>-<hw-short>/`. The sweep keeps a relative symlink at the arm's old
`results/` path so its scripts and comparison files still resolve, and `benchmarks/sweep-moves.json` maps
every old path to its new one. Runs with no suite (context, speculative decoding, speed, retests, arms that
failed before the suite) are filed the same way, by the checkpoint each file served; the kernel benchmarks
go with the build they were run for. What stays with a sweep: the harness, run-wide logs of runs that span
several cells, the paired comparisons (they cover two cells) and the articles. Most cells are artifact
rigs; six landed in existing serving rigs.

`jev/` is not a sweep. It holds the original L4 evidence review, with mixed-model and diffusion arms, and
was left as it is.

A new sweep run is filed the same way: score it in the harness, then move each arm to its cell.

### Names frozen by published links

GitHub does not redirect a renamed directory, so a directory that published pages link to keeps its name
even when the scheme would change it. Today that is the three sweep harnesses above and `jev/` (dev.to,
Medium, Builder Center, LinkedIn, and the Hugging Face model cards link to them and to
`jev-tpu-31b/repack_q4_0.py`, `w8a8_from_qat.py`, `w8a8_emb4.py`, `text_only.py`), and
`gpu-vllm-t4-2b-w4a16`, whose checkpoint is `q4w4a16emb4` under slot 5's fifth rule but which the Part 3
articles link to. Check `git grep 'github.com/xbill9/gemma4-dev/'` before renaming anything.

### `gpu` is a real platform slot, and the cloud is still not one

The five `gpu-vllm-l4-*` rigs are the first users of platform slot `gpu`. They came from
`~/gemma4-tips` / `~/gemma4-tips-aws` on 2026-08-07 and are artifact rigs on the same terms as the
`tpu-jax-v6e1-*` ones above.

**Cloud Run, GCE and EC2 all reduce to hardware slot `l4`.** That is the rule at the top of this file
working as intended — cloud provider is not a slot, and the old scheme's host slot (`cloudrun`, `ec2`)
has no home in a rig name. The host is recorded in two places that *are* evidence: the run directory
name (`2026-06-15-vllm-grid-ec2-l4`) and the report's own `Endpoint:` line. Resolve disagreements in
favour of the endpoint — one migrated 12B report is labelled "Cloud Run" while its endpoint is a bare
public IP in the AWS tree.

Migrating that tree needed **both** the runtime-slot and the encoding-slot cautions in the legacy table
below, and one more that is specific to it: the source directories duplicated each other's artifacts so
heavily (82 report files, 20 unique) that a directory name there is not evidence of the model it
served. Only reports whose own `Model:` and `Endpoint:` lines agreed were migrated — 10 of the 20.
Filling slot 4 or slot 5 by reading a `~/gemma4-tips` directory name would have produced five rigs
misattributed at once.

### EC2 GPU rigs take the instance family, not the GPU SKU

**Widened from a `g5g`-only carve-out to the general EC2 rule on 2026-08-28**, when
`gpu-jax-g4dn-2b` and `gpu-jax-g6-2b` were added. They were first created as `gpu-jax-t4-2b` and
`gpu-jax-l4-2b` under the SKU reading below, and renamed the same day. **Do not "correct" any of
them back to a SKU.**

The original carve-out covered `gpu-vllm-g5g-2b` (2026-08-12) and `gpu-jax-g5g-2b` (2026-08-18) —
the first `gpu` rigs that were *serving* rigs rather than artifact rigs, and the first whose
hardware was not an L4. The two arguments below were written to justify `g5g` specifically. The
first turned out to be narrow and the second turned out to be general, which is why the rule
widened rather than the exception multiplying.

The default reading would be `t4g`: the GPU is an NVIDIA **T4G**, slot 3 says "GPU SKU, lowercase, no
punctuation," and `g5g` is an instance family — the same category as `ec2` and `cloudrun`, which this
file excludes precisely because they say nothing about the silicon. Two facts beat it:

- **`t4g` is already taken, by CPUs.** AWS ships `t4g.nano`…`t4g.2xlarge`: Graviton2 **burstable CPU**
  instances with no GPU at all. They sit in the same instance-family namespace as `g5g` — AWS's own
  Graviton inventory lists `T4g` and `G5g` side by side. So `t4g` is the one GPU SKU whose spelling
  collides head-on with a well-known GPU-less instance type. **This argument is narrow** — `l4` and
  `a100` have no such problem — and on its own it would justify only `g5g`. The second argument is
  the one that generalizes.
- **`g5g` loses no information, because the family is 1:1 with the silicon.** The usual objection to a
  family name is that it is lossy — `ec2` could be any chip. G5g is the **only** Graviton+GPU family
  AWS has ever shipped, and there is no Graviton3 or Graviton4 GPU instance, so `g5g` names exactly
  one CPU+GPU pairing: Graviton2 + T4G. It is a *more* specific claim than `t4g`, not a vaguer one,
  because it pins the aarch64 host as well.

That second point is what makes the carve-out earn its keep rather than merely be tolerable. **The
host architecture is load-bearing on this rig in a way it is on no other.** The reason nothing here
runs out of the box is that no published CUDA build covers aarch64 *and* SM 7.5 together
(`@HARDWARE.md`). A slot value naming only the GPU would describe the half of the problem that is not
the problem.

Two limits on how far this generalizes:

- **This does not reopen the cloud slot.** Cloud provider is still not a slot, and `ec2`, `cloudrun`
  and `gce` are still not values for slot 3. What earns `g5g` its place is the 1:1 mapping to silicon,
  which no cloud name has.
- **On EC2 it now DOES license the family name, and that is the point.** The family is the unit you
  actually provision, quota and pay for — you request a `g6.xlarge`, never "an L4" — and it pins the
  host architecture, which the SKU does not. `g5g` and `g4dn` are the same Turing-class silicon on
  `aarch64` and `x86_64` respectively; naming both `t4`-something would hide the only difference
  between them, which is the entire reason the pair exists as an A/B. The family also separates
  `g6` from `g6f`, a whole L4 from half of one, which `l4` cannot.
- **A family that stops being 1:1 with its silicon needs revisiting.** If AWS ever ships a second
  Graviton+GPU family, `g5g` loses the property that earned it. Record that here if it happens.

The chip keeps its own name everywhere it is the chip under discussion — `@HARDWARE.md`'s section is
headed T4G, and so is the rig's `tpu.env`. Only the slot is the family. The same holds for the newer
pair: `gpu-jax-g6-2b` talks about the L4 and about Ada throughout its README, and its test class is
`AdaConstraintTests`, because those are claims about the chip rather than about the rig.

**Predates the scheme — not counter-examples:**

| Rig | Missing |
| --- | --- |
| `~/tpu-jax`, `~/tpu-jax-4b`, `-12b`, `-26b`, `-31b`, `-inf2`, `-v5e1-2b`, `-v6e1-2b` | **moved** into `~/jax-dev` under scheme names on 2026-11-03 and archived on GitHub; `~/jax-dev/NAMING.md` maps each one |
| `~/tpu-skill-claude`, `-codex`, `-agy` | not rigs — skill repos |
| `~/tpu-inference` | not a rig |

**`~/gemma4-tips` and `~/gemma4-tips-aws`** use the same legacy `-devops-agent` form and are **not a
naming reference**: their directory names misattribute models and hardware on a large scale
(`g2-48-26B-qat-L4` holds the *31B* report; one 12B report sits in 13 directories spanning 2B–31B).
The citable artifacts were migrated to the five `gpu-vllm-l4-*` rigs on 2026-08-07; the rest carry no
model line and are unattributable. Do not translate a name from this tree — read the report's own
`Model:` and `Endpoint:` lines.

**`~/gemma4-queens/*`** is a separate git repo using the older
`<platform>-<model>-<hardware>-<host>-agent` form with mixed case and a `-devops-agent` suffix. Nothing here
renames it. If it's ever migrated, platform/hardware/model read straight off the old name but the **runtime
slot must be confirmed by reading the project** — the old names don't record it, and every one of those
directories mentions vLLM, JAX, and PyTorch somewhere in its dependencies.

| Legacy name | Translates to |
| --- | --- |
| `tpu-2B-v5e1-devops-agent` | `tpu-<runtime>-v5e1-2b` |
| `tpu-12B-v6e1-devops-agent` | `tpu-<runtime>-v6e1-12b` |
| `gpu-2B-L4-ec2-agent` | `gpu-<runtime>-l4-2b` |
| `gpu-4B-inf-devops-agent` | `tpu-<runtime>-inf2-4b` (platform is the accelerator family, not the old `gpu` label; confirm the generation by reading the project) |
| `gpu-4B-cloudrun-devops-agent` | `gpu-<runtime>-<sku>-4b` |
| `g2-4-2B-qat-L4-devops-agent` | `gpu-<runtime>-l4-2b-<encoding>` (the old name records QAT, which is provenance, not an encoding — **read `MODEL_NAME` for the actual format** before filling slot 5, same caveat as the runtime slot) |

The old scheme's host slot (`ec2`, `cloudrun`) has no home in this scheme; that detail belongs in the
project's README and env file, not its directory name.

## Adding a rig

1. Name the directory from the four mandatory slots. For slot 1, pick the **control plane you will actually
   provision through** — `tpu` for the Cloud TPU API, `gce` for a Compute Engine TPU machine type, `gke` for
   a GKE node pool, `local` for hardware you already own and provision nothing for. This is a claim about the code in `server.py`, and a rig that switches paths needs the
   rename. Three of these can name one chip, so slot 1 is the only thing telling them apart.
2. Add slot 5 if the weights aren't the reference build — one lowercase token naming the **encoding**
   (`w4a16`, `q4_0`, `int4`), read off `MODEL_NAME`. Not `qat`, not the container, not a runtime flag.
3. Check the name is unique within its tree. Two rigs differing only in something no slot captures (zone, batch settings,
   KV-cache dtype) need a suffix of their own, not a reused name and not a misused encoding slot.
4. Create the GitHub repo under the **same** name — don't inherit a shorter remote from the rig you forked.
5. Set the authoritative values in `tpu.env` (`MODEL_NAME`, `ACCELERATOR_TYPE`, `TENSOR_PARALLEL_SIZE`, zone).
   The name describes; the env file decides — including the encoding, which must match `MODEL_NAME`.
6. Add a row to **Current inventory** above, filling the Variant column with `—` if there isn't one.
