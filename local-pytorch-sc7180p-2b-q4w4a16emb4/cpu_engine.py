"""Gemma 4 E2B, the QAT W4A16 repack with int4 vocabulary tables, in plain PyTorch on an aarch64 CPU with 3.4 GiB RAM.

    from cpu_engine import Engine
    eng = Engine()
    ids = eng.render([{"role": "user", "content": "Hi"}])
    text, stats = eng.generate(ids, max_new=64)

Weights: `xbill9/gemma-4-E2B-it-qat-q4_0-w4a16-ct-text-emb4`, the only checkpoint read. Every linear is int4, group 32,
symmetric, stored as eight 4-bit levels (q + 8) per int32 with one scale per group.

- Linears: repacked once at load into PyTorch's CPU int4 layout and multiplied with `aten._weight_int4pack_mm_for_cpu`
  against fp32 activations, zero point 0. That kernel computes (level - 8) * scale, so the weights it multiplies are
  the checkpoint's dequantized values exactly; activations stay fp32 throughout.
- Vocabulary tables (`embed_tokens`, `embed_tokens_per_layer`): never unpacked. They stay memory-mapped from the
  safetensors files and only the rows a prompt touches are read and unpacked; the per-layer table is 1.3 GB on disk
  and is the reason this fits beside a desktop session.
- Forward pass, K/V cache, sliding window and KV sharing: transformers' own Gemma 4 code with its DynamicCache.
"""

import json
import mmap
import os
import pathlib
import time

import torch
from huggingface_hub import snapshot_download
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
from transformers.models.gemma4 import modeling_gemma4 as g4

REPO = os.environ.get("MODEL_NAME", "xbill9/gemma-4-E2B-it-qat-q4_0-w4a16-ct-text-emb4")
REVISION = os.environ.get("MODEL_REVISION", "db715f83da4f13289761d7c45f4d19ceac84695d")
PREFIX = "model.language_model."
GROUP = 32
_ST_DTYPES = {
    "BF16": torch.bfloat16,
    "F16": torch.float16,
    "F32": torch.float32,
    "I32": torch.int32,
    "I64": torch.int64,
    "U8": torch.uint8,
    "I8": torch.int8,
}


class _Safetensors:
    """Tensors as views of copy-on-write memory maps: nothing is read from disk until a page is touched."""

    def __init__(self, root):
        self.root = pathlib.Path(root)
        self.where = json.loads((self.root / "model.safetensors.index.json").read_text())["weight_map"]
        self.maps = {}

    def _map(self, fname):
        if fname not in self.maps:
            with open(self.root / fname, "rb") as f:
                mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_COPY)
            n = int.from_bytes(mm[:8], "little")
            self.maps[fname] = (mm, json.loads(mm[8 : 8 + n]), 8 + n)
        return self.maps[fname]

    def __contains__(self, key):
        return key in self.where

    def get(self, key):
        mm, header, base = self._map(self.where[key])
        h = header[key]
        a, b = h["data_offsets"]
        dt = _ST_DTYPES[h["dtype"]]
        t = torch.frombuffer(mm, dtype=dt, count=(b - a) // dt.itemsize, offset=base + a)
        return t.view(h["shape"])


_SHIFTS = torch.arange(0, 32, 4, dtype=torch.int32)


def _levels(packed):
    """int32 [..., K/8] -> int32 levels 0..15 [..., K]; level j of a word sits at bits 4j."""
    return ((packed.unsqueeze(-1) >> _SHIFTS) & 15).flatten(-2)


class Int4Linear(torch.nn.Module):
    ROWS = 8192  # rows unpacked at a time while repacking, so lm_head never needs 1.6 GB of int32 at once

    def __init__(self, packed, scale):
        super().__init__()
        n, k = packed.shape[0], packed.shape[1] * 8
        self.in_features, self.out_features = k, n
        parts = [
            torch.ops.aten._convert_weight_to_int4pack_for_cpu(_levels(packed[r : r + self.ROWS]), 1)
            for r in range(0, n, self.ROWS)
        ]
        self.register_buffer("w", torch.cat(parts).contiguous(), persistent=False)
        s = scale.to(torch.float32).t()  # [K/32, N]
        self.register_buffer("sz", torch.stack([s, torch.zeros_like(s)], -1).contiguous(), persistent=False)

    def forward(self, x):
        shape = x.shape
        y = torch.ops.aten._weight_int4pack_mm_for_cpu(
            x.reshape(-1, shape[-1]).float().contiguous(), self.w, GROUP, self.sz
        )
        return y.view(*shape[:-1], self.out_features)


class PackedEmbedding(torch.nn.Module):
    """Gemma4TextScaledWordEmbedding over memory-mapped int4 rows: gather, unpack, scale, multiply by embed_scale."""

    def __init__(self, packed, scale, embed_scale):
        super().__init__()
        self.packed, self.scale, self.embed_scale = packed, scale, float(embed_scale)
        self.embedding_dim = packed.shape[1] * 8

    def forward(self, ids):
        flat = ids.reshape(-1)
        p, s = self.packed[flat], self.scale[flat].to(torch.float32)
        q = (_levels(p) - 8).to(torch.float32).view(flat.shape[0], -1, GROUP)
        w = (q * s.unsqueeze(-1)).view(flat.shape[0], -1)
        return (w * self.embed_scale).view(*ids.shape, -1)


def _set(root, name, module):
    parent, _, leaf = name.rpartition(".")
    setattr(root.get_submodule(parent) if parent else root, leaf, module)


class Engine:
    def __init__(self, threads=None):
        if threads:
            torch.set_num_threads(threads)
        t0 = time.time()
        self.path = snapshot_download(REPO, revision=REVISION, allow_patterns=["*.json", "*.jinja", "*.safetensors"])
        self.tok = AutoTokenizer.from_pretrained(self.path)
        cfg = AutoConfig.from_pretrained(self.path)
        del cfg.quantization_config  # the int4 tensors are handled here; compressed-tensors is not used
        with torch.device("meta"):
            model = AutoModelForCausalLM.from_config(cfg, dtype=torch.float32)
        st = _Safetensors(self.path)
        tm = model.model

        def ckpt(name):
            return PREFIX + name[len("model.") :] if name.startswith("model.") else name

        self.int4_linears = 0
        for name, mod in list(model.named_modules()):
            if isinstance(mod, torch.nn.Linear):
                key = ckpt(name)
                if key + ".weight_packed" not in st:
                    raise KeyError(f"{key}: expected an int4 linear, the repack quantizes every Linear")
                assert mod.bias is None
                _set(model, name, Int4Linear(st.get(key + ".weight_packed"), st.get(key + ".weight_scale")))
                self.int4_linears += 1
        for name in ("embed_tokens", "embed_tokens_per_layer"):
            old = getattr(tm, name)
            key = PREFIX + name
            setattr(
                tm,
                name,
                PackedEmbedding(st.get(key + ".weight_packed"), st.get(key + ".weight_scale"), old.scalar_embed_scale),
            )
        model.config.tie_word_embeddings = False

        # Everything still on meta is small: norms, layer scalars, rotary tables.
        for name, p in list(model.named_parameters()):
            if p.is_meta:
                _set(model, name, torch.nn.Parameter(st.get(ckpt(name)).to(torch.float32).clone(), requires_grad=False))
        tm.rotary_emb = g4.Gemma4TextRotaryEmbedding(cfg, device="cpu")
        for name, b in list(model.named_buffers()):
            if b.is_meta:
                key = ckpt(name)
                if key not in st:
                    raise KeyError(f"buffer {name} is on meta and not in the checkpoint")
                mod_name, _, leaf = name.rpartition(".")
                model.get_submodule(mod_name).register_buffer(leaf, st.get(key).to(torch.float32).clone())
        self.model = model.eval()
        self.load_s = time.time() - t0
        eos = model.generation_config.eos_token_id if model.generation_config else cfg.eos_token_id
        self.stop_ids = set(eos if isinstance(eos, list) else [eos])
        for t in ("<turn|>", "<end_of_turn>"):
            i = self.tok.convert_tokens_to_ids(t)
            if isinstance(i, int) and i != self.tok.unk_token_id:
                self.stop_ids.add(i)

    def render(self, messages, **kw):
        return self.tok.apply_chat_template(
            messages, add_generation_prompt=True, tokenize=True, return_dict=False, **kw
        )

    @torch.inference_mode()
    def generate(self, ids, max_new=128, on_token=None):
        """Greedy decode. Returns (text, stats)."""
        from transformers import DynamicCache

        ids = torch.tensor([list(ids)], dtype=torch.long)
        cache = DynamicCache(config=self.model.config)
        t0 = time.time()
        out = self.model(input_ids=ids, past_key_values=cache, use_cache=True, logits_to_keep=1)
        nxt = int(out.logits[0, -1].argmax())
        t1 = time.time()
        toks = [nxt]
        if on_token:
            on_token(nxt)
        pos = ids.shape[1]
        while len(toks) < max_new and nxt not in self.stop_ids:
            out = self.model(
                input_ids=torch.tensor([[nxt]]),
                past_key_values=cache,
                use_cache=True,
                position_ids=torch.tensor([[pos]]),
                logits_to_keep=1,
            )
            pos += 1
            nxt = int(out.logits[0, -1].argmax())
            toks.append(nxt)
            if on_token:
                on_token(nxt)
        t2 = time.time()
        body = toks[:-1] if toks[-1] in self.stop_ids else toks
        n_dec = len(toks) - 1
        stats = {
            "prompt_tokens": ids.shape[1],
            "completion_tokens": len(body),
            "prefill_s": round(t1 - t0, 3),
            "prefill_tok_s": round(ids.shape[1] / (t1 - t0), 2),
            "decode_s": round(t2 - t1, 3),
            "decode_tok_s": round(n_dec / (t2 - t1), 3) if n_dec else None,
            "stopped": toks[-1] in self.stop_ids,
        }
        return self.tok.decode(body, skip_special_tokens=True), stats
