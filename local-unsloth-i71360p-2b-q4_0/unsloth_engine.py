"""Gemma 4 E2B through Unsloth's FastModel, on the CPU of this host.

Unsloth 2026.12.6 falls back to the CPU when it finds no GPU. This CPU has no
native bfloat16, so Unsloth emulates it; float32 would need about twice the
9.6 GB checkpoint and does not fit next to a desktop in 15 GiB.
"""

import os
import time

MODEL_PATH = os.environ.get("MODEL_PATH", "/home/xbill/models/hf/gemma-4-E2B-it-qat-q4_0-unquantized")


class Engine:
    def __init__(self, threads=None, max_seq_length=4096):
        import torch
        import unsloth  # noqa: F401  (must import before transformers)
        from unsloth import FastModel

        if threads:
            torch.set_num_threads(threads)
        t0 = time.time()
        self.model, self.tok = FastModel.from_pretrained(
            MODEL_PATH, dtype=torch.bfloat16, load_in_4bit=False,
            max_seq_length=max_seq_length, full_finetuning=False)
        FastModel.for_inference(self.model)
        self.load_s = time.time() - t0
        self.torch = torch
        self.unsloth_version = unsloth.__version__

    def render(self, text):
        msgs = [{"role": "user", "content": [{"type": "text", "text": text}]}]
        return self.tok.apply_chat_template(msgs, add_generation_prompt=True,
                                            return_tensors="pt", return_dict=True)

    def generate(self, inputs, max_new):
        n_in = inputs["input_ids"].shape[1]
        with self.torch.inference_mode():
            t0 = time.time()
            first = self.model.generate(**inputs, max_new_tokens=1, do_sample=False)
            ttft = time.time() - t0
            t0 = time.time()
            out = self.model.generate(**inputs, max_new_tokens=max_new, do_sample=False)
            total = time.time() - t0
        n_out = out.shape[1] - n_in
        # Decode speed: the full run minus one prompt read and first token.
        decode_s = total - ttft
        return self.tok.decode(out[0][n_in:], skip_special_tokens=True), {
            "prompt_tokens": n_in,
            "new_tokens": n_out,
            "first_token_s": round(ttft, 3),
            "total_s": round(total, 3),
            "prompt_tok_s": round(n_in / ttft, 3),
            "decode_tok_s": round((n_out - 1) / decode_s, 3) if n_out > 1 else None,
            "same_first_token": bool(first[0, n_in] == out[0, n_in]),
        }
