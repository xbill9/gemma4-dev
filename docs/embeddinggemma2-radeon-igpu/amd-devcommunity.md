I wanted to see how well an ordinary laptop's integrated Radeon fits an embedding model. It is a great match, and it comes with the laptop at no extra cost.

![EmbeddingGemma 2 on the free GPU inside a Ryzen laptop](COVER)

**The laptop**
A Lenovo Yoga 6 with a Ryzen 5 7530U: the integrated Radeon (Barcelo, gfx90c) with a 2 GiB carve-out of 8 GiB of RAM, Mesa 26.2.8 RADV on Debian sid. The model is Google's EmbeddingGemma 2 as an F32 GGUF, served by llama.cpp `7182ef71e` with the Vulkan backend.

**Why it fits**
• The firmware reserves the 2 GiB carve-out for the GPU whether anything runs there or not. The server adds 1,355 MiB to it, plus 1,218 MiB of shared system memory.
• An encoder reads each input in one large batch, which is the work a GPU is built for.

**What it does**
• 877 tokens a second on a 6,898-token document and 1,206 on a 1,818-token one, 2.30x and 1.95x the CPU of the same chip.
• 99.998% cosine similarity to sentence-transformers fp32 or better over nine texts of 16 to 6,898 tokens, with every ranking kept.
• F32 beats bf16 on this GPU: 877 against 663 tokens a second, and closer to the reference.

**ROCm on the same chip**
gfx90c is not on the ROCm supported-GPU list, so the aim here was the best this hardware can do. Debian sid's ROCm 6.4 build for gfx900, run with `HSA_OVERRIDE_GFX_VERSION=9.0.0`, serves the model at 604 tokens a second on the 6,898-token input with flash attention on, and near-exactly to the reference with it off. On this chip Vulkan is 1.64x faster and needs only Mesa.

**Try it**
The rig is a Makefile and a `tpu.env`: `make build`, `make download`, `make gguf`, `make serve`.
https://github.com/xbill9/gemma4-dev/tree/main/local-llamacpp-r57530u-embed2

**Full write-up**
dev.to: https://dev.to/gde/embeddinggemma-2-on-the-free-gpu-inside-a-ryzen-laptop-och
Medium: https://medium.com/@xbill999/embeddinggemma-2-on-the-free-gpu-inside-a-ryzen-laptop-4ae541f0c842
Substack: https://xbill9.substack.com/p/embeddinggemma-2-on-the-free-gpu
