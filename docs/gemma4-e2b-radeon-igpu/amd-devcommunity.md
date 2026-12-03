I wanted to see how much a current language model gets out of an ordinary laptop's integrated Radeon, and wrote up everything from build to a full benchmark run.

![Gemma 4 E2B on a laptop's integrated Radeon GPU](COVER)

**The laptop**
A Lenovo Yoga 6 with a Ryzen 5 7530U: the integrated Radeon (Barcelo, gfx90c) with a 2 GiB carve-out of 8 GiB of RAM, Mesa 26.2.8 RADV on Debian sid. The model is Gemma 4 E2B as an exact Q4_0 GGUF, served by llama.cpp `7182ef71e` with the Vulkan backend.

**What it does**
• 32.37 tokens a second decoding with every layer on the iGPU, 1.26x the CPU of the same chip, and 348 tokens a second reading prompts, 3.08x the CPU.
• 1,616 of the 2,048 MiB carve-out while serving at an 8,192-token context: the 1.321 GB per-layer embedding table stays in the memory-mapped file in system RAM.
• About 41 tokens a second with Google's E2B drafter at 2 drafted tokens: 40.6 over six chat prompts (1.317x, 1.89x on code) and 41.86 sustained over a full GSM8K pass.
• Same answers with and without the drafter: GSM8K 0.9030 / 0.9014 and BFCL simple 0.9225 / 0.9225.

**ROCm on the same chip**
gfx90c is not on the ROCm supported-GPU list, so the aim here was the best this hardware can do. Debian sid's ROCm 6.4 build for gfx900, run with `HSA_OVERRIDE_GFX_VERSION=9.0.0`, decodes at 0.976x Vulkan, reads prompts at 0.589x and gives the same BFCL answers (368 against 369 of 400). On this chip Vulkan is the faster backend and needs only Mesa.

**Try it**
The rig is a Makefile and a `tpu.env`: `make build`, `make download`, `make draft`, `make serve`.
https://github.com/xbill9/gemma4-dev/tree/main/local-llamacpp-r57530u-2b-q4_0

**Full write-up**
dev.to: https://dev.to/gde/gemma-4-e2b-on-a-laptops-integrated-radeon-gpu-with-llamacpp-vulkan-and-a-speculative-drafter-nif
Medium: https://medium.com/@xbill999/gemma-4-e2b-on-a-laptops-integrated-radeon-gpu-with-llama-cpp-vulkan-and-a-speculative-drafter-8dd26190d5ec
Substack: https://xbill9.substack.com/p/gemma-4-e2b-on-a-laptops-integrated
