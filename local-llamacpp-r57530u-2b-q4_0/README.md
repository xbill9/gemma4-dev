# local-llamacpp-r57530u-2b-q4_0

Gemma 4 E2B-it, exact Q4_0 GGUF (`xbill9/gemma-4-E2B-it-qat-q4_0-exact-gguf`), served by
`llama-server` on the **Radeon integrated GPU** of a Ryzen 5 7530U (Lenovo Yoga 6 13ABR8) through
llama.cpp's Vulkan backend. No MCP server, no cloud.

```
sudo apt install cmake glslc libvulkan-dev spirv-headers
pip install -r requirements.txt     # system python3, no virtualenv
make build                          # Vulkan + CPU-only builds at 7182ef71e
make download && make verify
make serve                          # foreground; Ctrl-C stops it
make query                          # one chat completion
```

First light 2026-12-01: tg128 32.37 tok/s, pp512 348 t/s on the iGPU, 1.26x / 3.08x the CPU;
1,616 MiB of the 2,048 MiB carve-out in use while serving
(`benchmarks/runs/2026-12-01-first-light-r57530u/REPORT.md`).

`tpu.env` is the configuration; `CLAUDE.md` has the host and the rules.
