# local-llamacpp-i51335u-2b-q4_0

Gemma 4 E2B-it, exact Q4_0 GGUF (`xbill9/gemma-4-E2B-it-qat-q4_0-exact-gguf`), served by
`llama-server` on the **Iris Xe integrated GPU** of a Core i5-1335U (Lenovo Yoga 7 14IRL8) through
llama.cpp's Vulkan backend. No MCP server, no cloud.

```
sudo apt install cmake glslc libvulkan-dev spirv-headers vulkan-tools
pip install -r requirements.txt     # system python3, no virtualenv
make build                          # Vulkan + CPU-only builds at 7182ef71e
make download && make verify
make serve                          # iGPU, foreground; Ctrl-C stops it
make serve-cpu                      # the CPU arm instead
make query                          # one chat completion
```

First light 2026-12-02: pp512 359.8 t/s and tg128 20.65 tok/s on the iGPU, 3.66x / 0.79x the CPU
at `-t 12` (`benchmarks/runs/2026-12-02-first-light-i51335u/REPORT.md`).

`tpu.env` is the configuration; `CLAUDE.md` has the host and the rules.
