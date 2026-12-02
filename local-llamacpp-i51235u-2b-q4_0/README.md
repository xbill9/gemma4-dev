# local-llamacpp-i51235u-2b-q4_0

Gemma 4 E2B-it, exact Q4_0 GGUF (`xbill9/gemma-4-E2B-it-qat-q4_0-exact-gguf`), served by
`llama-server` on the **Iris Xe integrated GPU** of a Core i5-1235U (Samsung Galaxy Book2 360,
730QED) through llama.cpp's Vulkan backend. No MCP server, no cloud.

```
sudo apt install cmake glslc libvulkan-dev spirv-headers vulkan-tools
pip install -r requirements.txt     # system python3, no virtualenv
make build                          # Vulkan + CPU-only builds at 7182ef71e
make download && make verify
make serve                          # iGPU, foreground; Ctrl-C stops it
make serve-cpu                      # the CPU arm instead
make query                          # one chat completion
```

First light 2026-12-02: pp512 358.3 t/s and tg128 18.60 tok/s on the iGPU, 5.23x / 0.84x the CPU
at `-t 12` (`benchmarks/runs/2026-12-02-first-light-i51235u/REPORT.md`).

`tpu.env` is the configuration; `CLAUDE.md` has the host and the rules.
