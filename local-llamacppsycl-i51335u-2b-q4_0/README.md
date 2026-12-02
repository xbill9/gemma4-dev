# local-llamacppsycl-i51335u-2b-q4_0

Gemma 4 E2B-it, exact Q4_0 GGUF (`xbill9/gemma-4-E2B-it-qat-q4_0-exact-gguf`), served by
`llama-server` built with llama.cpp's **SYCL** backend (Intel oneAPI) on the Iris Xe integrated GPU
of a Core i5-1335U. Sibling of the Vulkan and OpenVINO rigs on the same host. No MCP server, no cloud.

```
# Intel compute runtime (Debian) and oneAPI (Intel's apt repo); see CLAUDE.md
make build                          # build-sycl at 7182ef71e
make download && make verify
make serve                          # foreground; Ctrl-C stops it
make query
```

First light 2026-12-02: pp512 216.67 t/s, tg128 14.91 tok/s, 0.60x / 0.72x Vulkan on the same host
(`benchmarks/runs/2026-12-02-first-light-sycl-i51335u/REPORT.md`).
