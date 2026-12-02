# local-llamacppopenvino-i51335u-2b-q4_0

Gemma 4 E2B-it, exact Q4_0 GGUF (`xbill9/gemma-4-E2B-it-qat-q4_0-exact-gguf`), served by
`llama-server` built with llama.cpp's **OpenVINO** backend on the Iris Xe integrated GPU of a
Core i5-1335U. Sibling of the Vulkan and SYCL rigs on the same host. No MCP server, no cloud.

```
# OpenVINO 2026.4.1 runtime in /opt/intel/openvino, OpenCL packages; see CLAUDE.md
make build                          # build-openvino at 7182ef71e
make download && make verify
make serve                          # foreground; Ctrl-C stops it
make query
```

First light 2026-12-02: pp512 366.52 t/s, tg128 20.78 tok/s, level with Vulkan on the same host,
with three memory switches in `tpu.env` that it needs to load on 5.6 GiB
(`benchmarks/runs/2026-12-02-first-light-openvino-i51335u/REPORT.md`).
