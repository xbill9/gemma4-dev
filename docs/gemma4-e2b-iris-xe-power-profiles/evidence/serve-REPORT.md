# Gemma 4 E2B through llama-server on yoga9i: iGPU against CPU, three platform profiles

2026-12-10, the host and model of `../2026-12-10-profiles-i71360p` (Lenovo Yoga 9 14IRP8, Core i7-1360P, Iris Xe,
exact Q4_0 E2B GGUF). iGPU arm: a Vulkan `llama-server` built at `7182ef71e` in `~/llama.cpp-7182ef7`
(`-DLLAMA_BUILD_NUMBER=11699`, so the build fetches the matching web UI), `-ngl 99 -fa 0 -t 4`; `devices.txt` lists
the Iris Xe as Vulkan0. CPU arm: `~/llama.cpp/build-cpu` at the same commit, `-ngl 0 -fa 1 -t 4` (its log says no
usable GPU). Both `-c 8192 --parallel 1`. `serve.py`: two prompts, greedy, 256 tokens, prompt cache off, thinking
off, one pass each, 60 s settle after each profile change; host started and ended at `performance`.

#### llama-server's own timings, generated tokens a second (`results.jsonl`)

| profile | iGPU code | iGPU story | CPU code | CPU story |
| :-- | --: | --: | --: | --: |
| low-power | 22.50 | 17.07 | 19.48 | 20.62 |
| balanced | 23.63 | 23.25 | 22.50 | 18.79 |
| performance | 23.08 | 23.03 | 25.39 | 24.28 |

All twelve replies hit the 256-token limit. Each arm gives the same reply opening under every profile; across arms the code
replies open identically and the story replies part after 104 characters ("forty years" on the iGPU, "thirty years" on the CPU).

#### Web UI

The server's built-in web UI, at `performance`, in Chrome (`ui-chat.txt`, `ui-screenshot.jpg`): a 118-token prompt
read at 123.54 tok/s and a 436-token reply (thinking on, the UI default) generated at 20.55 tok/s by the server's
log (`ui-server.log`), 20.60 by the UI. The GPU clock averaged 1,394 MHz over 25 busy seconds, 21 of them at 1,500
(`ui-freq.log`).

Not measured: more than one pass per cell, several requests at once, answer quality.
