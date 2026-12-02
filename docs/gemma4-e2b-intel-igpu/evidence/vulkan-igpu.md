ggml_vulkan: Found 1 Vulkan devices:
ggml_vulkan: 0 = Intel(R) Iris(R) Xe Graphics (RPL-U) (Intel open-source Mesa driver) | uma: 1 | fp16: 1 | bf16: 0 | fp4: 0 | warp size: 32 | shared memory: 49152 | int dot: 1 | matrix cores: none
| model                          |       size |     params | backend    | ngl | threads |  fa |            test |                  t/s |
| ------------------------------ | ---------: | ---------: | ---------- | --: | ------: | --: | --------------: | -------------------: |
| gemma4 E2B Q4_0                |   2.43 GiB |     4.63 B | Vulkan     |  99 |       4 |   1 |           pp512 |        259.70 ± 0.42 |
| gemma4 E2B Q4_0                |   2.43 GiB |     4.63 B | Vulkan     |  99 |       4 |   1 |           tg128 |         17.87 ± 0.01 |

build: 7182ef71e (11699)
