# 2026-12-02 parity — local-llamacpp-i51235u-embed2

EmbeddingGemma 2 (`google/embeddinggemma-2@f9972ac`, text tower) through `llama-server
--embeddings --pooling mean` on the Iris Xe iGPU of the Core i5-1235U (ADL GT2, Vulkan, Mesa ANV
26.2.8) and on the CPU-only build, llama.cpp `7182ef71e`, against sentence-transformers 6.1.0
(transformers 5.19.0, torch 2.15.0+cpu) at fp32 on the CPU. The nine texts, `cmp.py`, `ref.py`
and the arms are the Radeon sibling's (`local-llamacpp-r57530u-embed2/.../2026-12-01-parity-r57530u`),
so the two runs line up text for text. `prep_and_run.sh` built `build-cpu`, converted the GGUFs,
checked them and ran `run.sh`; it ran inside the E2B rig's accuracy chain, with no E2B server up.

GGUFs: F32 1,099,801,888 bytes and bf16 557,950,240, both file hashes as in `tpu.env` (`make
verify` OK), tensor hashes `49445b81…` and `f1545b1b…` (`tensor-sha.txt`), the Radeon rig's.
llama.cpp's token counts match the reference on every text: 19, 30, 22, 16, 1,818, 6,898, 27, 34, 20.

#### Result (`summary.py` → `results/summary.txt`)

| arm | worst similarity | 1,818 tokens | 6,898 tokens |
| :-- | --: | :-- | :-- |
| F32, iGPU, `-fa on` (served setting until now) | **63% (wrong)** | 99.99905%, 6.508 s | **73% (wrong)**, 20.441 s |
| F32, CPU | 99.999956% | 99.999974%, 3.115 s | 99.999982%, 24.495 s |
| bf16, iGPU, `-fa on` | **73% (wrong)** | 99.9987%, 6.123 s | **73% (wrong)**, 20.839 s |
| bf16, CPU | 99.9979% | 99.99959%, 6.450 s | 99.9979%, 29.089 s |
| F32, iGPU, `-fa on`, f32 K/V | **64% (wrong)** | 99.99905%, 6.219 s | **73% (wrong)**, 20.451 s |
| F32, iGPU, `-fa on`, `-c 2048` | 99.99905% | 99.99905%, 6.380 s | — |
| F32, iGPU, `-fa off`, `-c 2048` | 99.999952% | 99.999979%, 3.119 s | — |
| **F32, iGPU, `-fa off`, `-c 8192`** | **99.999952%** | 99.999979%, 2.382 s | 99.999988%, 15.515 s |

- **With flash attention on, the 6,898-token text comes back wrong on the iGPU** (1−cos 0.27 in
  all three `-fa on` arms at `-c 8192`), and in two of three arms the short texts sent after it
  are wrong too (f32: the next three; f32 K/V: the next one; bf16: none). The server reported
  no error.
- In each of those three runs the kernel logged `Fence expiration time out
  i915-0000:00:02.0:llama-server[<pid>]` one second after the server's last log line, that is
  when `run.sh` stopped it: GPU work submitted by the server had never completed
  (`results/dmesg-fence.txt`; pids 58805, 59670, 61437 in run order). The arms without flash
  attention, and the length probe below, logged none.
- **With flash attention off at the full 8,192 context the iGPU is level with the CPU**
  (99.999952% worst case against 99.999956%) and every embedding is right. It did not run out of
  memory, unlike on the Radeon sibling's 2 GiB carve-out: this iGPU maps up to 5,729 MiB.
- Even when it completes, flash attention costs accuracy here: 99.99905% at 1,818 tokens against
  99.999979% off.
- bf16 costs about 2e-5 on the CPU (99.9979% worst case), as on the Radeon; on the iGPU it is wrong with the F32 arms.

#### Length probe (`lengths.sh` → `results/lengths-*.json`, `results/lengths-fa1-vs-fa0.txt`)

Prefixes of the 6,898-token text at 513–6,898 tokens, twice each, on a fresh `-c 8192` server
with flash attention on, then off, and after each the 19-token query, compared with its reference.

- This time flash attention on returned right answers at every length (1−cos against `-fa off`
  1.1e-6 at 513 tokens rising to 6.2e-5 at 6,898) and the query after each was right, but it
  took **76.1 s at 6,898 tokens against 16.5 s off** (4.51x on the mean of two), and 4.06–4.62x
  from 5,121 tokens up. Its parity-run time of 20.4 s on the same text is the time of a wrong answer.
- So `-fa on` on this iGPU gave a slow right answer in one run and a fast wrong one in the other.
  What decides between them is unmeasured.

#### Speed, one request at a time

- F32 `-fa off -c 8192`: 763 tok/s at 1,818 tokens (2.382 s) and 445 at 6,898 (15.515 s) in the
  parity run; 409 tok/s at 6,898 on the mean of the probe's two passes (16.880 s).
- 1.308x / 1.579x the CPU build at 1,818 / 6,898 tokens.
- The Radeon sibling's F32 iGPU took 1.508 s / 7.866 s on the same texts: this iGPU takes 1.58x /
  1.97x as long.

#### Memory (`gpu-host.log` in the E2B rig's accuracy run, MemAvailable once a second)

Idle, the laptop had 6,084 MiB available (median). With the F32 server up at `-c 8192`: 3,142
MiB with `-fa on` and 1,208 MiB with `-fa off` (medians; minimum 1,098). So the server holds about
2.9 GiB with flash attention on and about 4.8 GiB with it off, most of it the attention buffer
for an 8,192-token batch. With flash attention off it cannot run beside the E2B server (which
leaves about 2.8 GiB available); `-c 2048 -fa off` is the setting to try for that, untested.

#### What changes in the rig

`tpu.env` `FLASH_ATTENTION=off`. F32 stays the served file.

#### Not measured

Several requests at once, a repeat of the `-fa on` parity arms to see how often they fail,
what the i915 driver does to a long GPU job (no hang or reset was logged), image or audio inputs,
Matryoshka truncation, and `-c 2048 -fa off` beside the E2B server.

#### Reproduce

```
make build download gguf verify
python3 benchmarks/runs/2026-12-02-parity-i51235u/ref.py      # ref.npy, ref_tokens.npy
benchmarks/runs/2026-12-02-parity-i51235u/run.sh               # the eight arms
benchmarks/runs/2026-12-02-parity-i51235u/lengths.sh           # the length probe
python3 benchmarks/runs/2026-12-02-parity-i51235u/summary.py
```
