# 2026-12-06 parity — local-llamacpp-i51340p-embed2

EmbeddingGemma 2 (`google/embeddinggemma-2@f9972ac`, text tower) through `llama-server
--embeddings --pooling mean` on the Iris Xe iGPU of the Core i5-1340P (RPL-P, up to 1,450 MHz,
Vulkan, Mesa ANV 26.2.8) and on the CPU-only build, llama.cpp `7182ef71e`, against
sentence-transformers 6.1.0 (transformers 5.19.0, torch 2.15.0+cpu) at fp32 on the CPU. Texts,
arms, `cmp.py`, `ref.py` and `lengths.py` are the i5-1235U sibling's
(`local-llamacpp-i51235u-embed2/.../2026-12-02-parity-i51235u`), so the two runs line up text for
text. Host `pika` (Samsung Galaxy Book3 360, 730QFG, 8 x 1 GiB LPDDR4X-4267), governor
`powersave`, platform profile `performance` (`prep.log`). `prep_and_run.sh` built `build-cpu`,
converted the GGUFs, checked them, built the reference and ran `run.sh`; `lengths.sh` ran after.

GGUFs: both file hashes as in `tpu.env` (`make verify` OK), tensor hashes `49445b81…` (F32) and
`f1545b1b…` (bf16), the i5-1235U and Radeon rigs' (`tensor-sha.txt`). The safetensors snapshot
matched Hugging Face's listed SHA-256 (`197a3296…`). llama.cpp's token counts match the reference
on every text: 19, 30, 22, 16, 1,818, 6,898, 27, 34, 20.

#### Result (`summary.py` → `results/summary.txt`)

| arm | worst similarity | 1,818 tokens | 6,898 tokens |
| :-- | --: | :-- | :-- |
| F32, iGPU, `-fa on` | **63% (wrong)** | 99.99905%, 5.061 s | **73% (wrong)**, 20.535 s |
| F32, CPU | 99.999956% | 99.999974%, 4.201 s | 99.999982%, 23.683 s |
| bf16, iGPU, `-fa on` | **63% (wrong)** | 99.9987%, 5.414 s | **73% (wrong)**, 20.999 s |
| bf16, CPU | 99.9979% | 99.99959%, 4.746 s | 99.9979%, 27.060 s |
| F32, iGPU, `-fa on`, f32 K/V | **63% (wrong)** | 99.99905%, 5.683 s | **73% (wrong)**, 20.680 s |
| F32, iGPU, `-fa on`, `-c 2048` | 99.99905% | 99.99905%, 5.858 s | — |
| F32, iGPU, `-fa off`, `-c 2048` | 99.999952% | 99.999979%, 2.846 s | — |
| **F32, iGPU, `-fa off`, `-c 8192`** (served) | **99.999952%** | 99.999979%, 2.392 s | 99.999988%, 17.615 s |

- **With flash attention on at `-c 8192`, the 6,898-token text comes back wrong on the iGPU**
  (1−cos 0.27) in all three arms, and in all three the three short texts sent after it are wrong
  too (1−cos 0.36–0.37). The server reported no error. On the i5-1235U the follow-on texts were
  wrong in two of three arms; here in three of three.
- The kernel logged 12 `Fence expiration time out i915-0000:00:02.0:llama-server[<pid>]` lines,
  four for each of those three servers (pids 108279, 108892, 109507), each at the second
  `run.sh` stopped that server (`results/dmesg-fence.txt`, against the arm windows in
  `results/mem-*.txt`). No arm without flash attention, and neither pass of the length test,
  logged one.
- **With flash attention off at the full 8,192 context the iGPU is level with the CPU**
  (99.999952% worst case against 99.999956%), and every embedding is right.
- Flash attention on with `-c 2048` returns right answers but costs accuracy and time: 99.99905%
  and 5.858 s at 1,818 tokens against 99.999979% and 2.846 s off.
- bf16 costs about 2e-5 on the CPU (99.9979% worst case), as on both siblings.

#### Length test (`lengths.sh` → `results/lengths-*.json`, `results/lengths-fa1-vs-fa0.txt`)

Prefixes of the 6,898-token text at 513–6,898 tokens, twice each, on a fresh `-c 8192` server
with flash attention on, then off, and after each the 19-token query compared with its reference.

- This time flash attention on returned right answers at every length (1−cos against `-fa off`
  1.1e-6 at 513 tokens rising to 6.2e-5 at 6,898), and the query after each was right (1.0e-7).
  It took **66.0 s at 6,898 tokens against 17.6 s off (3.75x on the mean of two)**, and 1.67x at
  513 tokens rising with length.
- So `-fa on` on this iGPU gave a fast wrong answer in the parity run and a slow right one here,
  as on the i5-1235U (76.1 s against 16.5 s there). What decides between them is unmeasured.

#### Speed, one request at a time, F32 `-fa off -c 8192`

- 760 tok/s at 1,818 tokens (2.392 s) and 392 at 6,898 (17.615 s) in the parity run; 391 tok/s at
  6,898 on the mean of the length test's two passes (17.623 s).
- 1.756x / 1.344x the CPU build at 1,818 / 6,898 tokens (CPU at `-t 12`, not swept).
- Against the i5-1235U's same arm: 1.00x the time at 1,818 tokens (2.382 s there) and 1.14x at
  6,898 (15.515 s there), so this laptop is no faster here despite its higher GPU clock. See the
  memory note below before reading that as the chip.
- Against the Radeon sibling's F32 iGPU arm: 1.59x / 2.24x its time at 1,818 / 6,898 tokens.

#### Memory (`results/mem-*.txt`, MemAvailable once a second per arm)

- Idle median 4,487 MiB available with no server up. Other work was running on the laptop (Chrome
  and three Claude Code sessions).
- **The served setting holds about 4.2 GiB (4,319 MiB) at peak**: available fell to 168 MiB while
  `-fa off -c 8192` embedded the long text, and to 319 MiB while `prep_and_run.sh` measured the
  served setting's footprint. The system had 5.2 GiB in swap at the end of the run. Whether
  swapping slowed the 6,898-token time against the i5-1235U is unmeasured.
- `-fa on` at `-c 8192` held about 3.1 GiB, `-c 2048` about 2.2–2.3 GiB either way, the CPU build
  about 1.3 GiB (F32) and 1.5 GiB (bf16).

#### Reproduce

`make download gguf verify` in the rig, then `./prep_and_run.sh && ./lengths.sh && python3
summary.py > results/summary.txt` here. The kernel lines come from `journalctl -k`.
