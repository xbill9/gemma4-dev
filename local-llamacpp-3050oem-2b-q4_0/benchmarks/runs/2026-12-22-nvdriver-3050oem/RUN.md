# 2026-12-22 — kernel driver A/B: nvdriver (nvidia_rs.ko) against stock NVIDIA

Status: nvidia_rs arm done; stock arm not yet run. REPORT.md is written after both.

Same llama.cpp build (d1044bc82), same GGUFs (sha256 checked against tpu.env), same
`spec_ab.py` (arms: none, q4x-n2, q4x-n2-again; 6 prompts, greedy x3 + 1 sampled, 256 tokens,
-c 8192 --parallel 1, GPU cooled to <=40 C per arm). The kernel driver and the NVIDIA
userspace it needs are the variable: nvidia_rs speaks GSP-RM 580.178.04, so its arm runs
580.178.04 libcuda/nvidia-smi from ~/nvidia-run; stock runs the installed 615.78.08.

## nvidia_rs arm (done)

Kernel 7.4.0-rc7-xbill-hsw-nova+, nvdriver 0a5f658 (see ~/.claude memory gpu-nova-trial for setup):

    PATH=~/nvidia-run/580.178.04:$PATH LD_LIBRARY_PATH=~/nvidia-run/580lib \
      python3 -u spec_ab.py ../../.. nvidia_rs

Results in `nvidia_rs/` (env.txt, results.jsonl, summary.txt, server logs).

## stock arm (to run)

Boot the default kernel (7.4.0-rc7-xbill-hsw+, NVIDIA 615.78.08), then from this directory:

    { uname -r; lspci -k -s 01:00.0 | grep 'in use'; git -C ~/llama.cpp log -1 --format='llama.cpp %h'; \
      nvidia-smi --query-gpu=name,driver_version,pstate,clocks.max.sm,clocks.max.mem,power.limit --format=csv; } > stock/env.txt
    python3 -u spec_ab.py ../../.. stock > stock/run.out 2>&1
    python3 summarize.py stock > stock/summary.txt

Stop the rig's own server first if it is running on the card (`make stop` in the rig).
