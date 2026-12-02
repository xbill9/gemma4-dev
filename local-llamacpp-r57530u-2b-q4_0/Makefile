# local-llamacpp-r57530u-2b-q4_0 — local llama.cpp rig on the Radeon iGPU of a
# Ryzen 5 7530U (Vulkan), Gemma 4 E2B exact Q4_0 GGUF.
#
# No provisioning: the GPU is in this machine. `make serve` is the whole of
# deploy, Ctrl-C the whole of teardown (NAMING.md, "`local` is the absence of a
# control plane"). Values come from tpu.env; a real environment variable wins.
include tpu.env
export

LLAMA_CPP_REPO ?= https://github.com/ggml-org/llama.cpp
MODEL_DIR = $(dir $(MODEL_PATH))

# NEVER a bare -j: it starts every translation unit at once, and this host has
# about 5.8 GiB of RAM after the GPU carve-out. Override with BUILD_JOBS=N.
BUILD_JOBS ?= 6
TARGETS = llama-server llama-bench llama-perplexity

.PHONY: all help build build-vulkan build-cpu build-rocm download draft verify info serve status metrics query gpu-mem lint

all: help

help:
	@echo "local-llamacpp-r57530u-2b-q4_0 — Radeon iGPU (Vulkan), Gemma 4 E2B exact q4_0"
	@echo "  make build      - Vulkan and CPU-only llama.cpp builds at LLAMA_CPP_COMMIT"
	@echo "  make build-rocm - HIP (ROCm) build for ROCM_GPU_TARGETS; serve it with BACKEND=rocm"
	@echo "  make download   - fetch the GGUF into MODEL_PATH's directory"
	@echo "  make draft      - fetch the exact Q4_0 drafter at its pinned revision, SHA-256 checked"
	@echo "  make verify     - SHA-256 of the GGUF against MODEL_SHA256"
	@echo "  make info       - resident-vs-lazy split, read off the artifact"
	@echo "  make serve      - llama-server in the foreground, N_GPU_LAYERS on the iGPU"
	@echo "  make status     - is it up?"
	@echo "  make query      - one chat completion"
	@echo "  make gpu-mem    - amdgpu VRAM / GTT in use right now"
	@echo "Never pass --no-mmap: per_layer_token_embd is TENSOR_READ_LAZY and needs mmap."

build: build-vulkan build-cpu

# Vulkan needs glslc and the Vulkan headers: apt install glslc libvulkan-dev spirv-headers.
build-vulkan:
	@command -v glslc >/dev/null || { echo "glslc not found: sudo apt install glslc libvulkan-dev spirv-headers"; exit 1; }
	@test -d $(LLAMA_CPP_DIR) || git clone $(LLAMA_CPP_REPO) $(LLAMA_CPP_DIR)
	git -C $(LLAMA_CPP_DIR) checkout --detach $(LLAMA_CPP_COMMIT)
	cmake -S $(LLAMA_CPP_DIR) -B $(LLAMA_CPP_DIR)/build-vulkan -DGGML_VULKAN=ON -DGGML_CUDA=OFF -DGGML_NATIVE=ON -DCMAKE_BUILD_TYPE=Release
	cmake --build $(LLAMA_CPP_DIR)/build-vulkan --config Release -j$(BUILD_JOBS) --target $(TARGETS)

# The CPU arm: a binary with no GPU backend compiled in, so a CPU number cannot
# include GPU work whatever llama.cpp's offload rules are.
build-cpu:
	@test -d $(LLAMA_CPP_DIR) || git clone $(LLAMA_CPP_REPO) $(LLAMA_CPP_DIR)
	git -C $(LLAMA_CPP_DIR) checkout --detach $(LLAMA_CPP_COMMIT)
	cmake -S $(LLAMA_CPP_DIR) -B $(LLAMA_CPP_DIR)/build-cpu -DGGML_VULKAN=OFF -DGGML_CUDA=OFF -DGGML_NATIVE=ON -DCMAKE_BUILD_TYPE=Release
	cmake --build $(LLAMA_CPP_DIR)/build-cpu --config Release -j$(BUILD_JOBS) --target llama-bench

# The ROCm arm. Needs hipcc, libamdhip64-dev, librocblas-dev, libhipblas-dev and rocminfo
# from apt (ROCm 6.4 in Debian sid). gfx90c is unsupported upstream; see tpu.env.
build-rocm:
	@command -v hipconfig >/dev/null || { echo "hipconfig not found: sudo apt install hipcc libamdhip64-dev librocblas-dev libhipblas-dev rocminfo"; exit 1; }
	@test -d $(LLAMA_CPP_DIR) || git clone $(LLAMA_CPP_REPO) $(LLAMA_CPP_DIR)
	git -C $(LLAMA_CPP_DIR) checkout --detach $(LLAMA_CPP_COMMIT)
	HIPCXX="$$(hipconfig -l)/clang" HIP_PATH="$$(hipconfig -R)" cmake -S $(LLAMA_CPP_DIR) -B $(LLAMA_CPP_DIR)/build-rocm -DGGML_HIP=ON -DGGML_VULKAN=OFF -DGGML_CUDA=OFF -DGPU_TARGETS=$(ROCM_GPU_TARGETS) -DGGML_NATIVE=ON -DCMAKE_BUILD_TYPE=Release
	cmake --build $(LLAMA_CPP_DIR)/build-rocm --config Release -j$(BUILD_JOBS) --target llama-server llama-bench

download:
	hf download $(MODEL_NAME) $(notdir $(MODEL_PATH)) --local-dir $(MODEL_DIR)

# The exact Q4_0 drafter from Hugging Face at the pinned revision, checked against
# SPEC_DRAFT_SHA256 (built in local-llamacpp-3050oem-2b-q4_0/benchmarks/runs/
# 2026-10-14-drafter-q4exact-3050oem).
draft:
	@mkdir -p $(dir $(SPEC_DRAFT_MODEL))
	@echo "$(SPEC_DRAFT_SHA256)  $(SPEC_DRAFT_MODEL)" | sha256sum -c --quiet - 2>/dev/null || \
	  curl -fL -o $(SPEC_DRAFT_MODEL).part https://huggingface.co/$(SPEC_DRAFT_HF)/resolve/$(SPEC_DRAFT_HF_REVISION)/$(notdir $(SPEC_DRAFT_MODEL))
	@test ! -f $(SPEC_DRAFT_MODEL).part || mv $(SPEC_DRAFT_MODEL).part $(SPEC_DRAFT_MODEL)
	echo "$(SPEC_DRAFT_SHA256)  $(SPEC_DRAFT_MODEL)" | sha256sum -c -

verify:
	@echo "$(MODEL_SHA256)  $(MODEL_PATH)" | sha256sum -c -

info:
	python3 inspect_gguf.py

# BACKEND=vulkan (default) or rocm; rocm runs the HIP build with the gfx900 override.
SERVER_CMD = $(if $(filter rocm,$(BACKEND)),HSA_OVERRIDE_GFX_VERSION=$(ROCM_HSA_OVERRIDE) $(LLAMA_SERVER_ROCM_BIN),$(LLAMA_SERVER_BIN))

serve:
	$(SERVER_CMD) \
	  -m $(MODEL_PATH) \
	  --host $(HOST) --port $(PORT) \
	  -ngl $(N_GPU_LAYERS) \
	  -c $(CONTEXT_SIZE) \
	  -ctk $(KV_CACHE_TYPE) -ctv $(KV_CACHE_TYPE) \
	  -fa $(FLASH_ATTENTION) \
	  -t $(THREADS) -tb $(THREADS_BATCH) \
	  --parallel $(PARALLEL_SLOTS) \
  --cache-ram $(CACHE_RAM) \
	  --reasoning $(REASONING) \
	  $(if $(filter 1,$(METRICS)),--metrics,) \
	  $(if $(SPEC_DRAFT_MODEL),-md $(SPEC_DRAFT_MODEL) --spec-type draft-mtp -ngld all --spec-draft-n-max $(SPEC_DRAFT_N_MAX),)

status:
	@curl -fsS $(ENDPOINT)/health && echo "  <- healthy" || echo "not serving at $(ENDPOINT)"

metrics:
	@curl -fsS $(ENDPOINT)/metrics || echo "no /metrics (METRICS=1 in tpu.env)"

# /v1/chat/completions: raw completions return an empty string on -it checkpoints.
query:
	@curl -fsS --max-time 300 $(ENDPOINT)/v1/chat/completions \
	  -H 'Content-Type: application/json' \
	  -d '{"model":"$(MODEL_NAME)","messages":[{"role":"user","content":"In one sentence, what is a TPU?"}],"max_tokens":1024,"temperature":0}' \
	  | python3 -m json.tool

# amdgpu's own counters. On this APU "VRAM" is the BIOS carve-out of system RAM.
gpu-mem:
	@python3 -c "import glob,os;d=os.path.dirname(sorted(glob.glob('/sys/class/drm/card*/device/mem_info_vram_used'))[0]);v=[int(open(os.path.join(d,f)).read()) for f in ('mem_info_vram_used','mem_info_vram_total','mem_info_gtt_used','mem_info_gtt_total')];print(f'VRAM {v[0]/2**20:.0f} / {v[1]/2**20:.0f} MiB  GTT {v[2]/2**20:.0f} / {v[3]/2**20:.0f} MiB')"

# Harnesses copied from other rigs (spec_ab.py, summarize.py in the drafter run) keep the
# source rig's style so they diff cleanly against it, and are not linted here.
lint:
	ruff check inspect_gguf.py benchmarks/runs/2026-12-01-first-light-r57530u
