# local-llamacpp-i51235u-2b-q4_0 — local llama.cpp rig on the Iris Xe iGPU of a
# Core i5-1235U (Vulkan, Mesa ANV), Gemma 4 E2B exact Q4_0 GGUF.
#
# No provisioning: the GPU is in this machine. `make serve` is the whole of
# deploy, Ctrl-C the whole of teardown (NAMING.md, "`local` is the absence of a
# control plane"). Values come from tpu.env; a real environment variable wins.
include tpu.env
export

LLAMA_CPP_REPO ?= https://github.com/ggml-org/llama.cpp
MODEL_DIR = $(dir $(MODEL_PATH))

# NEVER a bare -j: it starts every translation unit at once, and this host has
# about 7.5 GiB of RAM. Override with BUILD_JOBS=N.
BUILD_JOBS ?= 4
TARGETS = llama-server llama-bench llama-perplexity

.PHONY: all help build build-vulkan build-cpu download draft verify info serve serve-cpu status metrics query gpu-freq lint

all: help

help:
	@echo "local-llamacpp-i51235u-2b-q4_0 — Iris Xe iGPU (Vulkan), Gemma 4 E2B exact q4_0"
	@echo "  make build      - Vulkan and CPU-only llama.cpp builds at LLAMA_CPP_COMMIT"
	@echo "  make download   - fetch the GGUF into MODEL_PATH's directory"
	@echo "  make draft      - fetch the exact Q4_0 drafter at its pinned revision, SHA-256 checked"
	@echo "  make verify     - SHA-256 of the GGUF against MODEL_SHA256"
	@echo "  make info       - resident-vs-lazy split, read off the artifact"
	@echo "  make serve      - llama-server in the foreground, N_GPU_LAYERS on the iGPU"
	@echo "  make serve-cpu  - the same server with no layer on the iGPU, THREADS_CPU threads"
	@echo "  make status     - is it up?"
	@echo "  make query      - one chat completion"
	@echo "  make gpu-freq   - i915 GPU clock now / max (MHz)"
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

download:
	hf download $(MODEL_NAME) $(notdir $(MODEL_PATH)) --local-dir $(MODEL_DIR)

# The exact Q4_0 drafter from Hugging Face at the pinned revision, checked against
# SPEC_DRAFT_SHA256 (built in local-llamacpp-3050oem-2b-q4_0/benchmarks/runs/
# 2026-10-14-drafter-q4exact-3050oem).
draft:
	@mkdir -p $(dir $(SPEC_DRAFT_PATH))
	@echo "$(SPEC_DRAFT_SHA256)  $(SPEC_DRAFT_PATH)" | sha256sum -c --quiet - 2>/dev/null || \
	  curl -fL -o $(SPEC_DRAFT_PATH).part https://huggingface.co/$(SPEC_DRAFT_HF)/resolve/$(SPEC_DRAFT_HF_REVISION)/$(notdir $(SPEC_DRAFT_PATH))
	@test ! -f $(SPEC_DRAFT_PATH).part || mv $(SPEC_DRAFT_PATH).part $(SPEC_DRAFT_PATH)
	echo "$(SPEC_DRAFT_SHA256)  $(SPEC_DRAFT_PATH)" | sha256sum -c -

verify:
	@echo "$(MODEL_SHA256)  $(MODEL_PATH)" | sha256sum -c -

info:
	python3 inspect_gguf.py

serve:
	$(LLAMA_SERVER_BIN) \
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
	  $(SERVE_EXTRA) \
	  $(if $(SPEC_DRAFT_MODEL),-md $(SPEC_DRAFT_MODEL) --spec-type draft-mtp -ngld all --spec-draft-n-max $(SPEC_DRAFT_N_MAX),)

# The CPU arm from the same binary: no device, no layer offloaded. -t 12 measured best here.
serve-cpu:
	$(MAKE) serve N_GPU_LAYERS=0 THREADS=$(THREADS_CPU) THREADS_BATCH=$(THREADS_CPU) FLASH_ATTENTION=1 \
	  SERVE_EXTRA="-dev none"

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

# i915's own counters: actual and maximum GPU clock.
gpu-freq:
	@echo "GPU $$(cat /sys/class/drm/card0/gt_act_freq_mhz) / $$(cat /sys/class/drm/card0/gt_RP0_freq_mhz) MHz"

lint:
	ruff check inspect_gguf.py
