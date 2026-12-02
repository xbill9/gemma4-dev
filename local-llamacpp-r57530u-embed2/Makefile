# local-llamacpp-r57530u-embed2 — EmbeddingGemma 2 on the Radeon iGPU of a Ryzen 5
# 7530U (Vulkan), llama-server --embeddings.
#
# No provisioning: the GPU is in this machine. `make serve` is the whole of deploy,
# Ctrl-C the whole of teardown. Values come from tpu.env; a real environment
# variable wins.
include tpu.env
export

LLAMA_CPP_REPO ?= https://github.com/ggml-org/llama.cpp
RUN = benchmarks/runs/2026-12-01-parity-r57530u

# NEVER a bare -j: this host has about 5.8 GiB of RAM after the GPU carve-out.
BUILD_JOBS ?= 6

.PHONY: all help build build-vulkan build-cpu build-hip serve-hip download gguf verify serve status embed gpu-mem parity lint

all: help

help:
	@echo "local-llamacpp-r57530u-embed2 — Radeon iGPU (Vulkan), EmbeddingGemma 2 F32"
	@echo "  make build      - Vulkan and CPU-only llama-server at LLAMA_CPP_COMMIT (shared with the E2B rig)"
	@echo "  make download   - safetensors snapshot at MODEL_REVISION into MODEL_SNAPSHOT_DIR"
	@echo "  make gguf       - convert it to F32 (served) and bf16 (comparison) with that commit's converter"
	@echo "  make verify     - SHA-256 of both GGUFs"
	@echo "  make serve      - llama-server --embeddings in the foreground on the iGPU"
	@echo "  make build-hip  - ROCm/HIP llama-server (gfx900 code; needs hipcc, libhipblas-dev, librocblas-dev)"
	@echo "  make serve-hip  - the same server on ROCm, with HSA_OVERRIDE_GFX_VERSION=$(ROCM_GFX_OVERRIDE)"
	@echo "  make status     - is it up?"
	@echo "  make embed      - embed one query, print dimension and norm"
	@echo "  make gpu-mem    - amdgpu VRAM / GTT in use right now"
	@echo "  make parity     - the parity run against sentence-transformers (stops nothing; uses port 8092)"

build: build-vulkan build-cpu

# Vulkan needs glslc and the Vulkan headers: apt install glslc libvulkan-dev spirv-headers.
build-vulkan:
	@command -v glslc >/dev/null || { echo "glslc not found: sudo apt install glslc libvulkan-dev spirv-headers"; exit 1; }
	@test -d $(LLAMA_CPP_DIR) || git clone $(LLAMA_CPP_REPO) $(LLAMA_CPP_DIR)
	git -C $(LLAMA_CPP_DIR) checkout --detach $(LLAMA_CPP_COMMIT)
	cmake -S $(LLAMA_CPP_DIR) -B $(LLAMA_CPP_DIR)/build-vulkan -DGGML_VULKAN=ON -DGGML_CUDA=OFF -DGGML_NATIVE=ON -DCMAKE_BUILD_TYPE=Release
	cmake --build $(LLAMA_CPP_DIR)/build-vulkan --config Release -j$(BUILD_JOBS) --target llama-server llama-bench

# No GPU backend compiled in, so a CPU number cannot include GPU work.
build-cpu:
	@test -d $(LLAMA_CPP_DIR) || git clone $(LLAMA_CPP_REPO) $(LLAMA_CPP_DIR)
	git -C $(LLAMA_CPP_DIR) checkout --detach $(LLAMA_CPP_COMMIT)
	cmake -S $(LLAMA_CPP_DIR) -B $(LLAMA_CPP_DIR)/build-cpu -DGGML_VULKAN=OFF -DGGML_CUDA=OFF -DGGML_NATIVE=ON -DCMAKE_BUILD_TYPE=Release
	cmake --build $(LLAMA_CPP_DIR)/build-cpu --config Release -j$(BUILD_JOBS) --target llama-server llama-bench

# ROCm/HIP. Debian's rocBLAS ships no gfx90c kernels, so build for gfx900 (the same Vega
# family) and run with HSA_OVERRIDE_GFX_VERSION=9.0.0 so the runtime reports gfx900.
# apt install hipcc libamdhip64-dev libhipblas-dev librocblas-dev rocminfo rocm-cmake.
# Device code is memory-hungry to compile: HIP_BUILD_JOBS, not BUILD_JOBS.
HIP_BUILD_JOBS ?= 2
build-hip:
	@command -v hipconfig >/dev/null || { echo "hipconfig not found: sudo apt install hipcc libamdhip64-dev libhipblas-dev librocblas-dev rocminfo rocm-cmake"; exit 1; }
	@test -d $(LLAMA_CPP_DIR) || git clone $(LLAMA_CPP_REPO) $(LLAMA_CPP_DIR)
	git -C $(LLAMA_CPP_DIR) checkout --detach $(LLAMA_CPP_COMMIT)
	HIPCXX="$$(hipconfig -l)/clang" HIP_PATH="$$(hipconfig -R)" cmake -S $(LLAMA_CPP_DIR) -B $(LLAMA_CPP_DIR)/build-hip -DGGML_HIP=ON -DGPU_TARGETS=$(HIP_GPU_TARGET) -DGGML_VULKAN=OFF -DGGML_CUDA=OFF -DGGML_NATIVE=ON -DCMAKE_BUILD_TYPE=Release
	cmake --build $(LLAMA_CPP_DIR)/build-hip --config Release -j$(HIP_BUILD_JOBS) --target llama-server llama-bench

download:
	hf download $(MODEL_NAME) --revision $(MODEL_REVISION) --local-dir $(MODEL_SNAPSHOT_DIR)

# Convert with the converter of the commit that serves it. Needs llama.cpp's
# requirements/requirements-convert_hf_to_gguf.txt, which DOWNGRADES torch and
# transformers in the shared interpreter: re-pin them afterwards (CLAUDE.md).
gguf:
	python3 $(LLAMA_CPP_DIR)/convert_hf_to_gguf.py $(MODEL_SNAPSHOT_DIR) --outtype f32 --outfile $(MODEL_PATH)
	python3 $(LLAMA_CPP_DIR)/convert_hf_to_gguf.py $(MODEL_SNAPSHOT_DIR) --outtype bf16 --outfile $(MODEL_PATH_BF16)
	$(MAKE) verify

verify:
	@echo "$(MODEL_SHA256)  $(MODEL_PATH)" | sha256sum -c -
	@echo "$(MODEL_SHA256_BF16)  $(MODEL_PATH_BF16)" | sha256sum -c -

serve:
	$(LLAMA_SERVER_BIN) \
	  -m $(MODEL_PATH) \
	  --host $(HOST) --port $(PORT) \
	  --embeddings --pooling $(POOLING) \
	  -ngl $(N_GPU_LAYERS) \
	  -c $(CONTEXT_SIZE) -b $(UBATCH) -ub $(UBATCH) \
	  -fa $(FLASH_ATTENTION) \
	  -t $(THREADS) --parallel $(PARALLEL_SLOTS)

serve-hip:
	HSA_OVERRIDE_GFX_VERSION=$(ROCM_GFX_OVERRIDE) $(LLAMA_SERVER_HIP_BIN) \
	  -m $(MODEL_PATH) \
	  --host $(HOST) --port $(PORT) \
	  --embeddings --pooling $(POOLING) \
	  -ngl $(N_GPU_LAYERS) \
	  -c $(CONTEXT_SIZE) -b $(UBATCH) -ub $(UBATCH) \
	  -fa $(FLASH_ATTENTION) \
	  -t $(THREADS) --parallel $(PARALLEL_SLOTS)

status:
	@curl -fsS $(ENDPOINT)/health && echo "  <- healthy" || echo "not serving at $(ENDPOINT)"

# The prefix is the client's job; this target adds it the way a client must.
# `include tpu.env` keeps the double quotes around the value, so strip them here.
embed:
	@curl -fsS $(ENDPOINT)/v1/embeddings -H 'Content-Type: application/json' \
	  -d '{"input":"$(subst ",,$(QUERY_PREFIX))what is a TPU?"}' \
	  | python3 -c "import json,sys,math;e=json.load(sys.stdin)['data'][0]['embedding'];print('dim',len(e),'norm %.5f'%math.sqrt(sum(x*x for x in e)))"

gpu-mem:
	@python3 -c "import glob,os;d=os.path.dirname(sorted(glob.glob('/sys/class/drm/card*/device/mem_info_vram_used'))[0]);v=[int(open(os.path.join(d,f)).read()) for f in ('mem_info_vram_used','mem_info_vram_total','mem_info_gtt_used','mem_info_gtt_total')];print(f'VRAM {v[0]/2**20:.0f} / {v[1]/2**20:.0f} MiB  GTT {v[2]/2**20:.0f} / {v[3]/2**20:.0f} MiB')"

parity:
	cd $(RUN) && test -f ref.npy || (cd $(RUN) && HF_HUB_OFFLINE=1 python3 ref.py $(MODEL_SNAPSHOT_DIR))
	cd $(RUN) && ./run.sh

lint:
	ruff check $(RUN)
	bash -n $(RUN)/run.sh
