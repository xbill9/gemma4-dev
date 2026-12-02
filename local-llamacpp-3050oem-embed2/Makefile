# local-llamacpp-3050oem-embed2 — see tpu.env.
include tpu.env
export
LLAMA_CPP ?= /home/xbill/llama.cpp
SNAP = $(HOME)/.cache/huggingface/hub/models--google--embeddinggemma-2/snapshots/$(MODEL_REVISION)

.PHONY: download gguf serve parity
download:
	hf download $(MODEL_NAME) --revision $(MODEL_REVISION)
# Convert with the converter of the commit that serves it (a worktree at LLAMA_CPP_COMMIT).
gguf: download
	test -d /tmp/llama-$(LLAMA_CPP_COMMIT) || git -C $(LLAMA_CPP) worktree add --detach /tmp/llama-$(LLAMA_CPP_COMMIT) $(LLAMA_CPP_COMMIT)
	mkdir -p $(dir $(MODEL_PATH))
	python3 /tmp/llama-$(LLAMA_CPP_COMMIT)/convert_hf_to_gguf.py $(SNAP) --outtype bf16 --outfile $(MODEL_PATH)
	echo "$(MODEL_SHA256)  $(MODEL_PATH)" | sha256sum -c
serve:
	$(LLAMA_SERVER_BIN) -m $(MODEL_PATH) --host 127.0.0.1 --port $(PORT) --embeddings --pooling $(POOLING) \
	  -ngl 99 -c $(CONTEXT_SIZE) -b $(UBATCH) -ub $(UBATCH) --parallel 1 -t 6
