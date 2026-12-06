# local-pytorch-sc7180p-2b-q4w4a16emb4

Gemma 4 E2B, the QAT W4A16 repack with int4 vocabulary tables
(`xbill9/gemma-4-E2B-it-qat-q4_0-w4a16-ct-text-emb4`), in plain PyTorch on the CPU of a
Samsung Galaxy Book Go (Snapdragon 7c Gen 2, 3.4 GiB). See `CLAUDE.md`.

    sudo apt install python3-torch python3-transformers python3-safetensors python3-accelerate
    python3 first_light.py --threads 8 --max-new 64 --prompt "Hi"
