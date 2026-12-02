"""SHA-256 over a GGUF's tensors only (name + raw bytes, sorted by name), ignoring metadata.

A GGUF's file hash changes with converter metadata (general.name comes from the input
directory's name, license/tags from the model README), so two conversions of the same
weights can differ by file hash and still hold identical tensors. This is the hash that
says whether the weights are the same.

usage: PYTHONPATH=$LLAMA_CPP_DIR/gguf-py python3 tensor_sha.py file.gguf [...]
"""
import hashlib
import sys

from gguf import GGUFReader

for path in sys.argv[1:]:
    reader = GGUFReader(path)
    h = hashlib.sha256()
    for t in sorted(reader.tensors, key=lambda t: t.name):
        h.update(t.name.encode())
        h.update(bytes(t.data))
    print(h.hexdigest(), len(reader.tensors), path)
