"""Reference: sentence-transformers, fp32, CPU, text tower only (same settings as the T4 rig)."""
import sys
import time
import numpy as np
from sentence_transformers import SentenceTransformer
from texts import TEXTS

st = SentenceTransformer(sys.argv[1], device="cpu", model_kwargs={"dtype": "float32"},
                         config_kwargs={"vision_config": None, "audio_config": None})
t = time.time()
R = np.stack([st.encode([x], normalize_embeddings=True, convert_to_numpy=True)[0] for x in TEXTS]).astype(np.float64)
print(f"encode {time.time() - t:.1f}s")
np.save("ref.npy", R)
toks = [len(st.tokenizer(x)["input_ids"]) for x in TEXTS]
np.save("ref_tokens.npy", np.array(toks))
print("dim", R.shape, "tokens (ST tokenizer)", toks)
