"""Parity texts. The first five are verbatim from
gemma4-dev/gpu-vllm-t4-embed2/benchmarks/runs/2026-10-07-first-serve-t4/scripts/parity.py,
so the numbers line up with the T4 rig's 1-cos <= 7.0e-9."""

Q = "task: search result | query: "
D = "title: none | text: "
long = " ".join(
    f"Sentence {i}: tensor processing units accelerate matrix multiplication for neural networks."
    for i in range(120)
)
# ~7k tokens: crosses the 512 sliding window many times, exercising the full-attention layers.
vlong = " ".join(
    f"Paragraph {i}: the integrated Radeon shares system memory, and its Vulkan driver is RADV; "
    f"embedding models pool every token, so precision errors accumulate over length."
    for i in range(200)
)
TEXTS = [
    Q + "Which accelerator has no bf16 datapath?",
    D + "The Tesla T4 is a Turing part with fp16 tensor cores and no bfloat16 support.",
    D + "Sourdough bread needs a starter, flour, water and salt.",
    "task: sentence similarity | query: A cat sat on the mat.",
    D + long,
    D + vlong,
    D + "Zürich, 東京, Москва, and São Paulo — naïve café façade, emoji 🚀🧪.",
    D + "def f(x):\n    return [i * i for i in range(x) if i % 2]\n",
    Q + "how much memory does an encoder need without a kv cache",
]
