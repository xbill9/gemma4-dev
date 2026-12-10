"""One greedy reply per prompt through Unsloth, one JSON line each.

python3 first_light.py --threads N --max-new N [--prompt code|story|both] [--profile]
"""

import argparse
import json
import resource
import sys

PROMPTS = {  # the prompts of local-llamacpp-i71360p-2b-q4_0's serve2.py
    "code": "Write a Python function that checks whether a number is prime, with a docstring and two doctests.",
    "story": "Write a short story about a lighthouse keeper who finds a message in a bottle.",
}


def read(path):
    try:
        return open(path).read().strip()
    except OSError:
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--threads", type=int, required=True)
    ap.add_argument("--max-new", type=int, default=64)
    ap.add_argument("--prompt", default="both")
    a = ap.parse_args()

    import torch
    import transformers
    from unsloth_engine import Engine

    eng = Engine(threads=a.threads)
    names = list(PROMPTS) if a.prompt == "both" else [a.prompt]
    for name in names:
        temp0 = read("/sys/class/thermal/thermal_zone8/temp")
        text, stats = eng.generate(eng.render(PROMPTS[name]), a.max_new)
        print(json.dumps({
            "unsloth": eng.unsloth_version, "transformers": transformers.__version__,
            "torch": torch.__version__, "threads": torch.get_num_threads(),
            "platform_profile": read("/sys/firmware/acpi/platform_profile"),
            "pkg_temp_c_before": int(temp0) / 1000 if temp0 else None,
            "pkg_temp_c_after": int(read("/sys/class/thermal/thermal_zone8/temp")) / 1000,
            "load_s": round(eng.load_s, 2), "prompt": name, **stats,
            "peak_rss_mib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss // 1024,
            "reply": text,
        }, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    sys.exit(main())
