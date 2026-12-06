"""Load the repack, answer one prompt greedily, print load time, memory and speeds as one JSON line.

python3 first_light.py [--threads N] [--max-new N] [--prompt TEXT]
"""

import argparse
import json
import resource

import torch


def rss_mib():
    fields = dict(line.split(":", 1) for line in open("/proc/self/status") if ":" in line)
    return {k: int(fields[k].split()[0]) // 1024 for k in ("VmRSS", "RssAnon", "RssFile", "VmSwap")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--threads", type=int, default=None)
    ap.add_argument("--max-new", type=int, default=64)
    ap.add_argument("--prompt", default="Explain in two sentences why the sky is blue.")
    a = ap.parse_args()

    from cpu_engine import Engine

    eng = Engine(threads=a.threads)
    after_load = rss_mib()
    ids = eng.render([{"role": "user", "content": a.prompt}])
    text, stats = eng.generate(ids, max_new=a.max_new)
    print(
        json.dumps(
            {
                "torch": torch.__version__,
                "threads": torch.get_num_threads(),
                "load_s": round(eng.load_s, 1),
                "int4_linears": eng.int4_linears,
                "mem_after_load_mib": after_load,
                "mem_after_reply_mib": rss_mib(),
                "peak_rss_mib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss // 1024,
                **stats,
                "prompt": a.prompt,
                "reply": text,
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
